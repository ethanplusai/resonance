"""Design voices from language. Only explicitly saved synthetic voices persist."""

import itertools
import json
import re
import secrets
import shutil

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from .engine import RATE, synth
from .evaluate import tokens
from .report import clip

SCRIPT = "We took the long way home. There was a little shop on the corner, still playing records at midnight. Do you remember that place?"


def features(x):
    """Log-spaced spectrogram and an approximate fundamental for voiced frames."""
    blocks = np.lib.stride_tricks.sliding_window_view(x, 1440)[::480]
    centered = blocks - blocks.mean(axis=1, keepdims=True)
    spec = np.abs(np.fft.rfft(centered * np.hanning(1440), 2048)) ** 2
    indices = np.geomspace(6, 740, 36).astype(int)
    bands = np.stack(
        [
            np.mean(spec[:, a:b], axis=1)
            for a, b in itertools.pairwise(indices)
            if b > a
        ],
        axis=1,
    )
    levels = 10 * np.log10(np.maximum(bands, 1e-10))
    img = np.clip((levels - np.max(levels) + 65) * 255 / 65, 0, 255)
    image = img[np.linspace(0, len(img) - 1, 160).astype(int)].astype(int)
    ac = np.fft.irfft(np.abs(np.fft.rfft(centered, 4096)) ** 2)
    ac /= np.maximum(ac[:, 0:1], 1e-6)
    pitch = []
    for a in ac:
        peaks = np.flatnonzero((a[1:-1] > a[:-2]) & (a[1:-1] >= a[2:])) + 1
        peaks = peaks[(peaks >= 65) & (peaks <= 340)]
        if len(peaks):
            best = max(a[peaks])
            if best > 0.47:
                pitch.append(RATE / peaks[a[peaks] >= best * 0.9][0])
    peaks = np.array([np.max(np.abs(chunk)) for chunk in np.array_split(x, 440)])
    return {
        "wave": (peaks / max(1e-8, peaks.max())).round(4).tolist(),
        "seconds": round(len(x) / RATE, 2),
        "pitch": round(float(np.median(pitch))) if len(pitch) > 8 else None,
        "bands": image.tolist(),
    }


def lookup(root, key):
    if not isinstance(key, str) or not re.fullmatch("[a-f0-9]{16}", key):
        raise ValueError("Invalid voice.")
    path = root / key
    if path.is_symlink() or not path.is_dir():
        raise ValueError("Voice unavailable.")
    return path


def envelope(x):
    energy = np.array([np.sqrt(np.mean(chunk**2)) for chunk in np.array_split(x, 8)])
    return (energy / max(1e-8, energy.max())).round(3).tolist()


def describe(folder):
    meta = json.loads((folder / "voice.json").read_text())
    x, r = sf.read(folder / "reference.wav")
    if r != RATE or x.ndim != 1:
        raise ValueError("Invalid sample")
    return dict(
        **meta,
        **features(x),
        envelope=envelope(x),
        key=folder.name,
        preview=clip(folder / "reference.wav"),
    )


def install(root, x, meta):
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = root / secrets.token_hex(8)
    path.mkdir(mode=0o700)
    sf.write(path / "reference.wav", x, RATE)
    (path / "reference.txt").write_text(SCRIPT)
    (path / "voice.json").write_text(json.dumps(meta))
    return path


def route(s, path, body, send):
    library = s.root.parent / "voices"
    draft = s.folder / "drafts"
    if path == "/library":
        result = []
        for file in sorted(
            library.glob("*/voice.json"), key=lambda f: f.stat().st_mtime, reverse=True
        ):
            meta = json.loads(file.read_text())
            result.append(
                dict(
                    **meta,
                    key=file.parent.name,
                    envelope=envelope(sf.read(file.parent / "reference.wav")[0]),
                )
            )
        send({"library": result})
        return
    data = json.loads(body)
    if not isinstance(data, dict):
        raise TypeError("Invalid request")
    if path == "/design":
        import mlx.core as mx
        from mlx_audio.tts.utils import load_model

        prompt = data.get("prompt", "").strip()
        if not 8 <= len(prompt) <= 650:
            raise ValueError("Describe a voice in 8–650 characters.")
        if not (s.root / "design").is_dir():
            raise ValueError("Run resonance-models to install VoiceDesign.")
        s.release()
        model = load_model(str(s.root / "design"))
        for i in range(3):
            if s.cancel.is_set():
                break
            seed = secrets.randbits(31)
            mx.random.seed(seed)
            x = np.concatenate(
                [
                    np.asarray(p.audio).flatten()
                    for p in model.generate_voice_design(
                        text=SCRIPT,
                        instruct=prompt,
                        language="english",
                        temperature=0.75,
                        max_tokens=255,
                    )
                ]
            )
            if (
                not 3 * RATE <= len(x) <= 20 * RATE
                or not np.isfinite(x).all()
                or x.std() < 0.001
            ):
                continue
            text = s.transcribe(resample_poly(x, 2, 3).astype("f"))
            if tokens(text) != tokens(SCRIPT):
                send({"rejected": i + 1})
                continue
            item = install(
                draft, x, {"name": f"Take {i + 1}", "prompt": prompt, "seed": seed}
            )
            send({"candidate": describe(item)})
        return
    source = lookup(draft if data.get("draft") else library, data.get("key"))
    if path == "/sample":
        send({"candidate": describe(source)})
        return
    if path == "/save":
        name = data.get("name", "").strip()
        if not data.get("draft") or not 1 <= len(name) <= 40:
            raise ValueError("Name this new voice first.")
        meta = json.loads((source / "voice.json").read_text())
        meta["name"] = name
        dest = install(library, sf.read(source / "reference.wav")[0], meta)
        send({"candidate": describe(dest)})
        return
    text = data.get("text", "").strip()
    if path == "/read" and not 1 <= len(text) <= 180:
        raise ValueError("Use 1–180 characters.")
    s.release()
    for name in ("reference.wav", "reference.txt"):
        shutil.copyfile(source / name, s.folder / name)
    s.configs = {"V": {"model": str(s.models[0]), "temp": 0.3}}
    if path == "/use":
        s.handle("/choose", b"V", send)
        return
    from mlx_audio.tts.utils import load_model

    model = load_model(str(s.models[0]))
    y, _ = synth(model, s.folder, text, 0.3, 41)
    sf.write(s.folder / "reading.wav", y, RATE)
    send({"reading": clip(s.folder / "reading.wav")})
