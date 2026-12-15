"""Design voices from language. Only explicitly saved synthetic voices persist."""

import io
import itertools
import json
import re
import secrets
import shutil
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from .engine import RATE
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
    meta = json.loads((folder / "voice.json").read_text(encoding="utf-8"))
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


def install(root, x, meta, transcript=SCRIPT):
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = root / secrets.token_hex(8)
    path.mkdir(mode=0o700)
    sf.write(path / "reference.wav", x, RATE)
    (path / "reference.txt").write_text(transcript, encoding="utf-8")
    (path / "voice.json").write_text(json.dumps(meta))
    return path


def route(s, path, body, send):
    import base64

    from .library import bundle, default_key, resolve, voices

    library = s.root.parent / "voices"
    draft = s.folder / "drafts"
    if path == "/library":
        result = []
        for folder in voices(library).values():
            file = folder / "voice.json"
            meta = json.loads(file.read_text(encoding="utf-8"))
            result.append(
                dict(
                    **meta,
                    key=file.parent.name,
                    envelope=envelope(sf.read(file.parent / "reference.wav")[0]),
                )
            )
        send({"library": result, "default": default_key(library)})
        return
    if path == "/import":
        from .library import import_pack

        send({"candidate": describe(import_pack(body, draft))})
        return
    data = json.loads(body)
    if not isinstance(data, dict):
        raise TypeError("Invalid request")
    if path == "/recording":
        text = data.get("text", "").strip()
        capture = s.folder / "capture.wav"
        if (
            not capture.exists()
            or not 1 <= len(text) <= 800
            or data.get("consent") is not True
        ):
            raise ValueError("Confirm permission and check the transcript first.")
        x = sf.read(capture)[0]
        folder = install(
            draft,
            x,
            {
                "name": "My recording",
                "source": "recording",
                "prompt": "",
                "seed": secrets.randbits(31),
            },
            text,
        )
        send({"candidate": describe(folder)})
        return
    if path == "/design":
        from . import backend
        from .backend import load_model

        prompt = data.get("prompt", "").strip()
        if not 8 <= len(prompt) <= 650:
            raise ValueError("Describe a voice in 8–650 characters.")
        if not (s.root / "design").is_dir():
            from .backend import WINDOWS

            command = "resonance-models --full" if WINDOWS else "resonance-models"
            raise ValueError(f"Run {command} to install VoiceDesign.")
        s.release()
        model = load_model(str(s.root / "design"))

        from .acoustics import distance, measures

        limits = json.loads(
            Path(__file__).with_name("ranges.json").read_text(encoding="utf-8")
        )
        candidates = []
        count = 6 if data.get("select") else 3
        for i in range(count):
            send({"attempt": i + 1, "count": count})
            if s.cancel.is_set():
                break
            seed = secrets.randbits(31)
            backend.seed_rng(seed)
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
            if count == 3:
                send({"candidate": describe(item)})
            else:
                try:
                    row = measures(x)
                except ValueError:
                    continue
                score = (
                    distance(row, limits)
                    + 20 * row["clipped"]
                    + 0.025 * abs(row["seconds"] - 9)
                )
                candidates.append((score, i, item))
        for _, _, item in sorted(candidates)[:3]:
            send({"candidate": describe(item)})
        return
    if path == "/blend":
        from .blend import mix

        return mix(s, data, send)
    source = (
        lookup(draft, data.get("key"))
        if data.get("draft")
        else resolve(library, data.get("key"))
    )
    if path in ("/match", "/take", "/keep-match", "/recreate", "/transfer"):
        from .optimize import route as optimize

        return optimize(s, path, source, data, send)
    if path == "/tone":
        from .acoustics import tone

        db = data.get("db")
        if db not in [-4, 4]:
            raise ValueError("Choose warmer or brighter.")
        meta = json.loads((source / "voice.json").read_text(encoding="utf-8"))
        meta["name"] = "Warmer" if db < 0 else "Brighter"
        meta["tone_db"] = db
        folder = install(
            draft,
            tone(sf.read(source / "reference.wav")[0], db),
            meta,
            (source / "reference.txt").read_text(encoding="utf-8"),
        )
        send({"candidate": describe(folder)})
        return
    if path == "/default":
        if data.get("draft"):
            raise ValueError("Save this voice first.")
        library.mkdir(mode=0o700, parents=True, exist_ok=True)
        # The standalone Reader may bundle an older stock library.
        if source.parent != library and not (library / source.name).exists():
            import tempfile

            from .library import FILES

            with tempfile.TemporaryDirectory(dir=library) as scratch:
                staged = Path(scratch) / "entry"
                staged.mkdir(mode=0o700)
                for filename in FILES:
                    shutil.copyfile(source / filename, staged / filename)
                staged.rename(library / source.name)
        tmp = library / secrets.token_hex(12)
        tmp.write_text(source.name)
        tmp.replace(library / "default.txt")
        send({"default": source.name})
        return
    if path == "/export":
        raw = (
            (source / "reference.wav").read_bytes()
            if data.get("wav")
            else bundle(source, data.get("settings"))
        )
        send({"download": base64.b64encode(raw).decode()})
        return
    if path == "/sample":
        send({"candidate": describe(source)})
        return
    if path == "/save":
        name = data.get("name", "").strip()
        if (
            not data.get("draft")
            or not 1 <= len(name) <= 40
            or name.casefold() == "default"
            or not name.isprintable()
        ):
            raise ValueError("Choose a name other than default.")
        meta = json.loads((source / "voice.json").read_text(encoding="utf-8"))
        meta["name"] = name
        dest = install(
            library,
            sf.read(source / "reference.wav")[0],
            meta,
            (source / "reference.txt").read_text(encoding="utf-8"),
        )
        send({"candidate": describe(dest)})
        return
    text = data.get("text", "").strip()
    if path == "/read" and not 1 <= len(text) <= 180:
        raise ValueError("Use 1–180 characters.")
    if path in ("/read", "/lab"):
        from .speech import Speaker

        if s.reader is None:
            s.release()
            s.reader = Speaker(s.root)
        if path == "/lab":
            import time

            for line in [
                "Wait, did that really work?",
                "Move my call to Friday at ten.",
                "I know it's late. We can finish this tomorrow.",
            ]:
                if s.cancel.is_set():
                    return
                start = time.monotonic()
                raw = s.reader.render(source, line)
                elapsed = round(time.monotonic() - start, 2)

                x = sf.read(io.BytesIO(raw), dtype="float32")[0]
                heard = s.transcribe(resample_poly(x, 2, 3).astype("f"))
                send(
                    {
                        "line": line,
                        "seconds": elapsed,
                        "heard": heard,
                        "match": tokens(line) == tokens(heard),
                        "reading": "data:audio/wav;base64,"
                        + base64.b64encode(raw).decode(),
                    }
                )
            return
        from .environment import render_mix, settings, uri

        cfg = settings(data.get("settings", {}))
        s.dry = s.reader.perform(source, text, cfg)
        audio = render_mix(s.root, s.dry, cfg)
        send({"dry": uri(s.dry), "visual": features(sf.read(io.BytesIO(s.dry))[0])})
        send({"reading": "data:audio/wav;base64," + base64.b64encode(audio).decode()})
        return
    s.release()
    for name in ("reference.wav", "reference.txt"):
        shutil.copyfile(source / name, s.folder / name)
    from .optimize import preferred

    recipe = preferred(source, s.root)
    s.configs = {"V": {"model": str(s.root / recipe.model), "temp": recipe.temperature}}
    # A new voice can reuse the V key with a different checkpoint.
    s.active = None
    if path == "/use":
        from .environment import settings

        s.configs["V"]["performance"] = settings(data.get("settings", {}))[
            "performance"
        ]
        s.handle("/choose", b"V", send)
        s.speaker_folder = source
        return
