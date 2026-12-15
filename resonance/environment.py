"""Private local environments. All exported mixes use the same dry speech as A/B."""

import base64
import hashlib
import io
import json
import re
import secrets
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import soundfile as sf
from scipy import signal

from .design import lookup
from .engine import RATE

SCENES = (
    "studio",
    "home",
    "office",
    "kitchen",
    "cafe",
    "car",
    "outdoors",
    "construction",
)
DEFAULTS = {
    "environment": "studio",
    "performance": "standard",
    "mic": "clean",
    "level": 22,
    "size": 35,
    "distance": 0,
    "reverb": 0,
    "variation": 25,
    "adapt": False,
    "pitch": 50,
    "pace": 50,
    "pause": 50,
    "color": 50,
}
URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/dpdfnet2.onnx"
DIGEST = "ce35d6025fc71df0ef10d1540e1b7916837bbfe5f6896deb744508d2cad487a9"


def denoiser_file(root, download=False):
    path = root / "dpdfnet2.onnx"
    if not path.exists() and download:
        with urlopen(URL, timeout=90) as f:
            raw = f.read(11000000)
        if hashlib.sha256(raw).hexdigest() != DIGEST:
            raise ValueError("Unexpected speech enhancement model.")
        with path.open("xb") as f:
            f.write(raw)
    if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Run resonance-models to install or verify DPDFNet2.")
    return path


def separate(root, x):
    import sherpa_onnx as sh

    cfg = sh.OfflineSpeechDenoiserConfig()
    cfg.model.dpdfnet.model = str(denoiser_file(root))
    model = sh.OfflineSpeechDenoiser(cfg)
    clean = np.asarray(model.run(x.astype("f"), 16000).samples)
    if len(clean) != len(x) or not np.isfinite(clean).all() or clean.std() < 0.00015:
        raise ValueError("No clear speech was recovered. Try a closer recording.")
    return clean, x - clean


def settings(params):
    if not isinstance(params, dict) or set(params) - set(DEFAULTS):
        raise ValueError("Unknown environment settings.")
    cfg = DEFAULTS | params
    name = cfg["environment"]
    if not isinstance(name, str) or (
        name not in SCENES and not re.fullmatch("[0-9a-f]{16}", name)
    ):
        raise ValueError("Unknown environment.")
    if (
        cfg["performance"] not in ("standard", "conversation", "measured")
        or cfg["mic"] not in ("clean", "laptop", "phone", "warm")
        or type(cfg["adapt"]) is not bool
    ):
        raise ValueError("Invalid microphone or delivery.")
    for k in (
        "level",
        "size",
        "distance",
        "reverb",
        "variation",
        "pitch",
        "pace",
        "pause",
        "color",
    ):
        if type(cfg[k]) not in (float, int) or not 0 <= cfg[k] <= 100:
            raise ValueError("Use 0–100 for environment controls.")
    return cfg


def gap(cfg):
    base = 6720 if cfg["performance"] == "measured" else 3600
    return round(base * cfg["pause"] / 50)


def wav(x, rate=RATE):
    f = io.BytesIO()
    sf.write(
        f, x / max(1.0, np.max(abs(x)) / 0.975), rate, format="WAV", subtype="PCM_16"
    )
    return f.getvalue()


def uri(raw):
    return "data:audio/wav;base64," + base64.b64encode(raw).decode()


def mono(raw):
    return sf.read(io.BytesIO(raw), dtype="float32")[0]


def place(root, name):
    if name == "studio":
        return None
    if name in SCENES:
        path = Path(__file__).with_name("ambience") / (name + ".flac")
    else:
        path = lookup(root.parent / "environments", name) / "room.wav"
    if not path.is_file() or path.is_symlink():
        raise ValueError("Missing environment recording.")
    x, r = sf.read(path, dtype="float32")
    return signal.resample_poly(x, RATE, r) if r != RATE else x


def bed(root, cfg):
    x = place(root, cfg["environment"])
    if x is None or not cfg["level"]:
        return np.zeros(RATE, dtype="f")
    # Crossfade the seam. Two differently phased passes give slow movement.
    n = min(int(0.7 * RATE), len(x) // 5)
    fade = np.linspace(0, np.pi / 2, n)
    z = np.r_[x[n:-n], x[-n:] * np.cos(fade) + x[:n] * np.sin(fade)]
    a = cfg["variation"] / 100
    if a:
        cycle = np.linspace(0, np.pi * 2, len(z) * 2, endpoint=False)
        mix = 0.5 * a * (1 - np.cos(cycle))
        z = np.tile(z, 2)
        z = (1 - 0.65 * mix) * z + 0.65 * mix * np.roll(z, int(0.37 * len(z)))
        z *= 1 + 0.22 * a * np.sin(3 * cycle)
    z -= z.mean()
    # Smooth peak compression keeps rare kitchen impacts comfortable.
    z = np.tanh(z / (4 * max(z.std(), 1e-6)))
    return z * (0.078 * 10 ** ((-45 + 0.39 * cfg["level"]) / 20) / max(z.std(), 1e-6))


def response(cfg):
    """Combine microphone coloration, distance attenuation and early reflections."""
    mic = cfg["mic"]
    dist = cfg["distance"] / 100
    wet = cfg["reverb"] / 100
    size = cfg["size"] / 100
    boost = (
        cfg["level"] / 100 if cfg["adapt"] and cfg["environment"] != "studio" else 0.0
    )
    impulse = np.zeros(640)
    impulse[0] = 1
    if mic in ("phone", "laptop"):
        band = (300, 3400) if mic == "phone" else (160, 7400)
        impulse = signal.sosfilt(
            signal.butter(3, band, btype="bandpass", fs=RATE, output="sos"), impulse
        )
    if mic == "warm" or dist:
        cutoff = 10500 - 5800 * dist - (2100 if mic == "warm" else 0)
        impulse = signal.sosfilt(
            signal.butter(2, cutoff, fs=RATE, output="sos"), impulse
        )
    if cfg["color"] != 50:
        tilt = (cfg["color"] - 50) / 50
        low = signal.sosfilt(signal.butter(1, 1550, fs=RATE, output="sos"), impulse)
        impulse += (10 ** (tilt * 5 / 20) - 1) * (impulse - low)
    if boost:
        impulse += 0.45 * boost * np.diff(impulse, prepend=0.0)
    impulse *= 10 ** ((-8 * dist + 3 * boost) / 20)
    if not wet:
        return (
            impulse
            if mic != "clean" or dist or boost or cfg["color"] != 50
            else np.ones(1)
        )
    t = np.arange(int(RATE * (0.22 + 0.92 * size))) / RATE
    rng = np.random.default_rng(214)
    tail = rng.normal(size=len(t)) * np.exp(-7 * t / t[-1])
    tail[: int(RATE * (0.012 + 0.038 * size))] = 0
    tail = signal.sosfilt(signal.butter(2, 5300, fs=RATE, output="sos"), tail)
    tail *= 0.45 / np.linalg.norm(tail)
    for offset, gain in [(11, 0.32), (19, -0.23), (32, 0.17)]:
        tail[round(offset * (0.7 + size) * 0.001 * RATE)] += gain
    tail *= wet * (0.8 + dist)
    tail[0] = 1
    return signal.fftconvolve(impulse, tail)


def render_mix(root, raw, cfg):
    cfg = settings(cfg)
    ir = response(cfg)
    if len(ir) == 1 and (cfg["environment"] == "studio" or not cfg["level"]):
        return raw
    x = mono(raw)
    y = signal.oaconvolve(x, ir) if len(ir) > 1 else x.copy()
    if cfg["environment"] != "studio" and cfg["level"]:
        b = bed(root, cfg)
        y = y + np.resize(b, len(y))
        n = min(len(y) // 2, 480)
        y[:n] *= np.linspace(0, 1, n)
        y[-n:] *= np.linspace(1, 0, n)
    return wav(y)


def save_room(root, x, name):
    name = label(name)
    if (
        x.ndim != 1
        or not 5 * 16000 <= len(x) <= 30 * 16000
        or not np.isfinite(x).all()
        or x.std() < 0.000025
    ):
        raise ValueError("Use 5–30 seconds of audible room sound.")
    folder = root.parent / "environments" / secrets.token_hex(8)
    folder.mkdir(mode=0o700, parents=True)
    sf.write(folder / "room.wav", x, 16000)
    (folder / "name.txt").write_text(name, encoding="utf-8")
    return {"key": folder.name, "name": name}


def label(name):
    if (
        not isinstance(name, str)
        or not 1 <= len(name.strip()) <= 48
        or not name.isprintable()
    ):
        raise ValueError("Give this a name of 1–48 characters.")
    return name.strip()


def scene(root, key):
    p = lookup(root.parent / "scenes", key)
    data = json.loads((p / "scene.json").read_text(encoding="utf-8"))
    return data["voice"], settings(data["settings"])


def calibrate(x):
    # Fit a decay estimate after a single impulse. Noise-floor truncation
    # keeps room tone out of the early decay slope.
    peak = int(np.argmax(abs(x)))
    if peak < 3200 or len(x) - peak < 11200 or abs(x[peak]) > 0.995:
        raise ValueError(
            "Leave half a second before and one second after one unclipped clap."
        )
    noise = max(1e-12, np.mean(x[: peak - 2400] ** 2))
    e = np.mean(x[peak : peak + 11200].reshape(-1, 160) ** 2, axis=1)
    db = 10 * np.log10(np.maximum(e, 1e-12) / noise)
    idx = np.flatnonzero((db > 6) & (db < db.max() - 4))
    idx = idx[idx < 36]
    if len(idx) < 6 or db.max() < 27:
        raise ValueError("Too little decay to estimate. Try a clearer clap.")
    slope, _intercept = np.polyfit(idx * 0.01, db[idx], 1)
    if slope >= -30 or np.corrcoef(idx, db[idx])[0, 1] > -0.70:
        raise ValueError(
            "Couldn't measure a clean decay. Try one clap in a quieter room."
        )
    rt = float(np.clip(-60 / slope, 0.22, 1.14))
    return {"seconds": round(rt, 2), "size": round(100 * (rt - 0.22) / 0.92)}


PATHS = (
    "/rooms",
    "/room-capture",
    "/clap",
    "/room-save",
    "/scene-save",
    "/scene-show",
    "/scene-export",
    "/room-preview",
    "/remix",
    "/isolate",
    "/isolate-use",
)


def route(s, path, body, send):
    from .library import resolve

    root = s.root
    storage = root.parent
    capture = s.folder / "room.wav"
    if path == "/rooms":
        rooms = [
            {"key": p.parent.name, "name": p.read_text(encoding="utf-8")}
            for p in sorted((storage / "environments").glob("*/name.txt"))
        ]
        scenes = [
            {"key": p.parent.name, **json.loads(p.read_text(encoding="utf-8"))}
            for p in sorted((storage / "scenes").glob("*/scene.json"))
        ]
        send({"rooms": rooms, "scenes": scenes, "storage": str(storage)})
        return
    if path in ("/clap", "/room-capture"):
        x = np.frombuffer(body, dtype="<i2").astype("f") / 32768
        if path == "/clap":
            if not 32000 <= len(x) <= 160000:
                raise ValueError("Record 2–10 seconds for calibration.")
            send({"calibration": calibrate(x)})
            return
        if not 5 * 16000 <= len(x) <= 30 * 16000 or x.std() < 0.000025:
            raise ValueError("Capture 5–30 seconds of audible ambience.")
        sf.write(capture, x, 16000)
        send({"captured": uri(wav(x, 16000))})
        return
    if path == "/isolate":
        original = s.folder / "original.wav"
        if not original.exists():
            raise ValueError("Record or import speech first.")
        x = sf.read(original, dtype="float32")[0]
        clean, removed = separate(root, x)
        sf.write(s.folder / "clean.wav", clean, 16000)
        send({"clean": uri(wav(clean, 16000)), "removed": uri(wav(removed, 16000))})
        return
    data = json.loads(body)
    if not isinstance(data, dict):
        raise TypeError("Invalid settings.")
    if path == "/scene-show":
        import subprocess
        import sys

        folder = lookup(storage / "scenes", data.get("key"))
        target = folder / "scene.json"
        if (
            sys.platform not in ("darwin", "win32")
            or not target.is_file()
            or target.is_symlink()
        ):
            raise ValueError("This saved mix cannot be shown in Finder.")
        if sys.platform == "win32":
            import os

            os.startfile(str(folder.resolve()))
        else:
            subprocess.run(["/usr/bin/open", "-R", str(target)], check=True, timeout=6)
        return
    if path == "/isolate-use":
        which = "clean" if data.get("clean") is True else "original"
        x = sf.read(s.folder / (which + ".wav"))[0]
        sf.write(s.folder / "capture.wav", signal.resample_poly(x, 3, 2), RATE)
        send({"used": which})
        return
    if path == "/room-save":
        if not capture.exists():
            raise ValueError("Record an environment first.")
        send({"room": save_room(root, sf.read(capture)[0], data.get("name"))})
        return
    cfg = settings(data.get("settings", {}))
    if path == "/room-preview":
        ir = response(cfg)
        send(
            {
                "bed": None
                if data.get("filters_only") is True
                else uri(wav(bed(root, cfg))),
                "ir": uri(wav(ir)) if len(ir) > 1 else None,
                "gain": float(max(1, np.max(abs(ir)) / 0.975)),
            }
        )
        return
    if path == "/remix":
        if not getattr(s, "dry", None):
            raise ValueError("Render a phrase first.")
        send({"mixed": uri(render_mix(root, s.dry, cfg))})
        return
    voice = resolve(storage / "voices", data.get("voice"))
    record = {"settings": cfg, "voice": voice.name}
    if cfg["environment"] not in SCENES:
        lookup(storage / "environments", cfg["environment"])
    if path == "/scene-export":
        send({"file": base64.b64encode(json.dumps(record, indent=2).encode()).decode()})
        return
    record["name"] = label(data.get("name"))
    dest = storage / "scenes" / secrets.token_hex(8)
    dest.mkdir(mode=0o700, parents=True)
    (dest / "scene.json").write_text(json.dumps(record))
    send({"scene": {"key": dest.name, **record}})
