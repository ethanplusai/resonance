"""Run against installed weights and bundled synthetic voices only."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from resonance.engine import RATE
from resonance.environment import (
    SCENES,
    bed,
    mono,
    render_mix,
    separate,
    settings,
    wav,
)
from resonance.evaluate import tokens
from resonance.library import resolve
from resonance.speech import Speaker
from resonance.studio import Studio


def score(target, x):
    y = target * (target @ x) / (target @ target)
    return round(float(10 * np.log10((y @ y) / max(1e-14, (x - y) @ (x - y)))), 2)


def run(root, out):
    out.mkdir(exist_ok=True)
    s = Studio(root, out, "none")
    engine = Speaker(root)
    text = "Wait, are you still there? I thought you were already on your way."
    checks = []
    for i, name in enumerate(["June", "Theo", "Cleo"]):
        folder = resolve(engine.library, name)
        raw = engine.render(folder, text, "conversation")
        (out / f"{name}.wav").write_bytes(raw)
        clean = mono(raw)
        y = resample_poly(clean, 2, 3)
        for room in SCENES[1:]:
            cfg = settings(
                {
                    "environment": room,
                    "level": 36,
                    "size": 46,
                    "reverb": 27,
                    "distance": 12,
                    "mic": "clean",
                    "variation": 40,
                }
            )
            mixed = render_mix(root, raw, cfg)
            if not i:
                (out / f"{room}.wav").write_bytes(mixed)
            x = mono(mixed)
            asr = s.transcribe(resample_poly(x, 2, 3).astype("f"))
            bg = bed(root, cfg)
            noise = resample_poly(np.roll(bg, -i * RATE)[: len(clean)], 2, 3)
            noise = np.resize(noise, len(y))
            noisy = y + noise * (y.std() / noise.std()) * 10 ** (-5 / 20)
            enhanced, removed = separate(root, noisy)
            if i == 0 and room in ("office", "cafe", "kitchen"):
                for stem, v in [
                    ("input", noisy),
                    ("clean", enhanced),
                    ("removed", removed),
                ]:
                    (out / f"{room}-{stem}.wav").write_bytes(wav(v, 16000))
            row = {
                "voice": name,
                "environment": room,
                "match": tokens(asr) == tokens(text),
                "before": score(y, noisy),
                "after": score(y, enhanced),
                "peak": round(float(np.max(abs(x))), 4),
                "error": float(np.max(abs(noisy - enhanced - removed))),
            }
            checks.append(row)
            print(row, flush=True)
            (out / "results.json").write_text(json.dumps(checks, indent=2))
    for delivery in ("standard", "measured"):
        (out / f"{delivery}.wav").write_bytes(
            engine.render(resolve(engine.library, "June"), text, delivery)
        )
    for mic in ("phone", "warm", "laptop"):
        (out / f"{mic}.wav").write_bytes(
            render_mix(root, (out / "June.wav").read_bytes(), settings({"mic": mic}))
        )
    for level in [24, 56]:
        (out / f"level{level}.wav").write_bytes(
            render_mix(
                root,
                (out / "June.wav").read_bytes(),
                settings({"level": level, "environment": "office"}),
            )
        )
    for size in [10, 85]:
        (out / f"size{size}.wav").write_bytes(
            render_mix(
                root,
                (out / "June.wav").read_bytes(),
                settings({"size": size, "reverb": 60}),
            )
        )


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
