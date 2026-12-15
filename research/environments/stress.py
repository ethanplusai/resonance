"""Stress test each field recording at a conversational and a high level."""

import json
import sys
from pathlib import Path

from scipy.signal import resample_poly

from resonance.environment import SCENES, mono, render_mix, settings
from resonance.evaluate import tokens
from resonance.library import resolve
from resonance.speech import Speaker
from resonance.studio import Studio


def run(models, out):
    out.mkdir(exist_ok=True)
    speaker = Speaker(models)
    studio = Studio(models, out, "none")
    result = []
    for name, text in (
        ("Hugo", "Could you call me back on Thursday, just after lunch?"),
        ("Ada", "Your table is booked for six. Did you want to sit outside?"),
        ("Ravi", "Sorry, I missed the last part. Could you say that again?"),
    ):
        raw = speaker.render(resolve(speaker.library, name), text, "conversation")
        for room in SCENES:
            for level in (0,) if room == "studio" else (36, 78):
                mix = render_mix(
                    models, raw, settings({"environment": room, "level": level})
                )
                try:
                    heard = studio.transcribe(
                        resample_poly(mono(mix), 2, 3).astype("f")
                    )
                except ValueError:
                    heard = ""
                row = {
                    "voice": name,
                    "environment": room,
                    "level": level,
                    "text": text,
                    "heard": heard,
                    "match": tokens(heard) == tokens(text),
                }
                print(name, room, level, row["match"], flush=True)
                result.append(row)
                (out / "stress.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
