"""Render unseen speech and check word accuracy and reference similarity."""

import json
import sys
from pathlib import Path

import numpy as np
import sherpa_onnx as sh
import soundfile as sf
from scipy.signal import resample_poly

from resonance.evaluate import tokens
from resonance.speech import Speaker
from resonance.studio import Studio

LINES = [
    "Wait, are you sure we have enough time to walk there?",
    "I'll move your call to Thursday at ten.",
]


def main(root, base):
    s = Studio(root, base, "none")
    engine = Speaker(root)
    sp = sh.SpeakerEmbeddingExtractor(
        sh.SpeakerEmbeddingExtractorConfig(
            model=str(root / "verify.onnx"), num_threads=3
        )
    )

    def embed(x):
        stream = sp.create_stream()
        stream.accept_waveform(16000, x)
        stream.input_finished()
        vec = np.array(sp.compute(stream))
        return vec / np.linalg.norm(vec)

    groups = json.loads((base / "shortlist.json").read_text())
    results = {}
    for g in groups:
        for key in g:
            folder = base / "batch" / key
            ref = embed(
                resample_poly(
                    sf.read(folder / "reference.wav", dtype="float32")[0], 2, 3
                )
            )
            checks = []
            for n, line in enumerate(LINES):
                path = folder / f"new{n}.wav"
                if not path.exists():
                    path.write_bytes(engine.render(folder, line))
                x = resample_poly(sf.read(path, dtype="float32")[0], 2, 3)
                try:
                    heard = s.transcribe(x)
                except ValueError:
                    heard = ""
                checks.append(
                    {
                        "match": tokens(heard) == tokens(line),
                        "similarity": round(float(embed(x) @ ref), 4),
                    }
                )
            results[key] = checks
            print(key, checks, flush=True)
            if all(c["match"] for c in checks):
                break
        (base / "checks.json").write_text(json.dumps(results, indent=1))
    print("completed", len(results))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
