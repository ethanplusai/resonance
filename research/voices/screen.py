"""Screen a batch while generation proceeds, without loading a second TTS model."""

import json
import sys
import time
from pathlib import Path

import soundfile as sf
from scipy.signal import resample_poly

from resonance.acoustics import measures
from resonance.design import SCRIPT
from resonance.evaluate import tokens
from resonance.studio import Studio


def main(root, base):
    s = Studio(root, base, "none")
    s.accel = False
    for i in range(100):
        path = base / "batch" / f"{i:03d}"
        for _ in range(100):
            if (path / "voice.json").exists():
                break
            time.sleep(1)
        if not (path / "voice.json").exists():
            raise TimeoutError(str(path))
        if (path / "screen.json").exists():
            continue
        x = sf.read(path / "reference.wav")[0]
        try:
            result = measures(x)
            transcript = s.transcribe(resample_poly(x, 2, 3).astype("f"))
            result.update(match=tokens(SCRIPT) == tokens(transcript), heard=transcript)
        except ValueError:
            result = {"match": False}
        (path / "screen.json").write_text(json.dumps(result))
        print(i, result["match"], flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
