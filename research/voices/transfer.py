"""Check whether EQ changes on reference audio survive a new line."""

import io
import json
import sys
import tempfile
from pathlib import Path

import soundfile as sf
from validate import LINES

from resonance.acoustics import measures, tone
from resonance.speech import Speaker


def main(root, base):
    engine = Speaker(root)
    results = {}
    checks = json.loads((base / "checks.json").read_text())
    for k in list(checks)[:5]:
        folder = base / "batch" / k
        x = sf.read(folder / "reference.wav")[0]
        rows = []
        for db in (-4, 0, 4):
            with tempfile.TemporaryDirectory() as name:
                tmp = Path(name)
                sf.write(tmp / "reference.wav", tone(x, db), 24000)
                (tmp / "reference.txt").write_bytes(
                    (folder / "reference.txt").read_bytes()
                )
                y = sf.read(io.BytesIO(engine.render(tmp, LINES[0])))[0]
                rows.append(measures(y)["brightness"])
        print(k, rows, flush=True)
        results[k] = rows
    (base / "transfer.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
