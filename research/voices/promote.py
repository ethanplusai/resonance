"""Add the first take per direction to pass both new lines. Never copy human audio."""

import hashlib
import json
import shutil
import sys
from pathlib import Path


def main(base, stock):
    groups = json.loads((base / "shortlist.json").read_text())
    checks = json.loads((base / "checks.json").read_text())
    eligible = {
        k for k, v in checks.items() if len(v) == 2 and all(c["match"] for c in v)
    }
    selection = {}
    for group in groups:
        choices = [k for k in group if k in eligible]
        if not choices:
            continue
        k = choices[0]
        src = base / "batch" / k
        meta = json.loads((src / "voice.json").read_text())
        if meta["seed"] != 61000 + int(k):
            raise ValueError("Unexpected seed")
        key = hashlib.sha256((src / "reference.wav").read_bytes()).hexdigest()[:16]
        selection[meta["name"]] = k
        dest = stock / key
        dest.mkdir(exist_ok=True)
        for f in ("reference.wav", "reference.txt", "voice.json"):
            if (dest / f).exists() and (dest / f).read_bytes() != (
                src / f
            ).read_bytes():
                raise ValueError("ID collision")
            shutil.copyfile(src / f, dest / f)
    print(selection)
    (base / "selection.json").write_text(json.dumps(selection, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
