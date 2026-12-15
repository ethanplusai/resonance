"""Standalone, offline paired listening test. Generates no network traffic."""

import json
import random
import sys
from pathlib import Path

from resonance.report import clip


def main(base, dest):
    groups = json.loads((base / "shortlist.json").read_text())
    rng = random.Random(61000)
    pairs = []
    for group in groups:
        if len(group) < 2:
            continue
        winner = group[0]
        control = rng.choice(group[1:])
        pair = [
            (key, clip(base / "batch" / key / "reference.wav"), key == winner)
            for key in (winner, control)
        ]
        pairs.append(pair)
    template = Path(__file__).with_name("trial.html").read_text()
    with dest.open("x") as f:
        f.write(template.replace("__PAIRS__", json.dumps(pairs)))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
