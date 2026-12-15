"""Summarize the read-speech sample and rank clean candidates within direction."""

import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

from resonance.acoustics import bounds, distance, measures, tone


def main(base):
    humans = {}
    subset = set((base / "ids.txt").read_text().split())
    for f in sorted((base / "human").glob("*.wav")):
        if f.stem not in subset:
            continue
        try:
            humans[f.stem] = measures(sf.read(f)[0])
        except ValueError:
            continue
    limits = bounds(humans.values())
    designs = {}
    for f in sorted((base / "batch").glob("*/screen.json")):
        row = json.loads(f.read_text())
        row["direction"] = json.loads((f.parent / "voice.json").read_text())["name"]
        if row["match"]:
            row["outlier"] = distance(row, limits)
            # Tie breaker favors ordinary pace for this one 24-word script.
            row["penalty"] = round(
                row["outlier"] + 20 * row["clipped"] + 0.025 * abs(row["seconds"] - 9),
                5,
            )
        row.pop("heard", None)
        designs[f.parent.name] = row
    good = [v for v in designs.values() if v["match"]]
    print(len(humans), len(designs), len(good), limits, bounds(good), flush=True)
    data = {"human": humans, "limits": limits, "designs": designs}
    (base / "measurements.json").write_text(json.dumps(data, indent=1))
    names = list(dict.fromkeys(v["direction"] for v in designs.values()))
    pairs = []
    for name in names:
        group = [
            k
            for k, v in designs.items()
            if v["direction"] == name and v["match"] and 3 <= v["seconds"] <= 20
        ]
        group.sort(key=lambda k: designs[k]["penalty"])
        if not group:
            continue
        pairs.append(group)
    (base / "shortlist.json").write_text(json.dumps(pairs))
    print(pairs)
    trials = []
    for group in pairs:
        x = sf.read(base / "batch" / group[0] / "reference.wav")[0]
        trials.append([measures(tone(x, g)) for g in (-4, 0, 4)])
    (base / "shelf.json").write_text(json.dumps(trials))
    for key in ["hz", "brightness", "seconds"]:
        print(key, np.median([[v[key] for v in t] for t in trials], axis=0))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
