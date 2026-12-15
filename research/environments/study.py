import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

from resonance.environment import uri


def main(folder, dest):
    entries = {}
    for p in folder.glob("*.wav"):
        if (
            p.stem
            not in {
                "June",
                "level24",
                "level56",
                "standard",
                "size10",
                "size85",
                "laptop",
            }
            and "-" not in p.stem
        ):
            continue
        x = sf.read(p)[0]
        bars = np.array([max(abs(v)) for v in np.array_split(x, 49)])
        entries[p.stem] = {
            "url": uri(p.read_bytes()),
            "peaks": np.maximum(3, np.round(100 * bars / bars.max())).tolist(),
        }
    text = (
        Path(__file__)
        .with_name("listening.html")
        .read_text()
        .replace("__DATA__", json.dumps(entries))
    )
    with dest.open("x") as f:
        f.write(text)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
