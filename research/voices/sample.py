"""Stream OpenSLR 141 dev_clean.tar.gz on stdin. Keep at most four clips per speaker."""

import io
import re
import sys
import tarfile
from collections import Counter
from pathlib import Path

import soundfile as sf

out = Path(sys.argv[1])
out.mkdir(exist_ok=True)
counts = Counter()
with tarfile.open(fileobj=sys.stdin.buffer, mode="r|gz") as data:
    for item in data:
        name = Path(item.name).name
        if (
            not item.isfile()
            or not re.fullmatch(r"\d+_[0-9_]+\.wav", name)
            or not 240000 < item.size < 576100
        ):
            continue
        sp = name.split("_")[0]
        if counts[sp] >= 4:
            continue
        raw = data.extractfile(item).read()
        info = sf.info(io.BytesIO(raw))
        if info.samplerate == 24000 and info.channels == 1 and 5 <= info.duration <= 12:
            (out / name).write_bytes(raw)
            counts[sp] += 1
            if counts[sp] == 1:
                print(len(counts), name, flush=True)
print(len(counts), sum(counts.values()))
