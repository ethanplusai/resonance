import base64
import io
import json
from pathlib import Path

import numpy as np
import soundfile as sf


def clip(path):
    x, r = sf.read(path)
    # Linear gain only. Keep silence and dynamics intact.
    x = x * min(0.095 / max(x.std(), 1e-8), 0.96 / max(float(np.max(abs(x))), 1e-8))
    buf = io.BytesIO()
    sf.write(buf, x, r, format="WAV", subtype="PCM_16")
    return "data:audio/wav;base64," + base64.b64encode(buf.getvalue()).decode()


def report(folder, other=None):
    state = json.loads((folder / "session.json").read_text(encoding="utf-8"))
    if state.get("audition") and other is not None:
        raise ValueError("Use check with model comparisons only.")
    alternate = {}
    split = len(state["lines"])
    if other is not None:
        from .evaluate import crosscheck

        if (other / "reference.wav").read_bytes() != (
            folder / "reference.wav"
        ).read_bytes() or (other / "reference.txt").read_text(encoding="utf-8") != (
            folder / "reference.txt"
        ).read_text(encoding="utf-8"):
            raise ValueError("Both sessions must use the same reference and transcript")
        second = json.loads((other / "session.json").read_text(encoding="utf-8"))
        state = crosscheck(state, second)
        alternate = {
            (c["model"], c["temp"]): key for key, c in second["configs"].items()
        }
    audio = {"ref": clip(folder / "reference.wav")}
    for k, cfg in state["configs"].items():
        if state.get("audition"):
            source = cfg["source"]
            if source not in {f"clip-{i}" for i in range(1, 5)}:
                raise ValueError("Invalid clip ID")
            audio["source" + k] = clip(folder.parent / source / "reference.wav")
        key = alternate.get((cfg["model"], cfg["temp"]))
        cfg["model"] = Path(cfg["model"]).name
        for i in range(len(state["lines"])):
            audio[k + str(i)] = clip(
                folder / f"{k}{i}.wav" if i < split else other / f"{key}{i - split}.wav"
            )
    payload = json.dumps(dict(**state, audio=audio)).replace("<", r"\u003c")
    template = Path(__file__).with_name("listen.html").read_text(encoding="utf-8")
    (folder / ("Compare.html" if other else "Listen.html")).write_text(
        template.replace("/*SESSION*/", payload), encoding="utf-8"
    )
