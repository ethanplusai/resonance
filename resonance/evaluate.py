import json
import re
import statistics

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

NUMBERS = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
    "twenty",
]


def tokens(x):
    words = re.findall("[a-z0-9]+", x.lower().replace("'", "").replace("’", ""))

    return [
        NUMBERS[int(w)]
        if w.isdigit() and len(w) <= 2 and str(int(w)) == w and int(w) < len(NUMBERS)
        else w
        for w in words
    ]


def summarize(config):
    rows = config["runs"]
    return {
        "similarity": statistics.mean(x["similarity"] for x in rows),
        "onset": statistics.median(x["play"] for x in rows),
        "speed": 1 / statistics.median(x["rtf"] for x in rows),
        "flags": sum(not x["match"] or x["gap"] > 0.001 for x in rows),
    }


def recommend(configs):
    # Use a small indifference band to avoid chasing tiny score changes.
    eligible = {
        k: v["summary"]
        for k, v in configs.items()
        if not v["summary"]["flags"] and v["summary"]["speed"] > 1
    }
    if not eligible:
        return None
    best = max(v["similarity"] for v in eligible.values())
    return min(
        (k for k, v in eligible.items() if v["similarity"] >= best - 0.02),
        key=lambda k: eligible[k]["onset"],
    )


def evaluate(folder, verifier, asr):
    import sherpa_onnx as sh
    from faster_whisper import WhisperModel

    speaker = sh.SpeakerEmbeddingExtractor(
        sh.SpeakerEmbeddingExtractorConfig(model=str(verifier), num_threads=3)
    )
    whisper = WhisperModel(
        str(asr),
        device="cpu",
        compute_type="int8",
        cpu_threads=4,
        local_files_only=True,
    )

    def samples(name):
        x, r = sf.read(folder / (name + ".wav"))
        return resample_poly(x, 16000, r).astype("f")

    def embedding(x):
        s = speaker.create_stream()
        s.accept_waveform(16000, x)
        s.input_finished()
        z = np.array(speaker.compute(s))
        if not np.isfinite(z).all() or not np.linalg.norm(z):
            raise ValueError("Speaker check failed")
        return z / np.linalg.norm(z)

    ref = embedding(samples("reference"))
    state = json.loads((folder / "session.json").read_text(encoding="utf-8"))
    for key, cfg in state["configs"].items():
        for i, run in enumerate(cfg["runs"]):
            x = samples(key + str(i))
            heard = " ".join(
                p.text.strip()
                for p in whisper.transcribe(x, language="en", beam_size=2)[0]
            )
            run.update(
                heard=heard,
                match=tokens(heard) == tokens(state["lines"][i]),
                similarity=float(embedding(x) @ ref),
            )
        cfg["summary"] = summarize(cfg)
        print(key, cfg["summary"], flush=True)
    state["pick"] = recommend(state["configs"])
    (folder / "session.json").write_text(json.dumps(state, indent=2))
    return state


def crosscheck(first, second):
    """Keep labels aligned by checkpoint and temperature across two sessions."""

    def identity(cfg):
        return (cfg["model"], cfg["temp"])

    keys = {identity(c): k for k, c in first["configs"].items()}
    if set(keys) != {identity(c) for c in second["configs"].values()}:
        raise ValueError("Compare the same checkpoints and settings in both sessions")
    if set(map(str.lower, first["lines"])) & set(map(str.lower, second["lines"])):
        raise ValueError("Use different test lines in the second session")
    configs = {}
    for c in second["configs"].values():
        k = keys[identity(c)]
        runs = first["configs"][k]["runs"] + c["runs"]
        configs[k] = {**c, "runs": runs, "summary": summarize({"runs": runs})}
    picks = [
        first["pick"],
        keys[identity(second["configs"][second["pick"]])] if second["pick"] else None,
    ]
    return {
        "lines": first["lines"] + second["lines"],
        "configs": configs,
        "pick": picks[0] if picks[0] == picks[1] else None,
        "checks": picks,
        "split": len(first["lines"]),
    }
