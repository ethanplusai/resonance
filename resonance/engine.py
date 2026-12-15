"""Offline calibration. Only explicitly supplied model directories are loaded."""

import gc
import json
import random
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

RATE = 24000
LINES = [
    "Hey, I'm here. What's on your mind?",
    "Move the meeting to Friday and remind me to call her before noon.",
    "Wait. You did all that in a single afternoon? That's incredible.",
    "The train is leaving in ten minutes. Do you want me to hold the door?",
]


def prepare(path):
    x, r = sf.read(path, always_2d=True)
    x = resample_poly(x.mean(axis=1), RATE, r)
    if (
        not 3 * RATE <= len(x) <= 20 * RATE
        or not np.all(np.isfinite(x))
        or np.std(x) < 0.001
    ):
        raise ValueError("Use 3–20 seconds of clear, audible speech.")
    return x


def synth(model, folder, text, temp, seed):
    from . import backend

    backend.seed_rng(seed)
    start = time.perf_counter()
    audio = []
    chunks = []
    for part in model.generate(
        text=text,
        lang_code="english",
        ref_audio=str(folder / "reference.wav"),
        ref_text=(folder / "reference.txt").read_text(encoding="utf-8").strip(),
        temperature=temp,
        max_tokens=400,
        stream=True,
        streaming_interval=0.32,
    ):
        x = np.asarray(part.audio, dtype=np.float32).flatten()
        if x.size:
            audio.append(x)
            chunks.append((time.perf_counter() - start, len(x) / RATE))
    if not audio:
        raise ValueError("No audio returned")
    return np.concatenate(audio), chunks


def onset(x, chunks):
    # Keep 50 ms before speech. Wait until 100 ms of active material is buffered.
    frames = x[: len(x) // 240 * 240].reshape(-1, 240)
    hits = np.flatnonzero(np.mean(frames**2, axis=1) > 0.008**2)
    if not len(hits):
        raise ValueError("No speech detected")
    lead = int(hits[0]) / 100
    skip = max(0, lead - 0.05)
    ready = None
    total = 0
    gap = 0
    for arrived, duration in chunks:
        if ready is not None:
            gap = max(gap, arrived - (ready + total - skip))
        total += duration
        if ready is None and total >= lead + 0.1:
            ready = arrived
    if ready is None:
        ready = chunks[-1][0]
    return {
        "first": chunks[0][0],
        "raw": lead + chunks[0][0],
        "play": ready + lead - skip,
        "gap": gap,
        "rtf": chunks[-1][0] / total,
        "skip": skip,
    }


def render(folder, models, lines=LINES, progress=None):
    from . import backend
    from .backend import load_model

    candidates = [(str(Path(p).resolve()), t) for p in models for t in (0.3, 0.65)]
    random.SystemRandom().shuffle(candidates)
    configs = {
        chr(65 + i): {"model": p, "temp": t, "runs": []}
        for i, (p, t) in enumerate(candidates)
    }
    state = {"lines": lines, "configs": configs}
    for p in models:
        path = str(Path(p).resolve())
        print("Warming", path, flush=True)
        model = load_model(path)
        synth(model, folder, "Hello there.", 0.4, 19)
        for i, line in enumerate(lines):
            pairs = [(k, v) for k, v in configs.items() if v["model"] == path]
            for key, config in pairs[:: 1 if i % 2 == 0 else -1]:
                x, c = synth(model, folder, line, config["temp"], 41 + i)
                stats = onset(x, c)
                sf.write(folder / f"{key}{i}.wav", x, RATE)
                config["runs"].append(stats)
                print(key, i, round(stats["play"], 3), flush=True)
                if progress:
                    progress()
        del model
        gc.collect()
        backend.clear_cache()
    (folder / "session.json").write_text(json.dumps(state, indent=2))
