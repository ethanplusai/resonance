"""Choose whole phrases from a longer, single-speaker English recording."""

import json

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from .engine import RATE


def windows(x):
    # Detect pauses in 10 ms frames. Cut inside quiet gaps only.
    rms = np.sqrt(np.mean(x[: len(x) // 240 * 240].reshape(-1, 240) ** 2, axis=1))
    peak = np.percentile(rms, 95)
    if peak < 0.003:
        raise ValueError("Recording too quiet")
    active = np.flatnonzero(rms > max(0.002, peak * 0.055))
    parts = np.split(active, np.flatnonzero(np.diff(active) > 28) + 1)
    if not len(active):
        raise ValueError("No speech found")
    spans = []
    for i, part in enumerate(parts):
        start = max(0, int(part[0]) - 12)
        for end_part in parts[i:]:
            stop = min(len(rms), int(end_part[-1]) + 13)
            length = stop - start
            if length > 1100:
                break
            if length < 400:
                continue
            v = rms[start:stop]
            occupancy = float(np.mean(v > max(0.002, peak * 0.055)))
            if occupancy < 0.42:
                continue
            y = x[start * 240 : stop * 240]
            clipping = float(np.mean(np.abs(y) >= 0.995))
            if clipping > 0.003:
                continue
            spans.append(
                {
                    "start": start,
                    "stop": stop,
                    "activity": occupancy,
                    "clipped": clipping,
                }
            )
    return spans


def shortlist(spans, limit=4):
    if not spans:
        raise ValueError(
            "No usable 4–11 second phrase. Try clear speech with pauses between sentences."
        )
    # Keep the earliest usable phrase as a baseline. Favor separate excerpts.
    first = min(spans, key=lambda s: (s["start"], abs(s["stop"] - s["start"] - 700)))
    chosen = [first]
    for s in sorted(
        spans, key=lambda s: abs(s["stop"] - s["start"] - 700) - 100 * s["activity"]
    ):
        if len(chosen) >= limit:
            break
        if all(s["stop"] <= a["start"] or a["stop"] <= s["start"] for a in chosen):
            chosen.append(s)
    return chosen


def rank(rows):
    # Similarity is to the rest of the recording, never the same samples.
    for row in rows:
        row["score"] = (
            row["similarity"]
            - 0.15 * (1 - row["confidence"])
            - 0.1 * (1 - row["activity"])
            - 10 * row["clipped"]
        )
    return max(rows, key=lambda r: r["score"])


def select(source, folder, verifier, asr):
    import sherpa_onnx as sh
    from faster_whisper import WhisperModel

    info = sf.info(source)
    if not 15 <= info.duration <= 120:
        raise ValueError("Provide 15–120 seconds from a single speaker.")
    x, r = sf.read(source, always_2d=True)
    x = resample_poly(x.mean(axis=1), RATE, r)
    if not np.all(np.isfinite(x)):
        raise ValueError("Invalid samples")
    candidates = shortlist(windows(x))
    whisper = WhisperModel(
        str(asr),
        device="cpu",
        compute_type="int8",
        cpu_threads=4,
        local_files_only=True,
    )
    speaker = sh.SpeakerEmbeddingExtractor(
        sh.SpeakerEmbeddingExtractorConfig(model=str(verifier), num_threads=3)
    )

    def audio(y):
        return resample_poly(y, 2, 3).astype("f")

    def emb(y):
        s = speaker.create_stream()
        s.accept_waveform(16000, audio(y))
        s.input_finished()
        z = np.array(speaker.compute(s))
        if not np.isfinite(z).all() or not np.linalg.norm(z):
            raise ValueError("Speaker check failed")
        return z / np.linalg.norm(z)

    rows = []
    for c in candidates:
        a, b = c["start"] * 240, c["stop"] * 240
        y = x[a:b]
        segments = list(
            whisper.transcribe(
                audio(y), language="en", word_timestamps=True, beam_size=2
            )[0]
        )
        words = [w for seg in segments for w in seg.words]
        if len(words) < 4:
            continue
        text = " ".join(s.text.strip() for s in segments)
        c.update(
            transcript=text,
            confidence=float(np.mean([w.probability for w in words])),
            similarity=float(emb(y) @ emb(np.r_[x[:a], x[b:]])),
            name=f"clip-{len(rows) + 1}",
        )
        rows.append(c)
    if not rows:
        raise ValueError("No clear transcript found")
    best = rank(rows)
    folder.mkdir(mode=0o700, parents=True)
    for row in rows:
        d = folder / row["name"]
        d.mkdir()
        y = x[row["start"] * 240 : row["stop"] * 240]
        sf.write(d / "reference.wav", y, RATE, subtype="FLOAT")
        (d / "reference.txt").write_text(row["transcript"], encoding="utf-8")
    state = {"duration": len(x) / RATE, "clips": rows, "selected": best["name"]}
    (folder / "selection.json").write_text(json.dumps(state, indent=2))
    print("Review the transcript before synthesis:", folder / best["name"])
    return state


def audition(folder, anchor, model_path, verifier, asr, lines):
    """Measure every candidate against separate speech from the same speaker."""
    import random

    from .backend import load_model
    from .engine import onset, prepare, synth
    from .evaluate import evaluate
    from .report import report

    selection = json.loads((folder / "selection.json").read_text(encoding="utf-8"))
    rows = selection["clips"]
    if len(rows) < 2:
        raise ValueError("Need two usable phrases to compare")
    target = prepare(anchor)
    result = folder / "audition"
    result.mkdir(mode=0o700)
    sf.write(result / "reference.wav", target, RATE, subtype="FLOAT")
    random.SystemRandom().shuffle(rows)
    configs = {}
    for i, c in enumerate(rows):
        name = c["name"]
        if name not in {f"clip-{j + 1}" for j in range(4)}:
            raise ValueError("Invalid clip ID")
        configs[chr(65 + i)] = {
            "model": str(model_path.resolve()),
            "temp": 0.3,
            "source": name,
            "selected": name == selection["selected"],
            "runs": [],
        }
    model = load_model(str(model_path.resolve()))
    synth(model, folder / rows[0]["name"], "Good morning.", 0.3, 101)
    for j, line in enumerate(lines):
        pairs = list(configs.items())
        offset = j % len(pairs)
        for key, cfg in pairs[offset:] + pairs[:offset]:
            x, t = synth(model, folder / cfg["source"], line, 0.3, 203 + j)
            sf.write(result / f"{key}{j}.wav", x, RATE)
            cfg["runs"].append(onset(x, t))
            print(j, key, flush=True)
    state = {"configs": configs, "lines": lines, "audition": True}
    (result / "session.json").write_text(json.dumps(state))
    evaluate(result, verifier, asr)
    report(result)
