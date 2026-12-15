"""Mix Qwen speaker vectors before synthesis, without a dominant audio prompt."""

import json
import secrets

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from .design import SCRIPT, describe, install
from .engine import RATE
from .evaluate import tokens
from .library import resolve


def weights(values):
    w = np.asarray(values, dtype=float)
    if (
        w.shape != (3,)
        or not np.isfinite(w).all()
        or min(w) < 0
        or max(w) > 100
        or w.sum() <= 0
    ):
        raise ValueError("Give at least one voice some weight.")
    return w / w.sum()


def variations(w):
    yield w
    for i in [k for k in np.argsort(w)[::-1] if w[k] < 1][:2]:
        yield 0.7 * w + 0.3 * np.eye(3)[i]


def mix(s, data, send):
    from . import backend
    from .backend import load_model

    keys = data.get("keys")
    if (
        not isinstance(keys, list)
        or len(keys) != 3
        or not all(isinstance(k, str) for k in keys)
    ):
        raise ValueError("Choose three voices.")
    paths = [resolve(s.root.parent / "voices", k) for k in keys]
    if len(set(paths)) != 3:
        raise ValueError("Choose three different voices.")
    base = weights(data.get("weights"))
    names = [
        json.loads((p / "voice.json").read_text(encoding="utf-8"))["name"]
        for p in paths
    ]
    s.release()
    model = load_model(str(s.models[0]))
    refs = [
        backend.reference_array(sf.read(p / "reference.wav", dtype="float32")[0])
        for p in paths
    ]
    vectors = [model.extract_speaker_embedding(x) for x in refs]
    # mlx-audio 0.6.11 routes an audio-only prompt through this instance method.
    # Keep this short-lived instance isolated from regular clone synthesis.
    for i, w in enumerate(variations(base) if data.get("explore") else [base]):
        if s.cancel.is_set():
            return
        vector = sum(a * float(b) for a, b in zip(vectors, w))
        used = []

        def embedding(_, v=vector, used=used):
            used.append(True)
            return v

        model.extract_speaker_embedding = embedding
        for attempt in range(2):
            seed = 41 if attempt == 0 else secrets.randbits(31)
            backend.seed_rng(seed)
            y = np.concatenate(
                [
                    np.asarray(p.audio).flatten()
                    for p in model.generate(
                        text=SCRIPT,
                        ref_audio=refs[0],
                        lang_code="english",
                        temperature=0.45,
                        max_tokens=210,
                    )
                ]
            )
            if not used:
                raise ValueError("Speech engine does not support blending.")
            if s.cancel.is_set():
                return
            if (
                not 3 * RATE <= len(y) <= 20 * RATE
                or not np.isfinite(y).all()
                or y.std() < 0.001
            ):
                continue
            y = y / max(1.0, np.max(np.abs(y)) / 0.97)
            try:
                transcript = s.transcribe(resample_poly(y, 2, 3).astype("f"))
            except ValueError:
                continue
            if tokens(transcript) == tokens(SCRIPT):
                label = " · ".join(f"{n} {a:.0%}" for n, a in zip(names, w))
                meta = {
                    "source": "blend",
                    "name": f"Blend {i + 1}",
                    "seed": seed,
                    "prompt": " ".join(
                        json.loads((p / "voice.json").read_text(encoding="utf-8"))[
                            "prompt"
                        ][:200]
                        for p, amount in zip(paths, w, strict=True)
                        if amount > 0
                    ),
                    "recipe": {
                        "keys": keys,
                        "names": names,
                        "weights": w.tolist(),
                        "label": label,
                    },
                }
                folder = install(s.folder / "drafts", y, meta)
                send({"candidate": describe(folder)})
                break
        else:
            send({"rejected": i + 1})
