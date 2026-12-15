"""Local speaker matching. The selector sees only the input and generated speech."""

import json
from dataclasses import dataclass

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from . import backend, engine, environment
from .evaluate import tokens
from .mirror import Mirror
from .prosody import shape


@dataclass(frozen=True)
class Recipe:
    model: str
    temperature: float
    seed: int
    label: str


RECIPES = {
    "standard": Recipe("q0.6", 0.3, 41, "0.6B"),
    "large": Recipe("q1.7", 0.3, 41, "1.7B"),
    "alternate": Recipe("q0.6", 0.55, 73, "0.6B alternative"),
}


def available(root):
    return (root / "q1.7" / "config.json").is_file()


def preferred(folder, root):
    meta = folder / "voice.json"
    key = (
        json.loads(meta.read_text(encoding="utf-8")).get("recipeId")
        if meta.is_file()
        else None
    )
    if key == "large" and not available(root):
        return RECIPES["standard"]
    return (
        RECIPES.get(key, RECIPES["standard"])
        if isinstance(key, str)
        else RECIPES["standard"]
    )


def diagnostics(x):
    """Signal checks on mono 16 kHz input, before transcription."""
    frames = x[: len(x) // 320 * 320].reshape(-1, 320)
    rms = np.sqrt(np.mean(frames**2, axis=1))
    peak = float(np.percentile(rms, 95)) if len(rms) else 0
    active = int(np.count_nonzero(rms > max(0.004, 0.12 * peak)))
    notes = []
    if peak < 0.009:
        notes.append("Move closer or raise the microphone level.")
    if np.mean(np.abs(x) > 0.99) > 0.003:
        notes.append("The audio is clipping. Lower the microphone level.")
    if active * 0.02 < 3:
        notes.append("Try 8–12 seconds of continuous speech with one speaker.")
    if len(rms) and peak > 0.009 and np.percentile(rms, 10) > 0.32 * peak:
        notes.append("Check for steady background sound. Listen before saving.")
    return {
        "duration": round(len(x) / 16000, 2),
        "active": round(active * 0.02, 2),
        "notes": notes,
    }


def edits(reference, heard):
    expected = tokens(reference)
    prev = list(range(len(expected) + 1))
    for i, word in enumerate(tokens(heard), 1):
        row = [i]
        for j, target in enumerate(expected, 1):
            row.append(min(prev[j] + 1, row[-1] + 1, prev[j - 1] + int(word != target)))
        prev = row
    return prev[-1]


def choose(rows):
    """Prefer faithful speech, then the closest reference. Never use a held-out clip."""
    if not rows:
        raise ValueError("No usable speech. Try a clearer recording or shorter phrase.")
    return min(
        range(len(rows)), key=lambda i: (rows[i]["errors"], -rows[i]["similarity"])
    )


def downsample(x):
    return resample_poly(x, 2, 3).astype("f")


def vector(verifier, root, x):
    z = verifier.embedding(root, x)
    if not np.isfinite(z).all() or np.linalg.norm(z) < 0.99:
        raise ValueError("Voice check failed. Try a longer phrase.")
    return z


def assess(verifier, root, reference, samples, text, transcribe):
    x = downsample(samples)
    heard = transcribe(x)
    if not tokens(heard):
        raise ValueError("Could not verify the generated words.")
    similarity = float(reference @ vector(verifier, root, x))
    return {
        "heard": heard,
        "errors": edits(text, heard),
        "similarity": round(similarity, 5),
    }


def compare(studio, source, text, send):
    if not 1 <= len(text) <= 180 or len(tokens(text)) < 3:
        raise ValueError(
            "Use at least three words and at most 180 characters for a voice comparison."
        )
    studio.release()
    verifier = Mirror()
    ref = downsample(sf.read(source / "reference.wav", dtype="float32")[0])
    anchor = vector(verifier, studio.root, ref)
    rows, takes = [], []
    model = None
    current = None
    plans = ["standard", "large" if available(studio.root) else "alternate"]
    for key in plans:
        if studio.cancel.is_set():
            raise ValueError("Comparison stopped.")
        recipe = RECIPES[key]
        send({"checking": recipe.label})
        try:
            if recipe.model != current:
                model = None
                backend.clear_cache()
                model = backend.load_model(str(studio.root / recipe.model))
                current = recipe.model
            x, _ = engine.synth(model, source, text, recipe.temperature, recipe.seed)
            if not np.isfinite(x).all() or x.std() < 0.001:
                raise ValueError("Unusable speech.")
            raw = environment.wav(x)
            check = assess(
                verifier,
                studio.root,
                anchor,
                environment.mono(raw),
                text,
                studio.transcribe,
            )
        except (ValueError, RuntimeError, OSError, ImportError):
            send({"skipped": recipe.label})
            continue
        rows.append(
            dict(
                check,
                recipeId=key,
                label=recipe.label,
                audio=environment.uri(raw),
                wave=peaks(x),
            )
        )
        takes.append(raw)
    if studio.cancel.is_set():
        raise ValueError("Comparison stopped.")
    best = choose(rows)
    studio.match = (source, rows, takes)
    send({"matches": rows, "best": best})
    return best


def use(studio, source, index, cfg, send):
    from .design import features

    _, raw = comparison(studio, source, {"index": index})
    x = environment.mono(raw)
    if cfg["pitch"] != 50 or cfg["pace"] != 50:
        x = np.concatenate(list(shape([x], cfg)))
    studio.dry = environment.wav(x)
    mixed = environment.render_mix(studio.root, studio.dry, cfg)
    send(
        {
            "dry": environment.uri(studio.dry),
            "visual": features(x),
            "reading": environment.uri(mixed),
        }
    )


def comparison(studio, source, data):
    if not studio.match or studio.match[0] != source:
        raise ValueError("Run a new comparison for this voice.")
    _, rows, takes = studio.match
    index = data.get("index")
    if type(index) is not int or not 0 <= index < len(rows):
        raise ValueError("Choose an available take.")
    return rows[index], takes[index]


def route(studio, path, source, data, send):
    from .design import describe, install
    from .library import portable_mix
    from .speech import Speaker

    cfg = environment.settings(data.get("settings", {}))
    if path == "/match":
        text = data.get("text", "")
        if not isinstance(text, str):
            raise ValueError("Enter a phrase to compare.")
        index = compare(studio, source, text.strip(), send)
        use(studio, source, index, cfg, send)
        return
    if path == "/take":
        use(studio, source, data.get("index"), cfg, send)
        return
    if path == "/keep-match":
        row, _ = comparison(studio, source, data)
        name = data.get("name")
        if (
            not isinstance(name, str)
            or not name.strip()
            or len(name) > 40
            or not name.isprintable()
            or name.strip().casefold() == "default"
        ):
            raise ValueError("Give the new voice a name of up to 40 characters.")
        meta = json.loads((source / "voice.json").read_text(encoding="utf-8"))
        meta.update(name=name.strip(), recipeId=row["recipeId"], mix=portable_mix(cfg))
        dest = install(
            studio.root.parent / "voices",
            sf.read(source / "reference.wav")[0],
            meta,
            (source / "reference.txt").read_text(encoding="utf-8"),
        )
        send({"candidate": describe(dest)})
        return
    if path == "/recreate":
        row, _ = comparison(studio, source, data)
        text = (source / "reference.txt").read_text(encoding="utf-8").strip()
        if not text:
            raise ValueError("Check the recording transcript first.")
        recipe = RECIPES[row["recipeId"]]
        if studio.reader is None:
            studio.reader = Speaker(studio.root)
        raw = studio.reader.render(source, text, recipe=recipe)
        send({"recreation": environment.uri(raw), "wave": peaks(environment.mono(raw))})
        return
    if path == "/transfer":
        if studio.active:
            studio.release()
        if studio.reader is None:
            studio.reader = Speaker(studio.root)
        script = (
            "I almost missed the last train because I was watching the sky change color over the river. "
            "By the time I found my seat, the lights had come on in every little apartment along the water. "
            "You know that feeling when the whole city seems to go quiet for a second? "
            "I wanted to call you right then, but I thought you might already be asleep. "
            "Anyway, I made it home, and I saved you the last slice of pie."
        )
        recipe = None
        if "index" in data:
            row, _ = comparison(studio, source, data)
            recipe = RECIPES[row["recipeId"]]
        raw = studio.reader.render(
            source, script, cfg["performance"], cfg, recipe=recipe
        )
        send({"sample": environment.uri(raw), "script": script})


def peaks(x):
    values = np.array([np.max(np.abs(a), initial=0) for a in np.array_split(x, 100)])
    return (values / max(float(values.max()), 1e-8)).round(3).tolist()
