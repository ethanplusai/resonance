"""Session-only reference selection for opted-in, single-speaker turns."""

import base64
import re
import secrets
import time

import numpy as np
from scipy.signal import resample_poly

from .engine import RATE

LIMIT = 12
WORDS = (
    "river",
    "yellow",
    "garden",
    "window",
    "summer",
    "pencil",
    "coffee",
    "ocean",
    "apple",
    "silver",
)


def clean_turn(raw):
    if not raw or len(raw) % 2 or len(raw) > 16000 * 2 * 16:
        return None
    x = np.frombuffer(raw, dtype="<i2").astype("f") / 32768
    if len(x) < 16000 or (abs(x) > 0.99).mean() > 0.003:
        return None
    x = x - x.mean()
    frames = x[: len(x) // 320 * 320].reshape(-1, 320)
    rms = np.sqrt((frames**2).mean(axis=1))
    peak = np.percentile(rms, 95)
    if peak < 0.009:
        return None
    active = np.flatnonzero(rms > max(0.004, 0.12 * peak))
    if len(active) < 40:
        return None
    x = x[max(0, active[0] * 320 - 1600) : active[-1] * 320 + 2400]
    if len(x) > LIMIT * 16000 or len(active) * 320 < len(x) * 0.27:
        return None
    x *= min(4, 0.84 / max(0.01, np.max(abs(x))))
    return x


class Mirror:
    def __init__(self):
        self.words = secrets.SystemRandom().sample(WORDS, 2)
        self.prompt = f"I want to use my own voice in this conversation. My words are {self.words[0]} and {self.words[1]}."
        self.clips = []
        self.seconds = 0
        self.frozen = False
        self.deadline = time.monotonic() + 300
        self.verifier = None
        self.anchor = None

    def info(self, note=""):
        return {
            "seconds": round(self.seconds, 1),
            "review": " ".join(t for _, t in self.clips) if self.frozen else "",
            "prompt": self.prompt if not self.clips else "",
            "frozen": self.frozen,
            "note": note,
        }

    def embedding(self, root, x):
        import sherpa_onnx as sh

        if self.verifier is None:
            self.verifier = sh.SpeakerEmbeddingExtractor(
                sh.SpeakerEmbeddingExtractorConfig(
                    model=str(root / "verify.onnx"), num_threads=2
                )
            )
        stream = self.verifier.create_stream()
        stream.accept_waveform(16000, x)
        stream.input_finished()
        z = np.asarray(self.verifier.compute(stream))
        return z / max(float(np.linalg.norm(z)), 1e-8)

    def add(self, studio, raw):
        if self.frozen:
            return self.info()
        x = clean_turn(raw)
        first = not self.clips
        if x is None or (first and len(x) < 3 * 16000):
            if raw and not len(raw) % 2:
                samples = np.frombuffer(raw, dtype="<i2").astype("f") / 32768
                if (np.abs(samples) > 0.99).mean() > 0.003:
                    return self.info(
                        "Audio clipped. Lower the microphone level and try again."
                    )
                if samples.std() < 0.004:
                    return self.info(
                        "Too quiet. Move closer to the microphone and try again."
                    )
            if first:
                return self.info(
                    "Read the whole line in one turn. Allow at least 3 seconds of speech after silence is removed."
                )
            return self.info("Skipped a short or noisy turn. Try a longer phrase.")
        seconds = len(x) / 16000
        if seconds + self.seconds + len(self.clips) * 0.10 > LIMIT:
            return self.info("This turn was too long for the remaining space.")
        try:
            text = studio.transcribe(x)
        except ValueError:
            return self.info("I couldn't hear that clearly.")
        tokens = re.findall("[a-z]+", text.lower())
        if first and (
            not {"my", "own", "voice", *self.words}.issubset(tokens)
            or not re.search(r"^i want to use my own voice\b", " ".join(tokens))
        ):
            return self.info(
                "Please read the displayed line, including both random words."
            )
        if len(tokens) < 3 or len(text) > 320:
            return self.info("Skipped an unclear phrase.")
        vector = self.embedding(studio.root, x)
        if not np.isfinite(vector).all() or np.linalg.norm(vector) < 0.99:
            return self.info("Could not check the speaker.")
        if first:
            self.anchor = vector
        elif float(vector @ self.anchor) < 0.4:
            return self.info(
                "Different speaker or too much noise. Kept the last reference."
            )
        self.clips.append((x, text))
        self.seconds += seconds
        if self.seconds >= 10 or LIMIT - self.seconds < 1.4:
            self.frozen = True
        return self.info("Reference locked." if self.frozen else "Added clean speech.")

    def reference(self):
        if not self.clips:
            raise ValueError("Read the consent line first.")
        blocks = []
        for x, _ in self.clips:
            if blocks:
                blocks.append(np.zeros(1600, dtype="f"))
            blocks.append(x)
        return resample_poly(np.concatenate(blocks), 3, 2).astype("f"), " ".join(
            text for _, text in self.clips
        )


def clear(s):
    if s.mirror is None:
        return
    s.mirror = None
    s.history = []
    s.last_take = s.last_line = s.dry = None
    cache = getattr(s.model, "_icl_cache", None)
    if isinstance(cache, dict):
        cache.clear()


def route(s, body, send):
    import json

    from .design import describe, install

    data = json.loads(body)
    if not isinstance(data, dict):
        raise TypeError("Invalid mirror action.")
    op = data.get("op")
    if op not in ("off", "start", "sample", "save", "freeze"):
        raise ValueError("Unknown mirror action.")
    if op == "off":
        clear(s)
        send({"off": True})
        return
    if s.active != "V":
        raise ValueError("Choose a library voice first.")
    if op == "start":
        if data.get("consent") is not True:
            raise ValueError("Confirm this is your own voice.")
        clear(s)
        s.mirror = Mirror()
    if s.mirror is None or time.monotonic() > s.mirror.deadline:
        clear(s)
        raise ValueError("Mirror ended. Start it again to use your voice.")
    m = s.mirror
    m.deadline = time.monotonic() + 300
    if op == "sample":
        count = len(m.clips)
        result = m.add(s, base64.b64decode(data["audio"], validate=True))
        if count != len(m.clips):
            s.last_take = None
            s.last_line = None
        send({"mirror": result})
        return
    if op == "freeze" and m.clips:
        m.frozen = not m.frozen
    if op == "save":
        name = data.get("name", "").strip()
        if (
            not name.isprintable()
            or not 1 <= len(name) <= 40
            or name.casefold() == "default"
            or data.get("consent") is not True
        ):
            raise ValueError("Name your voice and confirm you want to save it.")
        x, text = m.reference()
        if len(x) > 20 * RATE or len(text) > 800:
            raise ValueError("Reference too long to save.")
        folder = install(
            s.root.parent / "voices",
            x,
            {
                "name": name,
                "source": "recording",
                "prompt": "",
                "seed": secrets.randbits(31),
            },
            text,
        )
        send({"candidate": describe(folder)})
        return
    send({"mirror": m.info()})
