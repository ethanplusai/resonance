"""Local, single-user live voice studio."""

import argparse
import base64
import gc
import json
import os
import re
import secrets
import shutil
import tempfile
import threading
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import soundfile as sf

from . import director, environment, mirror
from .backend import WINDOWS
from .direction import GROUPS, control_request, direct, interpret, voice_request
from .engine import RATE, render
from .evaluate import evaluate
from .prosody import shape
from .report import clip

LINES = [
    "I was just thinking about you. How did it go?",
    "Give me a second. I left my keys in the kitchen.",
]
OLLAMA = "http://127.0.0.1:11434/api/"


DESIGN_PATHS = (
    "/match",
    "/take",
    "/keep-match",
    "/recreate",
    "/transfer",
    "/import",
    "/recording",
    "/tone",
    "/default",
    "/lab",
    "/blend",
    "/export",
    "/design",
    "/save",
    "/sample",
    "/library",
    "/use",
    "/read",
)


def pcm(body):
    x = np.frombuffer(body, dtype="<i2").astype("f") / 32768
    if not 4800 <= len(x) <= 16000 * 31 or np.std(x) < 0.001:
        raise ValueError(
            "I couldn't hear enough speech. Check the microphone and try again."
        )
    return x


def voice_probability(body):
    """Classify the newest 64 ms using a short local context, never the chat worker."""
    from faster_whisper.vad import get_vad_model

    if not body or len(body) > 24576 or len(body) % 2:
        raise ValueError("Invalid speech window.")
    x = np.frombuffer(body, dtype="<i2").astype("f") / 32768
    if np.max(abs(x[-1024:])) < 0.0004:
        return 0.0
    # The packaged Silero wrapper writes to its input. Use a private, aligned copy.
    aligned = np.pad(x, ((-len(x)) % 512, 0))
    scores = get_vad_model()(aligned).reshape(-1)
    return float(np.max(scores[-2:]))


DIRECTIVE = " Reply to the caller in plain English. Answer their question directly, or ask a specific follow-up. Be brief. No emoji."


FAST = "qwen3:1.7b"
FULL = "qwen3:8b"


def live_reference(folder, output=None):
    """Let the reference supply a sentence break instead of predicting it on every turn."""
    src = folder / "reference.wav"
    x, rate = sf.read(src, dtype="float32", always_2d=True)
    hits = np.flatnonzero(np.max(abs(x), axis=1) > 0.003)
    target = round(rate * 0.55)
    if not hits.size or len(x) - hits[-1] >= target:
        return src
    dst = (output or folder) / "live-reference.wav"
    sf.write(dst, np.pad(x, ((0, target - int(len(x) - hits[-1] - 1)), (0, 0))), rate)
    return dst


def short_turn(lines):
    """Fast auditions need one complete thought. Keep short lead-ins with their follow-up."""
    for i, line in enumerate(lines):
        yield line
        if i or line.endswith("?") or len(line.split()) >= 8:
            return


def phrases(lines, cfg):
    # Keep an explicit pause control for directed reads. Otherwise let the
    # model carry breath and intonation across the entire conversational turn.
    if cfg["pause"] != 50 or cfg["performance"] == "measured":
        yield from lines
    else:
        line = " ".join(lines)
        if line:
            yield line


def speech_start(chunks):
    """Remove only leading quiet. Retain 45 ms for consonants and soft attacks."""
    tail = np.empty(0, dtype="f")
    started = False
    for block in chunks:
        if started:
            yield block
            continue
        x = np.concatenate((tail, block))
        hits = np.flatnonzero(abs(x) >= 0.003)
        if len(hits):
            started = True
            yield x[max(0, int(hits[0]) - 1080) :]
        else:
            tail = x[-1080:]
    if not started and tail.size:
        yield tail


def preload(brain):
    payload = json.dumps(
        {
            "model": brain,
            "think": False,
            "stream": False,
            "messages": [
                {"role": "system", "content": DIRECTIVE + ROLES["casual"]},
                {"role": "user", "content": "Hi"},
            ],
            "options": {"num_ctx": 2048, "num_predict": 1},
        }
    ).encode()
    try:
        with urlopen(
            Request(OLLAMA + "chat", payload, {"Content-Type": "application/json"}),
            timeout=90,
        ) as response:
            if "error" in json.load(response):
                raise ValueError("Could not load the local chat model.")
    except OSError as exc:
        raise ValueError("Check that Ollama can load " + brain) from exc


ROLES = {
    "casual": "Talk like a friend catching up. Be curious and relaxed.",
    "sales": "Play a sales rep. Find out what matters before offering a solution. Handle objections without pressure.",
    "support": "Play a support specialist. Acknowledge the issue and suggest one concrete next step.",
    "assistant": "Play a concise personal assistant. Help plan, but do not claim to have taken real actions.",
    "podcast": "Interview the user as a podcast host. Ask one thoughtful follow-up at a time.",
}


def instructions_for(role, custom):
    if role == "custom":
        if not isinstance(custom, str) or not 1 <= len(custom.strip()) <= 400:
            raise ValueError("Describe a character in 1–400 characters.")
        return custom.strip()
    if not isinstance(role, str) or role not in ROLES:
        raise ValueError("Choose a conversation scenario.")
    return ROLES[role]


def spoken_lines(lines, prompt):
    """Skip an echoed preamble, retaining an intentional standalone repetition."""

    def words(text):
        return re.findall(r"\w+", text.casefold())

    echo = None
    started = False
    for line in lines:
        tokens = words(line)
        if not tokens:
            continue
        if not started and len(tokens) > 1 and tokens == words(prompt):
            echo = line
            continue
        started = True
        yield line
    if not started and echo:
        yield echo


def answer(history, brain, scenario=""):
    instructions = scenario + DIRECTIVE
    if brain == FAST and scenario in ROLES.values():
        instructions = (
            scenario
            + " Reply naturally in English. One brief sentence. Give an answer or ask a question. Skip acknowledgements."
        )
    data = {
        "model": brain,
        "messages": [{"role": "system", "content": instructions}] + history,
        "think": False,
        "stream": True,
        "options": {"num_predict": 52, "temperature": 0.45, "num_ctx": 2048},
    }
    with urlopen(
        Request(
            OLLAMA + "chat",
            json.dumps(data).encode(),
            {"Content-Type": "application/json"},
        ),
        timeout=60,
    ) as response:
        text = ""
        for line in response:
            item = json.loads(line)
            if "error" in item:
                raise ValueError("Local chat model failed. Check Ollama.")
            text += item["message"]["content"]
            while boundary := re.search(r"[.!?]\s+", text):
                yield text[: boundary.end()].strip()
                text = text[boundary.end() :]
        if text.strip():
            yield text.strip()


class Studio:
    def __init__(self, root, session, brain):
        self.match = None
        self.mirror = None
        self.root = root
        self.folder = session
        self.requested_brain = brain
        self.brain = brain or FULL
        self.available = []
        self.last_take = None
        self.last_line = None
        self.speaker_folder = None
        self.live_ref = None
        self.fast_whisper = None
        self.use_tiny = False
        self.models = [root / "q0.6"]
        if not WINDOWS or (root / "q1.7" / "config.json").exists():
            self.models.append(root / "q1.7")
        self.whisper = self.reader = None
        self.accel = not WINDOWS and os.getenv("RESONANCE_ASR", "mps") == "mps"
        self.configs = {}
        self.active = None
        self.model = None
        self.history = []
        self.directions = []
        self.scenario = None
        self.cancel = threading.Event()

    def select_engine(self, available, selected=None):
        self.available = (
            [self.requested_brain]
            if self.requested_brain
            else [m for m in (FAST, FULL) if m in available]
        )
        self.available = [m for m in self.available if m in available]
        name = selected or (self.available[0] if self.available else None)
        if name not in self.available:
            raise ValueError(
                "Install "
                + (self.requested_brain or FAST + " or " + FULL)
                + " in Ollama."
            )
        self.brain = name
        self.use_tiny = name == FAST and all(
            (self.root / "whisper-tiny" / f).is_file()
            for f in ("config.json", "model.bin", "tokenizer.json", "vocabulary.txt")
        )

    def engine_info(self):
        return {
            "brain": self.brain,
            "director": True,
            "engines": self.available,
            "groups": GROUPS,
            "recognizer": "Tiny" if self.use_tiny else "Small",
        }

    def listen_live(self, x):
        if self.use_tiny:
            try:
                if self.fast_whisper is None:
                    from faster_whisper import WhisperModel

                    self.fast_whisper = WhisperModel(
                        str(self.root / "whisper-tiny"),
                        device="mps" if self.accel else "cpu",
                        compute_type="float32" if self.accel else "int8",
                        cpu_threads=4,
                        local_files_only=True,
                    )
                text = self.decode(self.fast_whisper, x)
                if text:
                    return text
                if not np.any(x):
                    return ""
            except (RuntimeError, ValueError, OSError):
                self.fast_whisper = None
                self.use_tiny = False
        return self.transcribe(x)

    @staticmethod
    def decode(model, x):
        parts = model.transcribe(
            x, language="en", beam_size=1, condition_on_previous_text=False
        )[0]
        return " ".join(s.text.strip() for s in parts).strip()

    def transcribe(self, x):
        try:
            return self._transcribe(x)
        except (RuntimeError, ValueError) as err:
            if not self.accel or str(err).startswith("Please speak"):
                raise
            self.accel = False
            self.whisper = None
            return self._transcribe(x)

    def _transcribe(self, x):
        if self.whisper is None:
            from faster_whisper import WhisperModel

            self.whisper = WhisperModel(
                str(self.root / "whisper"),
                device="mps" if self.accel else "cpu",
                compute_type="float32" if self.accel else "int8",
                cpu_threads=4,
                local_files_only=True,
            )
        text = self.decode(self.whisper, x)
        if not text:
            raise ValueError("Please speak a little closer to the microphone.")
        return text

    def release(self):
        self.match = None
        mirror.clear(self)
        self.dry = None
        self.active = self.model = self.reader = None
        self.last_take = None
        self.last_line = None
        self.speaker_folder = None
        self.live_ref = None
        self.history = []
        self.directions = []
        gc.collect()

    def packets(self, sentence, delivery):
        if self.mirror and self.mirror.clips:
            from . import backend

            samples, reference = self.mirror.reference()
            audio = backend.reference_array(np.pad(samples, (0, 9600)))
        else:
            audio = str(self.live_ref or self.folder / "reference.wav")
            reference = (
                (self.speaker_folder or self.folder) / "reference.txt"
            ).read_text(encoding="utf-8")
        return self.model.generate(
            text=sentence,
            lang_code="english",
            ref_audio=audio,
            ref_text=reference,
            temperature={"conversation": 0.62, "measured": 0.22}.get(
                delivery, self.configs[self.active]["temp"]
            ),
            max_tokens=400,
            stream=True,
            streaming_interval=0.24,
            **(
                {"top_k": 0, "top_p": 1.0}
                if delivery != "conversation"
                and self.configs[self.active]["temp"] <= 0.3
                else {}
            ),
        )

    def switch_speaker(self, message, data):
        from .design import describe, lookup
        from .library import STOCK, resolve, voices

        library = self.root.parent / "voices"
        current = self.speaker_folder
        if current is None:
            return None, None
        original = json.loads((current / "voice.json").read_text(encoding="utf-8"))[
            "name"
        ]
        target = None
        restore = data.get("restore")
        if (
            restore
            and isinstance(restore, dict)
            and re.fullmatch(
                r"(?:undo(?: that)?|switch back|go back|previous voice)[.!?]*",
                message.strip(),
                re.IGNORECASE,
            )
        ):
            target = (
                lookup(self.folder / "drafts", restore.get("key"))
                if restore.get("draft")
                else resolve(library, restore.get("key"))
            )
        elif data.get("pick"):
            target = (
                lookup(self.folder / "drafts", data["pick"])
                if data.get("pickDraft")
                else resolve(library, data["pick"])
            )
        else:
            if not re.search(
                r"voice|speaker|man|guy|male|feminine|masculine|switch|another|next|try |use |sound|talk|change|speak|give me|hear her|hear him",
                message,
                re.IGNORECASE,
            ):
                return None, None
            entries = voices(library)
            names = {
                key: json.loads((path / "voice.json").read_text(encoding="utf-8"))[
                    "name"
                ]
                for key, path in entries.items()
            }
            name = voice_request(message, names.values(), original)
            if not name:
                return None, None
            candidates = [path for key, path in entries.items() if names[key] == name]
            if len(candidates) > 1:
                candidates = [p for p in candidates if p.parent == STOCK]
            if len(candidates) != 1:
                return None, "Choose a speaker in the voice list."
            target = candidates[0]
        if target == current:
            return None, "That voice is already selected."
        candidate = describe(target)
        if self.active == "V":
            from .backend import load_model
            from .optimize import preferred

            recipe = preferred(target, self.root)
            path = str(self.root / recipe.model)
            if self.configs["V"].get("model", str(self.models[0])) != path:
                self.model = load_model(path)
            self.configs["V"].update(model=path, temp=recipe.temperature)
        self.live_ref = live_reference(target, self.folder)
        self.speaker_folder = target
        self.last_take = None
        return {**candidate, "draft": target.parent == self.folder / "drafts"}, None

    def capture_take(self, sentence, delivery, take):
        for packet in self.packets(sentence, delivery):
            block = np.asarray(packet.audio, dtype="f").flatten()
            take.append(block)
            yield block

    def warm_recognizer(self):
        if (self.fast_whisper if self.use_tiny else self.whisper) is None:
            try:
                self.listen_live(np.zeros(8000, dtype="f"))
            except ValueError:
                pass

    def handle(self, path, body, send):
        if path == "/mirror":
            return mirror.route(self, body, send)
        if path in ("/use", "/record", "/choose", "/clear", "/library"):
            mirror.clear(self)
        if path == "/engine":
            selected = body.decode()
            if not self.active or selected not in self.available:
                raise ValueError("Choose a local conversation model.")
            preload(selected)
            self.select_engine(self.available, selected)
            self.warm_recognizer()
            send(self.engine_info())
            return
        if path in environment.PATHS:
            return environment.route(self, path, body, send)
        if path in DESIGN_PATHS:
            from .design import route

            return route(self, path, body, send)
        if path == "/clear":
            self.release()
            self.configs = {}
            for f in self.folder.iterdir():
                if f.name == "drafts" and f.is_dir():
                    shutil.rmtree(f)
                else:
                    f.unlink()
            return
        if path == "/record":
            x = pcm(body)
            if not 3 <= len(x) / 16000 <= 20:
                raise ValueError("Record between 3 and 20 seconds.")
            text = self.transcribe(x)
            self.release()
            self.configs = {}
            from scipy.signal import resample_poly

            sf.write(self.folder / "original.wav", x, 16000)
            (self.folder / "clean.wav").unlink(missing_ok=True)
            sf.write(self.folder / "reference.wav", resample_poly(x, 3, 2), RATE)
            shutil.copyfile(self.folder / "reference.wav", self.folder / "capture.wav")
            from .optimize import diagnostics

            send(
                {
                    "transcript": text,
                    "reference": clip(self.folder / "reference.wav"),
                    "diagnostics": diagnostics(x),
                }
            )
        elif path == "/compare":
            if (self.folder / "capture.wav").exists():
                shutil.copyfile(
                    self.folder / "capture.wav", self.folder / "reference.wav"
                )
            text = body.decode().strip()
            if (
                not 1 <= len(text) <= 800
                or not (self.folder / "reference.wav").exists()
            ):
                raise ValueError("Record and check the transcript first.")
            self.release()
            self.configs = {}
            (self.folder / "reference.txt").write_text(text, encoding="utf-8")
            count = 0

            def progress():
                nonlocal count
                count += 1
                send({"progress": count, "total": 2 * len(self.models) * len(LINES)})

            render(self.folder, self.models, LINES, progress)
            d = evaluate(self.folder, self.root / "verify.onnx", self.root / "whisper")
            self.configs = d["configs"]
            send(
                {
                    "pick": d["pick"],
                    "takes": {
                        k: {
                            "size": Path(c["model"]).name,
                            "temp": c["temp"],
                            "summary": c["summary"],
                            "clips": [
                                clip(self.folder / f"{k}{i}.wav")
                                for i in range(len(LINES))
                            ],
                        }
                        for k, c in self.configs.items()
                    },
                }
            )
        elif path == "/choose":
            key = body.decode()
            if key not in self.configs:
                raise ValueError("Audition the models first.")
            try:
                with urlopen(OLLAMA + "tags", timeout=4) as r:
                    available = [m["name"] for m in json.load(r)["models"]]
            except OSError as e:
                raise ValueError("Open Ollama, then try again.") from e
            self.select_engine(
                available,
                self.brain
                if self.brain in self.available and self.brain in available
                else None,
            )
            from .backend import load_model

            send({"preparing": True})
            with ThreadPoolExecutor(max_workers=1) as pool:
                ready = pool.submit(preload, self.brain)
                if (
                    self.active is None
                    or self.configs[self.active]["model"] != self.configs[key]["model"]
                ):
                    self.release()
                    self.model = load_model(self.configs[key]["model"])
                self.last_take = None
                self.active = key
                self.live_ref = live_reference(self.folder)
                self.history = []
                self.warm_recognizer()
                ready.result()
                # Prime reference encoding and the decoder on this same MLX thread.
                # No warm-up audio is sent to the browser or added to the transcript.
                send({"warming": True})
                for packet in self.packets("Hello.", "standard"):
                    if np.asarray(packet.audio).size:
                        break
            send(self.engine_info())
        elif path in ("/caption", "/edit-caption"):
            if not self.active:
                raise ValueError("Choose a voice first.")
            recognize = self.transcribe if path == "/edit-caption" else self.listen_live
            send({"caption": recognize(pcm(body))})
        elif path in ("/talk", "/text", "/rehearse"):
            if not self.active:
                raise ValueError("Choose a voice first.")
            cfg = environment.settings(
                {
                    "performance": self.configs[self.active].get(
                        "performance", "standard"
                    )
                }
            )
            mode = None
            scenario = ""
            if path == "/rehearse":
                data = json.loads(body)
                if not isinstance(data, dict) or not isinstance(data.get("text"), str):
                    raise ValueError("Send a spoken or typed line.")
                mode = data.get("mode")
                if mode not in (None, "edit", "chat") or (
                    mode == "edit" and self.active != "V"
                ):
                    raise ValueError("Choose a library voice and a valid mode.")
                if mode == "edit":
                    scenario = ("edit",)
                    line = data.get("sampleLine") or director.SAMPLE
                    if not isinstance(line, str) or len(line) > 180:
                        raise ValueError("Choose a shorter audition line.")
                    line = " ".join(line.split()) or director.SAMPLE
                else:
                    scenario = instructions_for(data.get("role"), data.get("custom"))
                cfg = environment.settings(data.get("settings", {}))
                message = data["text"].strip()
            else:
                message = (
                    self.listen_live(pcm(body))
                    if path == "/talk"
                    else body.decode().strip()
                )
            if self.mirror:
                if path != "/rehearse" or data.get("mirroring") is not True:
                    mirror.clear(self)
                elif not self.mirror.clips:
                    raise ValueError("Read the consent line first.")
                else:
                    self.mirror.deadline = mirror.time.monotonic() + 300
            elif path == "/rehearse" and data.get("mirroring"):
                raise ValueError("Mirror ended. Start again to use your voice.")
            if self.scenario != scenario:
                self.last_take = None
                self.last_line = None
                self.history = []
                self.directions = []
                self.scenario = scenario
            if not 1 <= len(message) <= 1200:
                raise ValueError("Please use a shorter message.")
            send({"user": message})
            edit = None
            switched = None
            notice = None
            if path == "/rehearse" and self.active == "V":
                enabled = data.get("direct") is True
                if mode == "edit":
                    if data.get("previewOnly") is True:
                        edit = cfg
                    else:
                        switched, notice = self.switch_speaker(message, data)
                        if switched:
                            mirror.clear(self)
                        if not notice:
                            edit, notice = director.plan(
                                message,
                                cfg,
                                data.get("previous"),
                                data.get("focus")
                                if isinstance(data.get("focus"), str)
                                else None,
                                self.directions,
                                self.brain,
                                OLLAMA,
                                bool(switched),
                            )
                            if switched and edit is None:
                                edit, notice = cfg, None
                            if edit and edit != cfg:
                                self.directions = (
                                    self.directions
                                    + [
                                        {
                                            "request": message[:180],
                                            "changed": [
                                                k for k in cfg if cfg[k] != edit[k]
                                            ],
                                        }
                                    ]
                                )[-3:]
                elif mode is None and enabled:
                    switched, notice = self.switch_speaker(message, data)
                    edit = direct(
                        message,
                        cfg,
                        data.get("previous"),
                        data.get("focus")
                        if isinstance(data.get("focus"), str)
                        else None,
                    )
                    if switched:
                        mirror.clear(self)
                        edit = edit or cfg
                    elif edit and notice:
                        notice = None
                    elif edit is None and notice is None:
                        edit = interpret(message, cfg, self.brain, OLLAMA)
                if (
                    mode is None
                    and edit is None
                    and notice is None
                    and control_request(message)
                ):
                    notice = (
                        "Try a voice from the list, or tell me which slider to change."
                        if enabled
                        else "Turn on Edit by voice to change the sound."
                    )
            if notice:
                send({"notice": notice})
            full = []
            audio = bytearray()
            self.dry = None
            same_take = None
            takes = []
            if self.mirror and data.get("mirrorPreview") is True:
                lines = ["Here is a new sentence in my voice. How close does it sound?"]
                edit = cfg
            elif notice:
                lines = [notice]
            elif edit is not None:
                if (
                    self.last_take
                    and self.last_take[0] == edit["performance"]
                    and (mode != "edit" or line == self.last_line)
                ):
                    same_take = self.last_take[1]
                send({"edit": edit, "matched": bool(same_take), "speaker": switched})
                lines = [
                    "Here's how I sound now. What do you think?"
                    if edit != cfg
                    else "That setting is already there."
                ]
                if switched:
                    lines = [
                        self.last_line or "Here's how I sound now. What do you think?"
                    ]
                if mode == "edit":
                    lines = re.split(r"(?<=[.!?]) +", line, maxsplit=5)
                cfg = edit
            else:
                history = self.history[-10:] + [{"role": "user", "content": message}]
                # Interrupting playback must not discard what the speaker said.
                self.history = history
                lines = spoken_lines(answer(history, self.brain, scenario), message)
                if (
                    self.brain == FAST
                    and scenario in ROLES.values()
                    and cfg["pause"] == 50
                    and cfg["performance"] != "measured"
                ):
                    lines = short_turn(lines)
            # Reapply edits to original unpitched audio, never the last processed output.
            if same_take:
                lines = (text for text, _ in same_take)
            elif mode != "edit":
                lines = phrases(lines, cfg)
            for sentence in lines:
                if self.cancel.is_set():
                    return
                send({"synthesizing": True})
                full.append(sentence)
                delivery = cfg["performance"]
                take = []
                takes.append((sentence, take))
                if same_take:
                    chunks = iter(same_take[len(full) - 1][1])
                else:
                    chunks = self.capture_take(sentence, delivery, take)
                if len(full) > 1:
                    gap = environment.gap(cfg)
                    if gap:
                        audio.extend(bytes(gap * 2))
                        send({"audio": base64.b64encode(bytes(gap * 2)).decode()})
                for samples in speech_start(shape(chunks, cfg)):
                    if self.cancel.is_set():
                        return
                    if samples.size:
                        block = (samples.clip(-1, 1) * 32767).astype("<i2").tobytes()
                        audio.extend(block)
                        send({"audio": base64.b64encode(block).decode()})
            if not full:
                raise ValueError("No spoken response from Ollama. Please try again.")
            if audio and not self.cancel.is_set():
                if not notice:
                    self.last_line = " ".join(full)[:240]
                if not same_take and not notice:
                    self.last_take = (cfg["performance"], takes)
                self.dry = environment.wav(
                    np.frombuffer(audio, dtype="<i2").astype("f") / 32768
                )
            if edit is None and not notice:
                self.history = history + [
                    {"role": "assistant", "content": " ".join(full)}
                ]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def local(self):
        return self.headers.get("Host") == self.server.host

    def headers_for(self, mime):
        self.send_response(200)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; script-src 'unsafe-inline' blob:; worker-src blob:; style-src 'unsafe-inline'; media-src data:; connect-src 'self'; frame-ancestors 'none'",
        )
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Type", mime)
        self.end_headers()

    def do_GET(self):
        if not self.local() or self.path != "/":
            return self.send_error(404)
        self.headers_for("text/html; charset=utf-8")
        self.wfile.write(
            Path(__file__)
            .with_name("studio.html")
            .read_text(encoding="utf-8")
            .replace("__KEY__", self.server.token)
            .replace("__SHELL__", "PowerShell" if WINDOWS else "zsh")
            .replace("__PLATFORM__", "windows" if WINDOWS else "mac")
            .replace("__LIVE_VERSION__", "8")
            .encode()
        )

    def do_POST(self):
        if (
            not self.local()
            or self.headers.get("Origin") != "http://" + self.server.host
            or self.headers.get("X-Session") != self.server.token
        ):
            return self.send_error(403)
        if self.path not in (
            *DESIGN_PATHS,
            *environment.PATHS,
            "/record",
            "/compare",
            "/choose",
            "/talk",
            "/text",
            "/detect",
            "/engine",
            "/caption",
            "/edit-caption",
            "/mirror",
            "/rehearse",
            "/cancel",
            "/clear",
            "/quit",
        ):
            return self.send_error(404)
        length = self.headers.get("Content-Length", "")
        if (
            not length.isdigit()
            or len(length) > 7
            or int(length) > (1100000 if self.path == "/import" else 1000000)
        ):
            return self.send_error(413)
        body = self.rfile.read(int(length))
        self.headers_for("application/x-ndjson")

        def send(obj):
            self.wfile.write(json.dumps(obj).encode() + b"\n")
            self.wfile.flush()

        studio = self.server.studio
        if self.path == "/detect":
            try:
                send({"probability": voice_probability(body)})
            except (ValueError, RuntimeError, ImportError):
                send({"error": "Voice detection unavailable. Use Send now."})
            return
        if self.path in ("/cancel", "/quit"):
            studio.cancel.set()
            if self.path == "/quit":
                self.server.shutdown()
            return
        # Preview only reads room recordings. It must never wait for the ML worker
        # or clear its cancellation flag when a filter changes mid-sentence.
        if self.path == "/room-preview":
            try:
                with self.server.preview_gate:
                    environment.route(studio, self.path, body, send)
                    send({"done": True})
            except (ValueError, TypeError, OSError):
                send({"error": "Unable to load this room."})
            return
        if not self.server.gate.acquire(False):
            return send(
                {"error": "Still finishing the last request. Try again shortly."}
            )
        try:
            studio.cancel.clear()
            self.server.worker.submit(studio.handle, self.path, body, send).result()
            send({"done": True})
        except (BrokenPipeError, ConnectionResetError):
            pass
        except ValueError as e:
            send({"error": str(e)})
        except Exception as e:  # noqa: BLE001 -- report worker failure without exposing local paths
            send(
                {
                    "error": f"{type(e).__name__}. Check local models and Ollama, then retry."
                }
            )
        finally:
            self.server.gate.release()


class LocalServer(ThreadingHTTPServer):
    def service_actions(self):
        # Only release model caches on the same serial worker used for synthesis.
        ref = self.studio.mirror
        if ref and mirror.time.monotonic() > ref.deadline and self.gate.acquire(False):
            try:
                if ref is self.studio.mirror and mirror.time.monotonic() > ref.deadline:
                    self.worker.submit(mirror.clear, self.studio).result()
            finally:
                self.gate.release()


def main():
    os.environ["HF_HUB_OFFLINE"] = "1"
    p = argparse.ArgumentParser()
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--brain", help="Pin a local Ollama tag. Auto prefers Qwen3 1.7B.")
    p.add_argument("--no-browser", action="store_true")
    a = p.parse_args()
    root = a.models.resolve()
    if (not WINDOWS and not (root / "q1.7").is_dir()) or not all(
        (root / x).exists() for x in ("q0.6", "whisper", "verify.onnx")
    ):
        p.error("Run resonance-models first.")
    with (
        tempfile.TemporaryDirectory(prefix="resonance-") as session,
        ThreadPoolExecutor(max_workers=1) as worker,
        LocalServer(("127.0.0.1", 0), Handler) as server,
    ):
        server.studio = Studio(root, Path(session), a.brain)
        server.gate = threading.Lock()
        server.preview_gate = threading.Lock()
        server.worker = worker
        server.host = "127.0.0.1:" + str(server.server_port)
        server.token = secrets.token_hex(24)
        print("http://" + server.host, flush=True)
        if not a.no_browser:
            webbrowser.open("http://" + server.host)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.studio.cancel.set()


if __name__ == "__main__":
    main()
