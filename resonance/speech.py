"""Offline speech for local apps. No chat model or browser required."""

import argparse
import io
import json
import os
import re
import secrets
import subprocess
import sys
import tempfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import soundfile as sf

from .design import install
from .engine import RATE, synth
from .environment import gap, render_mix, scene, settings
from .library import bundle, portable_mix, resolve, unpack, voices
from .prosody import shape


def voice_settings(folder):
    meta = json.loads((folder / "voice.json").read_text(encoding="utf-8"))
    if isinstance(meta, dict) and meta.get("recipeId") in (
        "standard",
        "large",
        "alternate",
    ):
        return portable_mix(meta.get("mix", {}))
    return {}


class Speaker:
    def __init__(self, models):
        self.models = models
        self.library = models.parent / "voices"
        self.model = None
        self.previous = None
        self.checkpoint = "q0.6"

    def speak(self, voice, text, params=None, scene_id=None):
        if scene_id is not None:
            if params is not None or voice is not None:
                raise ValueError("Use a saved scene or a voice with settings.")
            voice, params = scene(self.models, scene_id)
        folder = resolve(self.library, voice)
        cfg = settings(params if params is not None else voice_settings(folder))
        raw = self.perform(folder, text, cfg)
        return render_mix(self.models, raw, cfg)

    def perform(self, folder, text, cfg):
        if all(cfg[k] == 50 for k in ("pitch", "pace", "pause")):
            return self.render(folder, text, cfg["performance"])
        return self.render(folder, text, cfg["performance"], cfg)

    def render(
        self, folder, text, performance="standard", controls=None, *, recipe=None
    ):
        controls = controls or settings({"performance": performance})
        if not isinstance(text, str) or not 1 <= len(text.strip()) <= 1500:
            raise ValueError("Use 1–1500 characters.")
        from .optimize import preferred

        recipe = recipe or preferred(folder, self.models)
        if self.model is None or recipe.model != self.checkpoint:
            from .backend import clear_cache, load_model

            self.model = None
            self.previous = None
            clear_cache()
            self.model = load_model(str(self.models / recipe.model))
            self.checkpoint = recipe.model
        # Do not reuse MLX's approximate reference cache across voices.
        identity = (folder / "reference.wav").read_bytes()
        if self.previous != identity:
            getattr(self.model, "_icl_cache", {}).clear()
            self.previous = identity
        audio = []
        lines = (
            [text.strip()]
            if performance == "conversation"
            else re.split(r"(?<=[.!?])\s+", text.strip())
        )
        for sentence in lines:
            while sentence:
                end = (
                    len(sentence)
                    if len(sentence) <= 180
                    else sentence.rfind(" ", 0, 181)
                )
                if end < 1:
                    raise ValueError("Use shorter words.")
                temp = {"conversation": 0.62, "measured": 0.22}.get(
                    performance, recipe.temperature
                )
                x, _ = synth(
                    self.model,
                    folder,
                    sentence[:end],
                    temp,
                    recipe.seed
                    if performance == "standard"
                    else recipe.seed + len(audio),
                )
                if not np.isfinite(x).all() or x.std() < 0.001:
                    raise ValueError("Unusable speech.")
                audio.extend(shape([x], controls))
                audio.append(np.zeros(gap(controls)))
                sentence = sentence[end:].strip()
        wav = io.BytesIO()
        y = np.concatenate(audio[:-1])
        sf.write(
            wav,
            y / max(1.0, np.max(np.abs(y)) / 0.97),
            RATE,
            format="WAV",
            subtype="PCM_16",
        )
        return wav.getvalue()


class API(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        if self.path != "/v1/audio/speech":
            return self.send_error(404)
        if (
            self.headers.get("Origin")
            or self.headers.get("Host") != f"127.0.0.1:{self.server.server_port}"
            or not secrets.compare_digest(
                self.headers.get("Authorization", "").encode(),
                b"Bearer " + self.server.token,
            )
        ):
            return self.send_error(403)
        try:
            self.connection.settimeout(10)
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 16384:
                return self.send_error(413)
            data = json.loads(self.rfile.read(size))
            if (
                not isinstance(data, dict)
                or data.get("response_format", "wav") != "wav"
                or data.get("model", "resonance") != "resonance"
            ):
                return self.send_error(400)
            engine = self.server.engine
            result = engine.speak(
                data.get("voice"),
                data.get("input"),
                data.get("settings"),
                data.get("scene"),
            )
        except (ValueError, TypeError):
            return self.send_error(400)
        except Exception:  # noqa: BLE001 -- keep local details out of HTTP errors
            return self.send_error(500)
        self.send_response(200)
        self.send_header("Content-Type", "audio/wav")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(result)))
        self.end_headers()
        self.wfile.write(result)


def main():
    os.environ["HF_HUB_OFFLINE"] = "1"
    p = argparse.ArgumentParser()
    p.add_argument("--models", type=Path, default=Path("models"))
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    add = sub.add_parser("import")
    add.add_argument("pack", type=Path)
    add.add_argument("name")

    serve = sub.add_parser("serve")
    serve.add_argument("--port", type=int, default=8765)
    export = sub.add_parser("export")
    export.add_argument("voice")
    export.add_argument("output", type=Path)
    say = sub.add_parser("say")
    say.add_argument("voice")
    say.add_argument("text", nargs="?")
    say.add_argument("-o", "--output", type=Path)
    mix = say.add_mutually_exclusive_group()
    mix.add_argument(
        "--scene", action="store_true", help="Use a saved setup ID instead of a voice"
    )
    mix.add_argument(
        "--settings", type=Path, help="JSON from Studio or a settings object"
    )
    args = p.parse_args()
    engine = Speaker(args.models.resolve())
    if args.cmd == "list":
        for key, path in voices(engine.library).items():
            print(
                key,
                json.loads((path / "voice.json").read_text(encoding="utf-8"))["name"],
            )
        return
    if args.cmd == "serve":
        key = os.getenv("RESONANCE_TOKEN", "")
        if not key.isascii() or len(key) < 24:
            p.error("Set RESONANCE_TOKEN to a long random ASCII secret.")
        with HTTPServer(("127.0.0.1", args.port), API) as server:
            server.token = key.encode()
            server.engine = engine
            print(f"http://127.0.0.1:{server.server_port}/v1/audio/speech", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
        return
    if args.cmd == "import":
        name = args.name.strip()
        if (
            not name.isprintable()
            or not 1 <= len(name) <= 40
            or name.casefold() == "default"
        ):
            p.error("Use a printable name of 1–40 characters other than default.")
        with tempfile.TemporaryDirectory() as tmp, args.pack.open("rb") as f:
            folder = unpack(f.read(1100001), Path(tmp))
            meta = json.loads((folder / "voice.json").read_text(encoding="utf-8"))
            if (
                not isinstance(meta, dict)
                or not isinstance(meta.get("prompt"), str)
                or type(meta.get("seed")) is not int
                or not 0 <= meta["seed"] < 2**31
            ):
                p.error("Invalid voice metadata.")
            result = install(
                engine.library,
                sf.read(folder / "reference.wav")[0],
                {
                    "prompt": meta["prompt"][:650],
                    "seed": meta["seed"],
                    "name": name,
                    "source": "imported",
                    **(
                        {"recipeId": meta["recipeId"], "mix": voice_settings(folder)}
                        if meta.get("recipeId") in ("standard", "large", "alternate")
                        else {}
                    ),
                },
                (folder / "reference.txt").read_text(encoding="utf-8"),
            )
            print(result.name)
        return
    with tempfile.TemporaryDirectory() as tmp:
        if args.cmd == "say" and args.scene:
            key, saved = scene(engine.models, args.voice)
            folder = resolve(engine.library, key)
        elif (
            args.cmd == "say"
            and args.voice.endswith(".zip")
            and Path(args.voice).is_file()
        ):
            with open(args.voice, "rb") as f:
                folder = unpack(f.read(1100001), Path(tmp))
        else:
            folder = resolve(engine.library, args.voice)
        if args.cmd == "export":
            with args.output.open("xb") as f:
                f.write(bundle(folder))
            return
        config = (
            json.loads(args.settings.read_text(encoding="utf-8"))
            if args.settings
            else voice_settings(folder)
        )
        cfg = saved if args.scene else settings(config.get("settings", config))
        raw = render_mix(
            engine.models,
            engine.perform(
                folder,
                args.text if args.text is not None else sys.stdin.read(1501),
                cfg,
            ),
            cfg,
        )
        if args.output:
            with args.output.open("xb") as f:
                f.write(raw)
        else:
            path = Path(tmp) / "speech.wav"
            path.write_bytes(raw)
            if sys.platform == "win32":
                import winsound

                winsound.PlaySound(str(path), winsound.SND_FILENAME)
            else:
                subprocess.run(["/usr/bin/afplay", str(path)], check=True)


if __name__ == "__main__":
    main()
