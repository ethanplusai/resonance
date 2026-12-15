import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from resonance import environment as env
from resonance.speech import Speaker
from resonance.studio import Studio


class Tests(unittest.TestCase):
    def setUp(self):
        t = TemporaryDirectory()
        self.addCleanup(t.cleanup)
        d = Path(t.name)
        self.models = d / "models"
        self.session = d / "session"
        self.session.mkdir()
        self.studio = Studio(self.models, self.session, "test")
        self.x = np.random.default_rng(11).normal(0, 0.06, 24000)
        self.raw = env.wav(self.x)

    def post(self, path, body):
        events = []
        self.studio.handle(
            path,
            body if isinstance(body, bytes) else json.dumps(body).encode(),
            events.append,
        )
        return events[-1]

    def test_dry_identity(self):
        self.assertEqual(self.raw, env.render_mix(self.models, self.raw, {}))
        self.assertEqual(
            self.raw,
            env.render_mix(
                self.models, self.raw, {"level": 0, "environment": "office"}
            ),
        )

    def test_controls(self):
        for bad in (
            {"environment": "../../outside"},
            {"reverb": np.nan},
            {"level": True},
            {"mic": "far"},
            {"size": -1},
            {"adapt": 2},
            {"variation": 101},
            {"unknown": 1},
        ):
            with self.assertRaises(ValueError):
                env.settings(bad)
        for mic in ("laptop", "phone", "warm"):
            r = env.response(env.settings({"mic": mic}))
            self.assertTrue(np.isfinite(r).all())
            self.assertGreater(len(r), 1)
        self.assertGreater(
            len(env.response(env.settings({"reverb": 35, "size": 90}))),
            len(env.response(env.settings({"reverb": 35, "size": 10}))),
        )

    def test_beds(self):
        for name in env.SCENES[1:]:
            cfg = env.settings({"environment": name})
            bed = env.bed(self.models, cfg)
            self.assertGreater(len(bed), 10 * env.RATE)
            self.assertGreater(bed.std(), 0.0005)
            self.assertLess(abs(bed[0] - bed[-1]), 0.015)
            loud = env.bed(self.models, cfg | {"level": 65})
            self.assertGreater(loud.std(), bed.std() * 3)
            x = env.mono(
                env.render_mix(
                    self.models,
                    self.raw,
                    cfg | {"level": 100, "adapt": True, "reverb": 95},
                )
            )
            self.assertTrue(np.isfinite(x).all())
            self.assertLess(np.max(abs(x)), 0.98)

    def test_capture_save_reload(self):
        with self.assertRaises(ValueError):
            self.post("/room-capture", bytes(160000))
        pcm = np.tile(self.x, 4)
        self.post("/room-capture", (pcm * 32767).astype("<i2").tobytes())
        self.assertFalse((self.models.parent / "environments").exists())
        room = self.post("/room-save", {"name": "Test room"})["room"]
        cfg = {"environment": room["key"], "performance": "conversation", "reverb": 40}
        saved = self.post(
            "/scene-save", {"settings": cfg, "voice": "June", "name": "Warm"}
        )["scene"]
        self.studio.handle("/clear", b"", lambda e: None)
        self.assertFalse((self.session / "room.wav").exists())
        self.assertIn(saved, self.post("/rooms", b"")["scenes"])
        with patch.object(Speaker, "render", return_value=self.raw) as synth:
            y = Speaker(self.models).speak(None, "Hello", scene_id=saved["key"])
            self.assertEqual(synth.call_args.args[-1], "conversation")
            self.assertEqual(y, env.render_mix(self.models, self.raw, cfg))
            self.assertNotEqual(y, self.raw)

    def test_live_filters_skip_bed(self):
        cfg = {"environment": "office", "mic": "phone", "adapt": True}
        full = self.post("/room-preview", {"settings": cfg})
        with patch.object(env, "bed", side_effect=AssertionError):
            fast = self.post("/room-preview", {"settings": cfg, "filters_only": True})
        self.assertTrue(full["bed"])
        self.assertEqual(fast, full | {"bed": None})

    def test_saved_setup_cli(self):
        from resonance.speech import main

        cfg = {"environment": "office", "performance": "measured"}
        key = self.post(
            "/scene-save", {"settings": cfg, "voice": "June", "name": "Desk"}
        )["scene"]["key"]
        out = self.session / "spoken.wav"
        args = [
            "resonance-voice",
            "--models",
            str(self.models),
            "say",
            "--scene",
            key,
            "Good morning",
            "-o",
            str(out),
        ]
        with (
            patch("sys.argv", args),
            patch.object(Speaker, "render", return_value=self.raw) as synth,
        ):
            main()
        self.assertEqual(synth.call_args.args[1:], ("Good morning", "measured"))
        self.assertEqual(out.read_bytes(), env.render_mix(self.models, self.raw, cfg))

    def test_calibration(self):
        rng = np.random.default_rng(10)
        x = rng.normal(0, 0.00002, 64000)
        with self.assertRaises(ValueError):
            env.calibrate(x)
        x[16000:] += rng.normal(0, 0.08, 48000) * 10 ** (
            -3 * np.arange(48000) / 16000 / 0.56
        )
        x[16000] = 0.6
        self.assertAlmostEqual(env.calibrate(x)["seconds"], 0.56, delta=0.06)

    def test_cache_and_clear(self):
        self.studio.dry = self.raw
        self.post("/remix", {"settings": {"mic": "phone"}})
        self.assertEqual(self.studio.dry, self.raw)
        self.studio.handle("/clear", b"", lambda e: None)
        with self.assertRaises(ValueError):
            self.post("/remix", {})
