"""Local, deterministic tests for the voice audition path. No model downloads."""

import base64
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np

from resonance.environment import response, settings
from resonance.prosody import shape
from resonance.studio import ROLES, Studio, instructions_for, voice_probability


class ConversationTests(unittest.TestCase):
    def test_pitch_and_pace_independent(self):
        x = np.sin(2 * np.pi * 220 * np.arange(24000) / 24000).astype("f")
        chunks = np.array_split(x, 31)
        self.assertTrue(
            np.array_equal(x, np.concatenate(list(shape(chunks, settings({})))))
        )
        for pitch, pace in [(0, 50), (100, 50), (50, 100), (50, 0), (0, 100), (100, 0)]:
            cfg = settings({"pitch": pitch, "pace": pace})
            y = np.concatenate(list(shape(chunks, cfg)))
            self.assertAlmostEqual(len(y), 24000 / (1 + (pace - 50) / 300), delta=1)
            hz = np.argmax(abs(np.fft.rfft(y))) * 24000 / len(y)
            self.assertAlmostEqual(hz, 220 * 2 ** ((pitch - 50) / 300), delta=1)
            self.assertLess(np.max(abs(np.diff(y))), 0.13)
            np.testing.assert_allclose(
                y, np.concatenate(list(shape([x], cfg))), atol=0.0001
            )

    def test_tone(self):
        dark, light = (response(settings({"color": v})) for v in [0, 100])
        self.assertLess(abs(np.fft.rfft(dark)[-1]), abs(np.fft.rfft(light)[-1]))
        for k in ["pitch", "pace", "color", "pause"]:
            with self.assertRaises(ValueError):
                settings({k: 101})

    def test_detection_windows(self):
        for length in (1, 1024, 1066, 12287, 12288):
            body = np.full(length, 1000, dtype="<i2").tobytes()
            score = voice_probability(body)
            self.assertTrue(0 <= score <= 1)
        self.assertEqual(voice_probability(bytes(2048)), 0)
        for body in (b"", b"x", bytes(24578)):
            with self.assertRaises(ValueError):
                voice_probability(body)

    def test_roles(self):
        for key in ROLES:
            self.assertTrue(instructions_for(key, None))
        for key, description in [
            ("unknown", ""),
            ("custom", "  "),
            ("custom", "x" * 401),
        ]:
            with self.assertRaises(ValueError):
                instructions_for(key, description)

    def test_rehearsal(self):
        with (
            TemporaryDirectory() as folder,
            patch(
                "resonance.studio.answer", return_value=["Hi.", "Welcome."]
            ) as answer,
        ):
            root = Path(folder)
            (root / "reference.txt").write_text("Hello")
            s = Studio(root, root, "local")
            s.model = Mock()
            s.model.generate.return_value = [Mock(audio=np.ones(2400) * 0.1)]
            s.active = "A"
            s.configs = {"A": {"temp": 0.3}}
            events = []

            def turn(role):
                s.handle(
                    "/rehearse",
                    json.dumps(
                        {
                            "text": "Hi",
                            "role": role,
                            "settings": {"pause": 100, "performance": "measured"},
                        }
                    ).encode(),
                    events.append,
                )

            turn("sales")
            self.assertEqual(
                s.model.generate.call_args.kwargs["streaming_interval"], 0.08
            )
            self.assertEqual(s.model.generate.call_args.kwargs["temperature"], 0.22)
            self.assertEqual(base64.b64decode(events[-2]["audio"]), bytes(2 * 13440))
            turn("sales")
            self.assertEqual(len(answer.call_args.args[0]), 3)
            turn("support")
            self.assertEqual(len(answer.call_args.args[0]), 1)
            self.assertEqual(answer.call_args.args[2], ROLES["support"])
            with patch.object(s, "transcribe", return_value="hi"):
                s.handle(
                    "/caption",
                    (np.sin(np.arange(16000)) * 20000).astype("<i2").tobytes(),
                    events.append,
                )
            self.assertEqual(events[-1], {"caption": "hi"})
            self.assertEqual(len(s.history), 2)
