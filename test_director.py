import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from resonance import director
from resonance.environment import DEFAULTS
from resonance.studio import Studio


class DirectorTests(unittest.TestCase):
    def plan(self, text, cfg=DEFAULTS, prev=None, recent=None):
        return director.plan(
            text, cfg, prev, None, recent or [], "qwen3:1.7b", "http://localhost/api/"
        )

    @patch("resonance.director.infer", side_effect=AssertionError)
    def test_feedback(self, _):
        smooth, _ = self.plan("A little raspy, can you clear it up?")
        self.assertLess(smooth["color"], 50)
        self.assertEqual(smooth["performance"], "measured")
        slower, _ = self.plan("You sound too fast")
        self.assertLess(slower["pace"], 50)
        halfway, _ = self.plan("That's too much", slower, DEFAULTS)
        self.assertTrue(slower["pace"] < halfway["pace"] < 50)
        self.assertEqual(self.plan("Undo that", halfway, slower)[0], slower)
        self.assertIsNone(self.plan("Keep the pitch the same")[0])

    def test_correction(self):
        first = "Increase the patch."
        raised, _ = self.plan(first)
        self.assertGreater(raised["pitch"], 50)
        cfg, _ = self.plan(
            "Pitch not patch",
            raised,
            DEFAULTS,
            [{"request": first, "changed": ["pitch"]}],
        )
        self.assertEqual(cfg, raised)

    def test_constraints(self):
        cfg, _ = self.plan(
            "Give me a late night radio voice but keep the pitch the same"
        )
        self.assertEqual(cfg["pitch"], 50)
        self.assertLess(cfg["pace"], 50)
        self.assertIsNone(self.plan("Don't raise the pitch")[0])
        self.assertIsNone(self.plan("Change my voice")[0])
        self.assertIsNone(self.plan("How are you?")[0])
        mix, _ = self.plan("Pitch up and pace down")
        self.assertGreater(mix["pitch"], 50)
        self.assertLess(mix["pace"], 50)

    @patch("resonance.director.urlopen")
    def test_bounded_model(self, request):
        stream = request.return_value.__enter__.return_value
        for key, expected in [
            ("clear", 62),
            ("erase_files", None),
            ("room_cafe", None),
            ("clarify", None),
        ]:
            stream.read.return_value = json.dumps(
                {"message": {"content": json.dumps({"style": key})}}
            )
            cfg, _ = self.plan("It sounds like a wool blanket is covering the mic")
            self.assertEqual(cfg and cfg["color"], expected)
        request.side_effect = TimeoutError()
        self.assertIsNone(self.plan("Sounds like a wool blanket")[0])

    @patch("resonance.director.infer", return_value=["steady_narration"])
    def test_compound(self, infer):
        cfg, _ = self.plan("Like a nature documentary but increase the pitch")
        self.assertGreater(cfg["pitch"], 50)
        self.assertLess(cfg["pace"], 50)
        infer.assert_called_once()


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.s = Studio(Path("."), Path("."), "test")
        self.s.active = "V"
        self.s.configs = {"V": {"temp": 0.3}}
        self.s.packets = Mock(return_value=[Mock(audio=np.ones(2400, dtype="f") * 0.2)])

    def turn(self, text, mode="edit", **kwargs):
        events = []
        self.s.handle(
            "/rehearse",
            json.dumps(
                dict(text=text, mode=mode, role="casual", direct=True, **kwargs)
            ).encode(),
            events.append,
        )
        return {k: v for e in events for k, v in e.items()}

    @patch("resonance.studio.answer", return_value=["Sure."])
    def test_mode_isolation(self, answer):
        self.assertIn("notice", self.turn("How are you?"))
        self.assertIn("edit", self.turn("Raise the pitch"))
        self.assertTrue(self.s.directions)
        answer.assert_not_called()
        self.assertNotIn("edit", self.turn("Raise the pitch", "chat"))
        answer.assert_called_once()
        self.assertEqual(self.s.directions, [])
        self.assertIn("notice", self.turn("What can you do?"))
        self.assertFalse(self.s.history)
        with self.assertRaises(ValueError):
            self.turn("Hi", "bogus")

    def test_audition(self):
        self.turn("Play", previewOnly=True, sampleLine="A test. One more.")
        self.assertEqual(self.s.packets.call_count, 2)
        self.assertTrue(
            self.turn("Raise the pitch", sampleLine="A test. One more.")["matched"]
        )
        self.assertFalse(
            self.turn("Raise the pitch", sampleLine="Different.")["matched"]
        )
        self.assertEqual(self.s.last_line, "Different.")

    def test_recognizer(self):
        self.s.transcribe = Mock(return_value="Editor")
        self.s.listen_live = Mock(return_value="Chat")
        with patch("resonance.studio.pcm", return_value=np.zeros(16000)):
            for path, expected in [("/edit-caption", "Editor"), ("/caption", "Chat")]:
                events = []
                self.s.handle(path, b"", events.append)
                self.assertEqual(events, [{"caption": expected}])
