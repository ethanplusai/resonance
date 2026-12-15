"""Exercise temporary self-reference without using a real person's voice."""

import base64
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import numpy as np

from resonance.mirror import clean_turn
from resonance.studio import Studio


class MirrorTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.s = Studio(self.root / "models", self.root / "session", "test")
        self.s.active = "V"
        self.s.model = Mock()
        self.s.model._icl_cache = {"fake": "fake"}
        self.raw = (np.sin(np.arange(64000) * 0.08) * 4500).astype("<i2").tobytes()
        self.s.transcribe = Mock(return_value="I have not confirmed anything")

    def post(self, op, **fields):
        events = []
        self.s.handle(
            "/mirror", json.dumps({"op": op, **fields}).encode(), events.append
        )
        return events[-1]

    def start(self):
        info = self.post("start", consent=True)["mirror"]
        self.s.transcribe.return_value = info["prompt"]
        self.s.mirror.embedding = Mock(return_value=np.array([1.0, 0.0]))

    def add(self):
        return self.post("sample", audio=base64.b64encode(self.raw).decode())["mirror"]

    def test_explicit_activation(self):
        with self.assertRaises(ValueError):
            self.post("start")
        with self.assertRaises(ValueError):
            self.add()
        self.start()
        self.s.transcribe.return_value = (
            "I want to use my own voice in this conversation"
        )
        self.assertEqual(self.add()["seconds"], 0)
        self.s.transcribe.return_value = self.s.mirror.prompt.replace(
            "I want", "I do not want"
        )
        self.assertEqual(self.add()["seconds"], 0)
        self.assertFalse(list(self.root.iterdir()))

    def test_screening(self):
        for x in (b"", b"x", bytes(80000), b"\xff\x7f" * 64000, self.raw * 5):
            self.assertIsNone(clean_turn(x))
        self.start()
        self.assertEqual(self.add()["seconds"], 4)
        self.s.mirror.embedding.return_value = np.array([0.0, 1.0])
        self.s.transcribe.return_value = "This is a different speaker."
        self.assertEqual(self.add()["seconds"], 4)
        self.s.mirror.embedding.return_value = np.array([1.0, 0.0])
        self.assertEqual(self.add()["seconds"], 8)
        self.assertEqual(self.add()["seconds"], 8)
        self.assertLessEqual(len(self.s.mirror.reference()[0]), 12 * 24000)

    def test_freeze_and_stop(self):
        self.start()
        self.add()
        self.post("freeze")
        self.assertEqual(self.add()["seconds"], 4)
        self.s.transcribe.assert_called_once()
        self.s.last_take = "temporary"
        self.s.dry = b"temporary"
        self.post("off")
        self.assertIsNone(self.s.mirror)
        self.assertIsNone(self.s.dry)
        self.assertIsNone(self.s.last_take)
        self.assertFalse(self.s.model._icl_cache)
        self.assertFalse(list(self.root.iterdir()))

    def test_only_save_persists(self):
        self.start()
        self.add()
        with self.assertRaises(ValueError):
            self.post("save", name="Test")
        saved = self.post("save", name="Test", consent=True)["candidate"]
        self.post("off")
        self.assertTrue(
            (self.root / "voices" / saved["key"] / "reference.wav").is_file()
        )

    def test_expiry(self):
        self.start()
        self.add()
        self.s.mirror.deadline = 0
        with self.assertRaises(ValueError):
            self.post("save", consent=True, name="Test")
        self.assertIsNone(self.s.mirror)
        self.assertFalse(list(self.root.iterdir()))
