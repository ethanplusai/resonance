import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from resonance.studio import Studio, answer, pcm


class LiveTests(unittest.TestCase):
    def test_audio_gate(self):
        for x in [np.zeros(16000), np.ones(1200), np.ones(600000)]:
            with self.assertRaises(ValueError):
                pcm(x.astype("<i2").tobytes())
        self.assertEqual(
            len(pcm((np.sin(np.arange(16000)) * 12000).astype("<i2").tobytes())), 16000
        )

    def test_word_boundaries(self):
        with patch("resonance.studio.urlopen") as call:
            call.return_value.__enter__.return_value = [
                json.dumps({"message": {"content": part}})
                for part in ["That's exciting! You", "'re six. How", " are you?"]
            ]
            self.assertEqual(
                list(answer([], "local")),
                ["That's exciting!", "You're six.", "How are you?"],
            )

    def test_live_memory(self):
        class Model:
            def generate(self, **kwargs):
                return [type("Part", (), {"audio": np.ones(2400) * 0.1})()]

        with (
            TemporaryDirectory() as tmp,
            patch("resonance.studio.answer", return_value=["Hello."]) as reply,
        ):
            root = Path(tmp)
            (root / "reference.txt").write_text("Hi")
            s = Studio(root, root, "test")
            s.model = Model()
            s.configs = {"A": {"temp": 0.3}}
            s.active = "A"
            events = []
            s.handle("/text", b"Hi", events.append)
            self.assertIn("audio", events[-1])
            s.handle("/text", b"Again", events.append)
            self.assertEqual(
                [v["content"] for v in reply.call_args.args[0]],
                ["Hi", "Hello.", "Again"],
            )
            s.cancel.set()
            s.handle("/text", b"Cancel", events.append)
            self.assertEqual(s.history[-1], {"role": "user", "content": "Cancel"})
            s.handle("/clear", b"", events.append)
            self.assertFalse(s.history)
            self.assertFalse(list(root.iterdir()))
            with self.assertRaises(ValueError):
                s.handle("/text", b"Hi", events.append)
