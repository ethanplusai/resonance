import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from resonance.acoustics import distance, measures, tone
from resonance.design import SCRIPT, route
from resonance.library import bundle, import_pack, resolve
from resonance.studio import Studio


class DesignTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.session = self.home / "work"
        self.session.mkdir()
        self.s = Studio(self.home / "models", self.session, "none")
        self.stock = resolve(self.home / "voices", "June")

    def request(self, path, **body):
        events = []
        route(self.s, path, json.dumps(body), events.append)
        return events[-1]

    def test_tone_preserves_duration(self):
        import soundfile as sf

        x = sf.read(self.stock / "reference.wav")[0]
        low = measures(tone(x, -4))
        high = measures(tone(x, 4))
        self.assertEqual(low["seconds"], high["seconds"])
        self.assertLess(low["brightness"], high["brightness"])
        with self.assertRaises(ValueError):
            tone(x, 12)
        with self.assertRaises(ValueError):
            measures(np.zeros(48000))

    def test_no_pitch_or_pause_bias(self):
        self.assertEqual(
            distance(
                {"hz": 500, "quiet": 100}, {"hz": [100, 150, 200], "quiet": [0, 10, 20]}
            ),
            0,
        )

    def test_private_recording(self):
        (self.session / "capture.wav").write_bytes(
            (self.stock / "reference.wav").read_bytes()
        )
        with self.assertRaises(ValueError):
            self.request("/recording", text=SCRIPT, consent=False)
        text = "Corrected reference transcript."
        take = self.request("/recording", text=text, consent=True)["candidate"]
        self.assertFalse((self.home / "voices").exists())
        saved = self.request("/save", draft=True, key=take["key"], name="Personal")[
            "candidate"
        ]
        path = self.home / "voices" / saved["key"]
        self.assertEqual((path / "reference.txt").read_text(), text)
        dest = import_pack(bundle(path), self.session / "drafts")
        self.assertEqual((dest / "reference.txt").read_text(), text)
        self.assertEqual(
            json.loads((dest / "voice.json").read_text())["source"], "imported"
        )
        self.s.handle("/clear", b"", lambda _: None)
        self.assertFalse((self.session / "capture.wav").exists())
        self.assertTrue(path.exists())

    def test_invalid_import(self):
        with self.assertRaises(ValueError):
            import_pack(b"not a pack", self.session / "drafts")

    def test_default_works_for_older_reader(self):
        self.request("/default", key=self.stock.name)
        self.assertTrue(
            (self.home / "voices" / self.stock.name / "reference.wav").exists()
        )
