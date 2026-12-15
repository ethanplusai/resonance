import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from resonance.design import features, install, lookup, route
from resonance.studio import Studio


class VoiceTests(unittest.TestCase):
    def test_pitch(self):
        x = 0.22 * np.sin(np.arange(24000 * 4) * 2 * np.pi * 160 / 24000)
        a = features(x)
        self.assertAlmostEqual(a["pitch"], 160, delta=2)
        self.assertEqual(len(a["bands"]), 160)
        self.assertIsNone(features(x * 0)["pitch"])

    def test_unknown_id(self):
        for k in ["../escape", "", None, "0000000000000000"]:
            with self.assertRaises(ValueError):
                lookup(Path("."), k)

    def test_save_design_and_clear_session(self):
        with TemporaryDirectory() as name:
            base = Path(name)
            session = base / "session"
            session.mkdir()
            s = Studio(base / "models", session, "test")
            x = 0.2 * np.sin(np.arange(96000) * 0.04)
            p = install(
                session / "drafts",
                x,
                {"name": "Take", "prompt": "Bright, quick", "seed": 25},
            )
            events = []
            route(
                s,
                "/save",
                json.dumps({"draft": True, "name": "Nova", "key": p.name}),
                events.append,
            )
            saved = events[0]["candidate"]
            self.assertEqual(saved["name"], "Nova")
            s.handle("/clear", b"", events.append)
            self.assertFalse(p.exists())
            route(s, "/sample", json.dumps({"key": saved["key"]}), events.append)
            self.assertEqual(saved["preview"], events[-1]["candidate"]["preview"])
