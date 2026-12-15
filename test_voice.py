import io
import json
import unittest
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import soundfile as sf

from resonance.blend import variations, weights
from resonance.library import bundle, resolve, unpack, voices
from resonance.speech import Speaker
from resonance.studio import Studio


class LibraryTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.root = self.base / "voices"
        self.studio = Studio(self.base / "models", self.base, "test")

    def test_presets_and_default(self):
        self.assertEqual(len(voices(self.root)), 26)
        self.assertEqual(resolve(self.root, "default"), resolve(self.root, "June"))
        selected = resolve(self.root, "Kit")
        self.studio.handle(
            "/default", json.dumps({"key": selected.name}), lambda e: None
        )
        self.assertEqual(resolve(self.root, "default").name, selected.name)
        self.assertEqual(
            (resolve(self.root, "default") / "reference.wav").read_bytes(),
            (selected / "reference.wav").read_bytes(),
        )
        for key in ["../../voices", None, "", "abc", "/etc/passwd"]:
            with self.assertRaises(ValueError):
                resolve(self.root, key)

    def test_packs(self):
        for key, path in voices(self.root).items():
            folder = self.base / key
            folder.mkdir()
            unpack(bundle(path), folder)
            for f in ["reference.wav", "reference.txt", "voice.json"]:
                self.assertEqual((folder / f).read_bytes(), (path / f).read_bytes())

    def test_bad_archive(self):
        data = io.BytesIO(bundle(resolve(self.root, "Ada")))
        with zipfile.ZipFile(data, "a") as z:
            z.writestr("../bad", "bad")
        with self.assertRaises(ValueError):
            unpack(data.getvalue(), self.base)
        self.assertFalse((self.base / "reference.wav").exists())
        with self.assertRaises(ValueError):
            unpack(b"x" * 1100001, self.base)

    def test_mix(self):
        for bad in [
            [-1, 1, 1],
            [0, 0, 0],
            [1],
            [float("nan"), 1, 1],
            [float("inf"), 1, 1],
        ]:
            with self.assertRaises(ValueError):
                weights(bad)
        a, b, c = variations(weights([5, 3, 2]))
        for w in (a, b, c):
            self.assertAlmostEqual(w.sum(), 1)
        self.assertGreater(b[0], a[0])
        self.assertGreater(c[1], a[1])

    def test_speech(self):
        s = Speaker(self.base / "models")
        s.model = object()
        folder = resolve(self.root, "Ellis")
        for bad in [" ", "a" * 1501, None]:
            with self.assertRaises(ValueError):
                s.render(folder, bad)
        with patch(
            "resonance.speech.synth", return_value=(np.sin(np.arange(24000)), [])
        ) as fake:
            x, r = sf.read(
                io.BytesIO(s.render(folder, "First line. Another sentence!"))
            )
            self.assertEqual(fake.call_count, 2)
            self.assertEqual(r, 24000)
            self.assertEqual(len(x), 51600)
            self.assertLess(max(abs(x)), 0.98)

    def test_fallback(self):
        self.studio.accel = True
        with patch.object(
            self.studio,
            "_transcribe",
            side_effect=[RuntimeError("unsupported"), "hello"],
        ):
            self.assertEqual(self.studio.transcribe(np.zeros(8000)), "hello")
            self.assertFalse(self.studio.accel)
