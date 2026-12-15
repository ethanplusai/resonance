import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np

from resonance.direction import direct, interpret
from resonance.environment import mono, settings
from resonance.library import bundle, import_pack, resolve
from resonance.studio import Studio


class DirectionTests(unittest.TestCase):
    def test_controls(self):
        for phrase in (
            "Let's turn the pitch up and the pace down.",
            "Pitch up, pace down",
            "Raise the pitch and lower the pace",
        ):
            cfg = direct(phrase, {})
            self.assertEqual((cfg["pitch"], cfg["pace"]), (65, 35))
        self.assertEqual(direct("Make your voice a little warmer", {})["color"], 42)
        self.assertEqual(direct("Make it sound like a radio host", {})["mic"], "warm")
        self.assertEqual(direct("Put me in a café", {})["environment"], "cafe")
        self.assertEqual(
            direct("Turn the background off", {"environment": "office"})["environment"],
            "studio",
        )
        self.assertEqual(direct("Set the pitch to 112", {})["pitch"], 100)
        self.assertEqual(direct("Turn that down", {"pitch": 65}, {}), settings({}))
        self.assertEqual(direct("Undo that", cfg, {}), settings({}))
        for phrase in (
            "How does pitch work?",
            "Don't turn the pitch down",
            "I like the office",
            "Make the coffee warmer",
            "Can you explain the sales pitch?",
            "Tell me about a radio host",
        ):
            self.assertIsNone(direct(phrase, {}))

    def test_description_boundaries(self):
        from io import BytesIO

        self.assertEqual(direct("Turn this up", {}, focus="pitch")["pitch"], 65)
        for result in ("gentle", "download ZIP", "../file"):
            with patch(
                "urllib.request.urlopen",
                return_value=BytesIO(
                    json.dumps({"message": {"content": result}}).encode()
                ),
            ):
                edit = interpret(
                    "Speak like a storyteller", {}, "local", "http://localhost/"
                )
                if result == "gentle":
                    self.assertLess(edit["pace"], 50)
                else:
                    self.assertIsNone(edit)
        with patch("urllib.request.urlopen") as request:
            self.assertIsNone(
                interpret("Tell me about jazz", {}, "local", "http://localhost/")
            )
            request.assert_not_called()

    def test_finder(self):
        with (
            TemporaryDirectory() as folder,
            patch("sys.platform", "darwin"),
            patch("subprocess.run") as call,
        ):
            root = Path(folder)
            s = Studio(root / "models", root, "test")
            events = []
            s.handle(
                "/scene-save",
                json.dumps({"voice": "June", "name": "Test"}).encode(),
                events.append,
            )
            key = events[0]["scene"]["key"]
            s.handle("/scene-show", json.dumps({"key": key}).encode(), events.append)
            self.assertEqual(
                call.call_args.args[0],
                ["/usr/bin/open", "-R", str(root / "scenes" / key / "scene.json")],
            )
            with self.assertRaises(ValueError):
                s.handle("/scene-show", b'{"key":"../../"}', events.append)
            call.assert_called_once()

    def test_edit_reuses_take(self):
        with (
            TemporaryDirectory() as folder,
            patch("resonance.studio.answer", return_value=["Welcome."]) as answer,
        ):
            root = Path(folder)
            s = Studio(root, root, "test")
            s.active = "V"
            s.configs = {"V": {"temp": 0.3}}
            x = (np.sin(np.arange(24000) * 0.09) * 0.3).astype("f")
            s.packets = Mock(return_value=[Mock(audio=x)])

            def turn(text, cfg, previous=None):
                events = []
                s.handle(
                    "/rehearse",
                    json.dumps(
                        {
                            "text": text,
                            "role": "casual",
                            "direct": True,
                            "settings": cfg,
                            "previous": previous,
                        }
                    ).encode(),
                    events.append,
                )
                return events

            turn("Hello", {})
            original = s.dry
            events = turn("Pitch up and pace down", {})
            edit = next(e for e in events if "edit" in e)
            self.assertTrue(edit["matched"])
            self.assertGreater(len(mono(s.dry)), len(mono(original)))
            turn("undo that", edit["edit"], {})
            self.assertEqual(s.dry, original)
            self.assertEqual(len(s.history), 2)
            s.packets.assert_called_once()
            answer.assert_called_once()
            s.release()
            self.assertIsNone(s.last_take)

    def test_portable(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            voice = resolve(root, "June")
            for env in ("office", "deadbeef12345678"):
                cfg = settings(
                    {"environment": env, "pitch": 67, "pace": 38, "mic": "warm"}
                )
                out = import_pack(bundle(voice, cfg), root)
                mix = json.loads((out / "voice.json").read_text())["mix"]
                if env != "office":
                    cfg["environment"] = "studio"
                self.assertEqual(cfg, mix)
            with self.assertRaises(ValueError):
                bundle(voice, {"pitch": 999})
