import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np

from resonance.direction import direct, interpret, voice_request
from resonance.environment import mono, settings
from resonance.library import bundle, import_pack, resolve
from resonance.studio import Studio


class DirectionTests(unittest.TestCase):
    def test_speaker_request(self):
        for message, name in [
            ("Hey, can you change this into a man's voice?", "Theo"),
            ("Switch from male to female", "Iris"),
            ("Can you switch to a neutral voice?", "Eden"),
            ("Give me an older man's voice", "Ellis"),
            ("Switch to Theo and increase the pitch", "Theo"),
            ("What makes a man's voice deeper?", None),
            ("Don't change to a man's voice", None),
            ("Tell me about a woman", None),
        ]:
            self.assertEqual(
                voice_request(message, ["June", "Theo"], "June"), name, message
            )

    def test_switch_and_undo(self):
        with TemporaryDirectory() as folder, patch("resonance.studio.answer") as chat:
            root = Path(folder)
            s = Studio(root / "models", root, "test")
            s.active = "V"
            s.configs = {"V": {"temp": 0.3}}
            june = resolve(root / "voices", "June")
            s.speaker_folder = june
            s.scenario = "Talk like a friend catching up. Be curious and relaxed."
            s.history = [{"role": "user", "content": "Hello"}]
            s.last_line = "Let's do another take."
            s.model = Mock()
            s.model.generate.return_value = [
                Mock(audio=np.sin(np.arange(16000) * 0.05) * 0.1)
            ]

            def call(text, **kwargs):
                events = []
                s.handle(
                    "/rehearse",
                    json.dumps(
                        {"role": "casual", "text": text, "direct": True, **kwargs}
                    ).encode(),
                    events.append,
                )
                return events

            events = call("Switch to a man's voice and raise the pitch")
            change = next(e for e in events if "edit" in e)
            self.assertEqual(change["speaker"]["name"], "Theo")
            self.assertGreater(change["edit"]["pitch"], 50)
            self.assertFalse(change["matched"])
            self.assertEqual(s.model.generate.call_args.kwargs["text"], s.last_line)
            self.assertEqual(
                s.model.generate.call_args.kwargs["ref_text"],
                (s.speaker_folder / "reference.txt").read_text(),
            )
            call(
                "Undo that",
                restore={"key": june.name},
                previous={},
                settings=change["edit"],
            )
            self.assertEqual(s.speaker_folder, june)
            self.assertEqual(len(s.history), 1)
            self.assertTrue(
                any("notice" in e for e in call("Switch to a male voice", direct=False))
            )
            self.assertTrue(
                any("notice" in e for e in call("Switch to NotARealPreset"))
            )
            chat.assert_not_called()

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
