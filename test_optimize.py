import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from resonance import design, environment, library, optimize
from resonance.studio import Studio


class MatchTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.models = self.root / "models"
        self.models.mkdir()
        self.session = self.root / "session"
        self.session.mkdir()
        self.studio = Studio(self.models, self.session, None)
        self.x = np.sin(np.arange(80000) * 0.05) * 0.25
        self.meta = {"name": "Local", "source": "recording", "seed": 41, "prompt": ""}
        self.voice = design.install(
            self.root / "voices", self.x, self.meta, "Hello from home."
        )
        self.studio.transcribe = lambda x: "Meet me at nine."
        self.events = []

    def call(self, path, **data):
        self.events.clear()
        self.studio.handle(
            "/" + path,
            json.dumps(dict(key=self.voice.name, **data)).encode(),
            self.events.append,
        )
        return self.events[-1]

    def compare(self, large=True, fail=False):
        if large:
            (self.models / "q1.7").mkdir(exist_ok=True)
            (self.models / "q1.7/config.json").touch()
        with (
            patch("resonance.backend.load_model", return_value=object()),
            patch("resonance.backend.clear_cache"),
            patch(
                "resonance.engine.synth",
                side_effect=[
                    (self.x, []),
                    RuntimeError() if fail else (self.x * 0.8, []),
                ],
            ),
            patch(
                "resonance.optimize.vector",
                side_effect=[np.array(x) for x in [[1, 0], [0.6, 0.8], [1, 0]]],
            ),
        ):
            return self.call("match", text="Meet me at 9.")

    def test_prefers_correct_words_then_similar_voice(self):
        self.assertEqual(optimize.edits("I'll call at nine.", "i'll CALL at 9"), 0)
        self.assertEqual(optimize.edits("meet me at nine", "meet me at night"), 1)
        self.assertEqual(
            optimize.choose(
                [
                    {"errors": 1, "similarity": 0.99},
                    {"errors": 0, "similarity": 0.6},
                    {"errors": 0, "similarity": 0.8},
                ]
            ),
            2,
        )
        with self.assertRaises(ValueError):
            optimize.choose([])

    def test_match_switch_and_save(self):
        out = self.compare()
        self.assertEqual(self.events[-2]["best"], 1)
        self.assertTrue(out["dry"].startswith("data:audio/wav"))
        with self.assertRaises(ValueError):
            self.call("take", index=-1)
        with self.assertRaises(ValueError):
            self.call("take", index=True)
        other = self.call("take", index=0, settings={"pitch": 18, "pace": 25})
        self.assertNotEqual(other["dry"], out["dry"])
        copy = self.call(
            "keep-match", index=1, name="Preferred", settings={"pitch": 41}
        )["candidate"]
        folder = library.resolve(self.root / "voices", copy["key"])
        self.assertEqual(optimize.preferred(folder, self.models).model, "q1.7")
        self.assertEqual(copy["mix"]["pitch"], 41)
        self.assertEqual(json.loads((self.voice / "voice.json").read_text()), self.meta)
        restored = library.import_pack(library.bundle(folder), self.root / "archive")
        self.assertEqual(optimize.preferred(restored, self.models).model, "q1.7")
        self.assertEqual(
            optimize.preferred(restored, self.root / "other").model, "q0.6"
        )
        with self.assertRaises(ValueError):
            optimize.comparison(self.studio, folder, {"index": 0})
        self.studio.release()
        with self.assertRaises(ValueError):
            self.call("take", index=0)

    def test_single_model_and_failure(self):
        self.compare(large=False)
        self.assertEqual(self.events[-2]["matches"][1]["recipeId"], "alternate")
        self.compare(fail=True)
        self.assertEqual(len(self.events[-2]["matches"]), 1)
        self.assertEqual(self.events[-2]["best"], 0)

    def test_bad_text_and_cancel(self):
        for text in [None, "", "one", "!" * 20, "hello world " * 50]:
            with self.assertRaises(ValueError):
                self.call("match", text=text)
        self.studio.cancel.set()
        with (
            patch("resonance.optimize.vector", return_value=np.ones(2)),
            self.assertRaisesRegex(ValueError, "stopped"),
        ):
            self.call("match", text="Meet me there")
        self.assertIsNone(self.studio.match)

    def test_recreate_and_clean_export(self):
        self.compare()
        with patch(
            "resonance.speech.Speaker.render", return_value=environment.wav(self.x)
        ) as render:
            result = self.call("recreate", index=1)
            self.assertIn("recreation", result)
            self.assertEqual(render.call_args.args[1], "Hello from home.")
            self.assertEqual(render.call_args.kwargs["recipe"].model, "q1.7")
            self.assertEqual(
                self.call(
                    "transfer",
                    index=0,
                    settings={"environment": "cafe", "mic": "phone"},
                )["sample"],
                environment.uri(environment.wav(self.x)),
            )

    def test_diagnostics(self):
        self.assertIn(
            "clipping", " ".join(optimize.diagnostics(np.ones(48000))["notes"])
        )
        self.assertIn(
            "closer", " ".join(optimize.diagnostics(np.zeros(48000))["notes"])
        )
        self.assertEqual(optimize.diagnostics(self.x)["duration"], 5)

    def test_model_and_effects_in_local_reader(self):
        from resonance.speech import Speaker

        self.compare()
        v = self.call("keep-match", index=1, name="Chosen", settings={"pace": 30})[
            "candidate"
        ]
        reader = Speaker(self.models)
        with (
            patch(
                "resonance.backend.load_model", side_effect=[object(), object()]
            ) as load,
            patch("resonance.backend.clear_cache"),
            patch("resonance.speech.synth", return_value=(self.x, [])),
        ):
            slow = reader.speak(v["key"], "This is a test.")
            self.assertEqual(load.call_args.args[0], str(self.models / "q1.7"))
            standard = reader.speak(self.voice.name, "This is a test.")
            self.assertEqual(load.call_args.args[0], str(self.models / "q0.6"))
            self.assertGreater(len(slow), len(standard))

    def test_normal_recording_reports_signal(self):
        with patch.object(self.studio, "transcribe", return_value="My own voice."):
            self.studio.handle(
                "/record", (self.x * 32000).astype("<i2").tobytes(), self.events.append
            )
        self.assertEqual(self.events[-1]["diagnostics"]["duration"], 5)
