"""Exercise Qwen's adapter without downloading weights during unit tests."""

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf

from resonance import backend, studio


class WindowsTests(unittest.TestCase):
    def setUp(self):
        self.engine = object.__new__(backend.TorchSpeech)
        self.model = self.engine.model = Mock()
        self.samples = np.linspace(-0.2, 0.2, 24000, dtype="float32")
        self.model.generate_voice_clone.return_value = ([self.samples], 24000)
        self.kw = {"text": "Hello.", "temperature": 0.4, "max_tokens": 100}

    def test_reference_prompt_and_stream_compatibility(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "reference.wav"
            sf.write(file, self.samples, 24000)
            for ref in (str(file), self.samples):
                packets = list(
                    self.engine.generate(
                        **self.kw,
                        ref_audio=ref,
                        ref_text="Reference",
                        stream=True,
                        streaming_interval=0.24,
                    )
                )
                self.assertEqual(len(packets), 1)
                np.testing.assert_equal(packets[0].audio, self.samples)
                args = self.model.generate_voice_clone.call_args.kwargs
                self.assertEqual(args["ref_text"], "Reference")
                self.assertEqual(args["ref_audio"][1], 24000)
                self.assertEqual(args["max_new_tokens"], 80)
                self.assertNotIn("stream", args)

    def test_blend_uses_supplied_vector(self):
        vector = np.array([0.5, 0.25])
        self.engine.extract_speaker_embedding = Mock(return_value=vector)
        with patch.dict(
            sys.modules,
            {"qwen_tts": SimpleNamespace(VoiceClonePromptItem=SimpleNamespace)},
        ):
            list(self.engine.generate(**self.kw, ref_audio=self.samples))
        args = self.model.generate_voice_clone.call_args.kwargs
        self.assertNotIn("ref_audio", args)
        prompt = args["voice_clone_prompt"][0]
        self.assertTrue(prompt.x_vector_only_mode)
        self.assertIs(prompt.ref_spk_embedding, vector)

    def test_reject_silent_and_runaway_output(self):
        for wav in (self.samples * 0.001, np.tile(self.samples, 7)):
            self.model.generate_voice_clone.return_value = ([wav], 24000)
            with self.assertRaisesRegex(ValueError, "too quiet"):
                list(
                    self.engine.generate(
                        **self.kw, ref_audio=self.samples, ref_text="Reference"
                    )
                )

    def test_design_and_sample_rate(self):
        self.model.generate_voice_design.return_value = ([self.samples], 24000)
        list(self.engine.generate_voice_design(**self.kw, instruct="Bright"))
        self.assertEqual(
            self.model.generate_voice_design.call_args.kwargs["instruct"], "Bright"
        )
        with self.assertRaises(ValueError):
            self.engine.packet(([self.samples], 16000))

    def test_cpu_recognizer_and_optional_checkpoint(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(studio, "WINDOWS", True),
        ):
            root = Path(tmp) / "models"
            base = studio.Studio(root, Path(tmp), None)
            self.assertFalse(base.accel)
            self.assertEqual(base.models, [root / "q0.6"])
            (root / "q1.7").mkdir(parents=True)
            (root / "q1.7" / "config.json").touch()
            self.assertEqual(len(studio.Studio(root, Path(tmp), None).models), 2)
