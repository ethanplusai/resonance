import itertools
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf

from resonance.engine import onset, prepare
from resonance.evaluate import recommend, tokens


class Calibration(unittest.TestCase):
    def test_transcript(self):
        self.assertEqual(tokens("I'm ten!"), tokens("I’m 10."))
        self.assertNotEqual(tokens("ten minutes"), tokens("12 minutes"))
        self.assertNotEqual(tokens("01"), tokens("one"))

    def test_selection(self):
        def row(sim, t, n=0, s=2):
            return {"summary": {"similarity": sim, "onset": t, "flags": n, "speed": s}}

        cases = {
            "A": row(0.8, 0.2),
            "B": row(0.81, 0.4),
            "C": row(0.9, 0.1, 1),
            "D": row(0.91, 0.1, s=0.7),
        }
        self.assertEqual(recommend(cases), "A")
        self.assertIsNone(recommend({"C": cases["C"]}))
        self.assertEqual(recommend(dict(**cases, E=row(0.89, 0.7))), "E")

    def test_buffer(self):
        x = np.r_[np.zeros(7200), np.ones(16800) * 0.4]
        a = onset(x, [(0.25, 0.32), (0.36, 0.32), (0.45, 0.36)])
        self.assertAlmostEqual(a["raw"], 0.55)
        self.assertAlmostEqual(a["play"], 0.41)
        self.assertEqual(a["gap"], 0)
        self.assertGreater(onset(x, [(0.25, 0.5), (0.8, 0.5)])["gap"], 0)
        with self.assertRaises(ValueError):
            onset(x * 0, [(0.25, 1)])

    def test_reference(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "test.wav"
            sf.write(p, np.zeros(64000), 16000)
            with self.assertRaises(ValueError):
                prepare(p)
            sf.write(p, 0.4 * np.sin(np.arange(64000) * 0.08), 16000)
            self.assertEqual(len(prepare(p)), 96000)


class Command(unittest.TestCase):
    def test_custom_lines_and_nested_folder(self):
        from unittest.mock import patch

        from resonance.__main__ import main

        with TemporaryDirectory() as tmp:
            f = Path(tmp)
            (f / "prompts").write_text("Hello there.\n\nNext line.\n")
            args = [
                "resonance",
                "compare",
                tmp,
                "--transcript",
                "Words",
                "--model",
                tmp,
                "--asr",
                tmp,
                "--verifier",
                str(f / "prompts"),
                "--lines",
                str(f / "prompts"),
                "--out",
                str(f / "sessions" / "test"),
            ]
            with (
                patch("sys.argv", args),
                patch("resonance.__main__.prepare", return_value=np.ones(24000)),
                patch("resonance.__main__.render") as render,
                patch("resonance.__main__.evaluate", return_value={"pick": None}),
                patch("resonance.__main__.report"),
            ):
                main()
                self.assertTrue((f / "sessions/test/reference.wav").is_file())
                self.assertEqual(
                    render.call_args.args[-1], ["Hello there.", "Next line."]
                )


class Crosscheck(unittest.TestCase):
    def test_relabel(self):
        from resonance.evaluate import crosscheck

        run = {"similarity": 0.7, "play": 0.3, "rtf": 0.4, "match": True, "gap": 0}
        a = {"model": "a", "temp": 0.3, "runs": [run]}
        b = {**a, "model": "b"}
        left = {"configs": {"A": a, "B": b}, "lines": ["One"], "pick": "A"}
        right = {"configs": {"B": a, "A": b}, "lines": ["Two"], "pick": "B"}
        self.assertEqual(crosscheck(left, right)["pick"], "A")
        right["pick"] = "A"
        self.assertIsNone(crosscheck(left, right)["pick"])
        with self.assertRaises(ValueError):
            crosscheck(left, left)


class ReferenceSelection(unittest.TestCase):
    def test_choose_distinct_phrases(self):
        from resonance.select import shortlist, windows

        tone = 0.15 * np.sin(np.arange(24000 * 5) * 0.08)
        phrases = np.tile(np.r_[tone, np.zeros(24000)], 5)
        picks = shortlist(windows(phrases))
        self.assertEqual(len(picks), 4)
        self.assertEqual(picks[0]["start"], 0)
        spans = sorted((p["start"], p["stop"]) for p in picks)
        for (_, end), (start, _) in itertools.pairwise(spans):
            self.assertLessEqual(end, start)

    def test_reject_bad_recordings(self):
        from resonance.select import shortlist, windows

        for x in (np.zeros(480000), np.ones(480000), np.ones(480000) * 0.1):
            with self.assertRaises(ValueError):
                shortlist(windows(x))

    def test_rank_penalty(self):
        from resonance.select import rank

        a = {"similarity": 0.92, "confidence": 0.9, "activity": 0.8, "clipped": 0}
        b = {**a, "similarity": 0.93, "confidence": 0.5}
        self.assertIs(rank([a, b]), a)

    def test_audition_uses_chosen_source(self):
        import json
        from unittest.mock import MagicMock, patch

        from resonance.__main__ import main

        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            d = base / "audition"
            d.mkdir()
            (d / "session.json").write_text(
                json.dumps(
                    {"configs": {"B": {"source": "clip-3", "model": tmp, "temp": 0.3}}}
                )
            )
            with (
                patch(
                    "sys.argv",
                    [
                        "resonance",
                        "say",
                        str(d),
                        "--take",
                        "B",
                        "Hello",
                        "--out",
                        str(d / "out.wav"),
                    ],
                ),
                patch.dict("sys.modules", {"mlx_audio.tts.utils": MagicMock()}),
                patch(
                    "resonance.__main__.synth",
                    return_value=(np.ones(24000) * 0.1, [(0.2, 1)]),
                ) as synth,
            ):
                main()
                self.assertEqual(synth.call_args.args[1], base / "clip-3")
