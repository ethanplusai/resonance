import argparse
import json
import os
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
import soundfile as sf

from .engine import LINES, RATE, onset, prepare, render, synth
from .evaluate import evaluate
from .report import report


def main():
    p = argparse.ArgumentParser(prog="resonance")
    subs = p.add_subparsers(dest="cmd", required=True)
    c = subs.add_parser("compare", help="Test local Qwen3-TTS Base checkpoints")
    c.add_argument("reference", type=Path)
    c.add_argument(
        "--lines", type=Path, help="Text file with one short English prompt per line"
    )
    c.add_argument("--transcript", required=True)
    c.add_argument("--model", type=Path, action="append", required=True)
    c.add_argument("--verifier", type=Path, required=True)
    c.add_argument("--asr", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    s = subs.add_parser("say", help="Render one new line with a take you approved")
    s.add_argument("session", type=Path)
    s.add_argument("--take", required=True)
    s.add_argument("text")
    s.add_argument("--out", type=Path, required=True)
    check = subs.add_parser("check", help="Compare two sessions on different scripts")
    check.add_argument("first", type=Path)
    check.add_argument("second", type=Path)
    for name, help_text in [
        ("select", "Extract and rank phrases from one recording"),
        ("audition", "Compare extracted phrases on new text"),
    ]:
        cmd = subs.add_parser(name, help=help_text)
        cmd.add_argument("input", type=Path)
        cmd.add_argument("--verifier", type=Path, required=True)
        cmd.add_argument("--asr", type=Path, required=True)
        if name == "select":
            cmd.add_argument("--out", type=Path, required=True)
        else:
            cmd.add_argument(
                "--anchor",
                type=Path,
                required=True,
                help="Separate 3–20 second sample of the same speaker",
            )
            cmd.add_argument("--model", type=Path, required=True)
            cmd.add_argument("--lines", type=Path, required=True)
    a = p.parse_args()
    if a.cmd in ("select", "audition"):
        from .select import audition, select

        if not a.verifier.is_file() or not a.asr.is_dir():
            p.error("Supply a local verifier and Whisper folder")
        if a.cmd == "select":
            if a.out.exists():
                p.error("Choose a new output path")
            select(a.input, a.out, a.verifier, a.asr)
        else:
            lines = [
                line.strip()
                for line in a.lines.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            if (
                not lines
                or any(len(line) > 200 for line in lines)
                or not a.model.is_dir()
            ):
                p.error("Supply short prompts and a local Qwen model")
            if (a.input / "audition").exists():
                p.error("This selection already contains an audition.")
            audition(a.input, a.anchor, a.model, a.verifier, a.asr, lines)
            print(a.input / "audition" / "Listen.html")
        return
    if a.cmd == "check":
        if (a.first / "Compare.html").exists():
            p.error("Compare.html already exists in the first session")
        report(a.first, a.second)
        print(a.first / "Compare.html")
        return
    if a.out.exists():
        p.error("Choose a new output path")
    if a.cmd == "compare":
        if (
            not a.transcript.strip()
            or not a.verifier.is_file()
            or not a.asr.is_dir()
            or not all(m.is_dir() for m in a.model)
        ):
            p.error(
                "Supply transcript, local model folders, verifier file and Whisper folder"
            )
        if len(a.model) > 13 or len({m.resolve() for m in a.model}) != len(a.model):
            p.error("Use 1–13 distinct checkpoints")
        x = prepare(a.reference)
        lines = (
            LINES
            if a.lines is None
            else [
                line.strip()
                for line in a.lines.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        )
        if not lines or any(len(line) > 200 for line in lines):
            p.error("Supply nonempty prompts up to 200 characters each")
        a.out.mkdir(mode=0o700, parents=True)
        sf.write(a.out / "reference.wav", x, RATE, subtype="FLOAT")
        (a.out / "reference.txt").write_text(a.transcript, encoding="utf-8")
        render(a.out, a.model, lines)
        state = evaluate(a.out, a.verifier, a.asr)
        report(a.out)
        print(
            "Measured pick:", state["pick"] or "Review manually", a.out / "Listen.html"
        )
    else:
        cfg = json.loads((a.session / "session.json").read_text(encoding="utf-8"))[
            "configs"
        ].get(a.take.upper())
        if not cfg or not a.text.strip() or len(a.text) > 200:
            p.error("Pick a valid take and 1–200 characters")
        if not Path(cfg["model"]).is_dir():
            p.error("Restore the local model folder before reusing this session.")
        from .backend import load_model

        source = a.session
        if "source" in cfg:
            if cfg["source"] not in {f"clip-{i}" for i in range(1, 5)}:
                p.error("Invalid source")
            source = a.session.parent / cfg["source"]
        x, chunks = synth(load_model(cfg["model"]), source, a.text, cfg["temp"], 123)
        stats = onset(x, chunks)
        sf.write(a.out, x[round(stats["skip"] * RATE) :], RATE, format="WAV")


if __name__ == "__main__":
    main()
