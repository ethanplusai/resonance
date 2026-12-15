"""Explicit model download, separate from offline inference."""

import argparse
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

from huggingface_hub import snapshot_download

from .backend import WINDOWS

CHECKSUM = "6928c40c3b5c695352998c261cb6f2250c4e52a991e324c0f63c2e10fe7c31f8"
SOURCE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/wespeaker_en_voxceleb_resnet34.onnx"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fast-only",
        action="store_true",
        help="Add just the optional Tiny English recognizer to an existing setup.",
    )
    if WINDOWS:
        parser.add_argument(
            "--full",
            action="store_true",
            help="Also download VoiceDesign and 1.7B Base.",
        )
    args = parser.parse_args()
    root = Path("models")
    if args.fast_only:
        snapshot_download(
            "Systran/faster-whisper-tiny.en",
            local_dir=root / "whisper-tiny",
            allow_patterns=[
                "config.json",
                "model.bin",
                "tokenizer.json",
                "vocabulary.txt",
            ],
        )
        return
    root.mkdir(exist_ok=True)
    if WINDOWS:
        checkpoints = {"q0.6": "0.6B-Base"}
        if args.full:
            checkpoints.update({"q1.7": "1.7B-Base", "design": "1.7B-VoiceDesign"})
        for folder, name in checkpoints.items():
            snapshot_download(
                f"Qwen/Qwen3-TTS-12Hz-{name}", local_dir=root / folder, max_workers=3
            )
    else:
        print("Downloading approximately 6.5 GB of models into", root.resolve())
        snapshot_download(
            "mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-4bit",
            local_dir=root / "design",
            max_workers=3,
        )
        for size in ("0.6", "1.7"):
            snapshot_download(
                f"mlx-community/Qwen3-TTS-12Hz-{size}B-Base-4bit",
                local_dir=root / ("q" + size),
                max_workers=3,
            )
    snapshot_download(
        "Systran/faster-whisper-small.en",
        local_dir=root / "whisper",
        allow_patterns=["config.json", "model.bin", "tokenizer.json", "vocabulary.txt"],
    )
    dest = root / "verify.onnx"
    if not dest.exists():
        with urlopen(SOURCE, timeout=90) as f:
            data = f.read()
        if sha256(data).hexdigest() != CHECKSUM:
            raise ValueError("Unexpected WeSpeaker checksum")
        with dest.open("xb") as out:
            out.write(data)
    if sha256(dest.read_bytes()).hexdigest() != CHECKSUM:
        raise ValueError("Unexpected local verifier. Check models/verify.onnx.")
    from .environment import denoiser_file

    denoiser_file(root, download=True)
    print("Ready.")


if __name__ == "__main__":
    main()
