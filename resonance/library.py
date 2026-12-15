"""Synthetic voice library shared by Studio and local clients."""

import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf

from .design import lookup
from .engine import RATE

STOCK = Path(__file__).with_name("presets")
FILES = ("voice.json", "reference.txt", "reference.wav")


def voices(root):
    entries = {}
    for folder in (root, STOCK):
        for f in sorted(
            folder.glob("*/voice.json"), key=lambda p: p.stat().st_mtime, reverse=True
        ):
            source = lookup(folder, f.parent.name)
            entries.setdefault(source.name, source)
    return entries


def default_key(root):
    marker = root / "default.txt"
    if marker.is_file():
        return marker.read_text(encoding="utf-8").strip()
    return "efe43f2ace29658b"  # June


def resolve(root, key):
    if key == "default":
        key = default_key(root)
    if not isinstance(key, str) or not key:
        raise ValueError("Choose a voice.")
    items = voices(root)
    if key in items:
        return items[key]
    matches = [
        p
        for p in items.values()
        if json.loads((p / "voice.json").read_text(encoding="utf-8"))["name"].casefold()
        == key.casefold()
    ]
    if len(matches) != 1:
        raise ValueError("Unknown or ambiguous voice. Use an ID from list.")
    return matches[0]


def portable_mix(value):
    from .environment import SCENES, settings

    cfg = settings(value)
    if cfg["environment"] not in SCENES:
        cfg["environment"] = "studio"
    return cfg


def bundle(folder, mix=None):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        hashes = {}
        for name in FILES:
            raw = (folder / name).read_bytes()
            if name == "voice.json" and mix is not None:
                raw = json.dumps({**json.loads(raw), "mix": portable_mix(mix)}).encode()
            z.writestr(name, raw)
            hashes[name] = hashlib.sha256(raw).hexdigest()
        z.writestr(
            "manifest.json",
            json.dumps(
                {
                    "format": "resonance/1",
                    "source": json.loads(
                        (folder / "voice.json").read_text(encoding="utf-8")
                    ).get("source", "synthetic"),
                    "engine": "Qwen3-TTS Base",
                    "sha256": hashes,
                },
                indent=2,
            ),
        )
    return out.getvalue()


def unpack(raw, folder):
    # Strict, bounded input. Never use archive paths or unpack executable code.
    if len(raw) > 1_100_000:
        raise ValueError("Oversize voice pack.")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        if sorted(z.namelist()) != sorted([*FILES, "manifest.json"]) or any(
            i.compress_type != 0 or i.file_size > 1_000_000 for i in z.infolist()
        ):
            raise ValueError("Unexpected voice pack contents.")
        manifest = json.loads(z.read("manifest.json"))
        if manifest.get("format") != "resonance/1":
            raise ValueError("Unsupported voice pack.")
        files = {k: z.read(k) for k in FILES}
        if {k: hashlib.sha256(v).hexdigest() for k, v in files.items()} != manifest.get(
            "sha256"
        ):
            raise ValueError("Damaged voice pack.")
    if not 1 <= len(files["reference.txt"].decode().strip()) <= 800:
        raise ValueError("Unexpected transcript.")
    wav = files["reference.wav"]
    if wav[:4] != b"RIFF" or wav[8:12] != b"WAVE":
        raise ValueError("Expected WAV.")
    with sf.SoundFile(io.BytesIO(wav)) as f:
        if (
            f.channels != 1
            or f.samplerate != RATE
            or f.subtype != "PCM_16"
            or not 3 * RATE <= len(f) <= 20 * RATE
            or np.std(f.read(20 * RATE)) < 0.001
        ):
            raise ValueError("Invalid reference.")
    for k, v in files.items():
        (folder / k).write_bytes(v)
    return folder


def import_pack(raw, folder):
    """Validate incoming metadata before it can appear in the UI."""
    import tempfile
    import zipfile

    from .design import install

    try:
        with tempfile.TemporaryDirectory() as tmp:
            source = unpack(raw, Path(tmp))
            meta = json.loads((source / "voice.json").read_text(encoding="utf-8"))
            if (
                not isinstance(meta, dict)
                or type(meta.get("seed")) is not int
                or not 0 <= meta["seed"] < 2**31
                or not isinstance(meta.get("prompt"), str)
            ):
                raise ValueError("Invalid metadata")
            return install(
                folder,
                sf.read(source / "reference.wav")[0],
                {
                    "name": "Imported voice",
                    "seed": meta["seed"],
                    "prompt": meta["prompt"][:650],
                    "source": "imported",
                    **(
                        {"recipeId": meta["recipeId"]}
                        if meta.get("recipeId") in ("large", "standard", "alternate")
                        else {}
                    ),
                    **({"mix": portable_mix(meta["mix"])} if "mix" in meta else {}),
                },
                (source / "reference.txt").read_text(encoding="utf-8"),
            )
    except (
        zipfile.BadZipFile,
        KeyError,
        AttributeError,
        RuntimeError,
        ValueError,
        TypeError,
    ) as e:
        raise ValueError(
            "Choose a valid Resonance ZIP with audio, settings and transcript."
        ) from e
