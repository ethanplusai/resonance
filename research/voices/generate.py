import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
import soundfile as sf
from mlx_audio.tts.utils import load_model

from resonance.design import SCRIPT

directions = [
    (
        "Mira",
        "woman in her thirties, low, warm and matter of fact. Soft Northern California vowels. Talking quietly across a desk",
    ),
    (
        "Theo",
        "young man, resonant baritone, dry humor. Modern London English, understated, small amused pauses",
    ),
    (
        "Nora",
        "older woman with a smoky, comforting alto and relaxed US Great Lakes vowels, telling someone close a secret",
    ),
    (
        "Hugo",
        "middle aged man with a relaxed, textured Australian accent. Affectionate and clear, never announcing",
    ),
    (
        "Jules",
        "young woman, very conversational Canadian English, light and crisp, with an amused lift on questions",
    ),
    (
        "Wes",
        "man in his forties from Georgia, gentle southern US drawl, dark low register, easy and intimate",
    ),
    (
        "Cleo",
        "woman with a lyrical Irish accent. Mid register, thoughtful, lively shifts in emphasis, quick and familiar",
    ),
    (
        "Amir",
        "man in his early thirties, articulate Indian English, light clear tenor, gentle curiosity, measured timing",
    ),
    (
        "Vera",
        "English woman in her fifties. Warm rounded low voice, very close and soft, dry wit",
    ),
    (
        "Leon",
        "young American man with an urban New York accent, raspy but clear, animated, conversational timing",
    ),
    (
        "Iris",
        "woman in her twenties from New Zealand, slightly breathy, upbeat, bright and precise, talking to her friend",
    ),
    (
        "Max",
        "older man from the Pacific Northwest, calm low bass with a soft gravel and a quiet laugh in the voice",
    ),
    (
        "Eden",
        "adult with an androgynous midrange voice. American English, casual, light vocal fry, relaxed and confident",
    ),
    (
        "Bea",
        "young woman speaking American English, low register with a slightly nasal edge, playful and quick",
    ),
    (
        "Otis",
        "man in his fifties, gentle Scottish accent. Grainy warm timbre, steady and reassuring",
    ),
    (
        "Zoe",
        "woman in her forties speaking lightly accented French English. Deliberate, melodic, soft consonants",
    ),
    (
        "Finn",
        "young man in his twenties, clipped conversational American English. Tenor, clear, excited to share a discovery",
    ),
    (
        "Mae",
        "woman with a rich warm voice from Texas, lightly textured and unhurried, speaking to an old friend",
    ),
    (
        "Ravi",
        "adult male, velvety soft, mid-low pitch, English with a gentle South African accent. Intimate storytelling",
    ),
    (
        "Skye",
        "adult female, clear contralto, American Midwest accent. Confident but tender, direct as if chatting in a kitchen",
    ),
]


def main(root, out):
    model = load_model(str(root / "design"))
    for i in range(100):
        name, desc = directions[i % 20]
        folder = out / f"{i:03d}"
        folder.mkdir(exist_ok=True, parents=True)
        if (folder / "voice.json").exists():
            continue
        seed = 61000 + i
        temp = [0.65, 0.75, 0.85, 0.7, 0.8][i // 20]
        mx.random.seed(seed)
        start = time.monotonic()
        prompt = (
            "A "
            + desc
            + ". Natural spontaneous speech, clean close microphone, no music."
        )
        x = np.concatenate(
            [
                np.asarray(p.audio).flatten()
                for p in model.generate_voice_design(
                    text=SCRIPT,
                    instruct=prompt,
                    language="english",
                    temperature=temp,
                    max_tokens=245,
                )
            ]
        )
        sf.write(folder / "reference.wav", x, 24000)
        (folder / "reference.txt").write_text(SCRIPT)
        (folder / "voice.json").write_text(
            json.dumps(
                {"name": name, "prompt": prompt, "seed": seed, "temperature": temp}
            )
        )
        print(
            i,
            name,
            round(len(x) / 24000, 2),
            round(time.monotonic() - start, 2),
            flush=True,
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
