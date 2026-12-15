# Resonance

Hear your own voice through different local speech settings. Choose a take blind, check the timing and word accuracy, then use that take to speak new text.

An experimental English calibration tool for Apple Silicon and Python 3.12. The browser supports microphone conversations and offline listening reports. Model inference runs locally through MLX. There is no account, paid endpoint or telemetry in Resonance.

## Make an original voice

Choose Voice design in the local studio. Describe the register, texture, accent, speaking pace and attitude of an imagined speaker. For example, try “a slightly raspy low tenor who sounds amused and speaks in short, quick bursts.” Give the model a direction you can recognize by ear. Descriptions are guidance and may not be followed precisely.

Generate variations makes three attempts using Qwen VoiceDesign on one fixed script. Whisper screens for missing or changed words. Fewer than three previews may qualify. The plot on each sleeve shows energy over time within frequency bands. The Hz value estimates median pitch, which can be off by an octave. Use Read line to test your own words or Talk live to try a conversation. Both use the local 0.6B base model conditioned on the synthetic preview, so delivery may change.

Name a take and save it to keep a copy of the generated reference, text, description and seed in the voices folder beside models. Start over and normal shutdown clear temporary takes, leaving explicitly saved designs in place. Keep the voices folder private. New installs start with example descriptions and no saved recordings. Record a voice still supports testing both base models.

## Use the local studio

After the model setup below, open Ollama with a local Qwen3 8B chat model installed. Run `resonance-studio` from the directory containing models. It opens a browser tab on the loopback interface. With another locally installed, non-thinking-capable or thinking-disabled Ollama chat model, pass its exact tag with `--brain`. The chat model handles the words, Whisper recognizes your speech and Qwen3-TTS generates the voice.

1. Grant microphone access to the loopback page. Read the sample for 8–15 seconds, stop, then correct the transcript if necessary.
2. Test both installed Qwen3-TTS sizes. Each speaks two lines at each of two temperatures. Listen first, reveal the measurements if useful and choose a voice. Estimated onset covers warmed synthesis only.
3. Start a conversation, speak, then pause for about 0.8 seconds. The app ignores microphone input during responses. Use Interrupt to stop playback. Type instead if preferred. Switching voices starts a fresh chat.
4. Use Quit studio or Control-C in Terminal. Closing the tab alone leaves the process running. The session directory contains the audio, transcript and generated samples until reset or normal shutdown. A crash may leave temporary files. Microphone profiles are temporary. Use only your own speech or a consenting speaker.

Only one tab at a time is supported. Keep Ollama local and avoid cloud model tags. The server checks the browser origin and session token. Do not expose it through a proxy. Test with headphones in a quiet room.

## Try it

Use a clean 3–20 second recording of one speaker you have permission to synthesize. Write down exactly what they said. Avoid music and long silences. Use a trusted machine and keep generated files private.

Install [uv](https://docs.astral.sh/uv/) and run these commands from the checkout. Allow about 8 GB of storage for dependencies and weights. Model setup needs internet access.

```sh
uv venv --python 3.12
uv pip install .
source .venv/bin/activate
resonance-models
```

Provide your WAV and transcript below. Omit the second model to compare only the two settings of the smaller one. Use a new output directory per session. For a second test, add `--lines my-prompts.txt` with a few unfamiliar short English sentences, one per line. Compare model names and temperatures across runs because the letters shuffle.

```sh
resonance compare ~/Downloads/reference.wav \
  --transcript "Replace this with the exact words in the recording." \
  --model models/q0.6 --model models/q1.7 \
  --verifier models/verify.onnx --asr models/whisper --out sessions/first
open sessions/first/Listen.html
```

To check whether a recommendation holds up, repeat the same command with the same reference, transcript and checkpoints, changing the output to `sessions/second` and adding `--lines my-prompts.txt`. Run `resonance check sessions/first sessions/second` and open `sessions/first/Compare.html`. It aligns the letters across scripts and flags disagreement.

Listen to the reference and each take. Rate all four lines before revealing results. Letters stay fixed within a session and shuffle on each new run. Ratings stay in the browser tab. To generate a new line, substitute your favorite letter for A.

```sh
resonance say sessions/first --take A "We can leave whenever you're ready." --out ~/Downloads/answer.wav
```

Use short English lines up to 200 characters. Keep the local model folders in place. Only load sessions and models you trust. The session contains reference audio, transcript, generated clips and model paths. **The HTML embeds all the audio**, including the reference. Share only with permission and identify synthetic speech when sharing.

## Find a reference in a longer recording

Use 15–120 seconds of one authorized English speaker with short pauses. In the activated environment, run

```sh
resonance select ~/Downloads/speech.wav --out sessions/source \
  --asr models/whisper --verifier models/verify.onnx
```

Listen to the extracted clips and verify each reference.txt. Correct transcription mistakes before generation. The selector looks for quiet boundaries, rejects heavy clipping, keeps the earliest usable baseline and up to three additional non-overlapping phrases of 4–11 seconds. It estimates how representative each excerpt is by comparing it against the rest of the recording. It penalizes low transcription confidence, silence and clipping. Scores in selection.json are experimental. Start and stop indices count 10 ms frames. No speaker separation is performed.

To find out whether the prediction actually helps, give it a separate 3–20 second sample of the same speaker and a text file containing new lines. With at least two candidates, run

```sh
resonance audition sessions/source --anchor ~/Downloads/separate.wav \
  --model models/q0.6 --lines my-prompts.txt \
  --asr models/whisper --verifier models/verify.onnx
open sessions/source/audition/Listen.html
resonance say sessions/source/audition --take B "How was your trip?" --out ~/Downloads/trip.wav
```

Replace B with your listening choice. The comparison uses the same model, temperature and seed per line. The separate sample is only for comparison. Each new line is rendered with the chosen source excerpt. The listening report contains the separate sample and all extracted clips. Keep the session folder intact and private.

The input prediction, highest measured similarity and fastest eligible take can disagree. Prefer your own listening judgment. In an early single-speaker synthetic trial the predicted source produced faster estimated onset while the baseline had higher similarity. This does not establish that selection improves naturalness.

## What did it measure?

- Each checkpoint speaks the same four lines at temperatures 0.30 and 0.65. Temperature changes the randomness of the model's choices. The seed is shared across candidates for a line. We warm each model before measuring and alternate the order of the settings.
- Whisper transcribes each clip. We compare normalized words, including numbers zero through twenty. A mismatch is a review flag. Whisper can make mistakes.
- WeSpeaker compares each clip against the reference. Higher cosine similarity means the speaker features are closer. A high score cannot establish identity, consent, naturalness or human preference.
- We simulate starting playback once 100 ms after the first detected sound is buffered, keeping up to 50 ms before it. We use a 10 ms RMS window and 0.008 threshold. The median estimated onset excludes model loading, device latency, transcription and any chatbot. Playback in the listening test retains original timing with level matching. The say command trims excess opening silence.
- A candidate with a transcript flag, simulated gap over 1 ms or median speed at or below realtime is ineligible. Of those within 0.02 cosine similarity of the best eligible candidate, we suggest the quickest onset. This margin is a heuristic. A listener can choose any take. If all fail, review manually.

Four lines are a screen. Repeat on unfamiliar phrases before trusting a result. Identical words and seeds can produce different audio across hardware or model versions. The current pilot covers Qwen3-TTS Base only. Streaming to an application and automatic hardware selection are future experiments.

## Development

Run `python -m unittest -v` in the activated environment. CPU tests use synthetic signals and require no weights. For an end-to-end check, follow the comparison above, inspect all transcript flags and synthesize a fresh line.

MIT covers this repository's code. Dependencies, downloaded weights and input audio have separate terms. See the [smaller checkpoint](https://huggingface.co/mlx-community/Qwen3-TTS-12Hz-0.6B-Base-4bit), [larger checkpoint](https://huggingface.co/mlx-community/Qwen3-TTS-12Hz-1.7B-Base-4bit), [Whisper](https://huggingface.co/Systran/faster-whisper-small.en) and [WeSpeaker distribution](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models).
