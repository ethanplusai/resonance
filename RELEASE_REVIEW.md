# Resonance | private beta review

## What to demonstrate

**Design a voice by talking to it.** Start with Kit, request a slower delivery and watch the control move. Compare the same line before and after. Ask to replicate your own voice, confirm, read the prompt and hear words you never recorded. Freeze a version and save it. Use a different sentence from another app through the local API. The last step shows why a reusable voice matters.

The first audience is a developer or creator auditioning a speaker for an app. For an assistant, listen for how it reads times and names, how it responds to a correction and whether it still sounds good through a phone filter. Export a rendered WAV for any editor, a reference ZIP for another Resonance installation, or call the local speech service by saved ID. A ZIP contains source speech. It is neither a model checkpoint nor a universal provider format.

## Where the work sits

| Project | Overlap and boundary |
|---|---|
| [Voicebox](https://github.com/jamiepine/voicebox) | Closest comparison. Local voice cloning, design, multiple engines, effects and agent integration already exist. Engine count is a poor launch claim. |
| [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) | Supplies the core speech synthesis, voice design and reference conditioning. Resonance implements the surrounding interaction, screening, comparison and persistence. |
| [ElevenLabs Voice Remixing](https://elevenlabs.io/docs/overview/capabilities/voice-remixing) | Editing a voice through language already exists. Show visible reversible controls, local processing and the same spoken test line. |
| [NVIDIA PersonaPlex](https://github.com/NVIDIA/personaplex) | Full-duplex speech-to-speech with a voice prompt. Resonance processes conversational turns, with interruptible playback. |
| [Seed-VC](https://github.com/Plachtaa/seed-vc) | Converts incoming speech or singing. Resonance generates a reply with new words from a short example. |

This is a comparison of published capabilities, not a head-to-head audio benchmark or proof of exclusivity. The distinctive bet is that people will make better decisions by *conversing, directing, comparing and saving* in one place. Test that with first-time users before claiming it is easier.

## What happens to a turn

1. The browser captures microphone audio. Silero detects speech and Whisper transcribes it. Supported voice directions change actual controls. For ordinary chat Ollama writes the reply. Local models must be installed and selected.
2. An explicit self-reference request opens a consent step. A fresh read-aloud line includes two random words. The recognizer checks affirmative wording and the words. The server rejects unusable levels, clipping and insufficient activity. WeSpeaker compares follow-up clips to the first embedding with a cosine threshold of 0.40. This is a heuristic. It cannot identify the speaker, establish rights or resist a determined replay.
3. Studio concatenates accepted speech with brief gaps, resamples to 24 kHz and supplies audio and text to [Qwen3-TTS Base on MLX](https://huggingface.co/mlx-community/Qwen3-TTS-12Hz-0.6B-Base-4bit). New context can change the result on the next turn. No training runs. Freeze keeps the reference fixed, though synthesis can still vary. Effects and ambience are separate.
4. The temporary reference is held in process memory while active. Stop, switching away and end clear the reference and model prompt cache. A five-minute inactivity timeout covers abandoned sessions. Browser close is best effort. Clearing application state is not secure memory erasure. Saved profiles, exports, ordinary Studio recordings and temporary session files have separate lifetimes. Keep Studio on loopback and use one tab.

## Evidence on one Apple Silicon Mac

Isolated Firefox with synthetic macOS speech fed through the microphone path proceeded from Talk through consent, first synthesis at 4.8 seconds of reference, extension to 7.7 seconds, freeze, transcript review, local save and spoken stop. Stop returned to the initial speaker and cleared the server reference. These numbers measure sample duration, **not latency**. Chromium import checks covered declined permission, MP3 drop, transcription, explicit save and denied microphone fallback. No microphone recording from a person was used in these checks.

A separate speaker test accepted Samantha, rejected Daniel and accepted Samantha again. A generated held-out line scored 0.797 against Samantha and 0.154 against Daniel. The same embedding family screened and scored the samples, so this is a sanity check only.

Exploratory synthesis with cumulative synthetic clips and two seeds per length yielded the following speaker cosine scores. Higher means closer under this measure. These are not percentages or human ratings.

| Voice | Short | Medium | Long |
|---|---|---|---|
| Samantha | 2.82 s · .747 / .781 | 5.05 s · .711 / .749 | 8.02 s · .767 / .794 |
| Daniel | 2.93 s · .730 / .749 | 5.36 s · .781 / .796 | 8.53 s · .811 / .773 |

The middle Samantha sample scored lower twice. Avoid “gets better every second.” A worthwhile next experiment is a blind comparison of the first and latest references using identical unseen lines, then letting the user restore the preferred one.

## Public release gates

- Repeat the README on a clean Apple Silicon Mac without developer caches. Measure cold startup, peak memory and warm end-of-speech to audible reply at median and 95th percentile. Check permission denial, interrupted downloads, sleep and restart.
- Use consenting human testers across accents, microphones and noisy rooms. Test overlapping speakers, replay, ASR errors, false rejections and unwanted capture. Verify that a failed challenge never writes a profile and that a bystander cannot silently replace the reference. Treat the current checks as friction only.
- Ask first-time users to create a speaker, hear the change, save and use the voice in another app without coaching. Track task completion, time and whether they understand what a pack contains.
- Review code, model terms and third-party audio separately. The MIT license covers project code. Confirm provenance and redistribution permissions for all 26 synthetic references and seven ambience beds, including [asset notes](resonance/ambience/README.md). Confirm the [VoiceDesign weights](https://huggingface.co/mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-4bit) and each downloaded dependency against the release manifest. Pin model revisions before promising reproducibility.
- Repeat the secret and personal-audio review on the final combined history, check packaged assets, add a reporting contact and test upgrade paths. Keep the repository private until reviewed. No public release or independent safety assessment is implied.
