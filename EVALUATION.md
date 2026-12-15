# Voice reference evaluation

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

In both trials Samantha's medium sample scored lower than the shorter sample. More reference speech does not consistently improve the match. The experiment used two synthetic speakers on one Mac and does not measure human listeners' preferences, noisy rooms, or resistance to replay.
