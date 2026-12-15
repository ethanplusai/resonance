<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/media/resonance-dark.svg">
    <img src="docs/media/resonance.svg" alt="Resonance" width="326">
  </picture>
</p>

<p align="center"><strong>Design a voice by talking to it.</strong></p>
<p align="center">An open-source voice studio for Apple Silicon. Create a speaker, direct a performance out loud and use the result in your own apps. Speech runs on your Mac.</p>

<p align="center">
  <a href="#install">Install</a> · <a href="#hear-the-difference">Listen</a> · <a href="GUIDE.md">Studio guide</a> · <a href="GUIDE.md#loopback-speech-endpoint">Local API</a> · <a href="RELEASE_REVIEW.md">Test results</a>
</p>

![The Studio playing June’s synthetic reference. The blue playhead follows the waveform across the screen.](docs/media/studio.gif)

## Hear the difference

> We took the long way home. There was a little shop on the corner, still playing records at midnight. Do you remember that place?

One performance by **June**, one of 26 synthetic voices included with Studio. Listen to what changes when you move her voice into a different room. Each link opens an 8.7-second MP3.

**[Studio · dry](https://raw.githubusercontent.com/ethanplusai/resonance/main/docs/media/june-studio.mp3)** &nbsp; / &nbsp; **[Coffee shop · warm mic](https://raw.githubusercontent.com/ethanplusai/resonance/main/docs/media/june-cafe.mp3)** &nbsp; / &nbsp; **[Office · phone mic](https://raw.githubusercontent.com/ethanplusai/resonance/main/docs/media/june-phone.mp3)**

## Direct the next take

Choose **Talk with June**, put on headphones and try these in order. With **Edit by voice** enabled, you can speak or type.

| Say | Watch and listen for |
| --- | --- |
| “Pitch up and pace down.” | Two controls move. Listen to the timing of the next line. |
| “Put me in a café.” | The room changes while the speaker stays the same. |
| “Undo that.” | The previous mix returns. |
| “Replicate my voice.” | Studio asks you to confirm and read a fresh line before using your speech. |

<p align="center"><img src="docs/media/new.png" alt="New Voice offers Design, Blend, Record and Import" width="49%"> <img src="docs/media/cafe.png" alt="June playing through a warm microphone in a coffee shop with the mixer open" width="49%"></p>

**Start from a description.** Describe a speaker, compare different takes blind and test the favorite on a line the model hasn't seen in the preview. Or blend three library voices and audition a few variations.

**Try your own voice.** Read the consent line, then listen to a new sentence. As you speak, Studio checks additional clips for quality and speaker similarity. Freeze the reference when you like it. More speech can change the match in either direction.

**Take it with you.** Render a WAV, export a reusable Resonance voice ZIP, read selected text on macOS or call the [local speech endpoint](GUIDE.md#loopback-speech-endpoint) from another app.

## Install

**Early release** · Apple Silicon Mac · English · Python 3.12 via [uv](https://docs.astral.sh/uv/) · about 10 GB free plus cache space. Initial downloads need internet access. Conversation also needs [Ollama](https://ollama.com/) running locally.

```sh
mkdir -p ~/Projects
cd ~/Projects
git clone https://github.com/ethanplusai/resonance.git
cd resonance
R="$HOME/Library/Application Support/Resonance"
mkdir -p "$R"
uv venv --python 3.12 "$R/.venv"
uv pip install --python "$R/.venv/bin/python" .
(cd "$R" && .venv/bin/resonance-models && .venv/bin/resonance-models --fast-only)
```

For conversation, open Ollama and run `ollama pull qwen3:1.7b`. You can skip Ollama for voice design and rendering.

```sh
zsh "./Open Resonance.command"
```

Next time, double-click **Open Resonance.command** in the checkout. Use **Quit Studio** when you finish. Closing the tab leaves the local process running.

<details>
<summary><strong>Render a WAV from Terminal</strong></summary>

```sh
cd "$HOME/Library/Application Support/Resonance"
.venv/bin/resonance-voice list
.venv/bin/resonance-voice say June "Your table is ready." -o table.wav
afplay table.wav
```

[Save a setup](GUIDE.md#save-a-setup) to reuse your mix or [connect the Mac selection reader](GUIDE.md#mac-selection-reader).

</details>

## How it works

[Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) generates speech on Apple Silicon through [MLX Audio](https://github.com/Blaizzy/mlx-audio). VoiceDesign creates original speakers from descriptions. The Base model uses reference audio and its transcript to speak new words without training a new model.

In conversation, Silero detects speech, Whisper transcribes it and Ollama writes responses. Studio applies supported voice directions to the mixer. You can interrupt playback. This is turn-based speech with variable latency.

- [How we screened 100 generated takes](research/voices/README.md)
- [How we tested room sound and speech cleanup](research/environments/README.md)
- [What we measured on one Mac and what remains untested](RELEASE_REVIEW.md)

## Privacy and responsible use

Use your own voice or a recording with explicit permission for synthesis and the intended use. Disclose synthetic speech. The read-aloud and speaker checks can make mistakes and cannot prove identity or permission.

Temporary self-reference audio stays in process memory. **Stop & forget** clears the active reference. Saved voices and ZIPs include actual speech and transcripts, stored without app-level encryption. Keep them private. [Storage and session details](GUIDE.md#try-your-own-voice-during-a-conversation).

## Contributing

Start with the [development notes](GUIDE.md#development) and [interface guide](BRAND.md). When reporting a bug, include your Mac chip, macOS version, browser, steps and what you heard. Reproduce it with a bundled voice whenever possible. Keep personal recordings, packs and credentials out of public issues.

[MIT](LICENSE) covers the code. [Room recordings](resonance/ambience/README.md) are CC0. The bundled synthetic references were generated with Qwen VoiceDesign. Downloaded weights and dependencies have [separate terms](GUIDE.md#development).
