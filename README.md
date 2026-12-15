<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/media/resonance-dark.svg">
    <img src="docs/media/resonance.svg" alt="Resonance" width="326">
  </picture>
</p>

<p align="center"><strong>Design a voice by talking to it.</strong></p>
<p align="center">An open-source voice studio for Apple Silicon and Windows (experimental). Create a speaker, direct a performance out loud and use the result in your own apps. Speech runs locally.</p>

<p align="center">
  <a href="#install">Install</a> · <a href="#hear-the-difference">Listen</a> · <a href="GUIDE.md">Studio guide</a> · <a href="GUIDE.md#loopback-speech-endpoint">Local API</a> · <a href="RELEASE_REVIEW.md">Test results</a>
</p>

![The Studio playing June’s synthetic reference. The blue playhead follows the waveform across the screen.](docs/media/studio.gif)

## Hear the difference

> We took the long way home. There was a little shop on the corner, still playing records at midnight. Do you remember that place?

One performance by **June**, one of 26 synthetic voices included with Studio. Listen to what changes when you move her voice into a different room. Each link opens an 8.7-second MP3.

**[Studio · dry](https://raw.githubusercontent.com/ethanplusai/resonance/main/docs/media/june-studio.mp3)** &nbsp; / &nbsp; **[Coffee shop · warm mic](https://raw.githubusercontent.com/ethanplusai/resonance/main/docs/media/june-cafe.mp3)** &nbsp; / &nbsp; **[Office · phone mic](https://raw.githubusercontent.com/ethanplusai/resonance/main/docs/media/june-phone.mp3)**

## Direct the next take

Choose June, put on headphones and select **Edit by voice**. Press **Play** to hear the audition line, then speak or type a change. Switch to **Conversation** to try a role without editing by speech.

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

English · Python 3.12. For conversation, run [Ollama](https://ollama.com/) locally with `ollama pull qwen3:1.7b`.

### Windows 11 x64 · experimental

Install [Python 3.12](https://www.python.org/downloads/windows/) with the Python launcher and [Git](https://git-scm.com/download/win). Start in PowerShell. This setup uses CPU PyTorch. Allow about 8 GB for the base setup plus cache space. No administrator privileges or PowerShell activation scripts are required.

```powershell
git clone https://github.com/ethanplusai/resonance.git
cd resonance
$R = Join-Path $env:LOCALAPPDATA "Resonance"
$env:PYTHONUTF8 = "1"
py -3.12 -m venv "$R\.venv"
$bin = "$R\.venv\Scripts"
& "$bin\python.exe" -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
& "$bin\python.exe" -m pip install .
Push-Location $R
& "$bin\resonance-models.exe"
& "$bin\resonance-voice.exe" say June "Your table is ready." -o table.wav
Invoke-Item .\table.wav
Pop-Location
& ".\Open Resonance.cmd"
```

Double-click **Open Resonance.cmd** next time. Models, voices and mixes stay under `%LOCALAPPDATA%\Resonance`. Run the commands below in that folder for **optional** downloads. VoiceDesign and the larger comparison model add several gigabytes. Ollama is needed only for conversation.

```powershell
cd "$env:LOCALAPPDATA\Resonance"
& ".\.venv\Scripts\resonance-models.exe" --full
& ".\.venv\Scripts\resonance-models.exe" --fast-only
```

Windows uses the original Qwen checkpoints. Do not copy the Mac MLX model folders. Voice ZIPs can be moved between installations. PyTorch returns a complete utterance before playback, so CPU replies can take time. The selection reader is Mac-only. To experiment with an NVIDIA GPU, install matching CUDA builds of torch and torchaudio from [PyTorch](https://pytorch.org/get-started/locally/) in this environment. GPU performance has not been verified.

### Apple Silicon Mac

Install [uv](https://docs.astral.sh/uv/) · about 10 GB free plus cache space. Initial downloads need internet access. Conversation also needs [Ollama](https://ollama.com/) running locally.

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

[Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) generates speech on Apple Silicon through [MLX Audio](https://github.com/Blaizzy/mlx-audio) and on Windows through PyTorch. VoiceDesign creates original speakers from descriptions. The Base model uses reference audio and its transcript to speak new words without training a new model.

In conversation, Silero detects speech, Whisper transcribes it and Ollama writes responses. Studio applies supported voice directions to the mixer. You can interrupt playback. This is turn-based speech with variable latency.

- [How we screened 100 generated takes](research/voices/README.md)
- [How we tested room sound and speech cleanup](research/environments/README.md)
- [What we measured on one Mac and what remains untested](RELEASE_REVIEW.md)

## Privacy and responsible use

Use your own voice or a recording with explicit permission for synthesis and the intended use. Disclose synthetic speech. The read-aloud and speaker checks can make mistakes and cannot prove identity or permission.

Temporary self-reference audio stays in process memory. **Stop & forget** clears the active reference. Saved voices and ZIPs include actual speech and transcripts, stored without app-level encryption. Keep them private. [Storage and session details](GUIDE.md#try-your-own-voice-during-a-conversation).

## Contributing

Start with the [development notes](GUIDE.md#development) and [interface guide](BRAND.md). When reporting a bug, include your processor, OS version, browser, steps and what you heard. Reproduce it with a bundled voice whenever possible. Keep personal recordings, packs and credentials out of public issues.

[MIT](LICENSE) covers the code. [Room recordings](resonance/ambience/README.md) are CC0. The bundled synthetic references were generated with Qwen VoiceDesign. Downloaded weights and dependencies have [separate terms](GUIDE.md#development).
