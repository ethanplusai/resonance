# Resonance Studio guide

[Back to Resonance](README.md)

Design a voice by talking to it. Start with a synthetic speaker, direct the next take out loud, then keep a reusable voice and room setup on your Mac.

English studio for Apple Silicon and Windows x64 (experimental), using Python 3.12. [Windows setup and limitations](README.md#windows-11-x64--experimental). The shell examples below target macOS. Models run locally through MLX or PyTorch, Whisper and Ollama. No Resonance account or telemetry. [Review the evidence and release limits](RELEASE_REVIEW.md).

## Start Studio from this checkout on Mac

Install [uv](https://docs.astral.sh/uv/) and open [Ollama](https://ollama.com/) for conversation. Allow roughly 10 GB for the environment, models and chat model, plus room for caches. Initial installation requires internet access. Run from the repository root.

```sh
R="$HOME/Library/Application Support/Resonance"
mkdir -p "$R"
uv venv --python 3.12 "$R/.venv"
uv pip install --python "$R/.venv/bin/python" .
(cd "$R" && .venv/bin/resonance-models && .venv/bin/resonance-models --fast-only)
ollama pull qwen3:1.7b
zsh "./Open Resonance.command"
```

For subsequent launches run just the last line. Wear headphones. Select a library voice and choose **Edit by voice**. Allow microphone access or type. Try “slow down”, then listen again. Use **Save & use** to keep a setup and see export options.

### Try your own voice during a conversation

1. Say **“Replicate my voice”** or select the matching button. Nothing from before activation becomes the reference. Confirm it is your voice and read the fresh sentence in one go. Speak alone for at least three seconds.
2. Listen to a new sentence. Watch the seconds of accepted speech increase as you talk. Studio screens additional turns for audio quality and similarity to the first speaker. It locks near ten seconds with a twelve-second cap. More audio can change pronunciation or make a voice worse. **Freeze reference** when you like the result.
3. **Save my voice…** freezes the sample for review. **Save on Mac** writes the accepted speech including the consent sentence, transcript and profile to the unencrypted local voices folder beside models. Effects are separate. A voice ZIP contains actual audio. Share only with explicit permission.
4. Say **“Stop replicating my voice”** or use **Stop & forget** to return to the original voice. This clears the temporary reference. It leaves saved voices, exports and any downloaded replies in place. End the conversation to release the microphone. Quit Studio when finished.

This uses a short audio example for synthesis of new words. No weights are trained. It cannot verify ownership, prevent replay or guarantee a match. Use only your own voice in this mode. For another consenting speaker, use Import with permission covering synthesis and the intended use. Disclose synthetic speech.

## Make an original voice

Choose **New Voice → Design** in Studio. Describe the register, texture, accent, speaking pace and attitude of an imagined speaker. For example, try “a slightly raspy low tenor who sounds amused and speaks in short, quick bursts.” Give the model a direction you can recognize by ear. Descriptions are guidance and may not be followed precisely.

**Generate Voices** makes three attempts using Qwen VoiceDesign on one fixed script. Whisper screens for missing or changed words. Fewer than three previews may qualify. The plot on each sleeve shows energy over time within frequency bands. The Hz value estimates median pitch, which can be off by an octave. Use Read line to test your own words or Talk live to try a conversation. Both use the local 0.6B base model conditioned on the synthetic preview, so delivery may change.

Name a take and save it to keep a copy of the generated reference, text, description and seed in the voices folder beside models. Start over and normal shutdown clear temporary takes, leaving explicitly saved designs in place. Keep the voices folder private. The searchable library includes 26 synthetic Qwen VoiceDesign presets. The bundled examples were generated from text prompts. Record a voice still supports testing both base models.

## Add a voice

**New Voice** offers Design, Blend, Record and Import. Record 3–20 seconds or drop a browser-decodable audio file of that length on Import (up to 16 MB, including WAV or MP3), review its transcript, confirm permission, then name and save it. ZIP import opens a draft you can audition first. Only use recordings and packs you have permission to synthesize and share. An exported pack includes the actual reference audio. Saved voices are local files without encryption by the app.

For designed voices, turn on **Screen six takes** to hear up to three finalists. The screen considers transcript matches, clipping, pace for the fixed passage, pitch variation, dynamics and high-frequency energy. **Listen blind** shuffles candidates and hides their names until you choose one. **Reference tone** creates a warmer or brighter copy. Audition a fresh sentence before saving because the effect on new speech can vary.

The [listening experiment](research/voices/README.md) covers 100 generated takes, 96 human comparison clips from [LibriTTS-R](https://www.openslr.org/141/) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), the ranking method and the limits of automated screening.

### Compare a recording against new speech

Record a single speaker for 8–12 seconds in a quiet place. Watch the microphone guidance, then listen back and correct the transcript. The activity estimate counts short windows above a level threshold. Noise can count as activity. Live replication also trims silence before checking for three seconds of speech in the first turn. It still requires the spoken consent line.

**Compare new speech automatically after saving** keeps the reference and runs a fresh phrase. Uncheck it to save without waiting. The main waveform initially plays the source. To generate new words, type a phrase of at least three words and press **Speak** with **Auto match** checked. Short phrases get one take. Auto match uses standard delivery. Use single takes for conversational or measured delivery.

Studio runs Qwen3-TTS Base 0.6B and 1.7B in sequence when both are installed. With just 0.6B it tries two sampling settings. Whisper checks the words. Among the takes with the fewest word edits, Studio picks the closest speaker embedding by cosine similarity to the recording. If one take fails, the other can still play. This checks one phrase at a time. A high score cannot establish identity, permission or naturalness.

- **Play all** plays the reference and available takes. **Hide picks** hides the model names and selection. Listen to the vowels and timing before revealing the pick.
- **Use take** puts a different performance in the mixer. Adjust pitch and pace to hear it change. **Recreate original words** generates a new reading of the reference transcript.
- **Save a copy** keeps the reference, selected model setting and portable mix under a new name. The original stays intact. Future lines use the saved preference, with a fallback to 0.6B if the larger model is unavailable. A preference can sound different on new text. Live conversation uses one selected model per turn.
- To compare an original synthetic voice, start with **Design** or **Blend**, then enable **Auto match** on the draft. The comparison target is the draft's synthesized reference.

## Blend and audition

Select a voice, open **Blend**, choose three distinct library entries and adjust their relative weights. **Make Blend** creates one candidate. **Try three variations** explores the requested balance and two nearby settings. Save a favorite, then select it as an input to the next round. **Test Voice** reads three new lines, compares normalized words with Whisper and times rendering. Listen for accent, pacing and identity yourself. The test cannot grade those qualities.

The 0.6B Qwen base model extracts three speaker vectors. Resonance interpolates them before synthesis on an isolated model instance, using the audio-only path of mlx-audio 0.6.11. The percentages describe vector weights. Perceived similarity can be nonlinear. A failed script check gets one retry. The resulting reference anchors future reads. Adjusting the text description separately generates a fresh speaker.

## Use your voices elsewhere

Open **Save & use** under the phrase. A **voice ZIP** lets another Resonance installation generate new speech from the reference. **Download mix** saves the current performance with effects. **Reference WAV** contains the original recording.

For an app that accepts audio prompts, open **Use in another speech app** and create a clean sample. Listen to the five generated sentences, check the transcript and download the WAV and text separately. Pitch and pace carry over. The room and microphone effects are left out. Confirm permission and the destination's terms before transferring anything. Resonance makes no upload and another provider may reproduce the voice differently.

After the setup below, run these commands beside the models directory or pass `--models /path/to/models` before the command. Only conversation uses Ollama.

```sh
resonance-voice list
resonance-voice say June "Your table is ready." -o table.wav
resonance-voice export Kit Kit.zip
resonance-voice say Kit.zip "Welcome back."
resonance-voice import Kit.zip "My copy"
echo 'The next train leaves in ten minutes.' | resonance-voice say default
```

**Use for Reader** selects the local default. IDs disambiguate duplicate names. **Download mix** downloads a rendered WAV. **Reference WAV** downloads the source. **Download voice ZIP** saves a ZIP containing the mono 24 kHz WAV, transcript, design metadata and checksums. Only share authorized packs. Names, prompts and blend provenance may be included. Checksums detect corruption and do not authenticate the creator. Import creates a new local ID and keeps the reference, prompt and seed. It does not install the parents. External services have their own permissions, clip lengths and quality requirements. A pack contains no weights or provider credentials.

### Mac selection reader

For the Mac launcher, place a Python 3.12 environment at `~/Library/Application Support/Resonance/.venv` with the project dependencies installed and the models at `~/Library/Application Support/Resonance/models`. Run `mac/reader.sh` from the checkout with Apple's Swift tools installed. Open Resonance Reader in ~/Applications once. Select up to 1,500 characters in an app supporting text Services and choose **Services → Speak with Resonance**. The reader starts a local process per selection. Model loading can take several seconds. Long text is rendered in sections and played after synthesis. The reader quits after idle time. This registers a Service, separate from the system voice picker. Move the app out of Applications to uninstall. Rebuild it for Python source changes.

## Place a voice in a room

Select a voice and press **Play mix**. The reference loops immediately, even before you synthesize a phrase. Choose a room and adjust Background while the voice plays. Switch **Dry voice** on and off to hear the difference at the same point in the line. Press **Stop** or Escape to finish.

Choose an example or type your own text and press **Speak** for a new take. **Play mix** now loops that phrase. Microphone, distance, background and room changes reuse the take. Changing delivery requires a fresh synthesis. **Download mix** saves one WAV with the chosen effects. The live preview runs in Web Audio and the WAV uses offline rendering, so peak levels, tails and loop boundaries can differ. The reference WAV stays dry. The Studio ZIP stores the mix as settings alongside the dry audio.

- **Environment** offers silence and seven [CC0 field recordings](resonance/ambience/README.md). **Listen to room** plays one background cycle by itself. Background adjusts room tone independently of reverb. Variation crossfades differently phased copies of the recording. It eventually repeats.
- **Delivery** changes synthesis, so it requires a new take. Standard renders sentence by sentence. Conversational renders up to 180 characters in one pass with increased sampling variation. Measured uses lower variation and longer gaps. Live streams sentence by sentence with adjustable timing and pitch.
- **Microphone** approximates frequency responses. Distance changes level and spectral balance. Room size changes simulated reflection timing and decay. Raise Reflections above zero to hear it. The optional voice lift uses the background slider to increase gain and brightness. It cannot infer or change the speaker's physical effort.
- **Talk** plays continuous background audio between turns. Use headphones so the microphone doesn't pick it up. You can mute it independently. For live room effects, start Talk from a designed or saved voice. The temporary microphone model comparison path stays dry.

### Capture a room or clean up speech

**Record ambience** captures 5–30 seconds on your Mac. Avoid private conversation. You can also import a WAV. Review the unfiltered sound, then name and save it. **Measure decay** separately records four seconds. Clap once after the first second and let the sound fade. Studio estimates the decay from the first part of the tail and sets room size. This approximation can be wrong with microphone processing, repeated peaks or noisy rooms. The clap stays in memory.

For a speech recording or imported voice WAV use **Separate speech from noise**. Compare the original with **Clean voice** and **Removed sound**. Enable the cleaned voice explicitly before saving or comparing. Listen for distorted syllables. [DPDFNet2](https://github.com/ceva-ip/DPDFNet) suppresses background noise and may retain other speakers or remove some of the intended speaker. The residual can still contain speech. Record ambience separately. Existing installations can run `resonance-models` to fetch the checksum-pinned denoiser (about 10 MB) alongside the other weights. No downloads happen during inference.

### Edit the voice in conversation

Choose **Edit by voice**. Type a short audition line and press **Play**. Describe a change by voice or text. Try “A little less raspy”, “Like a late night radio host but keep the pitch the same”, “That’s too much” or “Undo that”. Select a slider and say “Turn this up”. Watch the highlighted controls and listen to the same words. Studio reuses the dry take when possible. Changing the speaker, delivery or line can require a new recording.

The editor uses local Whisper Small. Direct requests use mixer controls. For indirect descriptions the selected local Qwen model can suggest a preset using the current settings and up to three recent edit requests. The preset can move several controls. It can approximate a sound and may misinterpret feedback. It cannot remove every vocal texture or invent new controls. Check **What I heard & changed** and use **Undo** if needed.

Choose **Conversation** to try the voice in a role without spoken mixer commands. Switching modes keeps the mix and clears the previous turn context and undo. Return to **Edit voice** to make another adjustment.

Say “Switch to a man's voice, raise the pitch and slow down” to change the reference and mix in the same turn. The Male, Female and Neutral shortcuts choose from labeled synthetic presets. The list also lets you select a particular voice. “Next voice” cycles through alternatives. Speaker changes synthesize the previous line again with the new reference. A switch can take longer than a pitch edit. Save on Mac to keep the combination.

The actual mixer controls move as the changes are applied. Reduced motion skips the animation. **What I heard & changed** displays up to 12 recent inputs and their actions in this tab. Leaving the conversation clears this activity list. Fast and Full use the same speaker controls. Full uses the larger chat model and Whisper Small.

When possible, direction replays your last reply with the new settings applied to the original take. The first edit or a delivery change can require fresh synthesis. Undo reverses the last spoken edit. A manual adjustment clears it. Only the controls change. Saving and downloading require a click.

### Save a setup

- **Save & use → Save on Mac** stores a named voice and mix. Reopen it under **Saved mixes** in the sidebar. **Show in Finder** reveals the settings file. The default Mac launcher keeps mixes in `~/Library/Application Support/Resonance/scenes`, personal voices in `voices` and custom rooms in `environments` alongside it. These files are local and unencrypted.
- **Download reply WAV** saves one spoken clip. Drag the downloaded file into an audio or video editor. Pitch and pace come from the take. Room and tone come from the current controls.
- **Download voice ZIP** includes source audio, transcript and mixer settings. Choose **New Voice → Import** on another Resonance installation. Custom room audio stays on the original Mac and imports use a silent studio in its place. This file cannot install a system voice in macOS.
- **Developers** shows Terminal and local API examples for a saved mix. **Settings JSON** includes local IDs. A client can use the saved ID in the `scene` field. Reset clears temporary captures and leaves saved files in place.

```sh
resonance-voice say June "I thought you were on your way." --settings June.json -o example.wav
```

After saving, **Use in another app** provides commands with your setup ID. Any Mac program that writes plain text to standard output can pipe it to the speech command. For example, replace SETUP_ID below with the displayed ID and run from beside the models directory.

```sh
echo "Testing the selected room." | resonance-voice say --scene SETUP_ID -o example.wav
```

For the Mac launcher, the commands shown in Studio assume the default virtual environment and model paths. The command line loads the model for each invocation. For repeated requests, start the authenticated server below and pass a saved setup as `{"scene":"SETUP_ID","input":"Hello"}` without a voice or settings override. A setup works on the Mac where you saved it. **Use for Reader** still selects just the voice.

An authenticated client can pass inline controls to the speech endpoint below.

```json
{
  "voice": "June",
  "input": "Are you still there?",
  "settings": {
    "environment": "office",
    "performance": "conversation",
    "mic": "warm",
    "level": 32,
    "size": 40,
    "distance": 10,
    "reverb": 22,
    "variation": 45,
    "pace": 50,
    "pitch": 50,
    "pause": 50,
    "color": 50,
    "adapt": false
  }
}
```

Use 0–100 for numeric settings. Pace, pitch, pause and warm-to-bright color default to 50. Environments are `studio`, `home`, `kitchen`, `office`, `car`, `construction`, `outdoors`, `cafe` or a saved recording ID. Microphones are `clean`, `warm`, `laptop` and `phone`. Performance accepts `standard`, `conversation` and `measured`. A saved setup request looks like `{"scene":"<16-character ID>","input":"Hello."}`. Each HTTP request renders a self-contained WAV. Continuous ambience is a Studio Live feature. Identify synthetic voices clearly in applications that use them.

See [the listening study and engineering checks](research/environments/README.md) for measured limitations.


## Loopback speech endpoint

```sh
export RESONANCE_TOKEN="$(openssl rand -hex 32)"
resonance-voice serve
```

Give the client the same token privately. Use the following request from a client with that environment variable.

```sh
curl --fail http://127.0.0.1:8765/v1/audio/speech \
  -H "Authorization: Bearer $RESONANCE_TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"model":"resonance","voice":"default","input":"See you soon.","response_format":"wav"}' \
  -o message.wav
```

This endpoint accepts local app requests, serializes inference and returns complete WAV files. It rejects browser origins. Keep it on loopback. Stop with Control-C. Use short English passages. Check numbers, punctuation and abbreviations by ear before relying on the result.


## Use the local studio

After the model setup below, open Ollama with Qwen3 1.7B or 8B installed locally. Run `resonance-studio` from the directory containing models. It opens a browser tab on the loopback interface. With another locally installed, non-thinking-capable or thinking-disabled Ollama chat model, pass its exact tag with `--brain`. The chat model handles the words, Whisper recognizes your speech and Qwen3-TTS generates the voice.

1. Grant microphone access to the loopback page. Read the sample for 8–15 seconds, stop, then correct the transcript if necessary.
2. Test the installed Qwen3-TTS sizes. Windows defaults to 0.6B. Each speaks two lines at each of two temperatures. Listen first, reveal the measurements if useful and choose a voice. Estimated onset covers warmed synthesis only.
3. Select **Edit by voice** and then **Conversation** for a designed voice or choose a recorded take. The local chat model, recognizer and speech decoder warm up before the test. Studio requests microphone access immediately. If access is denied, type a message or retry with **Start conversation**. Use headphones. Enable **Speak to interrupt** to cut in during a reply or switch it off and use **Interrupt**. End the conversation to release the microphone. Set `RESONANCE_ASR=cpu` to bypass the experimental Metal transcription backend.
4. Use Quit studio or Control-C in Terminal. Closing the tab alone leaves the process running. The session directory contains the audio, transcript and generated samples until reset or normal shutdown. A crash may leave temporary files. Microphone samples are temporary unless you explicitly save a voice. Saved profiles persist after reset and shutdown. Use only your own speech or a consenting speaker.

Only one tab at a time is supported. Keep Ollama local and avoid cloud model tags. The server checks the browser origin and session token. Do not expose it through a proxy. Test with headphones in a quiet room.

### Test a voice in conversation

Choose casual chat, sales, customer support, personal assistant, podcast host or a custom character. This is a local role-play with no connected tools. Switching scenarios starts fresh. The character and transcript are not saved in voice setups.

When testing a library voice or draft, edit the room, microphone and tone while a reply plays. **Dry voice** bypasses those effects and ambience. Pitch (±2 semitones), pace (approximately 83–117%), delivery and sentence gaps apply to the next reply. Pitch processing also shifts vocal resonances. Extreme edits can sound artificial. Sentence gaps are added between separately generated sentences. Studio phrase rendering in conversational mode uses one pass and can include its own pauses. Select **Save & use** to return to the editor with your changes. Name any unsaved voice first, then save a setup for reuse. Temporary blind model comparisons use their original settings.

Live mode uses the Silero detector bundled with faster-whisper to distinguish speech from room noise. During a pause, Studio sends the utterance so far to local Whisper. Continuing to talk discards that provisional transcript. Quick, natural and long pauses wait at least 180, 550 or 1,050 ms after detected speech. Choose **Send now** to finish a turn manually. Headphones help avoid false interruptions. The timing readout estimates the interval from the last detected speech or text submission to the first scheduled voice sample above a quiet threshold. It includes browser scheduling and excludes hardware output latency. Expand it for a breakdown.

For quicker replies, run `ollama pull qwen3:1.7b` and then `resonance-models --fast-only` beside your existing models directory. Together these add about 1.5 GB. Studio prefers the smaller chat model when installed. Fast uses Whisper Tiny if present, otherwise Small. Full uses Qwen3 8B and Whisper Small. Try Full if short words or details get missed. Recording a voice still uses Small. When both chat models are installed, end the conversation to switch between them. Use **Replay reply** to listen to the same take while adjusting the mix.

Conversation shows only your most recent input. During a reply the meter follows the voice audio before room effects. Studio adds quiet to a temporary copy of short-ended voice references to reduce the gap before speech. At the default pause setting it generates a whole reply in one take. Measured delivery or a custom pause setting uses separate sentences for exact control of the inserted pause. Saved voices and exported recordings are unchanged.

## Try the calibration CLI separately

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
