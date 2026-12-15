# Room and performance evaluation

These checks exercise one local Apple Silicon installation. Every input voice was synthesized for Resonance. The seven [field recordings](../../resonance/ambience/README.md) are CC0. No microphone data or saved user voices are in the test set.

## Findings

- The first test rendered one conversational line with June, Theo and Cleo and mixed each with all seven rooms at level 36, size 46, reflections 27 and distance 12. All 21 normalized Whisper transcripts matched the requested words. The largest absolute output sample was 0.652 or lower.
- In a separate test, we added field noise at 5 dB SNR to the same three clean synthetic utterances and ran DPDFNet2. Median scale-invariant signal-to-distortion ratio against the known clean signal rose from 5.00 dB to 14.46 dB. All 21 pairs improved. The lowest cleaned score was 10.31 dB. These are additive mixtures. A known clean signal is rarely available for actual room recordings.
- A second pass used three different speakers with one different sentence each. Three dry, 21 moderate and 21 loud renders matched the expected normalized words. This checks intelligibility under one recognizer on a small sample. It does not measure perceived realism, how distracting a sound is, or how well the software works with another human speaking nearby.
- A headless Chromium check with a simulated microphone exercised recording, import, cleanup, saving and reloading a setup, remixing the identical take, continuous ambience during an actual Ollama turn and muting. An authenticated HTTP client received a WAV using a saved setup. Physical microphone, room decay and speaker feedback still require field validation.

## Reproduce

Run in an activated project environment with the models installed. The output directory is temporary. Keep the generated HTML to listen offline.

```sh
export PYTHONPATH="$PWD"
D=$(mktemp -d)
python research/environments/benchmark.py models "$D"
python research/environments/stress.py models "$D"
python research/environments/study.py "$D" "$D/rooms.html"
```

The app uses an approximate room decay control based on the early slope after a single clap. A synthetic decay with a known 0.56 s target is covered by a unit test. The estimate and the modeled impulse response are simplified approximations.

## Listening study

Eight short pairs cover added ambience, level, delivery, microphone response, decay and three noise-removal examples. Room and mic comparisons reuse a single dry vocal. Delivery compares two complete generation modes, so both phrasing and sampling can differ. Listen to each pair before revealing settings. The removed sound is available after revealing cleanup pairs.

The page shuffles sides and records whether each vote preceded the reveal. No ratings are transmitted. Collect saved JSON from consenting listeners, analyze blind votes separately, and keep “neither” and ties visible. The browser smoke test used simulated ties and supplies no preference evidence. Use additional voices and new text with independent listeners before claiming a preference. For agent builders, also test time to first saved setup, errors loading it from an outside client and whether they reuse the setup for real work.
