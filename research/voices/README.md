# Which take would you keep?

This is a pilot of a screening rule for English voice design on Apple Silicon. A text prompt produces five synthetic performances. The question is whether listeners prefer a screened take to a randomly selected alternative that also said all the words.

## Source and method

The human reference is [LibriTTS-R, OpenSLR 141](https://www.openslr.org/141/), Yuma Koizumi et al., *LibriTTS-R: A Restored Multi-Speaker Text-to-Speech Corpus* (2023), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We streamed the clean development split and calculated acoustic statistics on four 5–12 second clips from each of 24 readers. The subset was fixed during the download. See ids.txt for exact utterance IDs. Only measurements and IDs are included here. No human audio went into reference prompts, model training or distribution.

We used 20 text directions and five seed and temperature combinations per direction on Qwen3-TTS VoiceDesign 1.7B. All candidates read the same passage. Whisper small.en matched 96 of 100 normalized transcripts. These 96 gave the following medians.

| Measure | Human | Generated |
|---|---:|---:|
| Approximate fundamental frequency, Hz | 156.1 | 170.2 |
| 10th to 90th percentile pitch span, semitones | 7.73 | 8.25 |
| Quiet frames, percent | 13.15 | 29.10 |
| Active level spread, dB | 19.15 | 18.40 |
| High-pass to broadband RMS, dB | −16.88 | −17.12 |

A 50 ms analysis window advances in 20 ms steps. Voicing uses normalized autocorrelation peaks. Pitch estimates can jump an octave. Frames below 4% of the 95th percentile RMS are quiet. Level spread is the difference between active 90th and 10th percentiles. Brightness uses a 3 kHz high-pass filter. These statistics depend on microphones, material and restoration.

The rule sums normalized distances outside human 5th–95th percentile ranges for span, level spread and brightness, then adds 20 times clipped fraction and 0.025 per second away from nine seconds for this passage. These weights are heuristics. Absolute pitch and silence fraction are excluded to avoid selecting for a particular register or punctuation pattern. The comparison uses different text, speakers and recording conditions. Audiobook pacing may differ from conversation.

For each direction the lowest penalty take was rendered on two unseen sentences using Qwen3-TTS Base 0.6B. All 40 normalized transcripts matched. checks.json includes WeSpeaker cosine similarities, which describe identity consistency only. selection.json maps each new preset to its take. No listener ratings have been collected.

## Controls

Reference equalization applied a two-tap filter at three settings with RMS matching and peak protection. Across the 20 references, median high-frequency ratios at warm, neutral and bright settings were −19.51, −17.48 and −15.07 dB. Median pitch was 186.9 Hz at each setting. In a five-voice test on one new sentence per setting, bright exceeded warm in 5/5 comparisons. Three had neutral between them. See shelf.json and transfer.json. New speech can vary with sampling.

## Listening study

trial.py pairs the lowest penalty take with one randomly selected transcript-matched alternative from each direction. The page shuffles pairs and side assignment. It uses level-adjusted previews, permits ties and saves JSON only on request. Keep all votes from a participant together. Report ties and compare decisive preferences against chance. The same person rating 20 pairs is one listener. Collect independent ratings on new prompts before generalizing. Automated button tests are excluded.

## Repeat locally

From the checkout in an activated Resonance environment with models installed, choose an empty temporary output directory. The source archive streams about 1.36 GB through the pipe. The commands below do not modify bundled voices.

```sh
export PYTHONPATH="$PWD"
D=$(mktemp -d)
R=research/voices
cp "$R/ids.txt" "$D/"
curl -fsSL https://www.openslr.org/resources/141/dev_clean.tar.gz | python "$R/sample.py" "$D/human"
python "$R/generate.py" models "$D/batch"
python "$R/screen.py" models "$D"
python "$R/rank.py" "$D"
python "$R/validate.py" models "$D"
python "$R/transfer.py" models "$D"
python "$R/promote.py" "$D" "$D/selected"
python "$R/trial.py" "$D" "$D/Listening.html"
```

Results can vary by hardware and dependencies. Before copying a new set to Studio, compare the new measured ranges against resonance/ranges.json. Delete temporary audio after review.
