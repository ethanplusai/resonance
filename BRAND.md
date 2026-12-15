# Studio interface reference

[Back to Resonance](README.md)

## Listening

![Playback of a voice in Studio](docs/media/studio.gif)

The vertical bars display measured peaks from the current audio. Blue marks elapsed playback. **Spectrum** shows how the energy in different frequency bands changes over time. The pitch estimate describes the reference clip and can be off by an octave.

## Mixing

![The room and microphone controls](docs/media/cafe.png)

**Play mix** repeats the reference or latest take. **Dry voice** bypasses the room and microphone processing. Some changes, including speech timing, take effect on the next generated line. See the [Studio guide](GUIDE.md#place-a-voice-in-a-room) for the individual controls.

## Implementation

The player, mixer, accessible control labels and responsive layout live in [studio.html](resonance/studio.html). The browser uses the system font. Waveform and spectrum measurements come from [design.py](resonance/design.py). The [light](docs/media/resonance.svg) and [dark](docs/media/resonance-dark.svg) wordmarks are SVGs.
