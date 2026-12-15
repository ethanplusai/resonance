# Resonance

Help builders hear an original synthetic voice before deciding whether to use it. Describe the speaking performance in ordinary words. Use short verbs, and name the difference between a generated preview, a reading of new text, and a conversation.

## The studio

- Use the existing paper #f4f5ee, ink #101110 and green #c3f78e. Set the editor on paper with ink text. Green marks the generation action. Use ink for the waveform and Live action. Use #d3471e for the playback cursor. Muted copy uses #585e58 and thin rules use #bfc3ba.
- Use Helvetica Neue with Helvetica and Arial fallbacks for controls. Voice names use regular Georgia with a serif fallback. Keep body text at 1rem and avoid small uppercase instructions.
- Lead with the voice name, followed by a full-width seekable audio player above the editor. Let the controls sit on the page. Avoid nested panels. On phones keep the full timeline above stacked controls. Saved voices use three columns.
- For Kit, draw 440 measured amplitude peaks and allow switching to spectral energy over time. Low frequencies sit at the bottom. The line height is scaled for legibility. Eight RMS energy measurements per sample form its library glyph. Frequency and length labels come from the recording. Play advances a thin line. At rest or with reduced motion the entire plot remains legible.
- Give controls a visible focus ring. Keep listening and stopping available by keyboard. Pair progress and errors with text. Keep microphone capture in the separate Record flow.
- Before review, check the no-library state, named recordings, 320px layout, long descriptions, rejected generations, voice persistence, playback, and conversation.

## Sources and implementation

DesignTaste references included Suno’s short creation prompt, ElevenLabs’ direct voice auditions, Radio Garden’s play surface, and Teenage Engineering’s indexed objects. Resonance uses an original frequency plot and system fonts. No reference assets ship with the product. Layout, controls and canvas live in resonance/studio.html. Frequency features and saved synthetic voices live in resonance/design.py. Local routes live in resonance/studio.py.
