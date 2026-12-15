# Resonance

A Mac voice studio for people who want to hear how a synthetic voice performs. Put listening first. Name actions in ordinary words. Keep model diagnostics in Compare Voices.

## Layout and controls

- Use system type throughout. Titles use semibold, tight tracking and a maximum of 44 px at the default text size. Body text is 15 px, text entry 16 px and metadata 13–14 px.
- Use white for the workspace, #1d1d1f for labels, #63636b for metadata, #f5f5f7 for grouped fields, #0071e3 for primary actions and #007aff for playback. Reserve #d92c28 for recording. Voice glyph colors differentiate library entries and never communicate a required state alone.
- Keep saved voices, recording and session controls in the sidebar. At 800 px and below, the sidebar opens from a button, accepts Escape and leaves the full player width available.
- Center the voice name, player and playback controls. Put the phrase test before voice generation. Use the toolbar for Live. Keep the layout flat. Do not use display serifs, promotional headings, dashboard tiles or colored page backgrounds.
- Kit is a useful example. Use real waveform peaks grouped to the available width. The track is keyboard seekable. Show elapsed and remaining time. The blue playhead and pause icon indicate playback. Spectrum is optional. The saved voice icon uses eight loudness measurements.
- Use rounded system controls and subtle hairline separators. Use a reduced-motion fade for transport icons. Keep focus visible for keyboard navigation. Check desktop, 390 px and 320 px widths, keyboard seek, sidebar, recording, new voices, long names and live turns.

## References and implementation

The sidebar, timeline and transport follow the listening workflow of Voice Memos on Mac. The app uses original SVG controls, browser system fonts and measured voice data. The surface and canvas live in resonance/studio.html. The local routes live in resonance/studio.py and signal analysis in resonance/design.py.
