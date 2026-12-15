"""Small, bounded pitch and timing edits for 24 kHz mono speech."""

import numpy as np


def shape(chunks, cfg):
    """Pitch by resampling, restore duration with waveform-similarity overlap-add.

    Keep fractional positions and overlap across TTS packet boundaries. The
    neutral setting bypasses all buffering. One hop is 20 ms at 24 kHz.
    """
    pitch = 2 ** ((cfg["pitch"] - 50) / 300)
    speed = 1 + (cfg["pace"] - 50) / 300
    if pitch == speed == 1:
        yield from chunks
        return
    hop, search = 480, 180
    fade = np.linspace(0, 1, hop, dtype=np.float32)
    buf = np.empty(0, dtype=np.float32)
    cursor = 0.0
    prev = None
    total = emitted = 0
    pos = 0.0
    last = np.empty(0, dtype=np.float32)
    for chunk in chunks:
        if not len(chunk):
            continue
        total += len(chunk)
        x = np.concatenate([last, chunk])
        indexes = np.arange(pos, len(x) - 1, pitch)
        shifted = np.interp(indexes, np.arange(len(x)), x)
        pos += len(indexes) * pitch - (len(x) - 1)
        last = x[-1:]
        buf = np.concatenate([buf, shifted.astype(np.float32)])
        output = []
        while round(cursor) + search + 2 * hop <= len(buf):
            lo = max(0, round(cursor) - search)
            hi = round(cursor) + search
            if prev is None:
                offset = 0
                output.append(buf[:hop])
            else:
                window = buf[lo : hi + hop]
                score = np.correlate(window, prev)
                energy = np.r_[0, np.cumsum(window * window, dtype=float)]
                score /= np.sqrt(energy[hop:] - energy[:-hop] + 1e-9)
                offset = lo + int(np.argmax(score))
                output.append(prev * (1 - fade) + buf[offset : offset + hop] * fade)
            prev = buf[offset + hop : offset + 2 * hop]
            emitted += hop
            cursor += hop * speed / pitch
        discard = max(0, int(cursor) - search)
        buf = buf[discard:]
        cursor -= discard
        if output:
            yield np.concatenate(output)
    remaining = round(total / speed) - emitted
    if remaining > 0:
        tail = buf[round(cursor) :]
        if not len(tail):
            tail = last
        out = np.interp(
            np.linspace(0, len(tail) - 1, remaining), np.arange(len(tail)), tail
        ).astype(np.float32)
        if prev is not None:
            n = min(hop, remaining)
            out[:n] = prev[:n] * (1 - fade[:n]) + out[:n] * fade[:n]
        yield out
