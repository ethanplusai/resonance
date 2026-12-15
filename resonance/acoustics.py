"""Descriptive speech measures. These are not perceptual quality scores."""

import numpy as np
from scipy.signal import butter, sosfilt


def measures(audio):
    x = np.asarray(audio, dtype=float)
    if x.ndim != 1 or len(x) < 24000 or not np.isfinite(x).all() or x.std() < 0.001:
        raise ValueError("Use at least a second of clear mono speech.")
    frames = np.lib.stride_tricks.sliding_window_view(x, 1200)[::480]
    frames = frames - frames.mean(axis=1, keepdims=True)
    rms = np.sqrt(np.mean(frames**2, axis=1))
    active = rms > max(1e-5, np.percentile(rms, 95) * 0.04)
    db = 20 * np.log10(rms[active] + 1e-9)
    ac = np.fft.irfft(abs(np.fft.rfft(frames[active], 4096)) ** 2)
    ac /= np.maximum(ac[:, 0:1], 1e-10)
    pitch = []
    for row in ac:
        peaks = (
            np.where((row[60:343] > row[59:342]) & (row[60:343] >= row[61:344]))[0] + 60
        )
        if len(peaks) and row[peaks].max() > 0.48:
            pitch.append(24000 / peaks[row[peaks] >= row[peaks].max() * 0.90][0])
    if len(pitch) < 10:
        raise ValueError("Too few voiced frames.")
    f = np.percentile(pitch, [10, 50, 90])
    high = sosfilt(butter(3, 3000, btype="highpass", fs=24000, output="sos"), x)
    return {
        "hz": round(f[1], 1),
        "span": round(12 * np.log2(f[2] / f[0]), 2),
        "quiet": round(100 * (1 - active.mean()), 1),
        "dynamics": round(np.ptp(np.percentile(db, [10, 90])), 2),
        "brightness": round(20 * np.log10(max(1e-8, high.std() / x.std())), 2),
        "seconds": round(len(x) / 24000, 3),
        "clipped": round(float(np.mean(abs(x) > 0.999)), 5),
    }


def bounds(rows):
    return {
        k: np.round(np.percentile([r[k] for r in rows], [5, 50, 95]), 2).tolist()
        for k in ("hz", "span", "quiet", "dynamics", "brightness")
    }


def distance(row, limits):
    # Penalize extremes, avoid rewarding a single median pitch.
    return round(
        sum(
            max(lo - row[k], 0, row[k] - hi) / max(1, hi - lo)
            for k, (lo, _, hi) in limits.items()
            if k not in {"hz", "quiet"}
        ),
        4,
    )


def tone(audio, db):
    """High shelf via pre-emphasis, unity gain at DC and specified gain at Nyquist."""
    if db not in (-4, 0, 4):
        raise ValueError("Select a valid tone.")
    gain = 10 ** (db / 20)
    y = audio + (gain - 1) * 0.5 * np.diff(audio, prepend=audio[0])
    y *= audio.std() / max(1e-9, y.std())
    return y / max(1, np.max(abs(y)) / 0.97)
