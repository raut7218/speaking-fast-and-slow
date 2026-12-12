"""Shared finishing step: trim edges, correct length, write 48 kHz 16-bit.

Every method goes through the same code. Silence is never added.
"""
import subprocess

import numpy as np

from .common import OUT_SR, RATIO

MAX_RESAMPLE = 0.003  # largest rate change hidden in the last step, about 5 cents


def speech_bounds(x, sr, drop_db=40.0, margin_s=0.04, min_run=3):
    """First and last sample of speech, by frame energy relative to the loudest frame."""
    hop, win = int(0.01 * sr), int(0.02 * sr)
    if len(x) < win:
        return 0, len(x)
    n = 1 + (len(x) - win) // hop
    power = np.concatenate([[0.0], np.cumsum(np.square(x))])
    starts = np.arange(n) * hop
    rms_db = 10 * np.log10((power[starts + win] - power[starts]) / win + 1e-12)
    active = rms_db > rms_db.max() - drop_db
    # Ignore isolated clicks: require min_run active frames in a row.
    runs = np.convolve(active, np.ones(min_run), "valid") >= min_run
    if not runs.any():
        return 0, len(x)
    first = int(np.argmax(runs))
    last = int(len(runs) - 1 - np.argmax(runs[::-1])) + min_run - 1
    margin = int(margin_s * sr)
    return max(0, starts[first] - margin), min(len(x), starts[last] + win + margin)


def trim(x, sr, **kw):
    a, b = speech_bounds(x, sr, **kw)
    return x[a:b]


def atempo(x, sr, tempo):
    """ffmpeg's WSOLA-style tempo change. tempo < 1 is slower; pitch is kept."""
    steps = []
    while tempo < 0.5:  # one atempo filter goes no lower than 0.5, so chain them
        steps.append(0.5)
        tempo /= 0.5
    chain = ",".join(f"atempo={t:.8f}" for t in [*steps, tempo])
    cmd = ["ffmpeg", "-v", "error", "-f", "f64le", "-ar", str(sr), "-ac", "1", "-i", "pipe:0",
           "-af", chain, "-f", "f64le", "-ar", str(sr), "-ac", "1", "pipe:1"]
    out = subprocess.run(cmd, input=x.astype("<f8").tobytes(), capture_output=True, check=True).stdout
    return np.frombuffer(out, dtype="<f8").copy()


def to_length(x, n):
    """Resample by a tiny factor to exactly n samples."""
    if len(x) == n:
        return x
    change = abs(n / len(x) - 1)
    if change > MAX_RESAMPLE:
        raise ValueError(f"length still off by {change:.2%} after stretching")
    from scipy.interpolate import make_interp_spline

    spline = make_interp_spline(np.arange(len(x)), x, k=3)
    return spline(np.linspace(0, len(x) - 1, n))


def stretch_to(x, sr, n):
    """Pitch-preserving stretch of x to exactly n samples."""
    if abs(n / len(x) - 1) <= MAX_RESAMPLE / 3:
        return to_length(x, n)
    tempo, best = len(x) / n, None
    for _ in range(6):  # atempo's output length is approximate, so refine the request
        y = atempo(x, sr, tempo)
        if best is None or abs(len(y) - n) < abs(len(best) - n):
            best = y
        if abs(len(y) / n - 1) < 5e-4:
            break
        tempo *= len(y) / n
    return to_length(best, n)


def finish(x, sr, n_input_48k):
    """Returns (48 kHz audio of exactly 1.7x the input, info for the report)."""
    import soxr

    target = round(RATIO * n_input_48k)
    raw_ratio = (len(x) / sr) / (n_input_48k / OUT_SR)
    if sr != OUT_SR:
        x = soxr.resample(x, sr, OUT_SR, quality="VHQ")
    x = trim(x, OUT_SR)
    info = {
        "raw_ratio": raw_ratio,
        "trimmed_ratio": len(x) / n_input_48k,
        "stretch": target / len(x),
    }
    return stretch_to(x, OUT_SR, target), info
