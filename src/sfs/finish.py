"""Shared finishing step: trim edges, correct length, write 48 kHz 16-bit.

Every method goes through the same code. Silence is never added.
"""
import subprocess

import numpy as np

from .common import OUT_SR, RATIO


def _active_span(active, min_run):
    """First and last frame that belong to min_run active frames in a row, or None."""
    runs = np.convolve(active, np.ones(min_run), "valid") >= min_run
    if not runs.any():
        return None
    return int(np.argmax(runs)), int(len(runs) - 1 - np.argmax(runs[::-1])) + min_run - 1


def speech_bounds(x, sr, core_db=25, reach_s=0.14, margin_s=0.04):
    """First and last sample of speech.

    Clearly audible speech (within core_db of the loudest frame) fixes the position. From
    there the bounds may reach out over quieter sound by at most reach_s, which keeps soft
    consonants but not the breaths, clicks and room noise that can come long before the
    first word. Checked on 180 VCTK clips from 36 speakers against published speech times:
    about 3% keep more than 150 ms of extra sound, against 51% for one adaptive threshold.
    """
    from scipy.signal import butter, sosfiltfilt

    hop, win = int(0.01 * sr), int(0.02 * sr)
    if len(x) < 4 * win:
        return 0, len(x)
    # Rumble below the voice would hide the pauses. Used for detection only.
    y = sosfiltfilt(butter(2, 120, "highpass", fs=sr, output="sos"), x)
    n = 1 + (len(y) - win) // hop
    power = np.concatenate([[0.0], np.cumsum(np.square(y))])
    starts = np.arange(n) * hop
    level = 10 * np.log10(np.maximum(power[starts + win] - power[starts], 0) / win + 1e-12)
    peak = level.max()
    core = _active_span(level > peak - core_db, 3)
    soft = _active_span(level > np.clip(np.percentile(level, 10) + 10, peak - 45, peak - 30), 3)
    if core is None or soft is None:
        return 0, len(x)
    reach, margin = round(reach_s / 0.01), int(margin_s * sr)
    first, last = max(soft[0], core[0] - reach), min(soft[1], core[1] + reach)
    return max(0, first * hop - margin), min(len(x), last * hop + win + margin)


def trim(x, sr):
    a, b = speech_bounds(x, sr)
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


def stretch_to(x, sr, n):
    """Pitch-preserving stretch of x to exactly n samples.

    ffmpeg works in blocks of about 20 ms and can stop short of the exact length. The
    run-out fed in after x lets it finish x completely; the cut at n, where x ends in
    the output, then removes the run-out again. It mirrors x's own tail, so a drift of a
    few ms never leaves digital silence at the end.
    """
    if len(x) == n:
        return x
    y = atempo(np.pad(x, (0, min(len(x) - 1, int(0.3 * sr))), "reflect"), sr, len(x) / n)
    if len(y) < n:
        raise ValueError(f"stretching returned {len(y)} of {n} samples")
    return y[:n]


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
