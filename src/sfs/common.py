"""Small helpers shared by every stage. Needs only numpy, soundfile and soxr."""
import json
import os
import zlib
from pathlib import Path

import numpy as np

RATIO = 1.7
OUT_SR = 48_000


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def load_audio(path, sr=None):
    """Mono float64 audio, resampled when sr is given."""
    import soundfile as sf
    import soxr

    x, file_sr = sf.read(str(path), dtype="float64", always_2d=True)
    x = x.mean(axis=1)
    if sr and sr != file_sr:
        x, file_sr = soxr.resample(x, file_sr, sr, quality="VHQ"), sr
    return x, file_sr


def save_audio(path, x, sr):
    """16-bit mono WAV, written atomically so a disconnect never leaves half a file."""
    import soundfile as sf

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    peak = np.abs(x).max() if len(x) else 0.0
    if peak > 0.999:
        x = x * (0.999 / peak)
    sf.write(str(tmp), x, sr, subtype="PCM_16", format="WAV")
    os.replace(tmp, path)


def clip_seed(clip_id, base=0):
    """Stable per-clip seed, so a resumed run matches an uninterrupted one."""
    return (zlib.crc32(clip_id.encode()) + base) % (2**31)


def report_error(where, err, first):
    """Full traceback of the first error, unless the data is private: messages can quote a sentence."""
    import traceback

    if first and os.environ.get("SFS_PRIVATE") != "1":
        print(f"--- first error in {where}", flush=True)
        traceback.print_exception(err)


def split_alignment(prompt_tokens, tokens, prompt_frames, frames):
    """Token index for every frame, spread evenly inside prompt and target separately."""
    a = np.arange(prompt_frames) * prompt_tokens // prompt_frames
    b = prompt_tokens + np.arange(frames) * tokens // frames
    return np.concatenate([a, b])


def add_final_punctuation(text):
    text = text.strip()
    return text if text[-1] in ".!?;:,…\"'" else text + "."
