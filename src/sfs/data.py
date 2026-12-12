"""Pick VCTK clips and download only the parts of the corpus that hold them.

VCTK 0.92 is CC-BY-4.0, from https://datashare.ed.ac.uk/handle/10283/3443. That server
refuses Colab, so this reads a Hugging Face copy, which also allows partial downloads.
"""
import io
import random
import re
import time
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from .common import OUT_SR, read_jsonl, save_audio, write_jsonl
from .finish import trim

VCTK = "datasets/sanchit-gandhi/vctk@73ef4ee7d49a6fed4ea1efd65f82b4c95faeb9de/data/*.parquet"
LANG = {"English": "en-gb", "American": "en-us"}
# Incomplete speakers according to the corpus notes (no text, or no second microphone).
SKIP = {"p280", "p315", "p362", "s5"}


def split_speakers(speakers, splits, seed):
    """Disjoint speaker sets, balanced over gender and accent as far as possible."""
    groups = defaultdict(list)
    for spk, info in sorted(speakers.items()):
        groups[(info["gender"], info["lang"])].append(spk)
    rng = random.Random(seed)
    for g in groups.values():
        rng.shuffle(g)
    keys = [("F", "en-us"), ("M", "en-gb"), ("F", "en-gb"), ("M", "en-us")]
    out, turn = {}, 0
    for name, n in splits.items():
        chosen = []
        while len(chosen) < n:
            if not any(groups[k] for k in keys):
                raise ValueError("not enough speakers")
            group = groups[keys[turn % 4]]
            turn += 1
            if group:
                chosen.append(group.pop())
        out[name] = chosen
    return out


class RemoteCorpus:
    """Reads the text columns of every shard once, then audio one block at a time."""

    def __init__(self):
        from huggingface_hub import HfFileSystem

        self.fs = HfFileSystem()
        self.shards = sorted(self.fs.glob(VCTK))
        self.speakers, self.index = {}, defaultdict(dict)
        for shard in range(len(self.shards)):
            for group, rows in self._retry(lambda: self._read_text(shard)):
                for i, r in enumerate(rows):
                    name = r["file"].rsplit("/", 1)[-1]
                    spk = r["speaker_id"]
                    if not name.endswith("_mic2.flac") or spk in SKIP or r["accent"] not in LANG:
                        continue
                    self.speakers[spk] = {"gender": r["gender"], "lang": LANG[r["accent"]]}
                    self.index[spk][name.removesuffix("_mic2.flac")] = (r["text"], (shard, group, i))
        print(f"data: corpus index has {len(self.speakers)} English and American speakers", flush=True)
        self._audio_block = lru_cache(maxsize=12)(self._read_audio)

    def _open(self, shard):
        import pyarrow.parquet as pq

        return pq.ParquetFile(self.fs.open(self.shards[shard], block_size=2**20))

    def _read_text(self, shard):
        f = self._open(shard)
        cols = ["speaker_id", "file", "text", "gender", "accent"]
        return [(g, f.read_row_group(g, columns=cols).to_pylist()) for g in range(f.metadata.num_row_groups)]

    def _read_audio(self, shard, group):
        return self._open(shard).read_row_group(group, columns=["audio"]).column("audio")

    def audio(self, where):
        shard, group, i = where
        return self._retry(lambda: self._audio_block(shard, group)[i].as_py()["bytes"])

    @staticmethod
    def _retry(fn, tries=5):
        for attempt in range(tries):
            try:
                return fn()
            except Exception as err:
                if attempt == tries - 1:
                    raise
                print(f"download retry {attempt + 1}: {type(err).__name__}", flush=True)
                time.sleep(2**attempt)


def build_split(corpus, names, per_speaker, seed, root, cfg):
    import soundfile as sf
    import soxr

    rows = []
    for spk in names:
        rng = random.Random(f"{seed}-{spk}")
        pool = sorted(corpus.index[spk])
        rng.shuffle(pool)
        kept = 0
        for utt in pool:
            if kept == per_speaker:
                break
            # The first 24 sentences are the same for every speaker, so leave them out.
            if int(utt.split("_")[1]) <= 24:
                continue
            text, where = corpus.index[spk][utt]
            text = re.sub(r"\s+", " ", text).strip().strip('"').strip()
            if not cfg["min_words"] <= len(text.split()) <= cfg["max_words"]:
                continue
            x, sr = sf.read(io.BytesIO(corpus.audio(where)), dtype="float64")
            if sr != OUT_SR:
                x = soxr.resample(x, sr, OUT_SR, quality="VHQ")
            x = trim(x, OUT_SR)
            dur = len(x) / OUT_SR
            if not cfg["min_seconds"] <= dur <= cfg["max_seconds"] or np.abs(x).max() < 0.01:
                continue
            wav = Path(root) / "natural" / f"{utt}.wav"
            save_audio(wav, x, OUT_SR)
            rows.append({"id": utt, "speaker": spk, "text": text, "n": len(x), "seconds": round(dur, 4),
                         "wav": f"natural/{utt}.wav", **corpus.speakers[spk]})
            kept += 1
        if kept < per_speaker:
            raise RuntimeError(f"{spk}: only {kept} usable clips")
        print(f"  {spk}: {kept} clips", flush=True)
    # Voice reference: the next clip of the same speaker, never the input itself.
    for spk in names:
        mine = [r for r in rows if r["speaker"] == spk]
        for i, r in enumerate(mine):
            r["reference"] = mine[(i + 1) % len(mine)]["id"]
    return rows


def prepare(cfg, root):
    """Creates <root>/<split>.jsonl. Finished splits are left alone."""
    root = Path(root)
    wanted = cfg["split"]
    manifest = root / f"{wanted}.jsonl"
    if manifest.exists():
        print(f"data: {wanted} already prepared, {len(read_jsonl(manifest))} clips")
        return manifest
    corpus = RemoteCorpus()
    speakers = {s: v for s, v in corpus.speakers.items() if len(corpus.index[s]) >= 60}
    chosen = split_speakers(speakers, {k: v["speakers"] for k, v in cfg["splits"].items()}, cfg["seed"])
    rows = build_split(corpus, chosen[wanted], cfg["splits"][wanted]["clips_per_speaker"],
                       cfg["seed"], root, cfg)
    write_jsonl(manifest, rows)
    print(f"data: {wanted} has {len(rows)} clips from {len(chosen[wanted])} speakers")
    return manifest
