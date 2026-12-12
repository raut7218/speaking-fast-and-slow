"""Pick VCTK clips and download only those out of the 11.7 GB zip."""
import io
import random
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from .common import OUT_SR, read_jsonl, save_audio, write_jsonl
from .finish import trim

# Direct link behind https://datashare.ed.ac.uk/handle/10283/3443, which saves a redirect per read.
VCTK_URL = "https://datashare.ed.ac.uk/server/api/core/bitstreams/535f4286-e54c-4038-838c-a02285e32cb2/content"
LANG = {"English": "en-gb", "American": "en-us"}
# Incomplete speakers according to the corpus notes (no text, or no second microphone).
SKIP = {"p280", "p315", "p362", "s5"}


def parse_speakers(text):
    out = {}
    for line in text.splitlines()[1:]:
        parts = line.split()
        if len(parts) >= 4 and parts[3] in LANG and parts[0] not in SKIP:
            out[parts[0]] = {"gender": parts[2], "lang": LANG[parts[3]]}
    return out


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
    """Random access into the zip, with retries because the server drops connections."""

    def __init__(self, url=VCTK_URL):
        self.url, self.zip = url, None
        self.names = self._retry(lambda z: z.namelist())

    def _retry(self, fn, tries=6):
        from remotezip import RemoteZip

        for attempt in range(tries):
            try:
                if self.zip is None:
                    self.zip = RemoteZip(self.url, timeout=60)
                return fn(self.zip)
            except Exception as err:
                self.zip = None
                if attempt == tries - 1:
                    raise
                print(f"download retry {attempt + 1}: {type(err).__name__}", flush=True)
                time.sleep(2**attempt)

    def read(self, name):
        return self._retry(lambda z: z.read(name))


def build_split(corpus, index, speakers, names, per_speaker, seed, root, cfg):
    import soundfile as sf
    import soxr

    rows = []
    for spk in names:
        rng = random.Random(f"{seed}-{spk}")
        pool = sorted(index[spk])
        rng.shuffle(pool)
        kept = 0
        for utt in pool:
            if kept == per_speaker:
                break
            # The first 24 sentences are the same for every speaker, so leave them out.
            if int(utt.split("_")[1]) <= 24:
                continue
            txt_name, flac_name = index[spk][utt]
            text = re.sub(r"\s+", " ", corpus.read(txt_name).decode("utf-8")).strip().strip('"').strip()
            if not cfg["min_words"] <= len(text.split()) <= cfg["max_words"]:
                continue
            x, sr = sf.read(io.BytesIO(corpus.read(flac_name)), dtype="float64")
            if sr != OUT_SR:
                x = soxr.resample(x, sr, OUT_SR, quality="VHQ")
            x = trim(x, OUT_SR)
            dur = len(x) / OUT_SR
            if not cfg["min_seconds"] <= dur <= cfg["max_seconds"] or np.abs(x).max() < 0.01:
                continue
            wav = Path(root) / "natural" / f"{utt}.wav"
            save_audio(wav, x, OUT_SR)
            rows.append({"id": utt, "speaker": spk, "text": text, "n": len(x), "seconds": round(dur, 4),
                         "wav": f"natural/{utt}.wav", **speakers[spk]})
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
    info_name = next(n for n in corpus.names if n.endswith("speaker-info.txt"))
    speakers = parse_speakers(corpus.read(info_name).decode("utf-8", "replace"))
    texts = {Path(n).stem: n for n in corpus.names if n.endswith(".txt") and "/txt/" in f"/{n}"}
    index = defaultdict(dict)
    for n in corpus.names:
        if n.endswith("_mic2.flac"):
            utt = Path(n).stem.removesuffix("_mic2")
            spk = utt.split("_")[0]
            if utt in texts and spk in speakers:
                index[spk][utt] = (texts[utt], n)
    speakers = {s: v for s, v in speakers.items() if len(index[s]) >= 60}
    chosen = split_speakers(speakers, {k: v["speakers"] for k, v in cfg["splits"].items()}, cfg["seed"])
    rows = build_split(corpus, index, speakers, chosen[wanted], cfg["splits"][wanted]["clips_per_speaker"],
                       cfg["seed"], root, cfg)
    write_jsonl(manifest, rows)
    print(f"data: {wanted} has {len(rows)} clips from {len(chosen[wanted])} speakers")
    return manifest
