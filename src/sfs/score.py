"""Finish every candidate, choose one per clip, then score it."""
import json
from pathlib import Path

import numpy as np

from .common import OUT_SR, RATIO, load_audio, read_jsonl, report_error, save_audio, write_jsonl
from .finish import finish, speech_bounds
from .metrics import Scorer, edit_distance, naturalness

MISS = (0.85, 1.15)  # stretch outside this range means the model missed the length


def to16(x):
    import soxr

    return soxr.resample(x, OUT_SR, 16_000, quality="VHQ")


def choose(cands):
    """Lowest phoneme error, then least stretching. Uses only this clip's own audio."""
    return min(cands, key=lambda c: (round(c["per"], 3), abs(np.log(c["stretch"]))))


def evaluate(x, natural, scorer):
    x16 = to16(x)
    e = scorer.embedding(x16)
    return {
        "sim_ref": float(e @ natural["ref_emb"]),
        "sim_input": float(e @ natural["emb"]),
        "naturalness": naturalness(scorer.utmos(x16), natural["mos"]),
    }


def score_method(method, rows, natural, scorer, out):
    """One row per clip. Clips with no usable output stay in the table as failures."""
    results, errors = [], 0
    for r in rows:
        base = {"id": r["id"], "speaker": r["speaker"]}
        meta_path = out / "raw" / method["name"] / f"{r['id']}.json"
        if not meta_path.exists():
            results.append({**base, "failed": "no output"})
            continue
        meta = json.loads(meta_path.read_text())
        nat, cands, last_error = natural[r["id"]], [], "no candidates"
        for k in range(meta["candidates"]):
            wav = meta_path.with_name(f"{r['id']}__{k}.wav")
            try:
                x, sr = load_audio(wav)
                y, info = finish(x, sr, r["n"])
            except Exception as err:
                report_error(f"finishing {method['name']}", err, first=not errors)
                last_error = type(err).__name__
                errors += 1
                continue
            final = out / "final" / method["name"] / f"{r['id']}__{k}.wav"
            save_audio(final, y, OUT_SR)
            y, _ = load_audio(final)  # score exactly what was written
            edits = edit_distance(nat["phonemes"], scorer.phonemes(to16(y)))
            a, b = speech_bounds(y, OUT_SR)
            cands.append({**info, "k": k, "edits": edits, "per": edits / max(1, len(nat["phonemes"])),
                          "ratio": len(y) / r["n"], "edge_s": max(a, len(y) - b) / OUT_SR})
        if not cands:
            results.append({**base, "failed": last_error})
            continue
        best, first = choose(cands), cands[0]
        y, _ = load_audio(out / "final" / method["name"] / f"{r['id']}__{best['k']}.wav")
        row = {**base, **best, **evaluate(y, nat, scorer), "phonemes": len(nat["phonemes"]),
               "missed": bool(method["kind"] != "stretch" and not MISS[0] <= best["stretch"] <= MISS[1]),
               "compute_s": meta["compute_s"], "audio_s": RATIO * r["n"] / OUT_SR}
        if len(cands) > 1:
            y, _ = load_audio(out / "final" / method["name"] / f"{r['id']}__{first['k']}.wav")
            one = evaluate(y, nat, scorer)
            row.update({f"first_{k}": v for k, v in one.items()}, first_edits=first["edits"],
                       first_missed=bool(not MISS[0] <= first["stretch"] <= MISS[1]))
        results.append(row)
    return results


def run(cfg, manifest, data_root, out):
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows, out = read_jsonl(manifest), Path(out)
    scorer = Scorer(device)
    natural = {}
    for r in rows:
        x16 = to16(load_audio(Path(data_root) / r["wav"])[0])
        natural[r["id"]] = {"emb": scorer.embedding(x16), "phonemes": scorer.phonemes(x16), "mos": scorer.utmos(x16)}
    for r in rows:
        natural[r["id"]]["ref_emb"] = natural[r["reference"]]["emb"]
    write_jsonl(out / "scores" / "natural.jsonl", [
        {"id": r["id"], "speaker": r["speaker"], "mos": natural[r["id"]]["mos"],
         "sim_ref": float(natural[r["id"]]["emb"] @ natural[r["id"]]["ref_emb"])} for r in rows])
    for m in cfg["methods"]:  # always from scratch, so fixed outputs are never shown with old scores
        results = score_method(m, rows, natural, scorer, out)
        write_jsonl(out / "scores" / f"{m['name']}.jsonl", results)
        print(f"score: {m['name']} done, {sum('failed' in r for r in results)} failed clips", flush=True)
