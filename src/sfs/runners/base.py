"""Common loop for all generators: resumable, one JSON per clip, no text in the logs."""
import argparse
import json
import time
from pathlib import Path

from ..common import read_jsonl, save_audio


def main(make_generator):
    """make_generator(params) returns fn(row, wav_path, params, n_candidates) -> (list of arrays, sr, extra)."""
    ap = argparse.ArgumentParser()
    for name in ("--manifest", "--data-root", "--out", "--methods"):
        ap.add_argument(name, required=True)
    args = ap.parse_args()
    rows, errors = read_jsonl(args.manifest), 0
    for method in json.loads(args.methods):
        out = Path(args.out) / "raw" / method["name"]
        out.mkdir(parents=True, exist_ok=True)
        todo = [r for r in rows if not (out / f"{r['id']}.json").exists()]
        if not todo:
            print(f"{method['name']}: already done", flush=True)
            continue
        generate, kinds = make_generator(method["params"]), {}
        started = time.time()
        for i, row in enumerate(todo, 1):
            t = time.time()
            try:
                waves, sr, extra = generate(row, Path(args.data_root) / row["wav"], method["params"], method["candidates"])
            except Exception as err:  # keep going; the report counts missing clips as failures
                # The type only: messages could contain the sentence.
                kinds[type(err).__name__] = kinds.get(type(err).__name__, 0) + 1
                errors += 1
                if errors >= 5 and errors == i:
                    raise RuntimeError(f"{method['name']}: the first {i} clips all failed, {kinds}") from err
                continue
            compute = time.time() - t
            for k, w in enumerate(waves):
                save_audio(out / f"{row['id']}__{k}.wav", w, sr)
            (out / f"{row['id']}.json").write_text(
                json.dumps({"candidates": len(waves), "compute_s": compute, "sr": sr, **extra}))
            if i % 10 == 0 or i == len(todo):
                print(f"{method['name']}: {i}/{len(todo)} clips, {time.time() - started:.0f}s", flush=True)
        if kinds:
            print(f"{method['name']}: errors {kinds}", flush=True)
