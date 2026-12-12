"""Stages that run in the core environment. Called by main.py."""
import argparse
import hashlib
import json
from pathlib import Path

import yaml

# Raise this when clip preparation changes, so old clips and outputs are never mixed in.
# v1 left room noise at the edges of clips; v2 still kept breaths and
# clicks before the first word; v3 cuts inputs at published speech times.
DATA_VERSION = "v3"


def load_config(path):
    path = Path(path)
    cfg = yaml.safe_load(path.read_text())
    if "base" in cfg:
        cfg = {**yaml.safe_load((path.parent / cfg.pop("base")).read_text()), **cfg}
    for m in cfg["methods"]:
        m.setdefault("params", {})
        m.setdefault("candidates", 1)
    if len({m["name"] for m in cfg["methods"]}) != len(cfg["methods"]):
        raise ValueError("method names must be unique")
    cfg["name"] = path.stem
    return cfg


def check_unchanged(cfg, out):
    """Outputs are resumed by method name, so refuse to mix two settings under one name."""
    out.mkdir(parents=True, exist_ok=True)
    seen_path = out / "methods.json"
    seen = json.loads(seen_path.read_text()) if seen_path.exists() else {}
    for m in cfg["methods"]:
        key = hashlib.sha256(json.dumps(m, sort_keys=True).encode()).hexdigest()[:16]
        if seen.setdefault(m["name"], key) != key:
            raise SystemExit(f"{m['name']} has new settings but old outputs in {out}. Rename it.")
    seen_path.write_text(json.dumps(seen, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["data", "plan", "score", "report"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--root", type=Path, required=True)
    a = ap.parse_args()
    cfg = load_config(a.config)
    data_root, out = a.root / "data" / f"vctk-{DATA_VERSION}", a.root / "outputs" / DATA_VERSION / cfg["name"]
    manifest = data_root / f"{cfg['split']}.jsonl"
    if a.stage == "data":
        from .data import prepare

        prepare(cfg, data_root)
    elif a.stage == "plan":
        check_unchanged(cfg, out)
        print(json.dumps({"methods": cfg["methods"], "manifest": str(manifest), "data_root": str(data_root), "out": str(out)}))
    elif a.stage == "score":
        from .score import run

        run(cfg, manifest, data_root, out)
    else:
        from .report import build

        build(cfg, out)


if __name__ == "__main__":
    main()
