#!/usr/bin/env python3
"""Zonos-v0.1 vs ZipVoice for 1.7x slower speech. One entry point for every stage.

    python main.py --stage all --config configs/smoke.yaml --root /content/drive/MyDrive/speaking-fast-and-slow

Standard library only: `setup` builds one environment per model with uv, and the other
stages run inside those.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
PYTHON = "3.11"
SOURCES = {
    "zipvoice": ("k2-fsa/ZipVoice", "2f7326fbfe999a3ad179e3f1af82a424d4a62819"),
    "zonos": ("Zyphra/Zonos", "bc40d98e1e1ab54fc65c483be127a90e3c7c0645"),
}
ENV_OF = {"stretch": "core", "zipvoice": "zipvoice", "zonos": "zonos"}
STAGES = ["setup", "test", "data", "generate", "score", "report"]


def run(cmd, **kw):
    subprocess.run([str(c) for c in cmd], check=True, **kw)


def in_env(work, env, args):
    path = [str(HERE / "src")] + ([str(work / "third_party" / env)] if env in SOURCES else [])
    run([work / "envs" / env / "bin" / "python", *args], cwd=HERE,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(path), "TOKENIZERS_PARALLELISM": "false"})


def setup(work):
    missing = [p for p, exe in (("espeak-ng", "espeak-ng"), ("ffmpeg", "ffmpeg")) if not shutil.which(exe)]
    if missing:
        run(["apt-get", "update", "-qq"], stdout=subprocess.DEVNULL)
        run(["apt-get", "install", "-y", "-qq", *missing], stdout=subprocess.DEVNULL)
    if not shutil.which("uv"):
        run([sys.executable, "-m", "pip", "install", "-q", "uv"])
    for name, (repo, sha) in SOURCES.items():
        dest = work / "third_party" / name
        if not (dest / ".complete").exists():
            shutil.rmtree(dest, ignore_errors=True)
            dest.mkdir(parents=True)
            tgz = dest.with_suffix(".tgz")
            urllib.request.urlretrieve(f"https://codeload.github.com/{repo}/tar.gz/{sha}", tgz)
            with tarfile.open(tgz) as t:
                t.extractall(dest.parent / f"{name}_x", filter="data")
            shutil.rmtree(dest)
            next((dest.parent / f"{name}_x").iterdir()).rename(dest)
            (dest / ".complete").touch()
    for env in ("core", "zipvoice", "zonos"):
        reqs = HERE / "requirements" / f"{env}.txt"
        stamp = work / "envs" / env / ".installed"
        if stamp.exists() and stamp.read_text() == reqs.read_text():
            continue
        print(f"setup: {env} environment", flush=True)
        shutil.rmtree(work / "envs" / env, ignore_errors=True)
        run(["uv", "venv", "-q", "--python", PYTHON, work / "envs" / env])
        run(["uv", "pip", "install", "-q", "--python", work / "envs" / env / "bin" / "python", "-r", reqs])
        frozen = subprocess.run(["uv", "pip", "freeze", "--python", str(work / "envs" / env / "bin" / "python")],
                                capture_output=True, text=True, check=True).stdout
        (work / f"{env}.lock.txt").write_text(frozen)
        stamp.write_text(reqs.read_text())
    print("setup: done")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", help=f"all, or a comma-separated list of {', '.join(STAGES)}")
    ap.add_argument("--config", default="configs/smoke.yaml")
    ap.add_argument("--root", type=Path, required=True, help="persistent folder, on Drive when on Colab")
    ap.add_argument("--work", type=Path, default=Path("/content/sfs-work"), help="fast local disk for environments")
    ap.add_argument("--fresh", default="", help="comma-separated method names whose old outputs are regenerated")
    a = ap.parse_args()
    work, root, config = a.work.resolve(), a.root.resolve(), (HERE / a.config).resolve()
    stages = STAGES if a.stage == "all" else a.stage.split(",")
    if set(stages) - set(STAGES):
        ap.error(f"unknown stage in {a.stage}")
    broken = []
    work.mkdir(parents=True, exist_ok=True)
    if "setup" in stages:
        setup(work)
    if "test" in stages:
        in_env(work, "core", ["-m", "pytest", "-q", "tests"])
    stage = lambda s: in_env(work, "core", ["-m", "sfs.stages", s, "--config", config, "--root", root])
    if "data" in stages:
        stage("data")
    if "generate" in stages:
        out = subprocess.run([str(work / "envs/core/bin/python"), "-m", "sfs.stages", "plan", "--config", str(config),
                              "--root", str(root)], cwd=HERE, env={**os.environ, "PYTHONPATH": str(HERE / "src")},
                             capture_output=True, text=True, check=True).stdout
        plan = json.loads(out)
        fresh = set(filter(None, a.fresh.split(",")))
        if fresh - {m["name"] for m in plan["methods"]}:
            ap.error(f"--fresh: unknown method in {a.fresh}")
        for name in fresh:
            shutil.rmtree(Path(plan["out"]) / "raw" / name, ignore_errors=True)
        for kind, env in ENV_OF.items():
            methods = [m for m in plan["methods"] if m["kind"] == kind]
            if not methods:
                continue
            try:
                in_env(work, env, ["-m", f"sfs.runners.{kind}", "--manifest", plan["manifest"], "--data-root",
                                   plan["data_root"], "--out", plan["out"], "--methods", json.dumps(methods)])
            except subprocess.CalledProcessError:  # one broken model must not hide the others' results
                broken.append(kind)
    for s in ("score", "report"):
        if s in stages:
            stage(s)
    if broken:
        sys.exit(f"FAILED: {', '.join(broken)}. See the traceback above; the report covers the rest.")


if __name__ == "__main__":
    main()
