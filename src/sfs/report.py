"""Aggregate tables. Prints averages only, never clip ids, text or per-clip values."""
import json
from pathlib import Path

import numpy as np

from .common import RATIO, read_jsonl

LIMITS = {"ratio": 0.01, "missed": 0.05, "per_over_baseline": 0.03}


def speaker_bootstrap(values, speakers, n=2000, seed=0):
    """95% interval of the mean, resampling speakers rather than clips."""
    groups = [np.asarray(values)[np.asarray(speakers) == s] for s in sorted(set(speakers))]
    if len(groups) < 5:
        return None
    rng = np.random.default_rng(seed)
    sums, counts = np.array([g.sum() for g in groups]), np.array([len(g) for g in groups])
    pick = rng.integers(0, len(groups), (n, len(groups)))
    means = sums[pick].sum(1) / counts[pick].sum(1)
    return [float(v) for v in np.percentile(means, [2.5, 97.5])]


def summarise(rows):
    ok = [r for r in rows if "failed" not in r]
    s = {"clips": len(rows), "failed": len(rows) - len(ok)}
    if not ok:
        return s
    mean = lambda k: float(np.mean([r[k] for r in ok]))
    s.update(raw_ratio=mean("raw_ratio"), raw_ratio_sd=float(np.std([r["raw_ratio"] for r in ok])),
             missed=mean("missed"), worst_ratio_error=float(max(abs(r["ratio"] / RATIO - 1) for r in ok)),
             worst_edge_s=float(max(r["edge_s"] for r in ok)),
             per=sum(r["edits"] for r in ok) / sum(r["phonemes"] for r in ok),
             sim_ref=mean("sim_ref"), sim_input=mean("sim_input"), naturalness=mean("naturalness"),
             compute_per_audio_s=sum(r["compute_s"] for r in ok) / sum(r["audio_s"] for r in ok))
    s["sim_ref_ci"] = speaker_bootstrap([r["sim_ref"] for r in ok], [r["speaker"] for r in ok])
    if all("first_edits" in r for r in ok):
        s["single"] = {"per": sum(r["first_edits"] for r in ok) / sum(r["phonemes"] for r in ok),
                       "missed": mean("first_missed"), "sim_ref": mean("first_sim_ref"),
                       "naturalness": mean("first_naturalness")}
    return s


def paired(a, b, key):
    """Mean of a - b over clips both methods produced."""
    b = {r["id"]: r for r in b if "failed" not in r}
    both = [(r, b[r["id"]]) for r in a if "failed" not in r and r["id"] in b]
    if not both:
        return None
    diff = [x[key] - y[key] for x, y in both]
    return {"mean": float(np.mean(diff)), "ci": speaker_bootstrap(diff, [x["speaker"] for x, _ in both])}


def passes(s, baseline):
    """The limits fixed in docs/PLAN.md."""
    return (s["failed"] == 0 and "per" in s and s["worst_ratio_error"] <= LIMITS["ratio"]
            and s["missed"] < LIMITS["missed"] and s["per"] <= baseline["per"] + LIMITS["per_over_baseline"])


def build(cfg, out):
    out = Path(out)
    natural = read_jsonl(out / "scores" / "natural.jsonl")
    scores = {m["name"]: read_jsonl(out / "scores" / f"{m['name']}.jsonl") for m in cfg["methods"]}
    summary = {name: summarise(rows) for name, rows in scores.items()}
    base = next((m["name"] for m in cfg["methods"] if m["kind"] == "stretch"), None)
    report = {"split": cfg["split"], "clips": len(natural), "speakers": len({r["speaker"] for r in natural}),
              "ceiling_sim_ref": float(np.mean([r["sim_ref"] for r in natural])),
              "natural_utmos": float(np.mean([r["mos"] for r in natural])), "methods": summary, "pairs": {}}
    if base and "per" in summary[base]:
        for name, s in summary.items():
            s["passes"] = passes(s, summary[base]) if name != base else None
    names = list(scores)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            report["pairs"][f"{a} - {b}"] = {k: paired(scores[a], scores[b], k) for k in ("sim_ref", "naturalness")}
    (out / "report.json").write_text(json.dumps(report, indent=2))
    text = to_markdown(report)
    (out / "report.md").write_text(text)
    print(text)
    return report


def to_markdown(rep):
    lines = [f"# {rep['split']}: {rep['clips']} clips, {rep['speakers']} speakers", "",
             f"Real clip against another real clip of the same speaker: similarity {rep['ceiling_sim_ref']:.4f}. "
             f"UTMOS of the inputs: {rep['natural_utmos']:.3f}.", "",
             "| Method | Failed | Raw ratio | Length misses | Phoneme errors | Voice similarity | Naturalness | Compute s per audio s | Passes |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name, s in rep["methods"].items():
        if "per" not in s:
            lines.append(f"| {name} | {s['failed']}/{s['clips']} | | | | | | | no |")
            continue
        verdict = {True: "yes", False: "no", None: "baseline"}[s.get("passes")]
        ci = f" ({s['sim_ref_ci'][0]:.4f} to {s['sim_ref_ci'][1]:.4f})" if s["sim_ref_ci"] else ""
        lines.append(f"| {name} | {s['failed']}/{s['clips']} | {s['raw_ratio']:.3f} ± {s['raw_ratio_sd']:.3f} | "
                     f"{s['missed']:.1%} | {s['per']:.1%} | {s['sim_ref']:.4f}{ci} | {s['naturalness']:.4f} | "
                     f"{s['compute_per_audio_s']:.2f} | {verdict} |")
    single = {n: s["single"] for n, s in rep["methods"].items() if s.get("single")}
    if single:
        lines += ["", "With one candidate instead of the best of several:", "",
                  "| Method | Length misses | Phoneme errors | Voice similarity | Naturalness |", "|---|---|---|---|---|"]
        lines += [f"| {n} | {s['missed']:.1%} | {s['per']:.1%} | {s['sim_ref']:.4f} | {s['naturalness']:.4f} |"
                  for n, s in single.items()]
    if rep["speakers"] < 5:
        lines += ["", "Too few speakers for intervals. Use this run to check that things work, not to rank methods."]
    return "\n".join(lines) + "\n"
