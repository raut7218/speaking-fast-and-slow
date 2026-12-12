#!/usr/bin/env python3
"""How many fast/slow training pairs does one LibriTTS-R subset give?

    python scripts/measure_pairs.py --data LibriTTS_R/dev-clean --out <folder>

Needs numpy, scipy, soundfile and espeak-ng. No GPU. A pair is two different sentences by one
speaker: a faster clip to use as the voice sample and a slower clip to learn from.

Pace depends on the words, so each clip is compared with the time its own sounds would
normally take. Two separate estimates of that time must agree before a pair counts.
"""
import argparse
import csv
import json
import os
import re
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sfs.finish import speech_bounds  # noqa: E402

PAUSE_S = 0.10  # quiet stretches at least this long count as pauses
MIN_S, MAX_S, MIN_PHONES = 2.0, 15.0, 15
THRESHOLDS = (1.2, 1.3, 1.4, 1.5, 1.7)
VOWEL_RUN = re.compile("[aeiouyæøœɐɑɒɔəɚɛɜɝɪʊʌʉɨᵻɯɤɵ]+")


def pauses(x, sr, min_s=PAUSE_S):
    """Total and longest pause in trimmed speech, in seconds."""
    hop, win = int(0.01 * sr), int(0.02 * sr)
    n = 1 + (len(x) - win) // hop
    power = np.concatenate([[0.0], np.cumsum(np.square(x))])
    starts = np.arange(n) * hop
    level = 10 * np.log10(np.maximum(power[starts + win] - power[starts], 0) / win + 1e-12)
    quiet = np.concatenate([[0], (level < np.percentile(level, 95) - 30).astype(int), [0]])
    edges = np.flatnonzero(np.diff(quiet))
    runs = (edges[1::2] - edges[::2]) * 0.01
    runs = runs[runs >= min_s]
    return float(runs.sum()), float(runs.max()) if len(runs) else 0.0


def count_sounds(text):
    """Vowels, other phonemes and words, from espeak-ng."""
    ipa = subprocess.run(["espeak-ng", "-q", "--ipa", "--sep=_", "-v", "en-us", "--stdin"], input=text,
                         capture_output=True, text=True, check=True).stdout
    words = ipa.replace("\n", " ").split()
    phones = [p for w in words for p in w.split("_") if re.sub("[ˈˌː ]", "", p)]
    vowels = sum(bool(VOWEL_RUN.search(p)) for p in phones)
    return vowels, len(phones) - vowels, len(words)


def read_clip(wav):
    import soundfile as sf

    wav = Path(wav)
    text_file = wav.with_suffix(".normalized.txt")
    if not text_file.exists():
        return None
    text = text_file.read_text(encoding="utf-8").strip()
    x, sr = sf.read(str(wav), dtype="float64", always_2d=True)
    x = x.mean(axis=1)
    a, b = speech_bounds(x, sr)
    x = x[a:b]
    if len(x) < 0.5 * sr:
        return None
    total, longest = pauses(x, sr)
    vowels, consonants, words = count_sounds(text)
    return dict(id=wav.stem, path=str(wav), speaker=wav.stem.split("_")[0], text=text, dur=len(x) / sr,
                pause=total, longest_pause=longest, vowels=vowels, consonants=consonants, words=words,
                breaks=len(re.findall(r"[,;:.!?—]", text[:-1])))


def add_pace(clips):
    """slow_*: how many times longer than usual the clip is for its own text. 1 = average."""
    col = lambda *names: np.array([[c[n] for n in names] for c in clips], dtype=float)
    dur, phones = col("dur")[:, 0], col("vowels", "consonants").sum(axis=1)
    spoken = np.maximum(dur - col("pause")[:, 0], 0.1)
    fits = {}
    for name, y, X in (("total", dur, col("vowels", "consonants", "words", "breaks")),
                       ("spoken", spoken, col("vowels", "consonants", "words"))):
        X = np.column_stack([X, np.ones(len(X))])
        w = 1 / np.sqrt(phones)  # longer clips vary more
        beta = np.linalg.lstsq(X * w[:, None], y * w, rcond=None)[0]
        fitted = np.maximum(X @ beta, 0.2)
        fits[name] = float(np.corrcoef(y, fitted)[0, 1] ** 2)
        for c, s in zip(clips, y / fitted):
            c[f"slow_{name}"] = float(s)
    for c, d, s, p in zip(clips, dur, spoken, phones):
        c["s_per_phone"], c["spoken_s_per_phone"] = float(d / p), float(s / p)
    return fits


def ratios(slow, fast):
    """Slowdown from fast to slow: (whole clip, words only). The lower of the two estimates."""
    whole = min(slow["slow_total"] / fast["slow_total"], slow["s_per_phone"] / fast["s_per_phone"])
    words = min(slow["slow_spoken"] / fast["slow_spoken"], slow["spoken_s_per_phone"] / fast["spoken_s_per_phone"])
    return whole, words


def count_pairs(groups, thr, words_thr=None):
    """Pairs slowed by at least thr overall; with words_thr the words must be slower too."""
    ok = lambda r: r[0] >= thr and (words_thr is None or r[1] >= words_thr)
    combos, separate, seconds, slow_clips, speakers = 0, 0, 0.0, 0, 0
    for clips in groups.values():
        order = sorted(clips, key=lambda c: c["slow_total"])
        partners = {}
        for s in order:
            fast = [f["id"] for f in order if f is not s and ok(ratios(s, f))]
            if fast:
                partners[s["id"]] = fast
                seconds += s["dur"]
        combos += sum(map(len, partners.values()))
        slow_clips += len(partners)
        speakers += bool(partners)
        used = set()  # greedy: fewest choices first, so a lower bound
        for s in sorted(partners, key=lambda i: len(partners[i])):
            free = [f for f in partners[s] if f not in used]
            if s not in used and free:
                used |= {s, free[-1]}
                separate += 1
    return dict(all_pairs=combos, separate_pairs=separate, slow_clips=slow_clips,
                slow_minutes=round(seconds / 60, 1), speakers=speakers)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--examples", type=int, default=6)
    a = ap.parse_args()
    wavs = sorted(map(str, a.data.rglob("*.wav")))
    if not wavs:
        sys.exit(f"no wav files in {a.data}")
    print(f"reading {len(wavs)} clips", flush=True)
    with ProcessPoolExecutor(os.cpu_count()) as pool:
        read = [c for c in pool.map(read_clip, wavs, chunksize=16) if c]
    clips = [c for c in read if MIN_S <= c["dur"] <= MAX_S and c["vowels"] + c["consonants"] >= MIN_PHONES]
    fits = add_pace(clips)
    groups = defaultdict(list)
    for c in clips:
        groups[c["speaker"]].append(c)

    spread = {}
    for key in ("slow_total", "slow_spoken"):
        q = np.array([np.percentile([c[key] for c in g], [10, 90]) for g in groups.values() if len(g) >= 20])
        r = q[:, 1] / q[:, 0]
        spread[key] = dict(median=float(np.median(r)), lowest=float(r.min()), highest=float(r.max()))
    result = dict(
        wavs=len(wavs), read=len(read), kept=len(clips), speakers=len(groups),
        hours=round(sum(c["dur"] for c in clips) / 3600, 2), text_explains_r2=fits,
        within_speaker_p90_over_p10=spread,
        whole_clip_slower={t: count_pairs(groups, t) for t in THRESHOLDS},
        words_slower_too={t: count_pairs(groups, t, 1 + (t - 1) / 2) for t in THRESHOLDS},
    )
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "pairs.json").write_text(json.dumps(result, indent=1))
    with open(a.out / "clips.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(clips[0]))
        w.writeheader()
        w.writerows(clips)

    print(json.dumps({k: v for k, v in result.items() if not isinstance(v, dict)}))
    print("text explains", {k: round(v, 3) for k, v in fits.items()}, "of length differences (R2)")
    print("slowest/fastest tenth within a speaker:", json.dumps(spread))
    for name in ("whole_clip_slower", "words_slower_too"):
        print(f"\n{name}\n{'ratio':>6}{'all pairs':>11}{'separate':>10}{'slow clips':>12}{'slow min':>10}{'speakers':>10}")
        for t, r in result[name].items():
            print(f"{t:>6}{r['all_pairs']:>11}{r['separate_pairs']:>10}{r['slow_clips']:>12}{r['slow_minutes']:>10}{r['speakers']:>10}")
    print("\nslowest clips for their text (check: long pause, or text that does not match?)")
    for c in sorted(clips, key=lambda c: -c["slow_total"])[:12]:
        print(f"{c['slow_total']:.2f}x words {c['slow_spoken']:.2f}x dur {c['dur']:.1f}s pause {c['pause']:.1f}s "
              f"(longest {c['longest_pause']:.1f}) {c['id']}: {c['text'][:90]}")

    # One strongest pair per speaker, to listen to.
    import soundfile as sf
    best = []
    for g in groups.values():
        pairs = [(min(ratios(s, f)), s, f) for s in g for f in g if s is not f]
        if pairs:
            best.append(max(pairs, key=lambda p: p[0]))
    print("\nexamples saved for listening")
    for i, (_, s, f) in enumerate(sorted(best, key=lambda p: -p[0])[:a.examples], 1):
        whole, words = ratios(s, f)
        for kind, c in (("fast", f), ("slow", s)):
            x, sr = sf.read(c["path"])
            dest = a.out / "examples" / f"{i}_{kind}.wav"
            dest.parent.mkdir(exist_ok=True)
            sf.write(str(dest), x, sr)
        print(f"{i}: speaker {s['speaker']} whole {whole:.2f}x words {words:.2f}x | fast: {f['text'][:60]} | slow: {s['text'][:60]}")


if __name__ == "__main__":
    main()
