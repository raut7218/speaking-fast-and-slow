import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import measure_pairs as mp  # noqa: E402


def clip(i, pace, speaker="a", pause=0.0, rng=np.random.default_rng(0)):
    v, c, w = (int(rng.integers(lo, hi)) for lo, hi in ((15, 40), (20, 60), (8, 20)))
    spoken = pace * (0.09 * v + 0.06 * c + 0.01 * w)
    return dict(id=f"{speaker}{i}", speaker=speaker, vowels=v, consonants=c, words=w, breaks=0,
                dur=spoken + pause, pause=pause)


def test_known_slow_clips_are_found_and_others_are_not():
    clips = [clip(i, 1.0) for i in range(60)] + [clip(100 + i, 1.8) for i in range(5)]
    mp.add_pace(clips)
    r = mp.count_pairs({"a": clips}, 1.5)
    assert r["slow_clips"] == 5 and r["separate_pairs"] == 5
    assert r["all_pairs"] > 200  # why pairs alone would mislead
    assert mp.count_pairs({"a": clips}, 2.2)["slow_clips"] == 0


def test_slower_only_through_pauses_is_told_apart():
    clips = [clip(i, 1.0) for i in range(60)] + [clip(100 + i, 1.0, pause=6.0) for i in range(4)]
    mp.add_pace(clips)
    assert mp.count_pairs({"a": clips}, 1.5)["slow_clips"] == 4
    assert mp.count_pairs({"a": clips}, 1.5, 1.25)["slow_clips"] == 0


def test_pauses_are_measured():
    sr = 24000
    t = np.arange(sr) / sr
    tone = 0.3 * np.sin(2 * np.pi * 200 * t)
    total, longest = mp.pauses(np.concatenate([tone, np.zeros(sr // 2), tone, np.zeros(sr // 20), tone]), sr)
    assert abs(total - 0.5) < 0.05 and abs(longest - 0.5) < 0.05


def test_sounds_are_counted():
    vowels, consonants, words = mp.count_sounds("This is my friend Tom.")
    assert words == 5 and vowels == 5 and 10 <= consonants <= 13
