"""No models and no downloads. These cover what the competition checks would reject."""
import json

import numpy as np
import pytest
import soundfile as sf

from sfs import data, finish, metrics, report, stages
from sfs.common import OUT_SR, RATIO, save_audio, split_alignment


def voice(seconds, sr=OUT_SR, f0=120.0):
    t = np.arange(int(seconds * sr)) / sr
    x = sum(np.sin(2 * np.pi * f0 * h * t) / h for h in range(1, 15))
    return 0.1 * x * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t))


def pad(x, sr, before, after):
    return np.concatenate([np.zeros(int(before * sr)), x, np.zeros(int(after * sr))])


def pitch(x, sr):
    ac = np.correlate(x[: sr // 2], x[: sr // 2], "full")[sr // 2 - 1 :]
    lo, hi = sr // 300, sr // 70
    return sr / (lo + np.argmax(ac[lo:hi]))


@pytest.mark.parametrize("sr", [24_000, 44_100, 48_000])
@pytest.mark.parametrize("made", [0.6, 1.5, 1.7, 1.9, 2.6])
def test_length_is_exact_and_pitch_is_kept(sr, made):
    n = int(1.234 * OUT_SR)
    y, info = finish.finish(pad(voice(1.234 * made, sr), sr, 0.2, 0.3), sr, n)
    assert len(y) == round(RATIO * n)
    assert abs(pitch(y, OUT_SR) / 120 - 1) < 0.02
    kept_edges = 1.7 * 1.234 / info["stretch"] - 1.234 * made
    assert 0.05 < kept_edges < 0.13  # per side: 40 ms margin and up to one 20 ms frame


@pytest.mark.parametrize("seconds", [0.6, 0.83, 1.37, 2.222, 5.7])
@pytest.mark.parametrize("ratio", [0.7, 0.97, 1.004, 1.3, 1.7, 2.6])
def test_stretch_keeps_the_whole_sound(seconds, ratio):
    """Exact length, no silent tail, and a marker near the end lands where it should."""
    x = voice(seconds)
    mark = len(x) - int(0.12 * OUT_SR)
    x[mark : mark + 960] *= 6
    n = round(len(x) * ratio)
    y = finish.stretch_to(x, OUT_SR, n)
    assert len(y) == n
    assert np.abs(y[-960:]).max() > 0.02
    assert abs(np.argmax(np.abs(y)) - (mark + 480) * ratio) < 0.04 * OUT_SR


def test_edge_silence_is_removed():
    y, _ = finish.finish(pad(voice(2.0), OUT_SR, 0.5, 0.8), OUT_SR, int(1.2 * OUT_SR))
    a, b = finish.speech_bounds(y, OUT_SR)
    assert a / OUT_SR < 0.05 and (len(y) - b) / OUT_SR < 0.05


@pytest.mark.parametrize("noise_db", [-80, -60, -55])
def test_room_noise_is_not_taken_for_speech(noise_db):
    """Regression: VCTK noise about 35 dB below the voice used to count as speech."""
    rng = np.random.default_rng(0)
    x = pad(voice(1.5), OUT_SR, 0.9, 0.7)
    x = x + rng.normal(0, 10 ** (noise_db / 20), len(x)) + 0.004 * np.sin(2 * np.pi * 50 * np.arange(len(x)) / OUT_SR)
    a, b = finish.speech_bounds(x, OUT_SR)
    assert 0.83 < a / OUT_SR < 0.9 and 2.4 <= b / OUT_SR < 2.47


@pytest.mark.parametrize("breath_db", [-32, -36, -40])
def test_breath_long_before_speech_is_removed(breath_db):
    """Regression: p287 clips kept up to a second of faint sound before the first word."""
    rng = np.random.default_rng(0)
    x = pad(voice(1.5), OUT_SR, 0.9, 0.5) + rng.normal(0, 1e-5, int(2.9 * OUT_SR))
    level = np.sqrt(np.mean(voice(1.5) ** 2)) * 10 ** (breath_db / 20)
    x[: int(0.85 * OUT_SR)] += rng.normal(0, level, int(0.85 * OUT_SR))
    a, b = finish.speech_bounds(x, OUT_SR)
    assert 0.69 < a / OUT_SR < 0.9 and 2.4 <= b / OUT_SR < 2.47  # at most 140 ms reach + 40 ms margin + frames


def test_input_clips_are_cut_at_published_times():
    times = data.parse_speech_times("p300_162 0.920 2.600\n\nbroken line here now\np1_1 0.010 1.000\n")
    assert times == {"p300_162": (0.92, 2.6), "p1_1": (0.01, 1.0)}
    x = np.arange(3 * OUT_SR, dtype=float)
    y = data.cut_speech(x, OUT_SR, times["p300_162"])
    assert y[0] == round(0.88 * OUT_SR) and len(y) == round(1.76 * OUT_SR)
    assert data.cut_speech(x, OUT_SR, times["p1_1"])[0] == 0


def test_tight_clip_is_left_alone():
    x = voice(1.5)
    a, b = finish.speech_bounds(x, OUT_SR)
    assert a == 0 and len(x) - b < 0.02 * OUT_SR


def test_click_before_speech_is_ignored():
    x = pad(voice(1.0), OUT_SR, 0.5, 0.0)
    x[100] = 0.9
    a, _ = finish.speech_bounds(x, OUT_SR)
    assert a > 0.4 * OUT_SR


def test_written_format(tmp_path):
    save_audio(tmp_path / "a.wav", voice(0.5) * 20, OUT_SR)
    info = sf.info(str(tmp_path / "a.wav"))
    assert (info.samplerate, info.channels, info.subtype, info.format) == (48_000, 1, "PCM_16", "WAV")
    assert np.abs(sf.read(str(tmp_path / "a.wav"))[0]).max() < 1.0


def test_naturalness_formula():
    assert metrics.naturalness(3.0, 5.0) == 0.5
    assert metrics.naturalness(5.0, 4.0) == 1.0
    assert metrics.naturalness(0.5, 4.0) == 0.0


def test_phoneme_errors():
    assert metrics.edit_distance("kitten", "sitting") == 3
    assert metrics.edit_distance([], ["a"]) == 1
    vocab = {0: "<pad>", 1: "a", 2: "aː", 3: "t"}
    assert metrics.collapse_ctc([0, 1, 1, 0, 1, 2, 3, 3, 0], vocab, 0) == ["a", "a", "a", "t"]


def test_split_alignment_keeps_prompt_and_target_apart():
    i = split_alignment(40, 40, 200, 340)
    assert len(i) == 540 and (np.diff(i) >= 0).all()
    assert i[:200].max() == 39 and i[200:].min() == 40 and i[-1] == 79
    assert np.bincount(i, minlength=80).min() >= 5  # no token is skipped


def test_speaker_sets_do_not_overlap():
    speakers = {f"{g}{l}{i}": {"gender": g, "lang": l} for g in "FM" for l in ("en-us", "en-gb") for i in range(12)}
    want = {"smoke": 2, "tune": 5, "eval": 20}
    got = data.split_speakers(speakers, want, 1)
    assert {k: len(v) for k, v in got.items()} == want
    assert len({s for v in got.values() for s in v}) == 27
    assert got == data.split_speakers(speakers, want, 1)


def test_changed_settings_need_a_new_name(tmp_path):
    cfg = {"methods": [{"name": "x", "kind": "stretch", "params": {"a": 1}}]}
    stages.check_unchanged(cfg, tmp_path)
    stages.check_unchanged(cfg, tmp_path)
    cfg["methods"][0]["params"]["a"] = 2
    with pytest.raises(SystemExit):
        stages.check_unchanged(cfg, tmp_path)


def make_scores(path, name, sim, failed=0, missed=False):
    rows = [{"id": f"{s}_{i}", "speaker": s, "raw_ratio": 1.7, "missed": missed, "ratio": 1.7, "edge_s": 0.04,
             "edits": 1, "phonemes": 20, "sim_ref": sim, "sim_input": sim, "naturalness": 0.9,
             "compute_s": 1.0, "audio_s": 2.0} for s in "abcdef" for i in range(3)]
    for r in rows[:failed]:
        r["failed"] = "no output"
    (path / "scores").mkdir(exist_ok=True)
    (path / "scores" / f"{name}.jsonl").write_text("\n".join(map(json.dumps, rows)))


def test_report_gates_and_privacy(tmp_path, capsys):
    cfg = {"split": "eval", "methods": [{"name": n, "kind": k} for n, k in
                                       [("base", "stretch"), ("good", "zonos"), ("gaps", "zonos"), ("late", "zonos")]]}
    make_scores(tmp_path, "base", 0.8)
    make_scores(tmp_path, "good", 0.9)
    make_scores(tmp_path, "gaps", 0.9, failed=2)
    make_scores(tmp_path, "late", 0.9, missed=True)
    (tmp_path / "scores" / "natural.jsonl").write_text(
        "\n".join(json.dumps({"id": f"{s}_0", "speaker": s, "mos": 4.0, "sim_ref": 0.95}) for s in "abcdef"))
    rep = report.build(cfg, tmp_path)
    assert [rep["methods"][m]["passes"] for m in ("good", "gaps", "late")] == [True, False, False]
    assert rep["pairs"]["base - good"]["sim_ref"]["mean"] == pytest.approx(-0.1)
    assert "a_0" not in capsys.readouterr().out
