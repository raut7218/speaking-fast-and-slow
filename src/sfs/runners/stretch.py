"""Baseline: plain time-stretching, no model."""
from ..common import RATIO, load_audio
from ..finish import atempo
from .base import main


def make(params):
    def generate(row, wav, params, n):
        x, sr = load_audio(wav)
        return [atempo(x, sr, 1 / RATIO)], sr, {}

    return generate


if __name__ == "__main__":
    main(make)
