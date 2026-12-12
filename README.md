# Speaking fast and slow

Compares **Zonos-v0.1** and **ZipVoice** on slowing English speech to 1.7x its length in the same voice, for the [MDC competition](https://competitions.mozilladatacollective.com/competitions/6/speaking-fast-and-slow/).

This round uses the pretrained models on openly licensed speech (VCTK). No training, no competition data. `about-competition/RULES.md` explains why.

## Run
On Colab: open `notebooks/colab.ipynb`, choose a GPU runtime, run all cells.

Anywhere with an NVIDIA GPU, `uv`, `ffmpeg` and `espeak-ng`:
```bash
python main.py --stage all --config configs/smoke.yaml --root ./outputs --work ./cache
```
Stages: `setup`, `test`, `data`, `generate`, `score`, `report`. Each one resumes where it stopped. To change a method's settings, give it a new name. To redo a method after a code fix, add `--fresh <name>`.

Results go to `<root>/outputs/<data version>/<config>/report.md`.

## Read more
- `docs/PLAN.md`: design, measurements, how a winner is chosen
- `docs/MODELS.md`: how both models work
- `about-competition/`: competition notes and the rules that affect us
