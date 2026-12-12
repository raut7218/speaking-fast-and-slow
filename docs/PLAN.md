# Plan: Zonos-v0.1 vs ZipVoice for 1.7x slower speech

Status: approved 2026-12-12, up to and including the 20-clip smoke test. Later steps are decided on its results.

## 1. Question
Given a natural-pace clip and its sentence, which pretrained model produces the better slow version at 1.7x the length: same words, same voice, natural timing? Does either beat plain time-stretching?

## 2. Scope
**This round:** both models as released, no training, on openly licensed speech (VCTK).

**Not in this round:**
- Running on competition clips. It waits for the organisers' answer on voice cloning (forum topic 73).
- Any training (see section 9).
- Any leaderboard submission.

## 3. Data
VCTK 0.92: CC-BY-4.0, 48 kHz, read sentences with transcripts, many English accents. The official server refuses Colab, so we read a Hugging Face copy (`sanchit-gandhi/vctk`, pinned) and fetch only the parts we need of its 11.7 GB.

| Set | Speakers | Clips | Use |
|---|---|---|---|
| Smoke | 2 | 20 | Does everything run end to end? |
| Tune | 5 | 50 | Choose settings |
| Eval | 20 others | 200 | Final comparison, run once |

- Clips of 1-6 s, balanced by gender, with US and UK accents, matching the competition's clip style.
- Edge silence is trimmed. The clip list is fixed by seed and saved in the repo.

**Limitation:** VCTK has no human slow recordings. The references are therefore:
- voice similarity: a *different* natural clip of the same speaker
- naturalness: the natural input clip

Scores are good for comparing methods, but are **not** comparable with leaderboard numbers.

Optional later: the Leeds Multi-Session Corpus has the same sentences in normal and clear style. It needs an access request (first reply within 10 working days).

## 4. Pipeline
```
natural clip + sentence
   |
   |-- A. time-stretch baseline (ffmpeg atempo)
   |-- B. ZipVoice : prompt = clip + its sentence, target = same sentence, frames = 1.7 x input
   |-- C. Zonos    : speaker embedding + phonemes, speaking_rate = phonemes / (1.7 x seconds)
   v
shared finishing step
   trim edge silence -> small pitch-preserving stretch -> 48 kHz mono 16-bit, exactly 1.7x
   v
checks and scores
```

The finishing step is identical for every method. Silence is never added to reach the length. The stretch factor is logged, and anything outside 0.85-1.15 counts as a **length miss**, because then the stretcher is doing the model's job.

## 5. Methods compared
| ID | Method | Purpose |
|---|---|---|
| A | Time-stretch 1.7x | Floor to beat |
| B1 | ZipVoice, Emilia checkpoint | Main ZipVoice entry |
| B2 | ZipVoice, LibriTTS checkpoint | Fallback with clearer training-data licence |
| B3 | B1 with prompt and target text aligned separately | The released alignment lets the prompt's words reach into a 1.7x output, see MODELS.md |
| C1 | Zonos transformer, speaker embedding only | Main Zonos entry |
| C2 | Zonos transformer + input clip as audio prefix | Clips are shorter than the 5-30 s Zyphra suggests |
| R | Real clip against another real clip | Ceiling for voice similarity |

Fairness: B and C both get 4 candidates per clip and the same selection rule: lowest phoneme error rate, then closest length. Selection uses only that clip, as the competition rules require. Single-candidate results are reported too.

Settings to tune, on the Tune set only:
- ZipVoice: sampling steps (8/16/32), guidance (0.5/1/2), trailing silence after the prompt (0/200 ms)
- Zonos: speaking-rate multiplier (0.85/1.0/1.15), guidance (2/3), pitch variation (20/45)

## 6. Measurements
| Measure | How | Why |
|---|---|---|
| Length | Raw ratio before finishing, share of length misses, final ratio | Hard check in the competition |
| Phoneme error rate | `facebook/wav2vec2-lv-60-espeak-cv-ft`, output vs input, vowel length ignored | Hard check; catches skipped or repeated words |
| Voice similarity | Cosine, `microsoft/wavlm-base-plus-sv` | Primary metric |
| Naturalness | UTMOS22 strong via SpeechMOS, competition formula | Secondary metric |
| Speed | Seconds of compute per second of audio | 1,934 test clips later |

These are our own implementations of the published description, not the official scripts. Differences are reported with 95% intervals, bootstrapped over speakers.

**How the winner is chosen, fixed in advance:**
1. Every final clip within 1% of 1.7x, and under 5% length misses.
2. Mean phoneme error rate no more than 3 points above the time-stretch baseline.
3. Among those that pass: higher voice similarity. If the interval includes zero, higher naturalness.
4. You listen blind to 10 clips per method. If your ears disagree with the scores, we report that, since the prizes are judged by listening.

The 1%, 5% and 3-point limits are my choices. The competition does not publish its own.

## 7. Code layout
```
main.py                 one entry point: --stage setup|test|data|generate|score|report|all  --config ...
configs/                base.yaml (splits), smoke.yaml; tune.yaml and eval.yaml follow the smoke test
src/sfs/data.py         clip selection and partial VCTK download
src/sfs/finish.py       shared trim / stretch / resample
src/sfs/runners/        stretch.py, zipvoice.py, zonos.py
src/sfs/metrics.py      our scorer
src/sfs/score.py        candidate choice and per-clip scores
src/sfs/report.py       tables and intervals
tests/                  exact length, no padding, file format, score formula
notebooks/colab.ipynb   mounts Drive, clones, runs main.py only
```
- Each model gets its own environment, since their dependencies may clash. Versions and model revisions are pinned.
- Every stage can resume, because Colab may disconnect.
- Git never holds audio, data, official scripts or tokens.

## 8. Running on Colab
1. Push the code to a public GitHub repo, `speaking-fast-and-slow`. Under the competition rules, publicly shared code counts as MPL-2.0 licensed.
2. The notebook mounts Drive, uses `MyDrive/speaking-fast-and-slow/{cache,data,outputs,reports}`, clones the repo and runs `main.py`.
3. Order: tests, Smoke (20), check, Tune (50), freeze settings, Eval (200), report.
4. Smoke measures the real speed. I give you a time estimate before starting Eval.

Likely trouble: `piper_phonemize` wheel for Colab's Python, espeak-ng install, GPU memory or bfloat16 speed on a T4. Smoke exists to catch these cheaply.

## 9. Later phases, each with its own go-ahead
**Competition clips**, only after the organisers allow it. The rules bar hosted coding assistants, so me, from seeing the data. In that mode the notebook prints averages only; audio, sentences and per-clip files stay on your Drive. You download the files and run the official scripts yourself.

**Training**, only if results justify it. ZipVoice has released training code; Zonos does not. The candidate is fine-tuning the LibriTTS checkpoint on naturally slow, openly licensed speech, so that 1.7x timing is familiar to it. For prizes, external training data must also be on MDC by the end of the competition.

**Licences before any submission:** ZipVoice's model card states no weight licence. Confirm with the authors.

## 10. What I need from you
| Needed | When |
|---|---|
| Colab open in Chrome, connected to the MCP, GPU runtime selected | Before the first run |
| Approve the Drive mount | First run |
| Post the question below on the forum | Any time, sooner is better |
| Blind listening, about 10 minutes | After Eval |

### Forum question to post
> Our planned system re-generates each sentence slowly with a public pretrained zero-shot TTS model, run on compute we control, using only the input clip as the voice reference.
> 1. Is that allowed on the test clips, and on the development clips for evaluation only?
> 2. The development dataset page forbids cloning the speakers' voices or training models that imitate them, while the competition page allows training on it. Is fine-tuning such a model on the development set allowed?
> 3. May the data be stored in a private Google Drive and processed in our own Colab session?

## 11. Deliverables
- Results table for all methods with intervals, and a clear recommendation
- Blind listening page and sample audio on Drive
- `docs/RESULTS.md` covering failures and limitations as well as scores
