# Speaking Fast and Slow: competition notes

Summarised in our own words on 2026-12-12 from the pages linked at the bottom. The official pages win if anything differs.

## At a glance
| | |
|---|---|
| Goal | Turn natural-pace English speech into slow, learner-friendly speech in the same voice |
| Target length | Output about **1.7x** the length of the input clip |
| Organiser | Mozilla Data Collective (MDC), platform run by DrivenData |
| Deadline | **19 Jan 2027, 23:59 UTC** |
| Prizes | $5,000 / $3,000 / $2,000 |
| Primary metric | Speaker similarity (WavLM cosine against the held-out human slow clip) |
| Secondary metric | Naturalness (UTMOS22 relative to the human slow clip) |
| Who wins | Chosen **by listening** among finalists, not by leaderboard rank alone |

## Data
| Split | Clips | Speakers | Audio | Access |
|---|---|---|---|---|
| Dev | 473 natural + slow pairs (399 + 74) | 2 male (US, UK) | 44.1 kHz / 48 kHz, **untrimmed** | Separate MDC dataset page, 226 MB tar.gz |
| Test | 1,934 natural clips only | 3, none in dev | 48 kHz, already trimmed | Competition data page (login) |

- Mono 16-bit PCM WAV. Natural clips last 0.6-5.7 s, 2.3 s on average.
- 1,000 sentences of 3-16 words, spread over CEFR levels A1-C2. Dev sentences also occur in test, read by other speakers.
- Dev clips must be trimmed with the official trimming script before use.
- `metadata.tsv` columns: clip_id, speaker_id, sentence_id, sentence, cefr_level, natural_path, natural_duration_s; dev adds slow_path, slow_duration_s, slow_ratio. Test metadata is a separate download.

## Scoring
Checks that make a submission fail:
1. Length ratio must be close to 1.7 for **every** clip. The tolerance is not published.
2. Content: phoneme error rate from a wav2vec 2.0 model, averaged over clips. The threshold is not published.
3. Padding: no silence or other non-speech added at the start or end.

Metrics, averaged over clips:
- **Speaker similarity**: cosine between `microsoft/wavlm-base-plus-sv` embeddings of the output and the human slow clip.
- **Naturalness**: `clip((s - 1) / (r - 1), 0, 1)`, with `s` and `r` the UTMOS22 scores of the output and the human slow clip.

Public leaderboard uses half of the test clips, the final one uses the other half.

Final judging weights four criteria equally: naturalness, clarity, voice match, suitability for a B1 learner. Padding a clip with repeats, silence or noise rules it out.

## Submission
One zip with 1,934 files named `<clip_id>.wav` at the top level: mono, 16-bit PCM, **48 kHz**. Nothing missing, nothing extra. One final submission must be ticked before the deadline.

## Leaderboard snapshot (2026-12-12)
| Rank | Speaker similarity | Naturalness |
|---|---|---|
| 1 | 0.9278 | 0.7795 |
| 4 | 0.9210 | 0.8823 |
| 5 | 0.9191 | 0.9485 |
| 8 | 0.9184 | 0.9484 |

Differences in similarity are very small. 137 people had joined.

## Links
- Overview: https://competitions.mozilladatacollective.com/competitions/6/speaking-fast-and-slow/
- Problem description: https://competitions.mozilladatacollective.com/competitions/6/speaking-fast-and-slow/page/18/
- About / references: https://competitions.mozilladatacollective.com/competitions/6/speaking-fast-and-slow/page/19/
- Rules: https://competitions.mozilladatacollective.com/competitions/6/speaking-fast-and-slow/rules/
- Dev dataset: https://mozilladatacollective.com/datasets/cmvpdp0dq001x07nvr2kl8gqw
- Forum: https://mdc-competitions.discourse.group/c/speaking-fast-and-slow/6
