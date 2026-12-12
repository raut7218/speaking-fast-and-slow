# Rules that affect this project

Own-words summary, 2026-12-12. Full text: https://competitions.mozilladatacollective.com/competitions/6/speaking-fast-and-slow/rules/

## Open conflict: voice cloning
The **dev dataset page** forbids cloning the speakers' voices or training models that imitate them.
The **competition page** says the dev set may be used to train and develop a solution.

Zonos-v0.1 and ZipVoice are both zero-shot voice-cloning TTS models, so:

| Use | Status |
|---|---|
| Fine-tune either model on dev recordings | Conflicts with the dev dataset terms as written |
| Zero-shot: give a dev clip to the model as voice prompt | **Unclear.** Asked on the forum 2026-12-11 (topic 73), no staff answer yet |
| Zero-shot on test clips | Same forum question, also unanswered |
| Train or evaluate on openly licensed speech instead | Outside the dev terms; external-data rules below apply |

## Coding assistants and hosted services
- Hosted coding assistants are allowed, but the data, and unpublished material derived from it, must not be disclosed to them.
- The rules define "Data" to include code supplied by the organisers (trimming and scoring scripts).
- Staff confirmed (topic 67, 2026-12-10) that aggregate metrics may be shared with an assistant. Audio, sentence text and per-clip outputs may not.
- Competition data must not go to hosted models or inference APIs.
- Whether a private cloud notebook may hold the dev data was asked on 2026-12-11 (topic 71), no staff answer yet. This covers Colab and Drive.

Working practice here: anything Claude can see (notebook output, logs, repo) carries aggregates only. Data and official scripts stay out of git.

## Models and external data
- Weights must be public, licensed for this use, and run in an environment we control.
- External training data needs a suitable licence and must be on MDC by the end of the competition.
- Winners release code under MPL-2.0 and must supply everything needed to reproduce the result.

## Test data
- Process every test clip independently and automatically. No pseudo-labelling or unsupervised learning on the test set.
- The `sentence` column may be used as model input (staff, topic 67).

## Code sharing
- Private sharing outside the team is forbidden. Public sharing is allowed and counts as MPL-licensed.

## Eligibility
- 18 or older, individuals only, one account each, one team each. US-sanctioned territories are excluded, and people in Russia cannot win prizes.
