# Zonos-v0.1 and ZipVoice for 1.7x slowing

Sources: source code of both repos, the ZipVoice paper (arXiv 2506.13053), the Zonos README, conditioning guide and release post. Facts read on 2026-12-12.

Neither model stretches audio. Both **re-synthesise** the sentence from its text in the voice of the input clip.

| | Zonos-v0.1 (transformer) | ZipVoice |
|---|---|---|
| Type | Autoregressive token LM | Non-autoregressive flow matching |
| Size | 1.6B parameters | 123M parameters |
| Training data | about 200k hours, not itemised | Emilia, 100k hours (a LibriTTS variant also exists) |
| Text input | eSpeak phonemes, `en-us` / `en-gb` | Text tokens, Zipformer text encoder |
| Voice input | 128-d speaker embedding, optional audio prefix | Prompt audio mel **plus its transcript** |
| Audio representation | 9 DAC codebooks with delay pattern, about 86 frames/s | Mel frames, about 94 frames/s |
| Decoder to waveform | DAC, 44.1 kHz | Vocos, **24 kHz** |
| Length control | `speaking_rate` in phonemes/s: a hint, stops at its own EOS | `duration="real"` with `features_lens`: **exact** |
| Training code | Not released | Released, with a fine-tune recipe |
| Weight licence | Apache-2.0 | None stated on the model card (code is Apache-2.0) |

## ZipVoice
1. The text encoder embeds prompt transcript + target text.
2. Average upsampling spreads the tokens evenly over the total number of frames.
3. The flow-matching decoder fills in the target frames, conditioned on the prompt mel, over a few Euler steps.
4. Vocos turns the mel into 24 kHz audio.

For this task, prompt = input clip, prompt text = target text = its sentence, target frames = 1.7 x input frames. The model then chooses how to distribute the time, which is the non-uniform timing the competition asks for.

**Alignment problem at 1.7x.** The released code spreads tokens evenly over prompt *and* target together. With the same sentence in both and a target 1.7x as long, each copy gets half of the 2.7 units, so the prompt's copy runs about 0.35 prompt-lengths into the output. It also rounds frames per token down and leaves the rest as silence at the end. Expected symptom: the sentence's last words repeated at the start. Variant B3 aligns the two parts separately to test this.

Other risks: even token spreading is only an initial guess and 1.7x may be unusual for it; content above 12 kHz is lost; one fast, short prompt pulls the output towards the fast style.

## Zonos-v0.1
1. The input clip becomes a speaker embedding.
2. Phonemes, embedding, speaking rate, pitch variation, fmax, emotion and language form a conditioning prefix.
3. The transformer samples DAC tokens with classifier-free guidance until codebook 0 emits EOS.
4. DAC decodes to 44.1 kHz.

For this task, `speaking_rate = phonemes / (1.7 x input seconds)`. Length is random, so generate several candidates, keep the one closest to target, then correct the small remaining error with a pitch-preserving stretch.

Risks: clips average 2.3 s while Zyphra suggests 5-30 s for cloning; skipped or repeated words; best-of-N costs time.

## Prize-eligibility notes
- Zonos: Apache-2.0, though its training data is not disclosed in detail.
- ZipVoice: weight licence needs confirming with the authors. The Emilia-trained checkpoint should be checked against Emilia's own terms. The LibriTTS checkpoint is the fallback.

## What I expect
ZipVoice should win on length accuracy and speed. Zonos keeps more bandwidth (44.1 vs 24 kHz), but WavLM and UTMOS22 both work on 16 kHz audio, so that should only matter to human judges, not to the scores. Speaker similarity is the open question. These are predictions, not results.
