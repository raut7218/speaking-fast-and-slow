"""ZipVoice: the clip is the voice prompt, its own sentence is the target, and the
number of output frames is set to exactly 1.7x the input.

This calls model.sample directly. The repo's command-line wrapper splits text into
chunks and derives the length from a speed factor, which we do not want here.

align = "average" is the released behaviour: tokens are spread evenly over prompt and
target together. At 1.7x the prompt's tokens then reach past the prompt, into the
output. align = "split" spreads them inside each part separately.
"""
import json
import math
from functools import lru_cache

import numpy as np
import torch
from huggingface_hub import hf_hub_download

from ..common import RATIO, add_final_punctuation, clip_seed, load_audio, split_alignment
from .base import main

REPO, REVISION = "k2-fsa/ZipVoice", "889dd609a42f0de9cf9aac335eae42677becb1b9"
SR, HOP, FEAT_SCALE, TARGET_RMS = 24_000, 256, 0.1, 0.1
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@lru_cache(maxsize=1)
def load(checkpoint):
    from vocos import Vocos
    from zipvoice.models.zipvoice import ZipVoice
    from zipvoice.tokenizer.tokenizer import EmiliaTokenizer, LibriTTSTokenizer
    from zipvoice.utils.checkpoint import load_checkpoint
    from zipvoice.utils.feature import VocosFbank

    class AlignedZipVoice(ZipVoice):
        align = "average"

        def forward_text_inference_gt_duration(self, tokens, features_lens, prompt_tokens, prompt_features_lens):
            if self.align == "average":
                return super().forward_text_inference_gt_duration(tokens, features_lens, prompt_tokens, prompt_features_lens)
            # All rows are candidates for the same clip, so they share one alignment.
            embed, _ = self.forward_text_embed([p + t for p, t in zip(prompt_tokens, tokens)])
            index = split_alignment(len(prompt_tokens[0]), len(tokens[0]), int(prompt_features_lens[0]), int(features_lens[0]))
            mask = torch.zeros(len(tokens), len(index), dtype=torch.bool, device=embed.device)
            return embed[:, torch.from_numpy(index).to(embed.device)], mask

    get = lambda f: hf_hub_download(REPO, f"{checkpoint}/{f}", revision=REVISION)
    tokenizer = (LibriTTSTokenizer if checkpoint.endswith("libritts") else EmiliaTokenizer)(token_file=get("tokens.txt"))
    with open(get("model.json")) as f:
        config = json.load(f)
    assert config["feature"]["sampling_rate"] == SR
    model = AlignedZipVoice(**config["model"], vocab_size=tokenizer.vocab_size, pad_id=tokenizer.pad_id)
    load_checkpoint(filename=get("model.pt"), model=model, strict=True)
    vocoder = Vocos.from_pretrained("charactr/vocos-mel-24khz")
    return model.to(DEVICE).eval(), tokenizer, vocoder.to(DEVICE).eval(), VocosFbank()


def make(params):
    model, tokenizer, vocoder, fbank = load(params["checkpoint"])

    model.align = params["align"]

    @torch.inference_mode()
    def generate(row, wav, params, n):
        x, _ = load_audio(wav, SR)
        frames = math.ceil(RATIO * len(x) / HOP)
        rms = float(np.sqrt(np.mean(x**2)))
        gain = max(1.0, TARGET_RMS / rms)
        # Optional silence after the prompt keeps its last sound out of the output.
        prompt = np.concatenate([x * gain, np.zeros(int(params["prompt_silence"] * SR))])
        feats = fbank.extract(torch.from_numpy(prompt).float()[None], SR).to(DEVICE)[None] * FEAT_SCALE
        # A new list per call: the LibriTTS tokenizer edits its argument in place.
        ids = tokenizer.texts_to_token_ids([add_final_punctuation(row["text"])])[0]
        torch.manual_seed(clip_seed(row["id"]))
        mel, lens, _, _ = model.sample(
            tokens=[ids] * n, prompt_tokens=[ids] * n, prompt_features=feats.repeat(n, 1, 1),
            prompt_features_lens=torch.full((n,), feats.size(1), device=DEVICE),
            features_lens=torch.full((n,), frames, device=DEVICE), duration="real",
            num_step=params["num_step"], guidance_scale=params["guidance"], t_shift=0.5)
        assert int(lens.min()) == int(lens.max()) == frames
        audio = vocoder.decode(mel.permute(0, 2, 1) / FEAT_SCALE).reshape(n, -1).clamp(-1, 1)
        return list((audio / gain).double().cpu().numpy()), SR, {"tokens": len(ids)}

    return generate


if __name__ == "__main__":
    main(make)
