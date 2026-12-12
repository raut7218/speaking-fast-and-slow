"""Scores, implemented from the public problem description (not the official scripts)."""
import json

import numpy as np

SV_MODEL = ("microsoft/wavlm-base-plus-sv", "feb593a6c23c1cc3d9510425c29b0a14d2b07b1e")
PHONE_MODEL = ("facebook/wav2vec2-lv-60-espeak-cv-ft", "ae45363bf3413b374fecd9dc8bc1df0e24c3b7f4")
UTMOS_URL = "https://github.com/tarepan/SpeechMOS/releases/download/v1.0.0/utmos22_strong_step7459_v1.pt"


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def naturalness(score, human):
    """Competition formula: output MOS relative to the human recording, limited to 0-1."""
    return float(np.clip((score - 1) / (human - 1), 0, 1))


def collapse_ctc(ids, vocab, blank):
    """Greedy CTC decoding. Vowel length marks are dropped, as in the competition check."""
    out, last = [], None
    for i in ids:
        if i != last and i != blank:
            token = vocab[i].replace("ː", "").replace("ˑ", "")
            if token and not token.startswith("<") and token not in ("|", " "):
                out.append(token)
        last = i
    return out


class Scorer:
    def __init__(self, device):
        import torch
        from huggingface_hub import hf_hub_download
        from speechmos.utmos22.strong.model import UTMOS22Strong
        from transformers import Wav2Vec2ForCTC, WavLMForXVector

        self.torch, self.device = torch, device
        self.sv = WavLMForXVector.from_pretrained(SV_MODEL[0], revision=SV_MODEL[1]).to(device).eval()
        self.phone = Wav2Vec2ForCTC.from_pretrained(PHONE_MODEL[0], revision=PHONE_MODEL[1]).to(device).eval()
        # Read the vocabulary directly: the HF tokenizer would need an espeak install to start.
        with open(hf_hub_download(PHONE_MODEL[0], "vocab.json", revision=PHONE_MODEL[1]), encoding="utf-8") as f:
            self.vocab = {i: t for t, i in json.load(f).items()}
        self.blank = self.phone.config.pad_token_id
        self.mos = UTMOS22Strong()
        self.mos.load_state_dict(torch.hub.load_state_dict_from_url(UTMOS_URL, map_location="cpu", progress=False))
        self.mos.to(device).eval()

    def _wave(self, x16):
        return self.torch.as_tensor(np.asarray(x16), dtype=self.torch.float32, device=self.device)[None]

    def embedding(self, x16):
        with self.torch.inference_mode():
            e = self.sv(self._wave(x16)).embeddings[0]
            return (e / e.norm()).cpu().numpy()

    def phonemes(self, x16):
        x = self._wave(x16)
        x = (x - x.mean()) / (x.std() + 1e-7)  # this model expects normalised input
        with self.torch.inference_mode():
            ids = self.phone(x).logits[0].argmax(-1).tolist()
        return collapse_ctc(ids, self.vocab, self.blank)

    def utmos(self, x16):
        with self.torch.inference_mode():
            return float(self.mos(self._wave(x16), 16_000)[0])
