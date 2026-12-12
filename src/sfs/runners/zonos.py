"""Zonos-v0.1 transformer: speaker embedding + phonemes + a speaking-rate hint.

The model decides itself when to stop, so length varies between candidates.
"""
from functools import lru_cache

import torch

from ..common import RATIO, add_final_punctuation, clip_seed, load_audio
from .base import main

REPO, REVISION = "Zyphra/Zonos-v0.1-transformer", "9d8331fc49cb5ba8aad2bb56cafd809c66598f4e"
FPS = 44_100 / 512
EOS = 1024
NOT_PHONES = set(" ;:,.!?¡¿—…\"«»“”()*~-/\\&ˈˌːˑ'̩_")


def count_phones(ipa):
    return sum(c not in NOT_PHONES for c in ipa)


@lru_cache(maxsize=1)
def load():
    from zonos.model import Zonos

    class BatchZonos(Zonos):
        """Upstream expand()s a batch of N rows to 2N, which only works for N = 1."""

        def _prefill(self, prefix, input_ids, inference_params, cfg_scale):
            if cfg_scale != 1.0:
                input_ids = input_ids.repeat(prefix.shape[0] // input_ids.shape[0], 1, 1)
            hidden = torch.cat([prefix, self.embed_codes(input_ids)], dim=1)
            return self._compute_logits(hidden, inference_params, cfg_scale)

    return BatchZonos.from_pretrained(REPO, revision=REVISION).eval()


def make(params):
    from zonos.conditioning import make_cond_dict, phonemize

    model = load()

    @torch.inference_mode()
    def generate(row, wav, params, n):
        x, sr = load_audio(wav, 44_100)
        seconds = len(x) / sr
        audio = torch.from_numpy(x).float()[None]
        text = add_final_punctuation(row["text"])
        phones = count_phones(phonemize([text], [row["lang"]])[0])
        prefix, total = None, RATIO * seconds
        if params["audio_prefix"]:
            ae = model.autoencoder
            prefix = ae.encode(ae.preprocess(audio, sr)[None].to(model.device)).repeat(n, 1, 1)
            text, phones, total = f"{text} {text}", 2 * phones, (1 + RATIO) * seconds
        rate = min(40.0, params["rate_multiplier"] * phones / total)
        cond = make_cond_dict(text=text, language=row["lang"], speaker=model.make_speaker_embedding(audio, sr),
                              speaking_rate=rate, pitch_std=float(params["pitch_std"]), fmax=22050.0,
                              device=model.device)
        c, u = model.prepare_conditioning(cond).chunk(2)
        torch.manual_seed(clip_seed(row["id"]))

        lengths = torch.full((n,), -1, device=model.device)

        def watch(frame, step, max_steps):
            """Codebook 0 emits the end token at audio frame `step`."""
            ended = (frame[:, 0, 0] == EOS) & (lengths < 0)
            lengths[ended] = step
            return True

        codes = model.generate(torch.cat([c.repeat(n, 1, 1), u.repeat(n, 1, 1)]), audio_prefix_codes=prefix,
                               max_new_tokens=int(FPS * (2 * RATIO * seconds + 1)), cfg_scale=float(params["cfg"]),
                               batch_size=n, sampling_params=dict(min_p=0.1), progress_bar=False,
                               disable_torch_compile=True, callback=watch)
        skip = 0 if prefix is None else prefix.shape[2]
        waves, unfinished = [], 0
        for i in range(n):
            end = codes.shape[2] if lengths[i] < 0 else min(codes.shape[2], skip + int(lengths[i]))
            unfinished += int(lengths[i] < 0)
            if end - skip < 5:
                continue
            # Decode with the prefix so the join is smooth, then cut it off.
            y = model.autoencoder.decode(codes[i : i + 1, :, :end]).reshape(-1)[skip * 512 :]
            waves.append(y.double().cpu().numpy())
        if not waves:
            raise RuntimeError("all candidates were empty")
        return waves, 44_100, {"phones": phones, "rate": rate, "unfinished": unfinished}

    return generate


if __name__ == "__main__":
    main(make)
