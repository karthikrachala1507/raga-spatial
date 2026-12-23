# Raga Spatial - core/sw14.py
# 14 stems on top of the pretrained BS-Roformer SW (6 stems, see separator_sw.py).
# Our own BSRNN stopped improving: five fine-tunes (v4-v8) stayed within 0.1 dB of v3
# on held-out songs. Here the pretrained trunk is kept, its last blocks are trained,
# and every stem's output layer starts as a copy of the closest pretrained stem.
# The training clips are 16 kHz, so masks cover the bands below 8.3 kHz only.

import os
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core import separator_sw as sw

SR      = 44100
N_BANDS = 52                                       # the first 52 bands = 384 bins
WIDTHS  = [2] * 24 + [4] * 12 + [12] * 8 + [24] * 8
N_BINS  = sum(WIDTHS)
GROUPS  = [(0, 24, 2), (24, 36, 4), (36, 44, 12), (44, 52, 24)]     # first band, last band, bins
START   = {"percussion": "drums", "hand_percussion": "drums", "plucked_strings": "guitar",
           "guitar": "guitar", "bowed_strings": "other", "string_section": "other", "wind": "other",
           "brass": "other", "keys_synth": "piano", "organ": "piano", "synth": "other",
           "vocals": "vocals", "bass": "bass", "folk_texture": "other"}


class SW14(nn.Module):
    def __init__(self, categories, trainable_blocks=3, base=None):
        super().__init__()
        base = base or sw.load_model("cpu")
        self.categories = list(categories)
        self.n_frozen   = len(base.layers) - trainable_blocks
        self.band_split, self.layers, self.final_norm = base.band_split, base.layers, base.final_norm
        self.parent = [sw.STEMS.index(START[c]) for c in self.categories]
        first = [[base.mask_estimators[p].to_freqs[b][0][0] for p in range(6)] for b in range(N_BANDS)]
        last  = [[base.mask_estimators[p].to_freqs[b][0][2] for p in range(6)] for b in range(N_BANDS)]
        self.register_buffer("hid_w", torch.stack([torch.stack([m.weight.data for m in r]) for r in first]))
        self.register_buffer("hid_b", torch.stack([torch.stack([m.bias.data for m in r]) for r in first]))
        pick = lambda b, k: torch.stack([getattr(last[b][p], k).data for p in self.parent])
        self.out_w = nn.ParameterList([nn.Parameter(torch.stack([pick(b, "weight") for b in range(s, e)]))
                                       for s, e, _ in GROUPS])
        self.out_b = nn.ParameterList([nn.Parameter(torch.stack([pick(b, "bias") for b in range(s, e)]))
                                       for s, e, _ in GROUPS])
        for p in list(self.band_split.parameters()) + list(self.layers[:self.n_frozen].parameters()):
            p.requires_grad_(False)
        self.register_buffer("window", torch.hann_window(2048), persistent=False)

    def _blocks(self, x, blocks):
        for time_block, freq_block in blocks:
            b, t, f, d = x.shape
            y = time_block(x.transpose(1, 2).reshape(b * f, t, d))[0]
            x = y.reshape(b, f, t, d).transpose(1, 2)
            x = freq_block(x.reshape(b * t, f, d))[0].reshape(b, t, f, d)
        return x

    def _heads(self, x, g):
        """Masks of one band group for all stems: (b, stem, t, bins, channel, 2)."""
        (s, e, bins), w, bias = GROUPS[g], self.out_w[g], self.out_b[g]
        h = torch.tanh(torch.einsum("btkd,kphd->btkph", x[:, :, s:e], self.hid_w[s:e]) + self.hid_b[s:e])
        y = torch.stack([torch.einsum("btkh,koh->btko", h[:, :, :, p], w[:, i]) + bias[:, i]
                         for i, p in enumerate(self.parent)], dim=1)               # b, stem, t, band, out
        y = nn.functional.glu(y.float(), dim=-1)
        return y.reshape(x.shape[0], len(self.parent), x.shape[1], (e - s) * bins, 2, 2)

    def _run(self, fn, *args):
        """In training, recompute instead of storing: slower by a little, far less GPU memory."""
        if self.training and torch.is_grad_enabled():
            return checkpoint(fn, *args, use_reentrant=False)
        return fn(*args)

    def forward(self, audio):                      # (batch, 2, samples) at 44.1 kHz
        b, _, n = audio.shape
        with torch.autocast("cuda", enabled=False):
            spec = torch.stft(audio.float().reshape(b * 2, n), 2048, 512, window=self.window,
                              return_complex=True).reshape(b, 2, 1025, -1)
        t = spec.shape[-1]
        x = torch.view_as_real(spec).permute(0, 3, 2, 1, 4).reshape(b, t, -1)     # bins, then channels
        with torch.no_grad():
            x = self._blocks(self.band_split(x), self.layers[:self.n_frozen])
        for block in self.layers[self.n_frozen:]:
            x = self._run(lambda y, blk=block: self._blocks(y, [blk]), x)
        x = self.final_norm(x)[:, :, :N_BANDS]
        masks = [self._run(self._heads, x, g) for g in range(len(GROUPS))]
        mask = torch.view_as_complex(torch.cat(masks, dim=3).contiguous())        # b, stem, t, bin, ch
        with torch.autocast("cuda", enabled=False):
            est  = mask.permute(0, 1, 4, 3, 2) * spec[:, None, :, :N_BINS]
            est  = nn.functional.pad(est, (0, 0, 0, 1025 - N_BINS))
            out  = torch.istft(est.reshape(-1, 1025, t), 2048, 512, window=self.window, length=n)
        return out.reshape(b, len(self.parent), 2, n)

    def trained_state(self):
        keep = {k for k, p in self.named_parameters() if p.requires_grad}
        return {k: v for k, v in self.state_dict().items() if k in keep}


def resample(x, n_out):
    """Exact band-limited resampling with one FFT; differentiable, any device."""
    n = x.shape[-1]
    s = torch.fft.rfft(x.float())
    m = n_out // 2 + 1
    s = s[..., :m] if m <= s.shape[-1] else nn.functional.pad(s, (0, m - s.shape[-1]))
    return torch.fft.irfft(s, n=n_out) * (n_out / n)


MODEL_SR = 16000                                   # the masks end at 8.3 kHz, so estimates are kept at 16 kHz
PIECE    = 4                                       # seconds; the model was trained on 4 s and gets worse on longer pieces


def load_model(device, path):
    ck    = torch.load(path, map_location="cpu")
    model = SW14(ck["categories"], ck["blocks"])
    left  = model.load_state_dict(ck["model"], strict=False)
    if left.unexpected_keys:
        raise ValueError("not an sw14 checkpoint: " + ", ".join(left.unexpected_keys[:3]))
    return model.to(device).eval()


def separate_16k(model, audio, device, batch=2, progress=None):
    """
    audio: (2, n) float32 at 44.1 kHz. Returns (stems, n16): the middle (L+R)/2 of every
    stem at 16 kHz. Pieces of 4 s overlap by half and are cross-faded.
    """
    n, size, hop = audio.shape[-1], PIECE * SR, PIECE * SR // 2
    size16, hop16 = PIECE * MODEL_SR, PIECE * MODEL_SR // 2
    n16    = int(np.ceil(n * MODEL_SR / SR))
    starts = list(range(0, n + hop, hop))          # the first piece starts half a piece early
    padded = np.pad(audio.astype(np.float32), ((0, 0), (hop, hop + size)))
    window = np.hanning(size16 + 1)[:-1].astype(np.float32)     # halves add up to exactly 1
    out    = np.zeros((len(model.categories), len(starts) * hop16 + size16), dtype=np.float32)
    for i in range(0, len(starts), batch):
        x = torch.from_numpy(np.stack([padded[:, s:s + size] for s in starts[i:i + batch]])).to(device)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            y = resample(model(x).mean(2), size16).cpu().numpy()
        for j in range(len(x)):
            out[:, (i + j) * hop16:(i + j) * hop16 + size16] += y[j] * window
        if progress and i % (10 * batch) == 0:
            progress("14-stem model: %d%%" % (100 * i // len(starts)))
    return out[:, hop16:hop16 + n16]
