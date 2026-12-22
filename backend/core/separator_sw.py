# Raga Spatial - core/separator_sw.py
# BS-Roformer SW: a ready-made 6-stem model (vocals, drums, bass, guitar, piano, other),
# 44.1 kHz stereo. Source: huggingface.co/enerjazzer/BS-ROFO-SW-Fixed, licence unclear
# (one source says CC BY-NC-SA), so treat it as non-commercial.
# NOT used by the app yet: training/compare_sw.py decides whether it is worth it.

import os
import re
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import paths

SW_CANDIDATES = [
    os.path.join(paths.APP_MODELS_DIR, "BS-Rofo-SW-Fixed.ckpt"),
    os.path.join(paths.DATA_DIR, "downloads", "bs_rofo_sw", "BS-Rofo-SW-Fixed.ckpt"),
]
STEMS = ["bass", "drums", "other", "vocals", "guitar", "piano"]    # order of the model's outputs
SR    = 44100


def find_model():
    return next((p for p in SW_CANDIDATES if os.path.exists(p)), None)


def _bs_roformer_class():
    """The package's __init__ also loads the mel variant (librosa, numba: 40 s on this
    disk). Only the module that is needed is imported here."""
    import importlib.util
    import types
    if "bs_roformer" not in sys.modules:
        spec = importlib.util.find_spec("bs_roformer")
        package = types.ModuleType("bs_roformer")
        package.__path__ = list(spec.submodule_search_locations)
        sys.modules["bs_roformer"] = package
        try:
            from bs_roformer.bs_roformer import BSRoformer
        finally:
            del sys.modules["bs_roformer"]         # others still get the full package
        return BSRoformer
    from bs_roformer.bs_roformer import BSRoformer
    return BSRoformer


def load_model(device, path=None):
    BSRoformer = _bs_roformer_class()
    path = path or find_model()
    if path is None:
        raise FileNotFoundError("BS-Rofo-SW-Fixed.ckpt not found")
    model = BSRoformer(dim=256, depth=12, stereo=True, num_stems=len(STEMS),
                       time_transformer_depth=1, freq_transformer_depth=1,
                       dim_head=64, heads=8, mask_estimator_depth=2,
                       stft_hop_length=512, num_residual_streams=1)
    for module in model.modules():                 # the checkpoint predates these layers
        if hasattr(module, "to_value_residual_mix"):
            module.to_value_residual_mix = None
    state = torch.load(path, map_location="cpu", weights_only=True)
    state = {re.sub(r"^(layers\.\d+\.\d+\.layers\.\d+\.\d+)\.", r"\g<1>.branch.", k): v
             for k, v in state.items()}
    model.load_state_dict(state)                   # strict: a wrong checkpoint must fail loudly
    return model.to(device).eval()


def separate(model, audio, device, chunk=352800):
    """audio: (2, n) float32 at 44.1 kHz. Returns {stem: (2, n)}."""
    n      = audio.shape[-1]
    hop    = chunk // 2
    padded = np.pad(audio, ((0, 0), (hop, hop + chunk)))
    window = np.hanning(chunk + 1)[:-1].astype(np.float32)      # halves add up to exactly 1
    out    = np.zeros((len(STEMS), 2, padded.shape[-1]), dtype=np.float32)
    for start in range(0, n + hop, hop):
        x = torch.from_numpy(padded[None, :, start:start + chunk].copy()).to(device)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
            y = model(x)[0].float().cpu().numpy()
        k = min(y.shape[-1], chunk)
        out[:, :, start:start + k] += y[:, :, :k] * window[:k]
    out = out[:, :, hop:hop + n]
    return dict(zip(STEMS, out))
