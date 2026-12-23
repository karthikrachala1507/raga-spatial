# Raga Spatial - core/separator_8stem.py
# 8-stem separation with the custom band-split RNN (core/bsrnn.py),
# trained by training/train_separator.py.
#
# The model works at 16 kHz mono, which on its own would cap every stem at
# 8 kHz. To keep the full 44.1 kHz bandwidth, the model's output is used only
# to decide HOW MUCH of each time-frequency cell belongs to each stem. Those
# shares (soft masks that sum to 1) are then applied to the original 44.1 kHz
# audio. Above 7.5 kHz, where the model cannot see, each stem gets the share
# it holds in the 4-7.5 kHz band at that moment. The stems therefore always
# add back up to the input.
#
# Two modes:
#   hybrid (default): vocals come from BS-Roformer (much stronger on
#                     voice); the custom model splits the instrumental into
#                     the other 7 stems.
#   pure:             all 8 stems come from the custom model.

import os
import sys
import numpy as np
import torch
import soundfile as sf
import soxr

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STEMS_DIR   = os.path.join(BACKEND_DIR, "outputs", "stems")

CATEGORIES = [
    "percussion", "plucked_strings", "bowed_strings",
    "wind", "keys_synth", "vocals", "bass", "folk_texture",
    "hand_percussion",         # models trained before 24 Nov 2026 have the first 8 only
    "guitar", "brass", "synth", "organ", "string_section"
]
LEGACY_8 = CATEGORIES[:8]

if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)
import paths

# Where to look for the trained model, in order. RAGA_SEP8_MODEL overrides.
MODEL_CANDIDATES = [
    # v5 (real-sounding mastered mixes) beat v3 on the 11-song scorecard on 23 Nov 2026
    os.path.join(paths.APP_MODELS_DIR, "separator_v5_best.pt"),
    os.path.join(paths.CHECKPOINTS_DIR, "separator_v5_best.pt"),
    os.path.join(paths.APP_MODELS_DIR, "separator_v3_best.pt"),
    os.path.join(paths.CHECKPOINTS_DIR, "separator_v3_best.pt"),
]

# Flute and other winds: v8 was not good enough to replace v5 overall, but it
# hears a solo flute much better. Only its wind estimate is borrowed. Measured
# on real flute over real backing: wind SI-SDR 14.3 -> about 16 dB, time the flute
# drops out of its stem 4% -> under 1%, and no violin or silence taken for wind.
WIND_CANDIDATES = [
    os.path.join(paths.APP_MODELS_DIR, "separator_v8_best.pt"),
    os.path.join(paths.CHECKPOINTS_DIR, "separator_v8_best.pt"),
]
WIND_GAIN   = 2.0

# Guitar, brass, synth, organ, string section and hand drums come from sw14 (core/sw14.py),
# a pretrained model taught our 14 stems. On songs without the voice neither model is best
# alone, but they make different mistakes: a weighted average per family beats either
# (training/compare_sw14.py). sw14 also divides each family between its members.
SW14_CANDIDATES = [
    os.path.join(paths.APP_MODELS_DIR, "sw14.pt"),
]
FAMILIES = {"percussion": ("hand_percussion",), "plucked_strings": ("guitar",),
            "bowed_strings": ("string_section",), "wind": ("brass",),
            "keys_synth": ("synth", "organ"), "bass": (), "folk_texture": ()}
# how much of a family's total comes from sw14, chosen on the clips that followed the training;
# on 161 untouched mixes: 4.7 -> 7.4 dB (put together), 9.2 -> 9.2 dB (real recordings)
SW14_SHARE = {"percussion": 0.4, "plucked_strings": 0.75, "bowed_strings": 0.5, "wind": 0.75,
              "keys_synth": 0.5, "bass": 0.6, "folk_texture": 0.75}

MODEL_SR    = 16000
CHUNK       = MODEL_SR * 10        # the model was trained on 10 s chunks
CHUNK_HOP   = MODEL_SR * 8         # 2 s overlap between chunks
FB_NFFT     = 4096                 # full-band STFT (93 ms window at 44.1 kHz)
FB_HOP      = 1024
SPLIT_HZ    = 7500.0               # masks from the model below, band shares above
HF_REF_HZ   = 4000.0               # lower edge of the band used for those shares
MIN_SHARE   = 0.005                # stems holding less than 0.5% are treated as absent

_MODEL_CACHE = {}


def find_model():
    override = os.environ.get("RAGA_SEP8_MODEL")
    for path in ([override] if override else []) + MODEL_CANDIDATES:
        if path and os.path.exists(path):
            return path
    return None


def is_available():
    return find_model() is not None


def pick_device():
    """GPU when it has room (training may be using it), otherwise CPU."""
    forced = os.environ.get("RAGA_DEVICE")
    if forced:
        return forced
    if torch.cuda.is_available():
        try:
            free, _ = torch.cuda.mem_get_info()
            if free > 3.0e9:
                return "cuda"
        except Exception:
            pass
    return "cpu"


def find_wind_model():
    if os.environ.get("RAGA_SEP8_MODEL"):          # a chosen model is used on its own
        return None
    return next((p for p in WIND_CANDIDATES if os.path.exists(p)), None)


def find_sw14():
    if os.environ.get("RAGA_SEP8_MODEL") or os.environ.get("RAGA_SW14") == "0":
        return None
    from core import separator_sw
    if separator_sw.find_model() is None:          # the pretrained part it is built on
        return None
    return next((p for p in SW14_CANDIDATES if os.path.exists(p)), None)


def blend_families(estimates, names, new, new_names, share=None):
    """
    estimates: (k, n) of the custom models for names. new: (14, n) from sw14.
    Each family total is a weighted average of both models; sw14 divides it between the
    members. Stems outside the families (the voice) are left alone.
    Returns (estimates, names) with the new members added.
    """
    share  = SW14_SHARE if share is None else share
    window = torch.hann_window(1024)

    def tf(x):
        return torch.stft(torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)),
                          1024, 256, window=window, return_complex=True)
    n = estimates.shape[1]
    estimates, names = list(estimates), list(names)
    for parent, members in FAMILIES.items():
        family = [parent] + [m for m in members if m not in names]
        if parent not in names:
            continue
        i, g   = names.index(parent), share[parent]
        parts  = torch.stack([tf(new[new_names.index(c)][:n]) for c in family])
        whole  = (1.0 - g) * tf(estimates[i]) + g * parts.sum(dim=0)
        power  = parts.abs() ** 2
        gains  = (power / (power.sum(dim=0, keepdim=True) + 1e-12)).sqrt()
        out    = [torch.istft(whole * gains[j], 1024, 256, window=window, length=n).numpy()
                  for j in range(len(family))]
        estimates[i] = out[0]
        estimates += out[1:]
        names     += family[1:]
    return np.stack(estimates), names


def run_sw14(path, source, side, sr, device, n16, progress=None):
    """sw14 on the stereo sound (mid and side given). Returns ((14, n16), stem names)."""
    from core import sw14
    side  = np.zeros_like(source) if side is None else np.pad(side, (0, max(0, len(source) - len(side))))[:len(source)]
    audio = np.stack([source + side, source - side])
    if sr != sw14.SR:
        audio = soxr.resample(audio.T, sr, sw14.SR).T
    model = sw14.load_model(device, path)
    try:
        out = sw14.separate_16k(model, audio, device, progress=progress)
        return np.pad(out, ((0, 0), (0, max(0, n16 - out.shape[1]))))[:, :n16], model.categories
    finally:
        del model
        torch.cuda.empty_cache()


def load_model(device, path=None):
    path = path or find_model()
    if path is None:
        raise FileNotFoundError("No 8-stem model found (separator_v3_best.pt)")
    key = (path, os.path.getmtime(path), device)
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]
    if BACKEND_DIR not in sys.path:
        sys.path.insert(0, BACKEND_DIR)
    from core.bsrnn import BandSplitRNN
    ckpt  = torch.load(path, map_location="cpu")
    cats  = list(ckpt.get("categories") or LEGACY_8)
    model = BandSplitRNN(n_stems=len(cats), **ckpt.get("config", {}))
    model.load_state_dict(ckpt["model"])
    model = model.to(device).eval()
    epoch = int(ckpt.get("epoch", -1)) + 1
    print("[Separator8] Loaded " + path + " (epoch " + str(epoch) + ") on " + device.upper())
    if len(_MODEL_CACHE) >= 3:
        _MODEL_CACHE.clear()
    model.categories = cats
    _MODEL_CACHE[key] = (model, epoch)
    return model, epoch


def infer_16k(model, audio_16k, device, progress=None):
    """Run the model over a whole song in overlapping 10 s chunks. Returns (8, n)."""
    n      = len(audio_16k)
    out    = np.zeros((model.n_stems, n), dtype=np.float32)
    weight = np.zeros(n, dtype=np.float32)
    fade   = CHUNK - CHUNK_HOP
    ramp   = np.linspace(0.0, 1.0, fade, dtype=np.float32)

    starts = list(range(0, max(n - fade, 1), CHUNK_HOP))
    for i, start in enumerate(starts):
        seg = audio_16k[start:start + CHUNK]
        seg_len = len(seg)
        if seg_len < CHUNK:
            seg = np.pad(seg, (0, CHUNK - seg_len))
        with torch.no_grad():
            x = torch.from_numpy(np.ascontiguousarray(seg, dtype=np.float32))[None].to(device)
            y = model(x)[0].float().cpu().numpy()
        w = np.ones(CHUNK, dtype=np.float32)
        if i > 0:
            w[:fade] = ramp
        if i < len(starts) - 1:
            w[-fade:] = ramp[::-1]
        out[:, start:start + seg_len] += y[:, :seg_len] * w[:seg_len]
        weight[start:start + seg_len] += w[:seg_len]
        if progress and (i % 5 == 0 or i == len(starts) - 1):
            progress("8-stem model: chunk " + str(i + 1) + "/" + str(len(starts)))
    return out / np.maximum(weight, 1e-8)


def _stft(x, window):
    return torch.stft(torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)),
                      FB_NFFT, FB_HOP, window=window, return_complex=True)


def fullband_stems(mix, estimates_16k, sr):
    """
    Apply the model's estimates as soft masks to the full-band signal.

    mix           : (n,) mono signal at sr - the signal to split
    estimates_16k : (k, n16) model outputs at 16 kHz for the k stems to split into
    Returns (k, n) stems that sum to mix, and each stem's share of the energy.
    """
    n = len(mix)
    k = estimates_16k.shape[0]
    window  = torch.hann_window(FB_NFFT)
    mix_tf  = _stft(mix, window)
    n_bins  = mix_tf.shape[0]
    split   = min(int(SPLIT_HZ / (sr / FB_NFFT)), n_bins)
    hf_from = int(HF_REF_HZ / (sr / FB_NFFT))

    # power of each estimate below the split, on the same grid as the mix
    power = torch.zeros((k, split, mix_tf.shape[1]), dtype=torch.float32)
    for i in range(k):
        up = soxr.resample(estimates_16k[i], MODEL_SR, sr).astype(np.float32)
        up = np.pad(up, (0, max(0, n - len(up))))[:n]
        power[i] = _stft(up, window)[:split].abs() ** 2

    energy = power.sum(dim=(1, 2))
    shares = (energy / (energy.sum() + 1e-12)).numpy()
    for i in range(k):
        if shares[i] < MIN_SHARE:
            power[i].zero_()                 # absent stem: give its crumbs to the others
    shares = (power.sum(dim=(1, 2)) / (power.sum() + 1e-12)).numpy()

    eps   = 1e-10 * float(power.max()) + 1e-20
    # every present stem gets an equal sliver of eps, so the masks add up to 1 even
    # where all estimates are near zero (hybrid mode: quiet spots left after the voice)
    present = torch.from_numpy((shares > 0).astype(np.float32))
    sliver  = present / present.sum().clamp(min=1.0)
    total   = power.sum(dim=0) + eps

    # share of the upper band per frame, smoothed over ~0.2 s
    hf = power[:, hf_from:split].sum(dim=1)                       # (k, frames)
    hf = torch.nn.functional.avg_pool1d(hf[None], 9, stride=1, padding=4)[0]
    hf_share = (hf + eps * sliver[:, None]) / (hf.sum(dim=0, keepdim=True) + eps)

    stems = np.zeros((k, n), dtype=np.float32)
    mask  = torch.empty((n_bins, mix_tf.shape[1]), dtype=torch.float32)
    for i in range(k):
        if shares[i] <= 0.0:
            continue
        mask[:split] = (power[i] + eps * sliver[i]) / total
        mask[split:] = hf_share[i][None, :]
        stems[i] = torch.istft(mix_tf * mask, FB_NFFT, FB_HOP, window=window,
                               length=n).numpy()
    return stems, shares


def _load_mid_side(path, sr, n):
    """(L+R)/2 and (L-R)/2 of a file; the side is None for a mono file."""
    audio, file_sr = sf.read(path, dtype="float32", always_2d=True)

    def fit(x):
        if file_sr != sr:
            x = soxr.resample(x, file_sr, sr).astype(np.float32)
        return np.pad(x, (0, max(0, n - len(x))))[:n]
    side = None
    if audio.shape[1] > 1:
        side = fit((audio[:, 0] - audio[:, 1]) * 0.5)
        if float(np.abs(side).max()) < 1e-4:
            side = None
    return fit(audio.mean(axis=1)), side


VOICE_HZ       = (200.0, 4000.0)   # where a voice has its body
TREBLE_HZ      = 4000.0
VOICE_HOLD_SEC = 0.15              # consonants before and after a sung note are kept
CLEAN_FLOOR    = 0.12              # about -18 dB: turned down, never cut dead


def clean_voice(voice, sr, side=None):
    """
    Remove treble that is not the singer from a voice stem.

    Between sung notes the treble of a separated voice is hiss and cymbal bleed,
    so it is turned down wherever the body of the voice is silent. During singing,
    the part of the treble that never changes (hiss) is subtracted. What is taken
    out is returned, so it can go back to the instruments and nothing is lost.
    Returns (voice, side, removed, removed_side).
    """
    n_fft, hop = 2048, 512
    window = torch.hann_window(n_fft)

    def tf(x):
        return torch.stft(torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)),
                          n_fft, hop, window=window, return_complex=True)
    spec  = tf(voice)
    power = (spec.abs() ** 2).numpy()
    freqs = np.arange(power.shape[0]) * sr / n_fft
    body  = power[(freqs >= VOICE_HZ[0]) & (freqs < VOICE_HZ[1])].sum(axis=0)
    loud  = float(np.percentile(body, 95))
    if loud <= 1e-9:
        return voice, side, np.zeros_like(voice), None if side is None else np.zeros_like(side)

    from scipy.ndimage import maximum_filter1d, uniform_filter1d, uniform_filter
    hold  = max(1, int(VOICE_HOLD_SEC * sr / hop))
    level = 10.0 * np.log10(maximum_filter1d(body, 2 * hold + 1) / loud + 1e-9)
    # treble closes from -28 to -40 dB below the singing, everything from -45 to -60
    treble_open = uniform_filter1d(np.clip((level + 40.0) / 12.0, 0.0, 1.0), 5)
    all_open    = uniform_filter1d(np.clip((level + 60.0) / 15.0, 0.0, 1.0), 5)

    gain   = np.tile(CLEAN_FLOOR + (1.0 - CLEAN_FLOOR) * all_open, (len(freqs), 1)).astype(np.float32)
    ramp   = np.clip((freqs - TREBLE_HZ * 0.8) / (TREBLE_HZ * 0.4), 0.0, 1.0)[:, None]
    gate   = CLEAN_FLOOR + (1.0 - CLEAN_FLOOR) * treble_open
    singing = level > -28.0
    if singing.sum() > 40:
        noise  = np.percentile(power[:, singing], 10, axis=1, keepdims=True)
        local  = uniform_filter(power, size=(3, 3))
        steady = np.clip(1.0 - 2.0 * noise / (local + 1e-12), CLEAN_FLOOR, 1.0)
    else:
        steady = 1.0
    gain *= (1.0 - ramp) + ramp * np.maximum(gate[None, :] * steady, CLEAN_FLOOR)
    gain  = torch.from_numpy(gain.astype(np.float32))

    def apply(s, x):
        return torch.istft(s * gain, n_fft, hop, window=window, length=len(x)).numpy()
    out = apply(spec, voice)
    if side is None:
        return out, None, voice - out, None
    out_side = apply(tf(side), side)
    return out, out_side, voice - out, side - out_side


def separate_8stems(audio, sr, job_id, vocals_path=None, instrumental_path=None,
                    progress=None, side=None):
    """
    Split a song into the category stems at full bandwidth.

    audio : mono signal at sr (44.1 kHz in the pipeline)
    vocals_path / instrumental_path : BS-Roformer outputs -> hybrid mode.
    side  : (L-R)/2 of the song at the same scale as audio, for the stereo ambience
            in pure mode (hybrid mode takes it from the BS-Roformer files)
    Returns {"mode", "model_epoch", "device", "paths": {stem: wav}, "audio": {stem: array}}
    """
    os.makedirs(STEMS_DIR, exist_ok=True)
    device       = pick_device()
    model, epoch = load_model(device)
    n            = len(audio)
    hybrid       = bool(vocals_path and instrumental_path
                        and os.path.exists(vocals_path)
                        and os.path.exists(instrumental_path))

    if hybrid:
        vocals, vocal_side = _load_mid_side(vocals_path, sr, n)
        source, side       = _load_mid_side(instrumental_path, sr, n)
        vocals, vocal_side, extra, extra_side = clean_voice(vocals, sr, vocal_side)
        source = source + extra                     # not the voice: back to the instruments
        if extra_side is not None:
            side = extra_side if side is None else side + extra_side
        names  = [c for c in model.categories if c != "vocals"]
    else:
        vocals, vocal_side = None, None
        source = np.asarray(audio, dtype=np.float32)
        names  = list(model.categories)

    print("[Separator8] Mode: " + ("hybrid" if hybrid else "pure")
          + " | " + str(round(n / sr, 1)) + "s | device " + device.upper())
    source_16k = soxr.resample(source, sr, MODEL_SR).astype(np.float32)
    estimates  = infer_16k(model, source_16k, device, progress)
    wind_path = find_wind_model()
    if wind_path and "wind" in names and wind_path != find_model():
        try:
            helper, _ = load_model(device, wind_path)
            extra = infer_16k(helper, source_16k, device)
            estimates[model.categories.index("wind")] = \
                WIND_GAIN * extra[helper.categories.index("wind")]
        except Exception as e:
            print("[Separator8] Wind helper not used (" + str(e) + ")")
    estimates  = estimates[[model.categories.index(c) for c in names]]
    sw14_path = find_sw14()
    if sw14_path and device == "cuda":             # minutes per song on a CPU
        try:
            if progress:
                progress("14-stem model: guitar, brass, synth, organ, strings, hand drums...")
            new, new_names = run_sw14(sw14_path, source, side, sr, device, estimates.shape[1], progress)
            estimates, names = blend_families(estimates, names, new, new_names)
        except Exception as e:
            print("[Separator8] 14-stem model not used (" + str(e) + ")")
    stems, shares = fullband_stems(source, estimates, sr)

    audio_out = {name: stems[i] for i, name in enumerate(names)}
    for name in CATEGORIES:                       # a model without this stem: silence
        if name not in audio_out and name != "vocals":
            audio_out[name] = np.zeros(n, dtype=np.float32)
    if hybrid:
        audio_out["vocals"] = vocals

    # Stereo ambience of each stem: the same masks on (L-R)/2. The mono stems carry
    # (L+R)/2, so together they give back the width of the recording.
    sides = {}
    if side is not None and float(np.abs(side).max()) >= 1e-4:
        side = np.pad(side, (0, max(0, n - len(side))))[:n].astype(np.float32)
        side_stems, _ = fullband_stems(side, estimates, sr)
        sides = {name: side_stems[i] for i, name in enumerate(names)}
    if vocal_side is not None:
        sides["vocals"] = vocal_side
    if not hybrid:
        voice, voice_side, extra, extra_side = clean_voice(audio_out["vocals"], sr, sides.get("vocals"))
        host = max((c for c in names if c != "vocals"), key=lambda c: float(np.sum(audio_out[c] ** 2)))
        audio_out["vocals"], audio_out[host] = voice, audio_out[host] + extra
        if extra_side is not None:
            sides["vocals"], sides[host] = voice_side, sides[host] + extra_side

    paths = {}
    for name in CATEGORIES:
        path = os.path.join(STEMS_DIR, job_id + "_" + name + ".wav")
        sf.write(path, np.clip(audio_out[name], -1.0, 1.0), sr, subtype="PCM_16")
        paths[name] = path
    print("[Separator8] Instrument shares: "
          + ", ".join(names[i] + " " + str(round(float(shares[i]) * 100)) + "%"
                      for i in range(len(names))))

    # for real_motion: these masks are applied to the stereo original, which still
    # contains the voice, so in hybrid mode the voice estimate is the real vocals
    motion_names, motion_est = list(names), estimates
    if hybrid:
        voc16 = soxr.resample(vocals, sr, MODEL_SR).astype(np.float32)[:estimates.shape[1]]
        voc16 = np.pad(voc16, (0, estimates.shape[1] - len(voc16)))
        motion_names = names + ["vocals"]
        motion_est   = np.concatenate([estimates, voc16[None]], axis=0)

    return {
        "mode":        "hybrid" if hybrid else "pure",
        "model_epoch": epoch,
        "device":      device,
        "paths":       paths,
        "audio":       audio_out,
        "estimates_16k": motion_est,          # for real_motion: masks reused on L and R
        "names":         motion_names,
        "sides":         sides,               # {stem: (L-R)/2}, empty for a mono song
    }
