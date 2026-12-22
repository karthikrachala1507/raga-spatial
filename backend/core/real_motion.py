"""
Raga Spatial - real_motion.py
Decides IF a song wants motion, WHERE in the timeline, and HOW the sound moves.

A stem moves only during a passage where it really leads the music:
  - a melodic stem (flute / wind, plucked, bowed, keys) is prominent while the
    voice is resting, for at least MIN_PHRASE_SEC, and
  - it is playing a tune that goes up and down (a held note or drone stays put),
  - or the original recording itself pans that stem in the passage.

The movement follows the music: the source swings with the pitch of the phrase
(higher notes to one side, lower notes to the other) plus whatever panning the
original has, so no two passages move alike. Only one stem moves at a time, the
strongest passages win, and at most MAX_COVERAGE of the song has motion. A song
with no such passage gets no motion at all.

Vocals, bass and drums are never moved.
"""
import numpy as np

HOP_SEC       = 1.0
SPREAD_MIN    = 0.20
SWING         = 0.25
MOVING_FRAC   = 0.50
MIN_SHARE     = 0.05
AZ_PER_PAN    = 85.0
AZ_MAX        = 100.0
SMOOTH_SEC    = 2.0
MIN_EVENT_SEC = 2.0
MELODIC       = ("wind", "plucked_strings", "guitar", "bowed_strings", "brass", "keys_synth", "synth",
                 "organ", "string_section")
MOVE_WEIGHT   = {"wind": 1.3, "plucked_strings": 1.1, "guitar": 1.0,
                 "bowed_strings": 1.0, "brass": 1.0, "keys_synth": 0.7, "synth": 0.8,
                 "organ": 0.7, "string_section": 0.8}

FRAME_SEC      = 0.1
MIN_PHRASE_SEC = 4.0
MAX_GAP_SEC    = 2.5       # breaths inside a phrase do not end it
MAX_PHRASE_SEC = 30.0
LEAD_RATIO     = 0.35      # stem power vs the other melodic + folk stems
VOICE_RATIO    = 0.5       # voice must be quieter than this times the stem
MIN_VOICED     = 0.45      # share of frames with a clear pitch
MIN_RANGE_ST   = 3.0       # semitones: less than this is a held note or drone
MAX_COVERAGE   = 0.45      # of the song
SPACING_SEC    = 4.0       # rest between two moving passages
SWEEP_MIN      = 45.0      # degrees either side of the stem's place
SWEEP_MAX      = 85.0
MAX_SPEED      = 110.0      # degrees per second
EASE_SEC       = 1.5


def _pan_series(l, r, sr):
    hop = int(HOP_SEC * sr)
    n = len(l) // hop
    if n < 4:
        return np.zeros(0), np.zeros(0)
    pl = (l[:n * hop].reshape(n, hop) ** 2).sum(axis=1)
    pr = (r[:n * hop].reshape(n, hop) ** 2).sum(axis=1)
    return (pr - pl) / (pr + pl + 1e-12), pr + pl


def analyse_stem(stem_l, stem_r, sr):
    """Returns dict(moving, spread, frac, pan_dev (per HOP_SEC), loud) or None."""
    pan, en = _pan_series(stem_l, stem_r, sr)
    if len(pan) < 8:
        return None
    loud = en > 0.05 * np.median(en + 1e-12)
    if loud.sum() < 8:
        return None
    k = int(round(4.0 / HOP_SEC))
    idx = [j for j in range(len(pan) - k) if loud[j:j + k].all()]
    if not idx:
        return None
    sw = np.array([pan[j:j + k].max() - pan[j:j + k].min() for j in idx])
    frac = float((sw > SWING).mean())
    spread = float(pan[loud].std())
    centre = float(np.median(pan[loud]))
    dev = np.where(loud, pan - centre, 0.0)
    ker = np.ones(max(1, int(SMOOTH_SEC / HOP_SEC))) / max(1, int(SMOOTH_SEC / HOP_SEC))
    dev = np.convolve(dev, ker, mode="same")
    swing_t = np.zeros(len(pan), bool)
    for j, s in zip(idx, sw):
        if s > SWING:
            swing_t[j:j + k] = True
    return {"moving": spread >= SPREAD_MIN and frac >= MOVING_FRAC,
            "spread": spread, "frac": frac, "dev": dev, "swing_t": swing_t}


def _frame_power(x, sr):
    hop = int(FRAME_SEC * sr)
    n = len(x) // hop
    return (np.asarray(x[:n * hop], dtype=np.float64).reshape(n, hop) ** 2).mean(axis=1)


def _smooth(x, width):
    width = max(1, int(width))
    return np.convolve(x, np.ones(width) / width, mode="same")


def find_phrases(audio, name, sr):
    """[(start_sec, end_sec, dominance)] where stem `name` leads while the voice rests."""
    power = {k: _smooth(_frame_power(v, sr), 1.0 / FRAME_SEC) for k, v in audio.items()}
    own = power[name]
    zero = np.zeros_like(own)
    others = sum((power[k] for k in MELODIC + ("folk_texture",) if k in power and k != name), zero)
    voice = power.get("vocals", zero)
    total = sum(power.values(), zero)
    floor = 0.01 * np.percentile(total, 95)                    # -20 dB under the loud parts
    lead = (own > floor) & (own > LEAD_RATIO * others) & (voice < VOICE_RATIO * own)

    runs, i, n = [], 0, len(lead)
    while i < n:
        if not lead[i]:
            i += 1
            continue
        j = i
        while j < n and lead[j]:
            j += 1
        if runs and (i - runs[-1][1]) * FRAME_SEC <= MAX_GAP_SEC:
            runs[-1][1] = j
        else:
            runs.append([i, j])
        i = j

    phrases = []
    for i, j in runs:
        while (j - i) * FRAME_SEC >= MIN_PHRASE_SEC:           # long solos are split
            k = min(j, i + int(MAX_PHRASE_SEC / FRAME_SEC))
            dom = float(np.mean(own[i:k] / (own[i:k] + others[i:k] + voice[i:k] + 1e-20)))
            phrases.append((i * FRAME_SEC, k * FRAME_SEC, dom))
            i = k
    return phrases


def melody_of(segment, sr, name):
    """(semitone curve, seconds per value, voiced share, range) of a phrase."""
    import librosa
    import soxr
    rate, hop = 16000, 512
    y = soxr.resample(np.asarray(segment, dtype=np.float32), sr, rate)
    fmin, fmax = (200.0, 2400.0) if name == "wind" else (110.0, 1600.0)
    f0, voiced, _ = librosa.pyin(y, fmin=fmin, fmax=fmax, sr=rate, frame_length=1024,
                                 hop_length=hop, resolution=0.2)
    ok = voiced & np.isfinite(f0)
    if ok.sum() < 8:
        return None
    st = 12.0 * np.log2(np.where(ok, f0, 1.0) / 440.0)
    t = np.arange(len(f0))
    st = np.interp(t, t[ok], st[ok])
    st = _smooth(np.pad(st, 8, mode="edge"), 11)[8:-8]         # about 0.35 s
    span = float(np.percentile(st, 92) - np.percentile(st, 8))
    return st, hop / rate, float(ok.mean()), span


def _limit_speed(x, step):
    """No jumps: forward and backward pass so the path is not delayed."""
    fwd, bwd = x.copy(), x.copy()
    for i in range(1, len(x)):
        fwd[i] = fwd[i - 1] + np.clip(x[i] - fwd[i - 1], -step, step)
        bwd[-i - 1] = bwd[-i] + np.clip(x[-i - 1] - bwd[-i], -step, step)
    return 0.5 * (fwd + bwd)


def detect_real_motion(audio_path, sr, separation, duration_sec, plan, levels, labels,
                       trajectory_res_sec, sides=None):
    """
    separation : dict from separator_8stem.separate_8stems
    plan       : {stem: {'azimuth', 'distance'}}   levels: {stem: {'active', 'share'}}
    labels     : {stem: display label}
    sides      : {stem: (L-R)/2 of the stem}, for the panning of the original
    Returns (events, trajectories, moving, report) - trajectories/moving keyed by stem.
    """
    audio = separation["audio"]
    candidates, report = [], {}
    for name in MELODIC:
        if name not in plan or name not in audio or not levels.get(name, {}).get("active"):
            continue
        pan = None
        if sides and name in sides:
            mid, side = audio[name], sides[name]
            pan = analyse_stem(mid + side, mid - side, sr)
        phrases = find_phrases(audio, name, sr)
        kept = 0
        for start, end, dom in phrases:
            i0, i1 = int(start * sr), int(end * sr)
            tune = melody_of(audio[name][i0:i1], sr, name)
            real = 0.0
            if pan is not None:
                a, b = int(start / HOP_SEC), max(int(end / HOP_SEC), int(start / HOP_SEC) + 1)
                real = float(pan["swing_t"][a:b].mean()) if len(pan["swing_t"][a:b]) else 0.0
            melodic = (tune is not None and tune[2] >= MIN_VOICED and tune[3] >= MIN_RANGE_ST)
            if not melodic and real < 0.5:
                continue                                        # drone / noise: stays still
            score = MOVE_WEIGHT[name] * dom * ((tune[2] * min(tune[3] / 12.0, 1.0)) if melodic else 0.2)
            score = (score + 0.3 * real) * min(end - start, 12.0)
            candidates.append({"score": score, "stem": name, "start": start, "end": end,
                               "tune": tune if melodic else None, "pan": pan if real >= 0.5 else None})
            kept += 1
        report[name] = {"lead_phrases": len(phrases), "musical_phrases": kept,
                        "original_pans": bool(pan is not None and pan["moving"])}

    chosen, used = [], 0.0
    for c in sorted(candidates, key=lambda c: -c["score"]):
        if used + (c["end"] - c["start"]) > MAX_COVERAGE * duration_sec:
            continue
        if any(c["start"] < o["end"] + SPACING_SEC and o["start"] < c["end"] + SPACING_SEC
               for o in chosen):
            continue
        chosen.append(c)
        used += c["end"] - c["start"]

    grid_n = int(np.ceil(duration_sec / trajectory_res_sec)) + 1
    t_grid = np.arange(grid_n) * trajectory_res_sec
    events, offsets, moving = [], {}, {}
    for c in sorted(chosen, key=lambda c: c["start"]):
        name = c["stem"]
        base = float(plan[name]["azimuth"])
        side_sign = 1.0 if np.cos(np.radians(base)) >= 0 else -1.0
        mask = (t_grid >= c["start"]) & (t_grid <= c["end"])
        t = t_grid[mask]
        off = np.zeros(len(t))
        how = []
        if c["tune"] is not None:
            st, step, _, span = c["tune"]
            centre = 0.5 * (np.percentile(st, 92) + np.percentile(st, 8))
            width = np.clip(33.0 + 5.5 * span, SWEEP_MIN, SWEEP_MAX)
            curve = np.clip((st - centre) / (0.5 * span), -1.0, 1.0) * width
            off += np.interp(t - c["start"], np.arange(len(st)) * step, curve)
            how.append("follows_melody")
        if c["pan"] is not None:
            dev = c["pan"]["dev"]
            off += np.interp(t, (np.arange(len(dev)) + 0.5) * HOP_SEC, dev) * AZ_PER_PAN * side_sign
            how.append("original_pan")
        off = np.clip(off, -AZ_MAX, AZ_MAX)
        off *= np.clip(np.minimum(t - c["start"], c["end"] - t) / EASE_SEC, 0.0, 1.0)
        off = _limit_speed(off, MAX_SPEED * trajectory_res_sec)
        offsets.setdefault(name, np.zeros(grid_n))[mask] = off
        moving.setdefault(name, np.zeros(grid_n, dtype=bool))[mask] = True
        events.append({"start_sec": round(c["start"], 1), "end_sec": round(c["end"], 1),
                       "duration_sec": round(c["end"] - c["start"], 1),
                       "type": "lead phrase", "spatial_motion": "+".join(how),
                       "dominant_instrument": labels.get(name, name),
                       "confidence": round(min(c["score"] / 12.0, 1.0), 2),
                       "pitch_sequence": [], "stem": name})

    trajectories = {name: ((float(plan[name]["azimuth"]) + off) % 360.0).astype(np.float32)
                    for name, off in offsets.items()}
    return events, trajectories, moving, report
