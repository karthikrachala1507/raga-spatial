# Raga Spatial - core/spatial_8stem.py
# 8-stem spatial layout, depth layering, per-stem analysis and binaural rendering.
#
# Azimuth: 0 = front, 90 = right, 180 = rear, 270 = left.
# Distance: 0 = nearest, 1 = farthest. Layer 1 is closest to the listener.

import os
import numpy as np
import soundfile as sf

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPATIAL_DIR = os.path.join(BACKEND_DIR, "outputs", "spatial")

# trim_db compensates the distance gain where the design would otherwise thin
# the mix: bass sits far back but must keep its weight.
STEM_LAYOUT = {
    "vocals":          {"label": "Vocals",          "layer": 1, "azimuth": 0,   "distance": 0.20,
                        "trim_db": 0.0, "color": "#60A5FA",
                        "contains": "voice, humming, chorus"},
    "plucked_strings": {"label": "Plucked strings", "layer": 2, "azimuth": 315, "distance": 0.35,
                        "trim_db": 0.0, "color": "#F59E0B",
                        "contains": "veena, sitar, guitar, mandolin, santoor"},
    "wind":            {"label": "Wind",            "layer": 4, "azimuth": 45,  "distance": 0.45,
                        "trim_db": 0.0, "color": "#86EFAC",
                        "contains": "bansuri, nadaswaram, shehnai, flute, sax, brass"},
    "keys_synth":      {"label": "Keys",    "layer": 5, "azimuth": 30,  "distance": 0.50,
                        "trim_db": 0.0, "color": "#FCA5A5",
                        "contains": "piano, electric piano, bells, tanpura drone"},
    "bowed_strings":   {"label": "Bowed strings",   "layer": 8, "azimuth": 225, "distance": 0.60,
                        "trim_db": 1.0, "color": "#34D399",
                        "contains": "solo violin, viola, cello"},
    "hand_percussion": {"label": "Hand percussion", "layer": 7, "azimuth": 120, "distance": 0.55,
                        "trim_db": 1.5, "color": "#FB7185",
                        "contains": "tabla, mridangam, ghatam, kanjira, dholak, thavil"},
    "percussion":      {"label": "Drums",           "layer": 10, "azimuth": 180, "distance": 0.65,
                        "trim_db": 2.0, "color": "#F87171",
                        "contains": "drum kit, electronic drums, cymbals"},
    "bass":            {"label": "Bass",            "layer": 12, "azimuth": 135, "distance": 0.75,
                        "trim_db": 4.0, "color": "#A78BFA",
                        "contains": "bass guitar, 808, sub"},
    "guitar":          {"label": "Guitar",          "layer": 3, "azimuth": 290, "distance": 0.40,
                        "trim_db": 0.0, "color": "#FACC15",
                        "contains": "acoustic, electric and distorted guitar"},
    "brass":           {"label": "Brass",           "layer": 9, "azimuth": 85,  "distance": 0.62,
                        "trim_db": 0.0, "color": "#FDBA74",
                        "contains": "trumpet, trombone, horn, brass section"},
    "synth":           {"label": "Synth / Pads",    "layer": 13, "azimuth": 320, "distance": 0.80,
                        "trim_db": 0.0, "color": "#C084FC",
                        "contains": "synth lead, pads, electronic ambience"},
    "organ":           {"label": "Organ / Harmonium", "layer": 6, "azimuth": 60, "distance": 0.52,
                        "trim_db": 0.0, "color": "#F472B6",
                        "contains": "organ, harmonium, accordion, harmonica"},
    "string_section":  {"label": "String section",  "layer": 11, "azimuth": 250, "distance": 0.70,
                        "trim_db": 0.0, "color": "#2DD4BF",
                        "contains": "orchestral strings, string pads"},
    "folk_texture":    {"label": "Folk / Texture",  "layer": 14, "azimuth": 270, "distance": 0.85,
                        "trim_db": 2.0, "color": "#FB923C",
                        "contains": "dappu, parai, dhol, kombu, atmosphere"},
}
STEM_ORDER = sorted(STEM_LAYOUT, key=lambda s: STEM_LAYOUT[s]["layer"])

# Stems that may sweep around the listener during melodic runs
MOTION_CARRIERS = ["plucked_strings", "wind"]

# AudioSet label families used to name what is inside each stem (BEATs)
FAMILY_WORDS = {
    "vocals":          ["singing", "vocal", "choir", "humming", "chant", "a capella", "yodel"],
    "plucked_strings": ["plucked", "guitar", "strum", "banjo", "sitar", "mandolin",
                        "ukulele", "pizzicato", "harp", "zither", "veena"],
    "wind":            ["flute", "wind instrument", "saxophone", "clarinet", "harmonica",
                        "bagpipe", "didgeridoo", "brass", "trumpet", "trombone",
                        "french horn", "oboe", "bassoon", "shofar"],
    "keys_synth":      ["piano", "keyboard", "organ", "harpsichord", "synthesizer",
                        "sampler", "accordion", "harmonium"],
    "bowed_strings":   ["bowed", "string section", "violin", "fiddle", "cello",
                        "double bass", "orchestra"],
    "percussion":      ["drum", "percussion", "snare", "hi-hat",
                        "cymbal", "gong", "marimba", "vibraphone",
                        "mallet", "steelpan", "rimshot", "timpani", "wood block",
                        "cowbell"],
    "hand_percussion": ["tabla", "mridangam", "ghatam", "hand drum", "conga", "bongo",
                        "tambourine", "maraca", "shaker", "clapping", "percussion",
                        "drum"],
    "guitar":          ["guitar", "strum", "distortion"],
    "brass":           ["brass", "trumpet", "trombone", "french horn"],
    "synth":           ["synthesizer", "electronic", "theremin", "ambient", "drone",
                        "didgeridoo", "effects unit", "organ"],
    "organ":           ["organ", "harmonium", "accordion", "harmonica"],
    "string_section":  ["string section", "orchestra", "violin", "cello", "bowed"],
    "bass":            ["bass guitar", "double bass", "bass"],
    "folk_texture":    ["drum", "percussion", "tabla", "tambourine", "ambient",
                        "folk", "bell", "chime", "rattle"],
}

ENVELOPE_HZ        = 4       # level curve sent to the UI (values per second)
TRAJECTORY_RES_SEC = 0.05
MOTION_EASE_SEC    = 0.4     # glide into and out of a motion sweep
ACTIVE_SHARE       = 0.01    # a stem with 1% of the song's energy is listed ...
LOCAL_SHARE        = 0.08    # ... and so is a short part: 8% of what plays at that moment
LOCAL_SEC          = 3.0     #     for at least this long in total


# ── Analysis ──────────────────────────────────────────────────────────────────

def stem_levels(stems, sr):
    """Energy share, activity and a level envelope per stem."""
    hop   = int(sr / ENVELOPE_HZ)
    info  = {}
    total = sum(float(np.sum(a.astype(np.float64) ** 2)) for a in stems.values()) + 1e-12
    env_peak = 1e-9
    for name, audio in stems.items():
        n   = len(audio) // hop
        env = np.sqrt(np.mean(audio[:n * hop].reshape(n, hop) ** 2, axis=1)) if n else np.zeros(1)
        env_peak = max(env_peak, float(env.max()))
        energy   = float(np.sum(audio.astype(np.float64) ** 2))
        info[name] = {"share": energy / total, "env": env,
                      "rms": float(np.sqrt(energy / max(len(audio), 1)))}
    now     = sum(d["env"] ** 2 for d in info.values())           # energy of each moment
    audible = now > 1e-3 * now.max()                              # skip near-silent moments
    for name, d in info.items():
        env = d["env"] / env_peak
        featured = float(np.sum(audible & (d["env"] ** 2 > LOCAL_SHARE * now))) / ENVELOPE_HZ
        d["active"]     = bool(d["share"] >= ACTIVE_SHARE
                               or (d["share"] >= 0.001 and featured >= LOCAL_SEC))
        d["active_pct"] = round(float(np.mean(env > 0.05)) * 100, 1)
        d["envelope"]   = [round(float(v), 3) for v in env]
        del d["env"]
    return info


GENERIC_LABELS = ("musical instrument", "music")     # true of every stem, says nothing


def name_instruments(stem_name, detection_windows, top_n=3):
    """Top BEATs labels of a stem that belong to its instrument family."""
    words  = FAMILY_WORDS.get(stem_name, [])
    scores, counts = {}, {}
    for window in detection_windows:
        for det in window.get("detections", []):
            label = det["label"]
            low   = label.lower()
            if low in GENERIC_LABELS:
                continue
            if any(w in low for w in words):
                scores[label] = scores.get(label, 0.0) + det["confidence"]
                counts[label] = counts.get(label, 0) + 1
    n_windows = max(len(detection_windows), 1)
    ranked = sorted(scores, key=lambda l: scores[l] / n_windows, reverse=True)
    return [{"label": l,
             "avg_confidence": round(scores[l] / counts[l], 3),
             "presence_pct":   round(counts[l] / n_windows * 100, 1),
             "window_count":   counts[l]} for l in ranked[:top_n]]


# ── Placement planner ─────────────────────────────────────────────────────────

MIN_ANGLE_GAP  = 35.0    # degrees: two stems closer than this must differ in depth
MIN_DEPTH_GAP  = 0.20    # distance units
FRONT_RESERVED = 20.0    # +/- degrees kept for the vocals (and bass) when they play
PLAN_PRIORITY  = ["vocals", "bass", "percussion", "hand_percussion", "plucked_strings", "wind",
                  "guitar", "bowed_strings", "keys_synth", "organ", "string_section", "brass", "synth", "folk_texture"]


def _angle_gap(a, b):
    return abs(((a - b + 180.0) % 360.0) - 180.0)


def plan_layout(active):
    """
    Choose an azimuth and distance for each ACTIVE stem.

    A stem keeps its home position unless that collides with a stem already
    placed: closer than MIN_ANGLE_GAP degrees AND closer than MIN_DEPTH_GAP in
    depth. Stems far enough apart in either angle or depth may share a region
    of the stage. Stems that are absent leave their space free, and the front
    centre stays with the vocals while they are playing. Deterministic.
    Returns {stem: {"azimuth": deg, "distance": d}}.
    """
    placed = {}
    for name in PLAN_PRIORITY:
        if name not in active or name not in STEM_LAYOUT:
            continue
        home, dist = float(STEM_LAYOUT[name]["azimuth"]), STEM_LAYOUT[name]["distance"]

        def free(az):
            if name not in ("vocals", "bass") and "vocals" in placed                     and _angle_gap(az, 0.0) < FRONT_RESERVED:
                return False
            for other in placed.values():
                if (_angle_gap(az, other["azimuth"]) < MIN_ANGLE_GAP
                        and abs(dist - other["distance"]) < MIN_DEPTH_GAP):
                    return False
            return True

        chosen = home
        if not free(home):
            for step in range(1, 10):
                found = None
                for sign in (1, -1):
                    cand = (home + sign * 25.0 * step) % 360.0
                    if free(cand):
                        found = cand
                        break
                if found is not None:
                    chosen = found
                    break
        placed[name] = {"azimuth": round(chosen, 1), "distance": dist}
    return placed



# ── Trajectories ──────────────────────────────────────────────────────────────

def build_trajectory(stem_name, motion_events, duration_sec, base=None):
    """Azimuth of a stem over time. Returns (azimuths, in_motion flags)."""
    from core.spatial import _motion_azimuth
    base  = float(STEM_LAYOUT[stem_name]["azimuth"] if base is None else base)
    n     = int(np.ceil(duration_sec / TRAJECTORY_RES_SEC)) + 1
    az    = np.full(n, base, dtype=np.float32)
    moving = np.zeros(n, dtype=bool)
    for ev in motion_events:
        start, end = float(ev["start_sec"]), float(ev["end_sec"])
        length = max(end - start, 1e-3)
        i0 = int(start / TRAJECTORY_RES_SEC)
        i1 = min(int(end / TRAJECTORY_RES_SEC) + 1, n)
        for i in range(i0, i1):
            t        = i * TRAJECTORY_RES_SEC
            progress = min(max((t - start) / length, 0.0), 1.0)
            target   = _motion_azimuth(base, ev["spatial_motion"], progress)
            # glide from/to the home position at the edges of the event
            edge  = min(t - start, end - t)
            blend = min(max(edge / MOTION_EASE_SEC, 0.0), 1.0)
            diff  = ((target - base + 180.0) % 360.0) - 180.0
            az[i] = (base + diff * blend) % 360.0
            moving[i] = True
    return az, moving


# ── Rendering ─────────────────────────────────────────────────────────────────

# Level of each stem relative to the ORIGINAL song, in dB. The song's own mix
# balance is kept; only the voice is eased a little so the backing comes through.
BALANCE_DB = {"vocals": -1.0}
LOW_HZ     = 180.0     # below this the ear cannot localise and HRTF sets lose level
SIDE_GAIN  = 0.9       # how much of the original stereo ambience is put back


def _split_low(x, sr):
    """(low, high) with low + high == x, zero phase."""
    from scipy.signal import butter, sosfiltfilt
    if len(x) < 64:
        return np.zeros_like(x), x
    sos = butter(4, LOW_HZ, btype="low", fs=sr, output="sos")
    low = sosfiltfilt(sos, x).astype(np.float32)
    return low, x - low


def soften_s(voice, sr, ratio_db=-4.0, max_cut_db=4.0):
    """Turn harsh "s" and "sh" sounds down a little; everything else is untouched."""
    from scipy.signal import butter, sosfiltfilt
    from scipy.ndimage import uniform_filter1d
    if len(voice) < 4096:
        return voice
    hiss = sosfiltfilt(butter(2, [5000.0, 12000.0], btype="band", fs=sr, output="sos"), voice).astype(np.float32)
    win  = int(0.012 * sr)
    p_s  = uniform_filter1d(hiss ** 2, win) + 1e-10
    p_v  = uniform_filter1d((voice - hiss) ** 2, int(0.12 * sr)) + 1e-10
    over = 10.0 * np.log10(p_s / p_v) - ratio_db
    cut  = uniform_filter1d(np.clip(over * 0.7, 0.0, max_cut_db), win)
    return voice - hiss * (1.0 - 10.0 ** (-cut / 20.0)).astype(np.float32)


def keep_tone(binaural, dry, sr, max_db=8.0):
    """
    Give a rendered stem the tone of its dry signal back. The HRTF of one fixed
    direction colours the sound (for the front: 5-12 kHz down, 12-16 kHz up). The
    same filter is used on both ears, so the position cues are not changed.
    """
    from scipy.signal import fftconvolve, firwin2, welch
    if len(dry) < 8192:
        return binaural
    freqs, want = welch(dry, sr, nperseg=4096)
    have  = sum(welch(ear, sr, nperseg=4096)[1] for ear in binaural) / 2.0
    marks = 200.0 * 2.0 ** (np.arange(0, 20) / 3.0)            # third octaves, 200 Hz - 16 kHz
    marks = marks[marks < min(16500.0, 0.45 * sr)]
    gain  = []
    for m in marks:
        sel = (freqs >= m / 1.122) & (freqs < m * 1.122)
        gain.append(10.0 * np.log10((want[sel].sum() + 1e-20) / (have[sel].sum() + 1e-20)))
    gain = np.array(gain)
    gain = np.clip(gain - np.mean(gain[(marks > 300) & (marks < 2000)]), -max_db, max_db)
    fir  = firwin2(1025, np.concatenate([[0.0], marks, [sr / 2.0]]),
                   10.0 ** (np.concatenate([[0.0], gain, [gain[-1]]]) / 20.0), fs=sr)
    return np.stack([fftconvolve(ear, fir, mode="same") for ear in binaural]).astype(np.float32)


def fold_absent(stems, sides, levels):
    """
    Stems too small to be listed are merged into a backing stem, never thrown
    away. Returns (stems, sides) holding the listed stems only.
    """
    stems, sides = dict(stems), dict(sides or {})
    if levels is None:
        return stems, sides
    listed = [n for n in stems if levels[n]["active"]]
    if not listed:
        return stems, sides
    backing = [n for n in listed if n not in ("vocals", "bass")] or listed
    host = max(backing, key=lambda n: levels[n]["share"])
    for name in [n for n in stems if n not in listed]:
        stems[host] = stems[host] + stems.pop(name)[:len(stems[host])]
        if name in sides:
            extra = sides.pop(name)
            sides[host] = sides[host] + extra if host in sides else extra
    return stems, sides


def render_stems(stems, sr, job_id, trajectories=None, levels=None, progress=None,
                 plan=None, sides=None):
    """
    Place every stem at its position and depth and mix to binaural stereo.

    stems        : {stem_name: mono array at sr}
    sides        : {stem_name: (L-R)/2 of that stem in the original recording}
    trajectories : {stem_name: azimuth array at TRAJECTORY_RES_SEC} for moving stems
    Writes <job>_spatial.wav and <job>_<stem>_binaural.mp3 with every stem still.
    When there are trajectories it also writes <job>_spatial_motion.wav and
    <job>_<stem>_motion_binaural.mp3, so motion can be switched on and off.
    Returns (mix_path, {stem: mp3}, motion_mix_path or None, {stem: motion mp3}).
    """
    from core import hrtf
    os.makedirs(SPATIAL_DIR, exist_ok=True)
    trajectories = trajectories or {}
    sofa   = hrtf.load_sofa()
    stems, sides = fold_absent(stems, sides, levels)
    n      = max(len(a) for a in stems.values())
    still, moved = {}, {}

    def fit(a):
        a = np.asarray(a, dtype=np.float32)[:n]
        return np.pad(a, (0, n - len(a)))

    def place(job):
        seed, name = job
        layout = STEM_LAYOUT[name]
        audio  = fit(stems[name])
        if name == "vocals":
            audio = soften_s(audio, sr)
        source_power = float(np.mean(audio.astype(np.float64) ** 2))
        if source_power <= 0.0:
            return
        plan_i = (plan or {}).get(name, {})
        dist   = plan_i.get("distance", layout["distance"])
        azim   = plan_i.get("azimuth", layout["azimuth"])
        if progress:
            progress("Placing " + layout["label"] + " (layer " + str(layout["layer"]) + ")")

        dry = hrtf.apply_distance_effect(audio, dist, sr, lowpass=(name != "bass"))
        low, high = _split_low(dry, sr)
        room = 0.0
        if name != "bass":                    # reverb on bass only muddies it
            room = hrtf.reverb_tail(audio, dist, sr, seed=seed + 1)
        binaural = hrtf.spatialise_static(high, azim, sofa, sr) + low[None] + room
        if name == "vocals":
            binaural = keep_tone(binaural, audio, sr)

        # loudness: what the listener gets per ear equals the stem's level in the song
        out_power = float(np.mean(binaural.astype(np.float64) ** 2))
        gain = np.sqrt(source_power / max(out_power, 1e-20)) * 10.0 ** (BALANCE_DB.get(name, 0.0) / 20.0)
        gain = float(min(gain, 16.0))
        side = 0.0
        if name in sides:
            s = fit(sides[name]) * (SIDE_GAIN * 10.0 ** (BALANCE_DB.get(name, 0.0) / 20.0))
            side = np.stack([s, -s])

        still[name] = (binaural * gain + side).astype(np.float32)
        if name in trajectories:
            sweep = hrtf.spatialise_trajectory(high, trajectories[name],
                                               TRAJECTORY_RES_SEC, sofa, sr)
            moved[name] = ((sweep + low[None] + room) * gain + side).astype(np.float32)

    # numpy and scipy release the interpreter lock, so stems render side by side
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(place, [(i, s) for i, s in enumerate(STEM_ORDER) if s in stems]))
        still = {s: still[s] for s in STEM_ORDER if s in still}

    if not still:
        raise RuntimeError("No active stems to render")

    mix = np.sum(list(still.values()), axis=0)
    motion_mix = np.sum([moved.get(k, v) for k, v in still.items()], axis=0) if moved else None
    peak = float(np.abs(mix).max())
    if motion_mix is not None:
        peak = max(peak, float(np.abs(motion_mix).max()))
    scale = 0.95 / max(peak, 1e-8)     # same scale for mixes and stems

    def write_mp3(name, data, suffix):
        path = os.path.join(SPATIAL_DIR, job_id + "_" + name + suffix + "_binaural.mp3")
        sf.write(path, np.clip(data * scale, -1.0, 1.0).T, sr, format="MP3",
                 bitrate_mode="CONSTANT", compression_level=0.2)      # 256 kbps: clean treble
        return path

    mix_path = os.path.join(SPATIAL_DIR, job_id + "_spatial.wav")
    sf.write(mix_path, (mix * scale).T, sr, subtype="PCM_16")
    with ThreadPoolExecutor(4) as pool:
        stem_paths = dict(zip(still, pool.map(lambda kv: write_mp3(kv[0], kv[1], ""), still.items())))
    motion_path, motion_paths = None, {}
    if moved:
        motion_path = os.path.join(SPATIAL_DIR, job_id + "_spatial_motion.wav")
        sf.write(motion_path, (motion_mix * scale).T, sr, subtype="PCM_16")
        with ThreadPoolExecutor(4) as pool:
            motion_paths = dict(zip(moved, pool.map(lambda kv: write_mp3(kv[0], kv[1], "_motion"), moved.items())))
    print("[Spatial8] Rendered " + str(len(still)) + " stems (" + str(len(moved))
          + " with a motion version) -> " + mix_path)
    return mix_path, stem_paths, motion_path, motion_paths
