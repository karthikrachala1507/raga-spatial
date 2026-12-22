# Raga Spatial - data_tools/pack_clips.py
# Copy a balanced selection of the 10 s training clips into ONE file, so training
# does not open thousands of small files on a mechanical disk.
#
#   python data_tools\pack_clips.py            writes data\processed\pack12.i16 / .json
#
# Clips of the same moment of the same song are stored next to each other. The
# original clips are only read. Use the pack with  set RAGA_PACK=pack12
import json
import os
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import paths

OUT = os.path.join(paths.DATA_DIR, "processed", "pack12")
PROGRAMS = os.path.join(paths.DATA_DIR, "processed", "slakh_programs.json")
N = 160000
THREADS = 8

# coherent windows: dataset -> (tracks, windows per track)
COHERENT = {"slakh2100": (420, 4), "saraga_carnatic": (999, 8), "saraga_audiovisual": (999, 6),
            "musdb18hq": (999, 8), "urmp": (999, 8)}
SINGLES_PER_CATEGORY = 1500       # clips, spread over as many recordings as possible
FOLDERS = ["percussion", "plucked_strings", "bowed_strings", "wind", "keys_synth",
           "vocals", "bass", "folk_texture"]


def slakh_programs():
    """{"Track00001-S03": MIDI program} for every Slakh stem."""
    if os.path.exists(PROGRAMS):
        return
    root = os.path.join(paths.DATASETS_DIR, "slakh2100")
    metas = [os.path.join(d, "metadata.yaml") for d, _, files in os.walk(root) if "metadata.yaml" in files]

    def read(path):
        # a line scan: a YAML parser needs minutes for these files
        out, stem, track = {}, None, os.path.basename(os.path.dirname(path))
        with open(path, encoding="utf-8") as f:
            for line in f:
                m = re.match(r"  (S\d+):", line)
                if m:
                    stem = m.group(1)
                m = re.match(r"    program_num: (\d+)", line)
                if m and stem:
                    out[track + "-" + stem] = int(m.group(1))
        return out
    programs = {}
    with ThreadPoolExecutor(THREADS) as pool:
        for part in pool.map(read, metas):
            programs.update(part)
    with open(PROGRAMS, "w") as f:
        json.dump(programs, f)
    print("Slakh programs:", len(programs), "stems of", len(metas), "tracks", flush=True)


def select():
    from training import train_separator as ts
    rng = random.Random(12)
    keys = []

    windows = {}
    for folder in FOLDERS:
        d = os.path.join(paths.STEMS_ALIGNED_DIR, folder)
        for name in (os.listdir(d) if os.path.isdir(d) else []):
            parts = name[:-4].split("__")
            if name.endswith(".wav") and len(parts) == 4:
                windows.setdefault(parts[0], {}).setdefault(parts[1], {}).setdefault(parts[3], []).append(
                    (d, "stems_aligned/" + folder + "/" + name))
    aligned_root = os.path.dirname(paths.STEMS_ALIGNED_DIR)
    for dataset, (n_tracks, n_windows) in COHERENT.items():
        tracks = sorted(windows.get(dataset, {}))
        rng.shuffle(tracks)
        for track in sorted(tracks[:n_tracks]):
            names = sorted(windows[dataset][track])
            step = max(len(names) / n_windows, 1.0)
            for i in range(min(n_windows, len(names))):
                keys += sorted(k for _, k in windows[dataset][track][names[int(i * step)]])
    print("coherent clips:", len(keys), flush=True)

    groups = {}
    for pool_dir in (paths.STEMS_T1_DIR, paths.STEMS_T2_DIR):
        tag = os.path.basename(os.path.normpath(pool_dir))
        for folder in FOLDERS:
            d = os.path.join(pool_dir, folder)
            for name in (os.listdir(d) if os.path.isdir(d) else []):
                if name.endswith(".wav"):
                    src = ts.clip_source(name)
                    cat = ts.effective_cat(folder, src)
                    origin = ts.clip_origin(src)
                    groups.setdefault(cat, {}).setdefault(origin, {}).setdefault(src, []).append(
                        tag + "/" + folder + "/" + name)
    for cat in sorted(groups):
        # round-robin over collections, then recordings, so none dominates
        queues = []
        for origin in sorted(groups[cat]):
            sources = [rng.sample(v, len(v)) for _, v in sorted(groups[cat][origin].items())]
            rng.shuffle(sources)
            queues.append([s[i] for i in range(12) for s in sources if i < len(s)])
        chosen, i = [], 0
        while len(chosen) < SINGLES_PER_CATEGORY and any(i < len(q) for q in queues):
            chosen += [q[i] for q in queues if i < len(q)]
            i += 1
        keys += sorted(chosen)
        print("  %-16s %5d clips from %d recordings" % (cat, len(chosen), len({k.rsplit("_", 1)[0] for k in chosen})), flush=True)
    return aligned_root, list(dict.fromkeys(keys))


def main():
    slakh_programs()
    root, keys = select()
    print("packing", len(keys), "clips, %.1f GB" % (len(keys) * N * 2 / 1e9), flush=True)

    def read(key):
        try:
            x, _ = sf.read(os.path.join(root, *key.split("/")), dtype="int16", always_2d=True)
        except Exception:
            return None
        x = x[:N, 0]
        return x if len(x) == N else np.pad(x, (0, N - len(x)))

    kept, t0 = [], time.time()
    with open(OUT + ".i16.tmp", "wb") as f, ThreadPoolExecutor(THREADS) as pool:
        for start in range(0, len(keys), 512):
            part = keys[start:start + 512]
            for key, x in zip(part, pool.map(read, part)):
                if x is not None:
                    f.write(x.tobytes())
                    kept.append(key)
            if start % 5120 == 0:
                print("%d/%d  %.0f s" % (len(kept), len(keys), time.time() - t0), flush=True)
    os.replace(OUT + ".i16.tmp", OUT + ".i16")
    with open(OUT + ".json", "w", encoding="utf-8") as f:
        json.dump(kept, f)
    print("DONE", len(kept), "clips in %.0f s" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
