# Raga Spatial - training/compare_sw.py
# Is the ready-made 6-stem model better than ours? Scored on held-out recordings, by family.
#   ours : v5 + wind from v8 (what the app uses for the instruments)
#   sw   : BS-Roformer SW
# MUSDB tracks are reported apart: public models are often trained on them, so
# those numbers may flatter it.
# Usage (from backend\, RAGA_PACK=pack12):  python training\compare_sw.py [number of mixes] [keys]
import os
import sys
import time
import numpy as np
import soxr
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import paths
from core import separator_8stem as sep, separator_sw as sw
from training import train_separator as T

DEV  = os.environ.get("RAGA_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
N    = int(sys.argv[1]) if len(sys.argv) > 1 else 70
CATS = T.CATEGORIES
GROUPS = {"bass": ["bass"], "drums": ["percussion", "hand_percussion"], "vocals": ["vocals"],
          "guitar": ["guitar", "plucked_strings"], "piano": ["keys_synth", "synth", "organ"]}


def main():
    pool = T.ClipPool(T.POOL_DIRS, T.ALIGNED_DIR)
    if len(sys.argv) > 2 and sys.argv[2] == "keys":
        # mixes that hold guitar, keys or bass and no MUSDB recording: windows of real
        # songs first, then mixes put together from single held-out recordings
        want = {CATS.index(c) for c in GROUPS["guitar"] + GROUPS["piano"] + GROUPS["bass"]}
        good = lambda r: (want & {c for c, *_ in r}) and not any("musdb" in os.path.basename(str(x[1])) for x in r)
        data, extra = T.ValCoherentDataset(pool, 10 ** 6), T.ValMixDataset(pool, 600)
        real = [r for r in data.recipes if good(r) and "saraga" not in str(r[0][1])]
        data.recipes = real[:N // 2] + [r for r in extra.recipes if good(r)][:N - len(real[:N // 2])]
        print("%d windows of real songs, %d put together" % (min(len(real), N // 2), len(data.recipes) - min(len(real), N // 2)))
    else:
        data = T.ValCoherentDataset(pool, N)
    ck   = lambda n: os.path.join(paths.CHECKPOINTS_DIR, n)
    mixes = [data[k] for k in range(len(data))]
    origin = [T.clip_origin(T.clip_source(os.path.basename(str(r[0][1])))) for r in data.recipes]

    print("%d mixes loaded" % len(mixes), flush=True)
    ours = []
    v5, _ = sep.load_model(DEV, ck("separator_v5_best.pt"))
    v8, _ = sep.load_model(DEV, ck("separator_v8_best.pt"))
    for mix, _, _ in mixes:
        with torch.no_grad():
            a = v5(mix[None].to(DEV))[0].float().cpu().numpy()
            b = v8(mix[None].to(DEV))[0].float().cpu().numpy()
        est = {c: a[i] for i, c in enumerate(v5.categories)}
        est["wind"] = sep.WIND_GAIN * b[v8.categories.index("wind")]
        ours.append(est)
    del v5, v8
    sep._MODEL_CACHE.clear()
    if DEV == "cuda":
        torch.cuda.empty_cache()

    print("our models done", flush=True)
    model, t0 = sw.load_model(DEV), time.time()
    print("sw loaded", flush=True)
    rows = []
    for k, (mix, target, active) in enumerate(mixes):
        x   = soxr.resample(mix.numpy(), 16000, sw.SR).astype(np.float32)
        out = sw.separate(model, np.stack([x, x]), DEV)
        for g, members in GROUPS.items():
            ids = [CATS.index(c) for c in members]
            y = soxr.resample(out[g].mean(0), sw.SR, 16000).astype(np.float32)
            y = torch.from_numpy(np.pad(y, (0, max(0, len(mix) - len(y))))[:len(mix)])
            z = torch.from_numpy(sum(ours[k][c] for c in members if c in ours[k])).float()
            true = target[ids].sum(0)
            if active[ids].max() > 0.5:
                rows.append((origin[k], g, float(T._sdr_db(true, z)), float(T._sdr_db(true, y))))
            else:
                p = float(mix.pow(2).sum()) + 1e-9
                rows.append((origin[k], g + " (absent)", 100 * float(z.pow(2).sum()) / p, 100 * float(y.pow(2).sum()) / p))
    print("SW: %.1f s per 10 s clip on %s" % ((time.time() - t0) / max(1, len(mixes)), DEV))
    print("%-18s %-20s %4s %7s %7s %s" % ("family", "recordings", "n", "ours", "sw", "sw better in"))
    for g in sorted({r[1] for r in rows}):
        absent = "absent" in g
        for tag, keep in (("all but musdb", lambda o: "musdb" not in o), ("musdb", lambda o: "musdb" in o)):
            v = np.array([r[2:] for r in rows if r[1] == g and keep(r[0])])
            if len(v):
                m = v.mean(0) if absent else np.median(v, axis=0)
                win = (v[:, 1] < v[:, 0]) if absent else (v[:, 1] > v[:, 0])
                print("%-18s %-20s %4d %7.1f %7.1f %3.0f%%" % (g, tag, len(v), m[0], m[1], 100 * win.mean()))
    print("SDR in dB, higher is better; (absent) = % of the mix wrongly put there, lower is better")


if __name__ == "__main__":
    main()
