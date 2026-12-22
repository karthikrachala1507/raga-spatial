# Raga Spatial - training/compare_split.py
# Ways to get the 14 stems, scored on held-out mixes the models never saw:
#   base   : v5 + wind from v8 (the app before v9, no guitar / brass / synth)
#   v9     : the 14-stem model alone
#   split  : base decides how much belongs to a family (plucked + guitar ...), v9 divides it
#   blend  : average of base families and v9 families, v9 divides them
# Usage (from backend\, RAGA_PACK=pack12):  python training\compare_split.py [checkpoint]
import os
import sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import paths
from core import separator_8stem as sep
from training import train_separator as T

DEV = os.environ.get("RAGA_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
CKPT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(paths.CHECKPOINTS_DIR, "separator_v9_best.pt")
CATS = T.CATEGORIES
FAMILY = [[CATS.index(p)] + [CATS.index(c) for c, q in T.PARENT_CAT.items() if q == p]
          for p in ("percussion", "plucked_strings", "wind", "keys_synth", "bowed_strings")]


def run(model, x):
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=DEV == "cuda"):
        y = model(x[None].to(DEV))[0].float()
    out = torch.zeros((len(CATS), y.shape[-1]), device=DEV)
    for i, c in enumerate(model.categories):
        out[CATS.index(c)] = y[i]
    return out


def power(y):
    w = torch.hann_window(1024, device=y.device)
    return torch.stft(y, 1024, 256, window=w, return_complex=True).abs() ** 2


def main():
    load = lambda p: sep.load_model(DEV, p)[0]
    ck = lambda n: os.path.join(paths.CHECKPOINTS_DIR, n)
    v5, v8 = load(ck("separator_v5_best.pt")), load(ck("separator_v8_best.pt"))
    sep._MODEL_CACHE.clear()
    v9 = load(CKPT)
    pool = T.ClipPool(T.POOL_DIRS, T.ALIGNED_DIR)
    wind = CATS.index("wind")
    for tag, data in (("coherent", T.ValCoherentDataset(pool, 70)), ("random", T.ValMixDataset(pool, 70))):
        sdr = {m: {c: [] for c in CATS} for m in ("base", "v9", "split", "blend")}
        fam = {m: {c: [] for c in ("plucked_strings", "wind", "keys_synth", "percussion", "bowed_strings")} for m in sdr}
        ghost = {m: {c: [] for c in CATS} for m in sdr}
        for k in range(len(data)):
            mix, target, active = data[k]
            y5, y8, y9 = run(v5, mix), run(v8, mix), run(v9, mix)
            y5[wind] = sep.WIND_GAIN * y8[wind]
            base, new = power(y5), power(y9)
            split, blend = base.clone(), base.clone()
            for ids in FAMILY:
                part = new[ids] / (new[ids].sum(0, keepdim=True) + 1e-12)
                split[ids] = base[ids].sum(0, keepdim=True) * part
                blend[ids] = 0.5 * (base[ids].sum(0, keepdim=True) + new[ids].sum(0, keepdim=True)) * part
            for i in range(len(CATS)):
                if not any(i in ids for ids in FAMILY):
                    blend[i] = 0.5 * (base[i] + new[i])
            w = torch.hann_window(1024, device=DEV)
            mix, target = mix.to(DEV), target.to(DEV)
            tf = torch.stft(mix, 1024, 256, window=w, return_complex=True)
            for m, p in (("base", base), ("v9", new), ("split", split), ("blend", blend)):
                est = torch.istft(tf[None] * (p / (p.sum(0, keepdim=True) + 1e-12)), 1024, 256, window=w, length=len(mix))
                for i, c in enumerate(CATS):
                    if active[i] > 0.5:
                        sdr[m][c].append(float(T._sdr_db(target[i], est[i])))
                    else:
                        ghost[m][c].append(100 * float(est[i].pow(2).sum() / mix.pow(2).sum()))
                for ids in FAMILY:
                    if active[ids].max() > 0.5:
                        fam[m][CATS[ids[0]]].append(float(T._sdr_db(target[ids].sum(0), est[ids].sum(0))))
        med = lambda v: "%5.1f" % np.median(v) if v else "  -  "
        print("== " + tag)
        for name, table in (("SDR dB", sdr), ("family SDR dB", fam), ("ghost share % when absent", ghost)):
            cols = [c for c in next(iter(table.values())) if any(table[m][c] for m in table)]
            print(name + ": " + " ".join(c[:6].rjust(6) for c in cols))
            for m in table:
                f = med if table is not ghost else (lambda v: "%5.1f" % np.mean(v) if v else "  -  ")
                print("  %-6s " % m + " ".join(" " + f(table[m][c]) for c in cols)
                      + "   mean %.2f" % np.mean([np.median(table[m][c]) for c in cols if table[m][c]]))


if __name__ == "__main__":
    main()
