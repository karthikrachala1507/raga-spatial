# Raga Spatial - training/compare_sw14.py
# The app's instrument splitting (v5 + wind from v8) against the 14-stem model sw14, the way
# the app uses them: on songs whose voice has already been taken out.
# "tune" = the held-out clips that were also used to follow the training; choices are made here.
# "test" = held-out recordings used nowhere else; only these numbers count.
#   run    : compute and keep both models' estimates (data/cache/sw14_compare.pt)
#   report : score the ways to combine them
# Usage (from backend\, RAGA_PACK=pack12):  python training\compare_sw14.py [run|report]
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import paths
from core import separator_8stem as sep, sw14
from training import train_separator as T
from training.train_sw14 import FAMILY

CATS  = T.CATEGORIES
CACHE = os.path.join(paths.DATA_DIR, "cache", "sw14_compare.pt")
CK    = lambda n: os.path.join(paths.CHECKPOINTS_DIR, n)
VOICE, WIND = CATS.index("vocals"), CATS.index("wind")
FAMS  = {f: [CATS.index(c) for c in m] for f, m in FAMILY.items() if f != "vocals"}


def recipes(pool, n_test):
    """(kind, part, recipe). Test clips share no source recording with the tune clips."""
    clean  = lambda r: not any("musdb" in str(x[1]) for x in r)
    source = lambda r: {T.clip_source(os.path.basename(str(x[1]))) for x in r}
    out = []
    for kind, data, n in (("songs", T.ValCoherentDataset(pool, 10 ** 6), 40), ("mixed", T.ValMixDataset(pool, 1000), 60)):
        good = [r for r in data.recipes if clean(r)]
        out += [(kind, "tune", r) for r in good[:n]]
        seen = set().union(*(source(r) for r in good[:n]))
        rest = [r for r in good[n:] if kind == "mixed" or not (source(r) & seen)]
        out += [(kind, "test", r) for r in rest[:n_test]]
        print("%s: %d clean, %d kept for the test (%d recordings)" % (
            kind, len(good), len(rest[:n_test]), len(set().union(set(), *(source(r) for r in rest[:n_test])))), flush=True)
    return out


def run():
    pool, items, t = T.ClipPool(T.POOL_DIRS, T.ALIGNED_DIR), [], time.time()
    for kind, part, r in recipes(pool, 120):
        mix, target, active = T.render_recipe(r)
        voice, active = target[VOICE].clone(), active.clone()
        mix, active[VOICE] = mix - voice, 0
        if active.max() > 0.5 and float(mix.abs().max()) > 1e-3:
            target[VOICE] = 0
            items.append({"kind": kind, "part": part, "mix": mix, "voice": voice,
                          "target": target.half(), "active": active})
    print("%d mixes ready, %.0f s" % (len(items), time.time() - t), flush=True)
    old = torch.load(CACHE) if os.path.exists(CACHE) else []
    if len(old) == len(items) and all(torch.equal(o["mix"], d["mix"]) for o, d in zip(old, items)):
        for o, d in zip(old, items):               # the app's models do not change: keep their results
            d["app"] = o["app"]
    else:
        app_models(items)
    print("app models done, %.0f s" % (time.time() - t), flush=True)
    model = sw14.load_model("cuda", CK("sw14_best.pt"))
    for key, heard in (("new", lambda d: d["mix"]), ("new_full", lambda d: d["mix"] + d["voice"])):
        for d in items:
            x = sw14.resample(heard(d), len(d["mix"]) * 441 // 160).numpy()
            y = sw14.separate_16k(model, np.stack([x, x]), "cuda")[:, :len(d["mix"])]
            d[key] = torch.from_numpy(y).half()
        torch.save(items, CACHE)
        print("%s done, %.0f s" % (key, time.time() - t), flush=True)


def app_models(items):
    v5, v8 = sep.load_model("cuda", CK("separator_v5_best.pt"))[0], sep.load_model("cuda", CK("separator_v8_best.pt"))[0]
    for d in items:
        with torch.no_grad():
            x = d["mix"][None].cuda()
            a, b = v5(x)[0].float(), v8(x)[0].float()
        y = torch.zeros((len(CATS), x.shape[-1]), device="cuda")
        for i, c in enumerate(v5.categories):
            y[CATS.index(c)] = a[i]
        y[WIND] = sep.WIND_GAIN * b[v8.categories.index("wind")]
        d["app"] = y.half().cpu()
    sep._MODEL_CACHE.clear()
    torch.cuda.empty_cache()


def spec(x, w):
    return torch.stft(x, 1024, 256, window=w, return_complex=True)


def combine(a, b, blend):
    """
    a, b: spectra (14, f, t) of the app and of sw14. Returns the power of each stem.
    blend[f] = how much of the family total comes from sw14 (0 = app, 1 = sw14). The
    members share the family total as sw14 divides it (separator_8stem.blend_families).
    """
    p = torch.zeros(a.shape, device=a.device)
    for f, ids in FAMS.items():
        whole = ((1 - blend[f]) * a[ids].sum(0) + blend[f] * b[ids].sum(0)).abs() ** 2
        part  = b[ids].abs() ** 2
        p[ids] = whole * part / (part.sum(0, keepdim=True) + 1e-12)
    return p


def report():
    items = torch.load(CACHE)
    w = torch.hann_window(1024, device="cuda")
    grid = (0.25, 0.4, 0.5, 0.6, 0.75)
    all_f = lambda g: dict.fromkeys(FAMS, g)
    ways = {"app": lambda a, b, c: a.abs() ** 2, "sw14": lambda a, b, c: b.abs() ** 2,
            "sw14 full": lambda a, b, c: c.abs() ** 2,
            "0.5 full": lambda a, b, c: combine(a, c, all_f(0.5)),
            "0.5 both": lambda a, b, c: combine(a, (b + c) / 2, all_f(0.5))}
    for g in grid:
        ways["%.2f" % g] = lambda a, b, c, g=g: combine(a, b, all_f(g))

    def evaluate(ways, part):
        res, ghost = {k: {} for k in ways}, {k: [] for k in ways}
        for d in items:
            if d["part"] != part:
                continue
            mix, target = d["mix"].cuda(), d["target"].cuda().float()
            a, b, m = spec(d["app"].cuda().float(), w), spec(d["new"].cuda().float(), w), spec(mix, w)
            c = spec(d["new_full"].cuda().float(), w)
            for name, fn in ways.items():
                p   = fn(a, b, c)
                p[VOICE] = 0
                est = torch.istft(m[None] * p / (p.sum(0, keepdim=True) + 1e-12), 1024, 256, window=w, length=len(mix))
                r   = res[name]
                for i, name_ in enumerate(CATS):
                    if d["active"][i] > 0.5:
                        r.setdefault("stem " + name_, []).append(float(T._sdr_db(target[i], est[i])))
                absent = [i for f in FAMS.values() for i in f if d["active"][f].max() < 0.5]
                ghost[name].append(100 * float(est[absent].pow(2).sum() / mix.pow(2).sum()))
                for f, ids in FAMS.items():
                    if d["active"][ids].max() > 0.5:
                        v = float(T._sdr_db(target[ids].sum(0), est[ids].sum(0)))
                        r.setdefault("family " + f, []).append(v)
                        r.setdefault("all " + d["kind"], []).append(v)
        return res, ghost

    def show(title, res, ghost):
        print("\n== %s (median SDR in dB)" % title)
        names = list(res)
        print("%-24s %4s " % ("", "n") + " ".join(n.rjust(10) for n in names))
        for k in sorted(next(iter(res.values()))):
            print("%-24s %4d " % (k, len(res[names[0]][k])) + " ".join("%10.2f" % np.median(res[n][k]) for n in names))
        print("%-24s %4s " % ("% in absent families", "") + " ".join("%10.1f" % np.mean(ghost[n]) for n in names))

    res, ghost = evaluate(ways, "tune")
    show("tune", res, ghost)
    best = {f: max(grid, key=lambda g: np.median(res["%.2f" % g]["family " + f])) for f in FAMS}
    print("best share of sw14 per family:", best)
    ways["per family"] = lambda a, b, c: combine(a, b, best)
    show("test", *evaluate(ways, "test"))


if __name__ == "__main__":
    if "report" not in sys.argv:
        run()
    if "run" not in sys.argv:
        report()
