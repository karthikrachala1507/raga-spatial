# Raga Spatial - training/train_sw14.py
# Fine-tunes the pretrained 6-stem BS-Roformer SW to our 14 stems (core/sw14.py).
# Saves every 250 steps and continues where it stopped. Settings (environment):
#   RAGA_RUN_NAME, RAGA_STEPS, RAGA_SW_BATCH, RAGA_SW_ACCUM, RAGA_SW_CROP (s), RAGA_SW_BLOCKS, RAGA_VAL_EVERY
# Usage (from backend\, RAGA_PACK=pack12):  python training\train_sw14.py [bench]
import json
import math
import os
import random
import sys
import threading
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import paths
from core import separator_8stem as sep, sw14
from training import train_separator as T

NAME    = os.environ.get("RAGA_RUN_NAME", "sw14")
STEPS   = int(os.environ.get("RAGA_STEPS", 12000))
BATCH   = int(os.environ.get("RAGA_SW_BATCH", 2))
ACCUM   = int(os.environ.get("RAGA_SW_ACCUM", 2))       # batches per weight update
CROP    = float(os.environ.get("RAGA_SW_CROP", 4.0))
BLOCKS  = int(os.environ.get("RAGA_SW_BLOCKS", 3))
VAL_EVERY, SAVE_EVERY, WARMUP = int(os.environ.get("RAGA_VAL_EVERY", 1000)), 250, 200
LR_HEAD, LR_TRUNK, EMA = 2e-4, 5e-5, 0.999
CATS    = T.CATEGORIES
FAMILY  = {"drums": ["percussion", "hand_percussion"], "guitar+plucked": ["plucked_strings", "guitar"],
           "bowed": ["bowed_strings", "string_section"], "wind": ["wind", "brass"],
           "keys": ["keys_synth", "synth", "organ"], "vocals": ["vocals"], "bass": ["bass"],
           "folk": ["folk_texture"]}
CKPT    = os.path.join(paths.CHECKPOINTS_DIR, NAME + "_latest.pt")
BEST    = os.path.join(paths.CHECKPOINTS_DIR, NAME + "_best.pt")
LOG     = os.path.join(paths.DATA_DIR, "logs", "training_log_" + NAME + ".json")


def save(obj, path):
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)               # a crash while saving never harms the old file


def val_set(pool, n_songs, n_mixed):
    """Held-out recordings only. No MUSDB: the pretrained model has probably heard it."""
    clean = lambda r: not any("musdb" in str(x[1]) for x in r)
    songs = [r for r in T.ValCoherentDataset(pool, 10 ** 6).recipes if clean(r)][:n_songs]
    mixed = [r for r in T.ValMixDataset(pool, 1000).recipes if clean(r)][:n_mixed]
    return [("songs", T.render_recipe(r)) for r in songs] + [("mixed", T.render_recipe(r)) for r in mixed]


def score(estimate, data):
    """estimate(mix16k) -> (14, n) at 16 kHz. Median SDR per stem and per family."""
    res = {}
    window = torch.hann_window(1024, device="cuda")
    for kind, (mix, target, active) in data:
        mix, target = mix.cuda(), target.cuda()
        est   = estimate(mix)
        tf    = torch.stft(mix, 1024, 256, window=window, return_complex=True)
        power = torch.stft(est, 1024, 256, window=window, return_complex=True).abs() ** 2
        est   = torch.istft(tf[None] * power / (power.sum(0, keepdim=True) + 1e-10), 1024, 256,
                            window=window, length=len(mix))
        for i, c in enumerate(CATS):
            if active[i] > 0.5:
                res.setdefault("stem " + c, []).append(float(T._sdr_db(target[i], est[i])))
        for f, members in FAMILY.items():
            ids = [CATS.index(c) for c in members]
            if active[ids].max() > 0.5:
                v = float(T._sdr_db(target[ids].sum(0), est[ids].sum(0)))
                res.setdefault("family " + f, []).append(v)
                res.setdefault("all " + kind, []).append(v)
    return {k: (round(float(np.median(v)), 2), len(v)) for k, v in sorted(res.items())}


def sw_estimate(model, seconds=5):
    def run(mix):
        out, step = [], seconds * 16000
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for s in range(0, len(mix), step):
                x = mix[s:s + step]
                y = model(sw14.resample(x, len(x) * 441 // 160)[None, None].expand(1, 2, -1))
                out.append(sw14.resample(y[0].mean(1), len(x)))
        return torch.cat(out, dim=-1)
    return run


def baseline(data):
    """What the app does today for the instruments: v5, with wind from v8."""
    ck = lambda n: os.path.join(paths.CHECKPOINTS_DIR, n)
    v5, v8 = sep.load_model("cuda", ck("separator_v5_best.pt"))[0], sep.load_model("cuda", ck("separator_v8_best.pt"))[0]

    def run(mix):
        with torch.no_grad():
            a, b = v5(mix[None])[0].float(), v8(mix[None])[0].float()
        out = torch.zeros((len(CATS), len(mix)), device="cuda")
        for i, c in enumerate(v5.categories):
            out[CATS.index(c)] = a[i]
        out[CATS.index("wind")] = sep.WIND_GAIN * b[v8.categories.index("wind")]
        return out
    r = score(run, data)
    sep._MODEL_CACHE.clear()
    del v5, v8
    torch.cuda.empty_cache()
    return r


def stereo(targets):
    """Pan every stem a little, so the mix is stereo like a real song. (b, s, n) -> (b, s, 2, n)"""
    b, s, _ = targets.shape
    width = torch.rand(b, s, device=targets.device) * 2 - 1
    for c in ("vocals", "bass"):
        width[:, CATS.index(c)] *= 0.15
    width = width * 0.6 * (torch.rand(b, 1, device=targets.device) < 0.7)
    angle = math.pi / 4 * (1 + width)
    gains = math.sqrt(2) * torch.stack([torch.cos(angle), torch.sin(angle)], dim=-1)
    return targets[:, :, None] * gains[..., None]


class EchoBuffer:
    """
    Keeps the last mixes in memory and hands out random crops of them, while a thread
    loads new ones. The data disk is slow and shared, so without this the GPU waits for
    it. Every use has its own crop, panning, and stem levels.
    """

    def __init__(self, loader, size=400, first=48):
        self.items, self.size, self.loaded, self.used, self.error = [], size, 0, 0, None
        self.lock, self.stop = threading.Lock(), False
        self.thread = threading.Thread(target=self._fill, args=(loader,), daemon=True)
        self.thread.start()
        while self.loaded < first and self.error is None:
            time.sleep(0.2)

    def _fill(self, loader):
        try:
            for _, targets, active in loader:
                for k in range(len(targets)):
                    ids  = torch.nonzero(active[k] > 0.5)[:, 0]
                    item = (ids, (targets[k][ids] * 32767).short())
                    with self.lock:
                        if len(self.items) < self.size:
                            self.items.append(item)
                        else:
                            self.items[self.loaded % self.size] = item
                        self.loaded += 1
                if self.stop:
                    return
        except Exception as e:
            self.error = e

    def batch(self, size, n):
        if self.error is not None:
            raise RuntimeError("the data loader stopped: %r" % self.error)
        with self.lock:
            picks = random.sample(self.items, size)
        self.used += size
        out = torch.zeros((size, len(CATS), n))
        for k, (ids, audio) in enumerate(picks):
            s = random.randint(0, audio.shape[-1] - n)
            level = 10 ** ((torch.rand(len(ids), 1) * 6 - 3) / 20)
            out[k, ids] = audio[:, s:s + n].float() / 32767 * level
        return out / torch.clamp(out.sum(1).abs().amax(-1) / 0.95, min=1.0)[:, None, None]


def step_loss(model, targets):
    n = targets.shape[-1]
    targets = stereo(targets.cuda(non_blocking=True))
    active  = (targets.pow(2).mean(dim=(-1, -2)).sqrt() > T.MIN_TARGET_RMS).float()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        pred = model(sw14.resample(targets.sum(1), n * 441 // 160))
    pred = sw14.resample(pred, n)
    flat = lambda x: x.transpose(1, 2).reshape(-1, len(CATS), n)
    return T.masked_loss(flat(pred), flat(targets), active.repeat_interleave(2, dim=0))


def main():
    bench = "bench" in sys.argv
    torch.backends.cudnn.benchmark = True
    pool  = T.ClipPool(T.POOL_DIRS, T.ALIGNED_DIR)
    model = sw14.SW14(CATS, BLOCKS).cuda()
    trunk = [p for k, p in model.named_parameters() if p.requires_grad and not k.startswith("out_")]
    head  = [p for k, p in model.named_parameters() if p.requires_grad and k.startswith("out_")]
    opt   = torch.optim.AdamW([{"params": head, "lr": LR_HEAD}, {"params": trunk, "lr": LR_TRUNK}],
                              weight_decay=1e-4)
    rate  = lambda i: min(1.0, (i + 1) / WARMUP) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, i / STEPS))))
    print("trained weights: heads %.1fM, trunk %.1fM" % (sum(p.numel() for p in head) / 1e6,
                                                         sum(p.numel() for p in trunk) / 1e6), flush=True)
    names = [k for k, p in model.named_parameters() if p.requires_grad]
    params = dict(model.named_parameters())
    ema   = {k: params[k].detach().clone() for k in names}
    start, best, log = 0, -1e9, []
    if os.path.exists(CKPT) and not bench:
        ck = torch.load(CKPT, map_location="cpu")
        model.load_state_dict(ck["model"], strict=False)
        opt.load_state_dict(ck["opt"])
        ema = {k: v.cuda() for k, v in ck["ema"].items()}
        start, best, log = ck["step"], ck["best"], ck["log"]
        print("continuing from step", start, flush=True)

    data = val_set(pool, 4, 4) if bench else val_set(pool, 40, 60)

    def validate(step):
        nonlocal best
        now = {k: params[k].detach().clone() for k in names}
        with torch.no_grad():
            for k in names:
                params[k].copy_(ema[k])
        model.eval()
        r = score(sw_estimate(model), data)
        with torch.no_grad():
            for k in names:
                params[k].copy_(now[k])
        total = (r["all songs"][0] + r["all mixed"][0]) / 2
        log.append({"step": step, "score": round(total, 3), "result": r})
        print("step %d score %.2f %s" % (step, total, {k: v[0] for k, v in r.items()}), flush=True)
        if not bench:
            json.dump(log, open(LOG, "w"), indent=1)
            if total > best:
                best = total
                save({"model": {k: v.cpu() for k, v in ema.items()}, "categories": CATS, "blocks": BLOCKS,
                      "step": step, "score": total}, BEST)

    if start == 0:
        t = time.time()
        r = baseline(data)
        print("app today score %.2f %s" % ((r["all songs"][0] + r["all mixed"][0]) / 2, {k: v[0] for k, v in r.items()}), flush=True)
        log.append({"step": -1, "result": r})
        validate(0)
        print("validation took %.0f s" % (time.time() - t), flush=True)

    todo   = 60 if bench else STEPS - start
    buffer = EchoBuffer(DataLoader(T.TrainMixDataset(pool, 10 ** 7), batch_size=2, num_workers=T.NUM_WORKERS))
    crop   = int(CROP * 16000) // 160 * 160
    model.train()
    t, losses, bad = time.time(), [], 0
    for i in range(start, start + todo):
        for g, lr in zip(opt.param_groups, (LR_HEAD, LR_TRUNK)):
            g["lr"] = lr * rate(i)
        loss = step_loss(model, buffer.batch(BATCH, crop))
        done = i + 1
        if torch.isfinite(loss):
            (loss / ACCUM).backward()
            losses.append(loss.item())
        else:
            bad += 1
            if bad > 50:
                raise RuntimeError("too many bad batches")
        if done % ACCUM == 0:
            if torch.isfinite(torch.nn.utils.clip_grad_norm_(head + trunk, 1.0)):
                opt.step()
                decay = min(EMA, (i + 1) / (i + 10))
                with torch.no_grad():
                    for k in names:
                        ema[k].lerp_(params[k], 1 - decay)
            else:
                bad += 1
            opt.zero_grad(set_to_none=True)
        if bench and done == 10:
            t = time.time()
        if bench and done == todo:
            print("bench %.2f s/step, peak %.2f GB, mixes loaded %d, loss %.4f -> %.4f" % (
                (time.time() - t) / (todo - 10), torch.cuda.max_memory_allocated() / 1e9, buffer.loaded,
                np.mean(losses[:15]), np.mean(losses[-15:])), flush=True)
        if done % 50 == 0 and not bench:
            print("step %d/%d loss %.4f  %.2f s/step  each mix used %.1f times  skipped %d" % (done, STEPS, np.mean(losses[-50:]), (time.time() - t) / 50, buffer.used / buffer.loaded, bad), flush=True)
            t = time.time()
        if done % VAL_EVERY == 0 or (done == STEPS and not bench):
            validate(done)
            model.train()
            t = time.time()
        if not bench and (done % SAVE_EVERY == 0 or done == STEPS):
            save({"model": model.trained_state(), "opt": opt.state_dict(), "ema": ema,
                  "step": done, "best": best, "log": log}, CKPT)
    buffer.stop = True
    print("DONE", flush=True)
    os._exit(0)                                   # do not wait for the loader processes


if __name__ == "__main__":
    main()
