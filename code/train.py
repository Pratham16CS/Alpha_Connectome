import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from tqdm.auto import tqdm

from model_v3 import ModelV3
from data import build_augmented_features
from losses_v3 import loss_topq, GlobalMomentCorr
from losses import masked_weighted_huber_and_corr


def parse_args():
    p = argparse.ArgumentParser("v3 objective/architecture screening trainer")
    p.add_argument("--train-path", required=True)
    p.add_argument("--utils-path", required=True)
    p.add_argument("--scaler-path", required=True)
    p.add_argument("--output-dir", required=True)

    p.add_argument("--sample-sequences", type=int, required=True,
                   help="REQUIRED. 0 = all 10607. Never implicit.")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--chunk-size", type=int, default=1000)
    p.add_argument("--hidden-size", type=int, default=64)
    p.add_argument("--rolling-window", type=int, default=100)

    p.add_argument("--learning-rate", type=float, default=2e-4)
    p.add_argument("--cosine", action="store_true")
    p.add_argument("--cosine-steps", action="store_true",
                   help="cosine decay by global step progress (works with epochs=1)")
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--huber-delta", type=float, default=1.0)
    p.add_argument("--corr-weight", type=float, default=0.10)

    p.add_argument("--loss", choices=["base", "topq", "topq_hard", "global"],
                   default="base")
    p.add_argument("--q", type=float, default=0.2)
    p.add_argument("--global-beta", type=float, default=0.995)

    p.add_argument("--model", choices=["shared", "rot"], default="shared")
    p.add_argument("--head", choices=["linear", "mlp"], default="linear")
    p.add_argument("--mode-loss-weight", type=float, default=0.3)

    p.add_argument("--ema-beta", type=float, default=0.0,
                   help="0 disables; 0.999 typical")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--checkpoint-every-sequences", type=int, default=100)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--init-from", default="",
                   help="load weights only; fresh optimizer and schedule")
    p.add_argument("--init-ema", action="store_true",
                   help="with --init-from, load that checkpoint's EMA weights")
    return p.parse_args()


def load_utils(path):
    sys.path.insert(0, path)
    from utils import FEATURE_COLUMNS, TARGET_COLUMNS
    try:
        from utils import WARMUP
    except Exception:
        WARMUP = 99
    return FEATURE_COLUMNS, TARGET_COLUMNS, int(WARMUP)


def iter_chunks(pf, g, FC, TC, mean, std, chunk, device, warmup, rw):
    fr = pf.read_row_group(g).to_pandas()
    x = build_augmented_features(fr, FC, rw).astype(np.float64)
    x = np.clip((x - mean) / std, -1e6, 1e6)
    x = np.nan_to_num(x, nan=0., posinf=0., neginf=0.).astype(np.float32)
    y = np.nan_to_num(fr[list(TC)].to_numpy(np.float32))
    if "need_prediction" in fr.columns:
        need = fr["need_prediction"].to_numpy(bool)
    else:
        need = np.arange(len(x)) >= warmup
    del fr
    for s in range(0, len(x), chunk):
        e = min(s + chunk, len(x))
        yield (torch.from_numpy(x[s:e]).unsqueeze(0).to(device),
               torch.from_numpy(y[s:e]).unsqueeze(0).to(device),
               torch.from_numpy(need[s:e]).unsqueeze(0).to(device))


def compute_mode_stats(pf, groups, TC, n=20):
    ds, ss = [], []
    for g in groups[:n]:
        fr = pf.read_row_group(g, columns=list(TC) + ["need_prediction"]).to_pandas()
        y = fr[list(TC)].to_numpy(np.float64)
        m = fr["need_prediction"].to_numpy(bool)
        yc = np.clip(np.nan_to_num(y[m]), -2, 2)
        ds.append((yc[:, 0] - yc[:, 1]) / 2)
        ss.append((yc[:, 0] + yc[:, 1]) / 2)
    d, s = np.concatenate(ds), np.concatenate(ss)
    return {"mu_d": float(d.mean()), "sd_d": float(d.std()),
            "mu_s": float(s.mean()), "sd_s": float(s.std())}


def modes_from_targets(y):
    yc = torch.clamp(y, -2.0, 2.0)
    return torch.stack([(yc[..., 0] - yc[..., 1]) / 2,
                        (yc[..., 0] + yc[..., 1]) / 2], dim=-1)


def clip_grad(model, max_norm):
    ps = [p for p in model.parameters() if p.grad is not None]
    if not ps:
        return 0.0
    sq = torch.zeros((), dtype=torch.float64, device=ps[0].grad.device)
    ok = True
    for p in ps:
        g = p.grad.detach()
        if not torch.isfinite(g).all():
            ok = False
        sq = sq + g.to(torch.float64).square().sum()
    n = float(torch.sqrt(sq).cpu())
    if not ok or not math.isfinite(n):
        raise FloatingPointError("non-finite gradient")
    if max_norm > 0 and n > max_norm:
        sc = max_norm / (n + 1e-12)
        for p in ps:
            p.grad.mul_(sc)
    return n


def main():
    a = parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(a.seed)
        torch.backends.cudnn.benchmark = True

    dev = torch.device(a.device)
    FC, TC, WARMUP = load_utils(a.utils_path)
    out = Path(a.output_dir); out.mkdir(parents=True, exist_ok=True)
    ck_path = out / "latest.pt"

    sc = np.load(a.scaler_path, allow_pickle=False)
    mean = sc["feature_mean"].astype(np.float64)
    std = np.maximum(sc["feature_std"].astype(np.float64), 1e-6)
    input_size = int(mean.shape[0])

    pf = pq.ParquetFile(a.train_path)
    total = pf.num_row_groups
    if a.sample_sequences == 0 or a.sample_sequences >= total:
        groups = list(range(total)); subset = None
        print(f"Using ALL {total} sequences")
    else:
        subset = np.random.default_rng(a.seed).choice(
            total, size=a.sample_sequences, replace=False).tolist()
        groups = subset
        print(f"Random subset: {len(groups)}/{total} (seed={a.seed})")

    mstats = compute_mode_stats(pf, groups, TC) if a.model == "rot" else None
    if mstats:
        print("mode stats:", json.dumps(mstats, indent=2))

    model = ModelV3(input_size, a.hidden_size, a.dropout, a.model, mstats,
                    head_kind=a.head).to(dev)

    if a.init_from:
        ck0 = torch.load(a.init_from, map_location="cpu", weights_only=False)
        key = "ema_state_dict" if (a.init_ema and ck0.get("ema_state_dict")) \
              else "model_state_dict"
        model.load_state_dict(ck0[key], strict=True)
        print(f"Initialized weights from {a.init_from} [{key}]")
    opt = torch.optim.AdamW(model.parameters(), lr=a.learning_rate,
                            weight_decay=a.weight_decay)

    ema = None
    if a.ema_beta > 0:
        ema = {k: v.detach().clone() for k, v in model.state_dict().items()}

    start_epoch, start_pos, order, hist = 1, 0, None, []
    if a.resume:
        ck = torch.load(ck_path, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model_state_dict"], strict=True)
        opt.load_state_dict(ck["optimizer_state_dict"])
        if ema is not None and ck.get("ema_state_dict"):
            ema = {k: v.to(dev) for k, v in ck["ema_state_dict"].items()}
        start_epoch = int(ck["epoch"]); start_pos = int(ck["next_pos"])
        order = ck["order"]; hist = ck.get("history", [])
        if ck.get("subset") is not None:
            subset = ck["subset"]; groups = subset
        print(f"Resume epoch {start_epoch} pos {start_pos} on {len(groups)} sequences")

    gmc = GlobalMomentCorr(2, a.global_beta, device=dev) if a.loss == "global" else None

    def compute_loss(pred, modes, y, mask):
        if a.loss == "base":
            main = masked_weighted_huber_and_corr(
                pred, y, mask, delta=a.huber_delta, corr_weight=a.corr_weight)
        elif a.loss in ("topq", "topq_hard"):
            main = loss_topq(pred, y, mask, delta=a.huber_delta,
                             corr_weight=a.corr_weight, q=a.q,
                             hard=(a.loss == "topq_hard"))
        else:
            main = gmc(pred, y, mask, delta=a.huber_delta,
                       corr_weight=a.corr_weight)
        total, hb, cr = main
        if a.model == "rot" and a.mode_loss_weight > 0:
            mt = modes_from_targets(y)
            ml, mh, mc = masked_weighted_huber_and_corr(
                modes, mt, mask, delta=a.huber_delta, corr_weight=a.corr_weight)
            total = total + a.mode_loss_weight * ml
        return total, hb, cr

    def save(ep, pos, odr):
        torch.save({"model_state_dict": model.state_dict(),
                    "ema_state_dict": ema,
                    "optimizer_state_dict": opt.state_dict(),
                    "epoch": ep, "next_pos": pos, "order": odr,
                    "subset": subset, "history": hist,
                    "config": vars(a), "mode_stats": mstats,
                    "input_size": input_size, "hidden_size": a.hidden_size,
                    "rolling_window": a.rolling_window}, ck_path)

    for ep in range(start_epoch, a.epochs + 1):
        model.train()
        if order is None:
            order = np.random.default_rng(a.seed * 1000 + ep).permutation(groups).tolist()
            start_pos = 0
        if a.cosine and a.epochs > 1:
            f = 0.5 * (1 + math.cos(math.pi * (ep - 1) / a.epochs))
            lr = a.learning_rate * (0.1 + 0.9 * f)
            for gp in opt.param_groups:
                gp["lr"] = lr
            print(f"epoch {ep} lr={lr:.2e}")

        rl = rh = rc = gn = 0.0
        upd = clip = 0
        t0 = time.time()
        bar = tqdm(range(start_pos, len(order)), initial=start_pos,
                   total=len(order), desc=f"Epoch {ep}")
        for pos in bar:
            g = int(order[pos])
            if a.cosine_steps:
                prog = ((ep - 1) + pos / max(len(order), 1)) / max(a.epochs, 1)
                prog = min(max(prog, 0.0), 1.0)
                f = 0.5 * (1 + math.cos(math.pi * prog))
                for gp in opt.param_groups:
                    gp["lr"] = a.learning_rate * (0.1 + 0.9 * f)
            if gmc is not None:
                gmc.reset()
            hid = None
            for xb, yb, mb in iter_chunks(pf, g, FC, TC, mean, std,
                                          a.chunk_size, dev, WARMUP, a.rolling_window):
                opt.zero_grad(set_to_none=True)
                pred, hid, modes = model(xb, hid, return_modes=True)
                loss, hb, cr = compute_loss(pred, modes, yb, mb)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"loss non-finite ep{ep} pos{pos}")
                loss.backward()
                n = clip_grad(model, a.grad_clip)
                if a.grad_clip > 0 and n > a.grad_clip:
                    clip += 1
                opt.step()
                hid = tuple(h.detach() for h in hid)
                if ema is not None:
                    b = a.ema_beta
                    with torch.no_grad():
                        for k, v in model.state_dict().items():
                            if v.dtype.is_floating_point:
                                ema[k].mul_(b).add_(v.detach(), alpha=1 - b)
                            else:
                                ema[k] = v.detach().clone()
                rl += float(loss.detach()); rh += hb; rc += cr; gn += n; upd += 1
            bar.set_postfix(loss=f"{rl/max(upd,1):.4f}", clip=clip)
            if (pos + 1) % a.checkpoint_every_sequences == 0:
                save(ep, pos + 1, order)
                print(f"ep{ep} seq{pos+1}/{len(order)} loss {rl/max(upd,1):.6f} "
                      f"gn {gn/max(upd,1):.4f} clip {clip} {time.time()-t0:.0f}s")

        res = {"epoch": ep, "sequences": len(order), "updates": upd,
               "loss": rl / max(upd, 1), "huber": rh / max(upd, 1),
               "corr_loss": rc / max(upd, 1), "grad_norm_mean": gn / max(upd, 1),
               "clipped_updates": clip, "elapsed_seconds": time.time() - t0}
        
        hist.append(res)
        print("EPOCH RESULT:", json.dumps(res, indent=2))
        order = None
        save(ep + 1, 0, None)
        import shutil
        shutil.copyfile(ck_path, out / f"epoch_{ep}.pt")
        print(f"snapshot -> {out / f'epoch_{ep}.pt'}")

    print("Training complete:", ck_path)


if __name__ == "__main__":
    main()