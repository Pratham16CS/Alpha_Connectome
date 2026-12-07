import argparse
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from tqdm.auto import tqdm

from model_v3 import ModelV3
from data import build_augmented_features


def parse_args():
    p = argparse.ArgumentParser("evaluate v3 checkpoint with official Global WP")
    p.add_argument("--valid-path", required=True)
    p.add_argument("--utils-path", required=True)
    p.add_argument("--scaler-path", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--sample-sequences", type=int, required=True)
    p.add_argument("--chunk-size", type=int, default=1000)
    p.add_argument("--use-ema", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def san(a):
    return np.nan_to_num(a, nan=0., posinf=0., neginf=0.)


class Acc:
    def __init__(self, k=2):
        self.S = np.zeros((6, k)); self.rows = 0
        self.sp = np.zeros(k); self.sp2 = np.zeros(k)
        self.sy = np.zeros(k); self.sy2 = np.zeros(k); self.n = 0

    def add(self, p, y, m):
        if not m.any():
            return
        pp = san(p[m]).astype(np.float64); yy = san(y[m]).astype(np.float64)
        self.n += len(pp)
        self.sp += pp.sum(0); self.sp2 += (pp * pp).sum(0)
        self.sy += yy.sum(0); self.sy2 += (yy * yy).sum(0)
        pc = np.clip(pp, -2, 2); yc = np.clip(yy, -2, 2); w = np.abs(yc)
        self.rows += len(pp)
        self.S[0] += w.sum(0); self.S[1] += (w * pc).sum(0); self.S[2] += (w * yc).sum(0)
        self.S[3] += (w * pc * pc).sum(0); self.S[4] += (w * yc * yc).sum(0)
        self.S[5] += (w * pc * yc).sum(0)

    def result(self):
        c = []
        for j in range(self.S.shape[1]):
            s0 = self.S[0, j]
            if s0 <= 1e-12:
                c.append(0.); continue
            mp, my = self.S[1, j] / s0, self.S[2, j] / s0
            cov = self.S[5, j] / s0 - mp * my
            vp = max(self.S[3, j] / s0 - mp * mp, 0.)
            vy = max(self.S[4, j] / s0 - my * my, 0.)
            d = np.sqrt(vp * vy)
            c.append(float(np.clip(cov / d, -1, 1)) if d > 1e-12 else 0.)
        n = max(self.n, 1)
        pm, ym = self.sp / n, self.sy / n
        ps = np.sqrt(np.maximum(self.sp2 / n - pm ** 2, 0.))
        ys = np.sqrt(np.maximum(self.sy2 / n - ym ** 2, 0.))
        return c, float(np.mean(c)), self.rows, pm, ps, ym, ys


def main():
    a = parse_args()
    sys.path.insert(0, a.utils_path)
    from utils import FEATURE_COLUMNS, TARGET_COLUMNS
    try:
        from utils import WARMUP
    except Exception:
        WARMUP = 99

    dev = torch.device(a.device)
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = ModelV3(int(ck["input_size"]), int(ck["hidden_size"]),
                    cfg.get("dropout", 0.0), cfg.get("model", "shared"),
                    ck.get("mode_stats")).to(dev)
    state = ck["ema_state_dict"] if (a.use_ema and ck.get("ema_state_dict")) \
        else ck["model_state_dict"]
    model.load_state_dict(state, strict=True)
    model.eval()
    print(f"model={cfg.get('model')} loss={cfg.get('loss')} q={cfg.get('q')} "
          f"clip={cfg.get('grad_clip')} chunk={cfg.get('chunk_size')} "
          f"ema={'ON' if a.use_ema and ck.get('ema_state_dict') else 'OFF'}")

    sc = np.load(a.scaler_path, allow_pickle=False)
    mean = sc["feature_mean"].astype(np.float64)
    std = np.maximum(sc["feature_std"].astype(np.float64), 1e-6)
    rw = int(ck["rolling_window"])

    pf = pq.ParquetFile(a.valid_path)
    n = pf.num_row_groups if a.sample_sequences == 0 \
        else min(a.sample_sequences, pf.num_row_groups)
    acc = Acc(len(TARGET_COLUMNS))
    nf = 0

    with torch.no_grad():
        for g in tqdm(range(n), desc="eval"):
            fr = pf.read_row_group(g).to_pandas()
            x = build_augmented_features(fr, FEATURE_COLUMNS, rw).astype(np.float64)
            x = san(np.clip((x - mean) / std, -1e6, 1e6)).astype(np.float32)
            y = san(fr[list(TARGET_COLUMNS)].to_numpy(np.float32))
            need = fr["need_prediction"].to_numpy(bool) if "need_prediction" in fr \
                else np.arange(len(x)) >= WARMUP
            scored = fr["is_scored"].to_numpy(bool) if "is_scored" in fr \
                else np.ones(len(x), bool)
            m = need & scored
            hid, parts = None, []
            for s in range(0, len(x), a.chunk_size):
                e = min(s + a.chunk_size, len(x))
                p, hid = model(torch.from_numpy(x[s:e]).unsqueeze(0).to(dev), hid)
                hid = tuple(h.detach() for h in hid)
                pn = p.squeeze(0).cpu().numpy()
                nf += int((~np.isfinite(pn)).sum())
                parts.append(san(pn))
            acc.add(np.concatenate(parts), y, m)
            del fr, x, y

    c, wp, rows, pm, ps, ym, ys = acc.result()
    print("\nOFFICIAL METRIC:")
    print({"t0": c[0], "t1": c[1], "weighted_pearson": wp,
           "blocks": n, "selected_rows": rows, "nonfinite": nf})
    print("\n--- distribution (scored rows) ---")
    for k, t in enumerate(TARGET_COLUMNS):
        print(f"{t}: pred mean={pm[k]:+.4f} std={ps[k]:.4f} | "
              f"target mean={ym[k]:+.4f} std={ys[k]:.4f} | "
              f"std ratio={ps[k]/max(ys[k],1e-8):.3f}")


if __name__ == "__main__":
    main()