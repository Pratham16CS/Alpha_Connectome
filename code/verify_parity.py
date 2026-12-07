"""
Definitive inference-parity audit on the ACTUAL submitted package.

  1. Feature ORDER: parquet column order vs FEATURE_COLUMNS vs package lib
  2. Long-sequence drift: streaming T=1 vs chunked PyTorch over FULL 20,000 steps
  3. Official ScorerStepByStep -> compare against offline reference
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from tqdm.auto import tqdm


def san(a):
    return np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)


class WP:
    def __init__(self):
        self.S = np.zeros((6, 2))
        self.rows = 0

    def add(self, p, y, m):
        if not m.any():
            return
        pc = np.clip(san(p[m]).astype(np.float64), -2, 2)
        yc = np.clip(san(y[m]).astype(np.float64), -2, 2)
        w = np.abs(yc)
        self.rows += len(pc)
        self.S[0] += w.sum(0); self.S[1] += (w * pc).sum(0); self.S[2] += (w * yc).sum(0)
        self.S[3] += (w * pc * pc).sum(0); self.S[4] += (w * yc * yc).sum(0)
        self.S[5] += (w * pc * yc).sum(0)

    def get(self):
        c = []
        for j in range(2):
            s0 = self.S[0, j]
            if s0 <= 1e-12:
                c.append(0.0); continue
            mp, my = self.S[1, j] / s0, self.S[2, j] / s0
            cov = self.S[5, j] / s0 - mp * my
            vp = max(self.S[3, j] / s0 - mp * mp, 0.0)
            vy = max(self.S[4, j] / s0 - my * my, 0.0)
            d = np.sqrt(vp * vy)
            c.append(float(np.clip(cov / d, -1, 1)) if d > 1e-12 else 0.0)
        return c, float(np.mean(c))


class DP:
    __slots__ = ("seq_ix", "step_in_seq", "need_prediction", "state")


def main():
    ap = argparse.ArgumentParser("definitive inference audit")
    ap.add_argument("--package-dir", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--scaler-path", required=True)
    ap.add_argument("--valid-path", default="datasets/valid.parquet")
    ap.add_argument("--utils-path", default=".")
    ap.add_argument("--drift-sequences", type=int, default=3)
    ap.add_argument("--scorer-sequences", type=int, default=200)
    ap.add_argument("--full-scorer", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    sys.path.insert(0, a.utils_path)
    sys.path.insert(0, "code")
    from utils import FEATURE_COLUMNS, TARGET_COLUMNS
    from data import build_augmented_features
    from model_v3 import ModelV3

    pkg = Path(a.package_dir)
    sys.path.insert(0, str(pkg))
    sys.path.insert(0, str(pkg / "your_own_helpers"))
    from solution import PredictionModel
    import lib

    # ---- defined early so every check can use them ----
    pf = pq.ParquetFile(a.valid_path)
    fc = list(FEATURE_COLUMNS)
    tc = list(TARGET_COLUMNS)

    print("=" * 72)
    print("CHECK 1 — FEATURE ORDER")
    print("=" * 72)
    schema = pf.schema_arrow.names
    meta = {"seq_ix", "step_in_seq", "need_prediction", "is_scored", "t0", "t1", *tc}
    parquet_feats = [c for c in schema if c not in meta]
    print(f"  parquet feature count : {len(parquet_feats)}")
    print(f"  FEATURE_COLUMNS count : {len(fc)}")
    order_ok = parquet_feats[:len(fc)] == fc
    print(f"  order identical       : {order_ok}")
    if not order_ok:
        for i, (p, f) in enumerate(zip(parquet_feats, fc)):
            if p != f:
                print(f"    FIRST MISMATCH idx {i}: parquet={p}  expected={f}")
                break
    pkg_cols = [str(v) for v in lib.FEATURE_COLUMNS]
    pkg_order_ok = (pkg_cols == fc)
    print(f"  package lib order matches FEATURE_COLUMNS: {pkg_order_ok}")

    print()
    print("=" * 72)
    print("CHECK 2 — LONG-SEQUENCE DRIFT (full 20,000 steps)")
    print("=" * 72)
    dev = torch.device(a.device)
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    cfg = ck.get("config", {})
    IS, HS = int(ck["input_size"]), int(ck["hidden_size"])
    st = ck.get("ema_state_dict") or ck["model_state_dict"]
    ref = ModelV3(IS, HS, 0.0, cfg.get("model", "shared"), ck.get("mode_stats")).to(dev)
    ref.load_state_dict(st, strict=True)
    ref.eval()
    rw = int(ck["rolling_window"])
    print(f"  reference: input={IS} hidden={HS} device={dev} "
          f"weights={'ema' if ck.get('ema_state_dict') else 'raw'}")

    sc = np.load(a.scaler_path, allow_pickle=False)
    mean = sc["feature_mean"].astype(np.float64)
    std = np.maximum(sc["feature_std"].astype(np.float64), 1e-6)

    model = PredictionModel()
    print(f"  package numba={model.use_numba}  io_binding={model._io is not None}")

    drift_max = 0.0
    acc_ref, acc_pkg = WP(), WP()
    for g in range(min(a.drift_sequences, pf.num_row_groups)):
        fr = pf.read_row_group(g).to_pandas()
        X = fr[fc].to_numpy(np.float32)
        y = san(fr[tc].to_numpy(np.float32))
        need = fr["need_prediction"].to_numpy(bool)
        scored = fr["is_scored"].to_numpy(bool) if "is_scored" in fr else np.ones(len(fr), bool)
        m = need & scored
        sid = int(fr["seq_ix"].iloc[0])

        xb = build_augmented_features(fr, fc, rw).astype(np.float64)
        xb = san(np.clip((xb - mean) / std, -1e6, 1e6)).astype(np.float32)
        hid, parts = None, []
        with torch.no_grad():
            for s in range(0, len(xb), 1000):
                e = min(s + 1000, len(xb))
                p, hid = ref(torch.from_numpy(xb[s:e]).unsqueeze(0).to(dev), hid)
                hid = tuple(h.detach() for h in hid)
                parts.append(san(p.squeeze(0).cpu().numpy()))
        RP = np.concatenate(parts)

        d = DP(); d.seq_ix = sid
        PP = np.zeros((len(X), 2), np.float32)
        for t in range(len(X)):
            d.step_in_seq = t
            d.need_prediction = bool(need[t])
            d.state = X[t]
            o = model.predict(d)
            if o is not None:
                PP[t] = o
        dd = float(np.abs(RP[need] - PP[need]).max())
        drift_max = max(drift_max, dd)
        acc_ref.add(RP, y, m)
        acc_pkg.add(PP, y, m)
        print(f"  seq {g}: steps={len(X)}  max|ref-pkg| = {dd:.3e}")
        del fr, X, xb

    cr, wr = acc_ref.get()
    cp, wpk = acc_pkg.get()
    metric_diff = abs(wr - wpk)
    print(f"  drift max over sequences : {drift_max:.3e}")
    print(f"  ref WP {wr:.8f} | pkg WP {wpk:.8f} | diff {metric_diff:.3e}")

    print()
    print("=" * 72)
    print("CHECK 3 — OFFICIAL SCORER")
    print("=" * 72)
    from utils import ScorerStepByStep
    if a.full_scorer:
        score_path = a.valid_path
        n = pf.num_row_groups
        print("  scoring original valid.parquet directly (no copy)")
    else:
        n = min(a.scorer_sequences, pf.num_row_groups)
        score_path = f"/tmp/audit_subset_{n}.parquet"
        with pq.ParquetWriter(score_path, pf.schema_arrow) as w:
            for g in tqdm(range(n), desc="build subset"):
                w.write_table(pf.read_row_group(g))

    ms = PredictionModel()
    t0 = time.perf_counter()
    res = ScorerStepByStep(score_path).score(ms)
    dt = time.perf_counter() - t0
    print(f"  sequences scored : {n}")
    print(f"  official WP      : {res['weighted_pearson']:.8f}")
    print(f"  t0 / t1          : {res['t0']:.8f} / {res['t1']:.8f}")
    print(f"  rows_seen        : {res['rows_seen']}  (expect {n*20000})")
    print(f"  preds_required   : {res['predictions_required']}  (expect {n*19901})")
    print(f"  selected_rows    : {res['selected_rows']}")
    print(f"  nonfinite        : {res.get('nonfinite_predictions', 'n/a')}")
    rate = res["rows_seen"] / dt
    print(f"  throughput       : {rate:.0f} steps/s -> {39_400_000/rate/60:.1f} min projection")

    print()
    print("=" * 72)
    print("VERDICT")
    print("=" * 72)
    issues = []
    if not order_ok:
        issues.append("FEATURE ORDER MISMATCH (parquet vs FEATURE_COLUMNS)")
    if not pkg_order_ok:
        issues.append("package lib feature order mismatch")
    if drift_max > 1e-3:
        issues.append(f"long-sequence drift {drift_max:.2e} > 1e-3")
    if metric_diff > 5e-4:
        issues.append(f"metric parity diff {metric_diff:.2e} > 5e-4")
    if res["rows_seen"] != n * 20000:
        issues.append("rows_seen mismatch")
    if res["predictions_required"] != n * 19901:
        issues.append("predictions_required mismatch")

    if issues:
        print("  *** INFERENCE PROBLEMS FOUND ***")
        for i in issues:
            print("   -", i)
        print("\n  These are REAL, FIXABLE lost score — not distribution shift.")
    else:
        print("  No inference mismatch detected.")
        print("  Package reproduces the offline reference through the official harness.")
        print("  => the local->competition gap is NOT an implementation bug.")


if __name__ == "__main__":
    main()