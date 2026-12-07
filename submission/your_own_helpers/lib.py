import math
from pathlib import Path

import numpy as np

try:
    from numba import njit
    HAS_NUMBA = True
except Exception:
    HAS_NUMBA = False

    def njit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        def _d(f):
            return f
        return _d


HERE = Path(__file__).resolve().parent
_RT = np.load(HERE / "arrays.npz", allow_pickle=False)


def _get(names):
    for n in names:
        if n in _RT:
            return _RT[n]
    raise KeyError(f"arrays.npz missing any of {names}")


FEATURE_COLUMNS = [str(v) for v in _get(("feature_columns",))]
BASE_MEAN = np.ascontiguousarray(
    _get(("base_mean", "feat_mean", "feature_mean")), dtype=np.float64
)
BASE_STD = np.ascontiguousarray(
    _get(("base_std", "feat_std", "feature_std")), dtype=np.float64
)
BASE_STD = np.maximum(BASE_STD, 1e-6)

INPUT_SIZE = int(_get(("input_size",))) if "input_size" in _RT else len(BASE_MEAN)
HIDDEN_SIZE = int(_get(("hidden_size",)))
WIN = int(_get(("rolling_window",))) if "rolling_window" in _RT else 100

if INPUT_SIZE != 113:
    raise ValueError(f"expected input_size 113, got {INPUT_SIZE}")

VOL_A = 74
VOL_N = 22

_BM = BASE_MEAN
_BS = BASE_STD
_WIN = WIN


@njit(cache=True)
def _core(raw, buf, pos, cnt, out_base):
    # raw is float32, preserving NaN/Inf exactly like build_augmented_features.

    # Store ORIGINAL i1_v values, not sanitized values.
    p = pos[0]
    for j in range(VOL_N):
        buf[p, j] = raw[VOL_A + j]

    p += 1
    if p >= _WIN:
        p = 0
    pos[0] = p

    c = cnt[0]
    if c < _WIN:
        c += 1
    cnt[0] = c

    # Match pandas:
    # rolling(window, min_periods=1).std(ddof=1).mean(axis=1).fillna(0)
    # Pandas skips NaN per column. If a window contains Inf, std is invalid.
    rsum = 0.0
    rn = 0

    for j in range(VOL_N):
        n = 0
        s = 0.0
        has_inf = False

        for t in range(c):
            v = buf[t, j]
            if math.isnan(v):
                continue
            if not math.isfinite(v):
                has_inf = True
                break
            n += 1
            s += v

        if has_inf or n < 2:
            continue

        mean = s / n
        ss = 0.0
        for t in range(c):
            v = buf[t, j]
            if math.isnan(v):
                continue
            d = v - mean
            ss += d * d

        sd = math.sqrt(ss / (n - 1))
        if math.isfinite(sd):
            rsum += sd
            rn += 1

    r = rsum / rn if rn > 0 else 0.0

    # build_augmented_features casts rolling_vol to float32 before normalization.
    r = float(np.float32(r))

    # Normalize AFTER preserving NaN/Inf, then clip, then nan_to_num.
    for i in range(112):
        val = (float(raw[i]) - _BM[i]) / _BS[i]

        if math.isnan(val):
            val = 0.0
        elif val < -1e6:
            val = -1e6
        elif val > 1e6:
            val = 1e6

        out_base[i] = np.float32(val)

    val = (r - _BM[112]) / _BS[112]
    if math.isnan(val):
        val = 0.0
    elif val < -1e6:
        val = -1e6
    elif val > 1e6:
        val = 1e6

    out_base[112] = np.float32(val)


class FeatureCompiler:
    def __init__(self):
        self.use_numba = bool(HAS_NUMBA)
        self._buf = np.zeros((WIN, VOL_N), dtype=np.float64)
        self._pos = np.zeros(1, dtype=np.int64)
        self._cnt = np.zeros(1, dtype=np.int64)
        self._raw = np.zeros(112, dtype=np.float32)
        self._base = np.zeros(INPUT_SIZE, dtype=np.float32)

    def reset(self):
        self._buf[:] = 0.0
        self._pos[0] = 0
        self._cnt[0] = 0

    def step(self, state):
        self._raw[:] = state

        if self.use_numba:
            _core(self._raw, self._buf, self._pos, self._cnt, self._base)
            return self._base

        # NumPy fallback, same semantics.
        raw = self._raw
        p = int(self._pos[0])
        self._buf[p, :] = raw[VOL_A:VOL_A + VOL_N]
        self._pos[0] = (p + 1) % WIN
        c = min(int(self._cnt[0]) + 1, WIN)
        self._cnt[0] = c

        win = self._buf[:c]
        stds = []
        for j in range(VOL_N):
            col = win[:, j]
            if np.isinf(col).any():
                continue
            col = col[~np.isnan(col)]
            if len(col) >= 2:
                sd = col.std(ddof=1)
                if np.isfinite(sd):
                    stds.append(sd)

        r = float(np.float32(np.mean(stds))) if stds else 0.0

        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            vals = (raw.astype(np.float64) - _BM[:112]) / _BS[:112]
            vals = np.clip(vals, -1e6, 1e6)
            vals = np.where(np.isnan(vals), 0.0, vals)
            self._base[:112] = vals.astype(np.float32)

            v = (r - _BM[112]) / _BS[112]
            v = np.clip(v, -1e6, 1e6)
            if np.isnan(v):
                v = 0.0
            self._base[112] = np.float32(v)

        return self._base