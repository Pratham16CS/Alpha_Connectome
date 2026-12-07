# Model: Residual LayerNorm GRU with MLP Head

## Summary

    prediction = GRU(113 base features)

| Component | Value |
|---|---|
| Architecture | 2-layer residual LayerNorm GRU |
| Input size | 113 |
| Hidden size | 128 |
| Head | Linear(128,256) -> GELU -> Linear(256,2) |
| Output | 2 (`t0`, `t1`) |
| Rolling window | 100 |
| Inference | ONNX Runtime, CPU, single thread |

## Features

The 112 provided features, plus one engineered feature: the mean rolling sample
standard deviation (window 100, `ddof=1`) across the 22 `i1` volume-like columns.
All features are causal and sequence-local. Book indices are treated as
identifiers, not depth levels.

## Normalization

Train-only global mean and standard deviation. No validation or test data is used
to fit any statistic.

## Training

- All 10,607 training sequences, AdamW, cosine learning-rate decay.
- Objective: metric-weighted Huber plus a cross-chunk global-moment
  weighted-correlation surrogate, aligning training with the pooled,
  magnitude-weighted evaluation metric.
- Polyak weight averaging (beta 0.999).
- Final weights: average of the averaged weights from three low-learning-rate
  continuations on disjoint training subsets (weight-space averaging).

An auxiliary linear branch was evaluated and its learned gate converged to
|alpha| < 0.0012, so no auxiliary path is included.

## Local validation (all 1,873 sequences)

| Metric | Value |
|---|---:|
| `t0` weighted Pearson | 0.6667523 |
| `t1` weighted Pearson | 0.6781221 |
| **Global Weighted Pearson** | **0.6724372** |
| Scored rows | 3,528,273 |
| Non-finite predictions | 0 |

Prediction/target std ratio: `t0 = 0.816`, `t1 = 0.811`.

## Inference

Row-by-row callback. All state resets when `seq_ix` changes. The causal feature
compiler updates on every row including warm-up. One ONNX step is executed per
row with explicit recurrent state. Returns `None` during warm-up, otherwise a
finite `float32` array of shape `(2,)`.

The streaming compiler is a row-wise reimplementation of the training feature
pipeline, Numba-accelerated with an identical NumPy fallback. ONNX Runtime is
invoked through a preallocated `io_binding`, so no per-row allocation occurs.

Verified: feature parity, prediction parity, weighted-Pearson parity against the
offline PyTorch reference; determinism, sequence-state isolation, warm-up
handling, output shape/dtype, and NaN/Inf robustness.

## Files

    solution.py
    model.onnx
    your_own_helpers/lib.py
    your_own_helpers/arrays.npz
    MODEL.md

Runtime dependencies: `numpy`, `onnxruntime`. Numba optional. PyTorch not required.

## Compliance

Scaler fitted on training data only; all features causal; state reset per
sequence; no future rows, no validation targets, no test labels, no `is_scored`;
`seq_ix` used only for reset detection.