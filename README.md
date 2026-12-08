# 📈 WNN Connectome: High-Performance Streaming LOB Forecasting

A rigorously engineered, streaming-optimized GRU solution for time-series Limit-Order-Book (LOB) forecasting. This repository demonstrates how to bridge the gap between offline model training and strict, low-latency production inference constraints.

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-ee4c2c.svg)](https://pytorch.org/)
[![ONNX](https://img.shields.io/badge/ONNX-1.16+-005CED.svg)](https://onnx.ai/)
[![Hugging Face Models](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-blue)](https://huggingface.co/PCS1626/wnn-connectome-gru)
[![Top 20%](https://img.shields.io/badge/Rank-1156/5837-brightgreen.svg)](#)

---

## 🏆 Results & Performance

| Metric | Value | Context |
| :--- | :--- | :--- |
| **Competition Score (WP)** | **0.64747** | Final leaderboard score |
| **Final Rank** | **1156 / 5837** | Top 20% globally |
| **Local Validation WP** | **0.6724** | Measured on held-out validation set |
| **Inference Runtime** | **~29 minutes** | For 39.4M steps (50% under the strict 60-min cap) |
| **Throughput** | **~22,100 steps/sec** | Measured on competition CPU infrastructure |

---

## 🏗️ Architecture & Modeling

The core model is designed to balance expressive temporal modeling with strict inference latency constraints, deliberately avoiding heavy architectures like Transformers that suffer from $O(T^2)$ streaming costs.

*   **Backbone**: 2-layer Gated Recurrent Unit (GRU) with a hidden size of 128.
*   **Prediction Head**: Multi-Layer Perceptron (MLP) consisting of `Linear → GELU → Dropout(0.05) → Linear`. The MLP head proved significantly more robust than a simple linear projection, adding ~0.005 to the final score.
*   **State Management**: The GRU hidden states are explicitly passed and updated row-by-row during inference, ensuring constant $O(1)$ memory and compute complexity per step.

---

## ⚙️ Data Engineering & Feature Pipeline

The model ingests **113 features** per timestep, engineered for strict causal validity (zero lookahead bias).

1.  **Raw LOB Features (112)**: Price levels, volumes, and their first-order deltas for two distinct instruments (`i0` and `i1`).
2.  **Causal Rolling Volatility (1)**: A custom feature computing the row-wise mean of rolling sample standard deviations (`ddof=1`) over instrument `i1` volumes. 
    *   *Engineering Detail*: The rolling window uses `min_periods=1` and `fillna(0)` to ensure finite warm-up inputs, perfectly mirroring Pandas' NaN-skipping behavior in the Numba-compiled inference path.

### 🔒 The "Silent Bug" Fix (Critical)
During development, a subtle but catastrophic inference mismatch was discovered: the training pipeline sanitized `NaN` values *after* normalization, while the initial inference package sanitized them *before*. For a `NaN` input, the model received `0.0` during training but `−mean/std` (a massive spike) during inference. Aligning the Numba compiler to exactly match the Pandas training semantics recovered **~0.0034** in weighted Pearson score.

---

## 🧠 Training Strategy

*   **Objective**: Global-Moment Correlation Loss, optimized to directly maximize the competition's weighted Pearson metric.
*   **Optimizer**: AdamW with a learning rate of `5e-4`, chunked BPTT (Backpropagation Through Time) of 4000 steps, and a cosine annealing schedule.
*   **Stochastic Weight Averaging (SWA)**: Instead of relying on a single checkpoint, the final model is an average of weights from multiple low-learning-rate fine-tuning branches trained on disjoint data subsets. This smooths the loss landscape, reduces variance, and provides a reliable ~0.001–0.002 boost in generalization without increasing inference cost.
*   **Exponential Moving Average (EMA)**: Maintained during training to stabilize gradients and provide a robust fallback for weight averaging.

---

## ⚡ Latency & Inference Optimization

Meeting the strict 60-minute inference budget for 39.4 million sequential steps required aggressive optimization. The submission package achieves **~22,100 steps/second** through:

1.  **Numba JIT Compilation**: The feature compiler (`lib.py`) is compiled to machine code, eliminating Python interpreter overhead for the per-step rolling statistics and normalization.
2.  **Pre-allocated State Buffers**: All NumPy arrays for the GRU hidden states, feature buffers, and outputs are allocated once at initialization and mutated in-place, preventing garbage collection pauses.
3.  **ONNX Runtime I/O Binding**: The model is exported to ONNX and executed using `io_binding`. This bypasses the Python GIL and eliminates costly memory copies between the host and the execution provider, feeding raw pointers directly to the C++ backend.
4.  **Sequential Execution Mode**: ONNX is configured with `intra_op_num_threads=1` and `ORT_SEQUENTIAL` to prevent thread-contention overhead in a single-threaded streaming loop.

---

## 🔍 Engineering Rigor: Verification Pipeline

A model is only as good as its deployment. This repository includes a custom **Inference Parity Auditor** (`code/verify_parity.py`) designed to catch deployment bugs *before* submission. It validates:

*   **Feature Order Alignment**: Ensures the parquet schema, training constants, and inference package arrays are in the exact same order.
 each step.
*   **Long-Sequence Drift Detection**: Runs the offline PyTorch model and the ONNX streaming package side-by-side over full 20,000-step sequences, flagging any floating-point accumulation errors or state-reset bugs (target drift: `< 1e-3`).
*   **End-to-End Harness Scoring**: Feeds the exact submission package into the official competition `ScorerStepByStep` class to guarantee the local metric matches the harness metric bit-for-bit.

---

## 🚀 How to Run

### 1. Environment Setup
```bash
pip install -r requirements.txt
```

### 2. Training
Train the model with SWA and EMA enabled.
```bash
python code/train.py \
  --train-path datasets/train.parquet \
  --output-dir checkpoints/final_model \
  --epochs 2 --hidden-size 128 --head mlp --learning-rate 5e-4 --chunk-size 4000
```

### 3. Export to ONNX
```bash
python code/export_onnx.py \
  --checkpoint checkpoints/final_model/latest.pt \
  --output-path submission/model.onnx
```

### 4. Evaluation & Parity Check (Crucial)
Before any submission, verify that the exported package perfectly matches the offline model.
```bash
python code/verify_parity.py \
  --package-dir submission/ \
  --checkpoint checkpoints/final_model/latest.pt \
  --scaler-path checkpoints/final_model/scaler.npz \
  --scorer-sequences 200
```
*Pass Condition: `drift max < 1e-3` and `metric parity diff < 5e-4`.*

---

## 📝 Key Lessons Learned

1. **Ensembling > Micro-optimization**: Weight-space averaging (SWA) provided more reliable, consistent gains than complex architectural changes or adding marginal features.
2. **Beware of Silent Inference Bugs**: A subtle difference in `NaN` sanitization order between training and inference caused a measurable ~0.003 score drop. Rigorous, automated parity checking is non-negotiable in production ML.
3. **Distribution Shift is Real**: A persistent ~0.025 gap between local validation and the hidden test set highlights the inherent challenge of temporal drift in financial microstructure data. Robust normalization and SWA are the best defenses.
4. **Measure the Target Environment**: Never extrapolate inference runtime from a development machine. Optimizing for the actual deployment hardware's throughput profile is critical to avoiding timeout failures.

## 🤗 Hugging Face Hub

The trained model weights, ONNX graph, scaler, and configuration are publicly available on the Hugging Face Hub:  
👉 **[Pratham16CS/wnn-connectome-gru](https://huggingface.co/Pratham16CS/wnn-connectome-gru)**

You can download the artifacts directly in Python:
```python
from huggingface_hub import hf_hub_download
model_pt = hf_hub_download("PCS1626/wnn-connectome-gru", "model.pt")
scaler_npz = hf_hub_download("PCS1626/wnn-connectome-gru", "scaler.npz")
```
