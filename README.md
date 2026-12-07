# WNN Connectome Starterpack

A high-performance, streaming-optimized GRU solution for time-series limit-order-book (LOB) forecasting. 

## 🏆 Results
- **Local Validation WP**: 0.6724
- **Competition Score**: ~0.645 (Top 20%)
- **Inference Runtime**: ~29 minutes (well under the 60-minute strict limit)

## 🏗️ Architecture
- **Model**: 2-layer GRU (hidden size 128) with an MLP prediction head and Dropout (0.05).
- **Features**: 112 raw LOB features (price, volume, deltas for 2 instruments) + 1 causal rolling volatility feature.
- **Training**: Stochastic Weight Averaging (SWA) across multiple fine-tuning branches to reduce variance and improve generalization. Global-moment correlation loss.
- **Inference**: Highly optimized, row-by-row streaming via Numba-compiled stateful feature compilation and ONNX Runtime with I/O binding.

## 🔍 Key Engineering Highlights
This project goes beyond standard model training to solve real-world deployment constraints:
1. **Strict Inference Parity**: Developed a custom `verify_parity.py` script to guarantee bit-exact alignment between offline PyTorch evaluation and the row-by-row ONNX submission package, catching subtle NaN-handling and state-reset bugs.
2. **Long-Sequence Drift Detection**: Validated model state stability over full 20,000-step sequences to prevent floating-point accumulation errors.
3. **Streaming Optimization**: Achieved ~11,500+ steps/sec on CPU by pre-allocating arrays, using Numba for causal rolling statistics, and leveraging ONNX `io_binding` to eliminate memory copies.

## 🚀 How to Run

### 1. Setup
```bash
pip install -r requirements.txt
```
### 2. Training
```bash
python code/train.py \
  --train-path datasets/train.parquet \
  --output-dir checkpoints/final_model \
  --epochs 2 --hidden-size 128 --head mlp --learning-rate 5e-4

```

### 3. Evaluation & Parity Check
```bash
python code/verify_parity.py \
  --package-dir submission/ \
  --checkpoint checkpoints/final_model/latest.pt \
  --scaler-path checkpoints/final_model/scaler.npz
```
