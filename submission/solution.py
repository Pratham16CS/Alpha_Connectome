import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "your_own_helpers"))

import lib
import onnxruntime as ort


class PredictionModel:
    def __init__(self):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.sess = ort.InferenceSession(
            str(HERE / "model.onnx"), sess_options=opts,
            providers=["CPUExecutionProvider"])

        self.input_size = int(lib.INPUT_SIZE)
        self.hidden_size = int(lib.HIDDEN_SIZE)
        self.use_numba = bool(lib.HAS_NUMBA)
        self.fc = lib.FeatureCompiler()

        H = self.hidden_size
        self._x = np.zeros((1, 1, self.input_size), dtype=np.float32)
        self._h0 = np.zeros((1, 1, H), dtype=np.float32)
        self._h1 = np.zeros((1, 1, H), dtype=np.float32)
        self._p = np.zeros((1, 1, 2), dtype=np.float32)
        self._n0 = np.zeros((1, 1, H), dtype=np.float32)
        self._n1 = np.zeros((1, 1, H), dtype=np.float32)
        self._out = np.zeros(2, dtype=np.float32)

        self._feed = {"x": self._x, "h0": self._h0, "h1": self._h1}
        self._io = None
        try:
            io = self.sess.io_binding()
            io.bind_input("x", "cpu", 0, np.float32, self._x.shape, self._x.ctypes.data)
            io.bind_input("h0", "cpu", 0, np.float32, self._h0.shape, self._h0.ctypes.data)
            io.bind_input("h1", "cpu", 0, np.float32, self._h1.shape, self._h1.ctypes.data)
            io.bind_output("pred", "cpu", 0, np.float32, self._p.shape, self._p.ctypes.data)
            io.bind_output("h0_out", "cpu", 0, np.float32, self._n0.shape, self._n0.ctypes.data)
            io.bind_output("h1_out", "cpu", 0, np.float32, self._n1.shape, self._n1.ctypes.data)
            self.sess.run_with_iobinding(io)
            self._io = io
        except Exception:
            self._io = None

        self.seq_ix = None
        self._last_step = -1
        self._warmup()

    def _warmup(self):
        z = np.zeros(112, dtype=np.float32)
        for _ in range(3):
            self.fc.step(z)
            self._run()
        self.fc.reset()
        self._h0.fill(0.0)
        self._h1.fill(0.0)
        self.seq_ix = None
        self._last_step = -1

    def _reset(self):
        self.fc.reset()
        self._h0.fill(0.0)
        self._h1.fill(0.0)

    def _run(self):
        if self._io is not None:
            self.sess.run_with_iobinding(self._io)
            self._h0[:] = self._n0
            self._h1[:] = self._n1
        else:
            p, n0, n1 = self.sess.run(None, self._feed)
            self._p[:] = p
            self._h0[:] = n0
            self._h1[:] = n1

    def predict(self, data_point):
        sid = data_point.seq_ix
        step = data_point.step_in_seq
        if sid != self.seq_ix or step == 0 or step < self._last_step:
            self.seq_ix = sid
            self._reset()
        self._last_step = step

        self._x[0, 0, :] = self.fc.step(data_point.state)
        self._run()

        if not data_point.need_prediction:
            return None

        out = self._out
        p = self._p[0, 0]
        out[0] = p[0] if np.isfinite(p[0]) else 0.0
        out[1] = p[1] if np.isfinite(p[1]) else 0.0
        return out.copy()