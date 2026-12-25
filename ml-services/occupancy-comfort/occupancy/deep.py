"""LSTM and GRU occupancy models: scaling, training control and saving. The networks themselves are
in nets.py and run in one helper process (`python -m occupancy.nets`), because on macOS PyTorch
cannot share a process with XGBoost.

A network reads the last 32 steps (8 hours) of presence and, where counts exist, of count. Every
series has a second channel that marks missing steps, so a gap never looks like an empty zone. The
rest of the feature row goes through a small dense layer. As for the other algorithms there is one
network per horizon, pooled over the building's zones, and presence and count are separate models:
presence minimises cross-entropy, count the absolute error of the change from the current count.

Small and CPU-only by design (CLAUDE.md). The number of epochs comes from early stopping inside the
training rows (algorithms.inner_split); validation data never decide it. Training is deterministic
for a seed and the fixed thread count. Weights are stored as numpy arrays.
"""

from __future__ import annotations

import pickle
import subprocess
import sys
import threading
from typing import Any

import numpy as np
import pandas as pd

from occupancy import SEQUENCE_STEPS

KINDS = ("lstm", "gru")
DEFAULTS: dict[str, float] = {"hidden": 32, "layers": 1, "dropout": 0.1, "learning_rate": 1e-3, "batch_size": 256,
                              "max_epochs": 30, "patience": 4}
# (integer, minimum, maximum) for TrainRequest.config hyperparameters.
HYPERPARAMETERS: dict[str, tuple[bool, float, float | None]] = {
    "hidden": (True, 4, 256), "layers": (True, 1, 4), "dropout": (False, 0.0, 0.9), "learning_rate": (False, 1e-5, 0.1),
    "batch_size": (True, 16, 2048), "max_epochs": (True, 1, 500), "patience": (True, 1, 100)}
FALLBACK_EPOCHS = 10   # too little data to early-stop
# Longest a helper call may take before the helper is killed (seconds).
CALL_TIMEOUT = {"fit": 6 * 3600.0, "predict": 600.0}


class HelperError(RuntimeError):
    """The helper reported an error, died or timed out. The same request fails again, so jobs do not retry it."""


class _Helper:
    """One long-lived helper process, started on first use and after any failure. Calls are serialised."""

    def __init__(self):
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()

    def call(self, name: str, *args):
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                # -P: never import modules from the current directory
                self._proc = subprocess.Popen([sys.executable, "-P", "-m", "occupancy.nets"], stdin=subprocess.PIPE,
                                              stdout=subprocess.PIPE)
            proc = self._proc
            timer = threading.Timer(CALL_TIMEOUT[name], proc.kill)
            timer.start()
            try:
                pickle.dump((name, args), proc.stdin, protocol=pickle.HIGHEST_PROTOCOL)
                proc.stdin.flush()
                status, value = pickle.load(proc.stdout)
            except BaseException as e:
                # Whatever went wrong, the channel is out of step: the next call starts a new helper.
                timed_out = not timer.is_alive()
                proc.kill()
                proc.wait()
                self._proc = None
                if not isinstance(e, Exception):
                    raise
                reason = "timed out" if timed_out else f"stopped (exit code {proc.returncode})"
                raise HelperError(f"deep-model helper process {reason}: {type(e).__name__}") from e
            finally:
                timer.cancel()
        if status != "ok":
            raise HelperError(f"deep-model helper: {value}")
        return value


_HELPER = _Helper()


def _scale(values: np.ndarray) -> float:
    std = float(np.nanstd(values)) if np.isfinite(values).any() else 0.0
    return std if std > 1e-12 else 1.0


class DeepNet:
    """One network. task 'presence' predicts a probability, task 'count' a change in people."""

    def __init__(self, kind: str, task: str, config: dict[str, Any], seed: int = 42):
        self.kind, self.task, self.seed = kind, task, seed
        self.config = {k: (int if HYPERPARAMETERS[k][0] else float)(config.get(k, v)) for k, v in DEFAULTS.items()}

    def _prepare(self, X: pd.DataFrame, y: np.ndarray) -> None:
        """Columns and scales, from the given rows only."""
        self.sequences = [[f"{s}_seq_{i:03d}" for i in reversed(range(SEQUENCE_STEPS))]   # oldest step first
                          for s in ("presence", "count") if f"{s}_seq_000" in X]
        if not self.sequences:
            raise ValueError("the deep models need the sequence columns")
        self.static = [c for c in X.columns if "_seq_" not in c]
        self.sequence_scale = [1.0 if s[0].startswith("presence") else _scale(X[s].to_numpy(dtype=float)) for s in self.sequences]
        static = X[self.static].to_numpy(dtype=float)
        self.median = np.nanmedian(np.where(np.isnan(static).all(axis=0), 0.0, static), axis=0)
        filled = np.where(np.isnan(static), self.median, static)
        std = filled.std(axis=0)
        self.mean, self.std = filled.mean(axis=0), np.where(std > 1e-12, std, 1.0)
        self.y_scale = 1.0 if self.task == "presence" else _scale(np.asarray(y, dtype=float))

    def arrays(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """(rows, steps, channels) and (rows, other inputs). Channels per series: value, missing (0/1)."""
        channels = []
        for columns, scale in zip(self.sequences, self.sequence_scale):
            v = X[columns].to_numpy(dtype=float)
            missing = np.isnan(v)
            channels += [np.where(missing, 0.0, v) / scale, missing.astype(float)]
        static = X[self.static].to_numpy(dtype=float)
        static = (np.where(np.isnan(static), self.median, static) - self.mean) / self.std
        return np.stack(channels, axis=2).astype(np.float32), static.astype(np.float32)

    def _data(self, X: pd.DataFrame, y: np.ndarray):
        return (*self.arrays(X), (np.asarray(y, dtype=float) / self.y_scale).astype(np.float32))

    def fit(self, X: pd.DataFrame, y: np.ndarray, fit_rows: np.ndarray, stop_rows: np.ndarray) -> dict[str, Any]:
        """fit_rows and stop_rows lie inside the training rows X (algorithms.inner_split)."""
        probe = stop = None
        if fit_rows.sum() >= 100 and stop_rows.sum() >= 20:
            self._prepare(X[fit_rows], y[fit_rows])      # scaled on its own rows
            probe, stop = self._data(X[fit_rows], y[fit_rows]), self._data(X[stop_rows], y[stop_rows])
        self._prepare(X, y)
        out = _HELPER.call("fit", self.kind, self.task, self.config, self.seed, probe, stop, self._data(X, y), FALLBACK_EPOCHS)
        self.state = out["state"]
        return {"epochs": out["epochs"], "epochs_tried": len(out["history"]),
                "parameters": int(sum(v.size for v in self.state.values()))}

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """The logit (presence) or the change in people (count)."""
        out = _HELPER.call("predict", self.kind, self.config, self.state, *self.arrays(X))
        return out.astype(np.float64) * self.y_scale

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p = 1 / (1 + np.exp(-np.clip(self.predict(X), -50, 50)))
        return np.column_stack([1 - p, p])
