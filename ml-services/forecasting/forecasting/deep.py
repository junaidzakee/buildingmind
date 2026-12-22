"""Deep forecasting models: LSTM, GRU, CNN-LSTM and Transformer (the specification's advanced phase).

They use the same rows as the other algorithms: the same features, split purge, training-only
fit, registry, intervals and evaluation. On top of the feature row they read a short window of
recent load (``seq_lag_000`` = load at the issue time, ``seq_lag_001`` = 15 min earlier, ...),
which features.build adds when asked (``sequence_steps``). The network encodes that window with
its sequence layer and the rest of the row (calendar, lags, weather, occupancy) with a small
dense layer, and maps both to the load at issue time + horizon (forecasting/nets.py).

Small and CPU-only by design (CLAUDE.md): one recurrent or attention layer of 32 units by
default, 6,000-15,000 weights. Training is seeded and deterministic.

No validation-year data is used here. The number of epochs is chosen by early stopping on the
same purged inner split as XGBoost (the last 15% of the training rows, with a one-day embargo;
algorithms.inner_split); the network is then refit on all training rows for that many epochs.

PyTorch runs in one helper process (spawned on first use, reused afterwards) because on macOS it
cannot share a process with XGBoost (see nets.py). Scaling happens here, so everything the
network sees passes through _scalers and _arrays in this process. Weights are stored as numpy
arrays in the model bundle.
"""

from __future__ import annotations

import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np
import pandas as pd

KINDS = ("lstm", "gru", "cnn_lstm", "transformer")
SEQ_PREFIX = "seq_lag_"
DEFAULTS: dict[str, float] = {"sequence_steps": 32, "hidden": 32, "layers": 1, "dropout": 0.1, "learning_rate": 1e-3,
                              "weight_decay": 1e-4, "batch_size": 256, "max_epochs": 30, "patience": 4,
                              "inner_validation_fraction": 0.15}
# Hyperparameters accepted in TrainRequest.config: (integer, minimum, maximum).
HYPERPARAMETERS: dict[str, tuple[bool, float, float | None]] = {
    "sequence_steps": (True, 4, 672), "hidden": (True, 4, 256), "layers": (True, 1, 4), "dropout": (False, 0.0, 0.9),
    "learning_rate": (False, 1e-5, 0.1), "weight_decay": (False, 0.0, 1.0), "batch_size": (True, 16, 8192),
    "max_epochs": (True, 1, 500), "patience": (True, 1, 100), "inner_validation_fraction": (False, 0.05, 0.5),
}
_POOL: ProcessPoolExecutor | None = None


def _pool() -> ProcessPoolExecutor:
    global _POOL
    if _POOL is None:
        _POOL = ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn"))
    return _POOL


def _call(name: str, *args):
    global _POOL
    try:
        return _pool().submit(_dispatch, name, *args).result()
    except Exception as e:
        if type(e).__name__ == "BrokenProcessPool":   # helper died: start a fresh one next time
            _POOL = None
        raise


def _dispatch(name: str, *args):
    from forecasting import nets
    return getattr(nets, name)(*args)


def sequence_steps(config: dict[str, Any]) -> int:
    return int(config.get("sequence_steps", DEFAULTS["sequence_steps"]))


def _setting(config: dict[str, Any], key: str) -> Any:
    value = config.get(key, DEFAULTS[key])
    return int(value) if HYPERPARAMETERS[key][0] else float(value)


class DeepRegressor:
    """Scikit-learn-style regressor: fit on a feature frame, predict from one. Picklable."""

    def __init__(self, kind: str, config: dict[str, Any], seed: int = 42):
        if kind not in KINDS:
            raise ValueError(f"unknown deep model '{kind}'")
        self.kind, self.seed = kind, seed
        self.config = {k: _setting(config, k) for k in DEFAULTS}

    # ------------------------------------------------------------------ preprocessing
    def _columns(self, X: pd.DataFrame) -> None:
        seq = sorted((c for c in X.columns if c.startswith(SEQ_PREFIX)), reverse=True)  # oldest step first
        if len(seq) != self.config["sequence_steps"]:
            raise ValueError(f"expected {self.config['sequence_steps']} {SEQ_PREFIX}* columns, got {len(seq)}")
        self.seq_columns = seq
        self.static_columns = [c for c in X.columns if not c.startswith(SEQ_PREFIX)]

    def _scalers(self, X: pd.DataFrame, y: pd.Series) -> None:
        static = X[self.static_columns].to_numpy(dtype=np.float64)
        median = np.nanmedian(np.where(np.isnan(static).all(axis=0), 0.0, static), axis=0) if static.size \
            else np.zeros(static.shape[1])
        filled = np.where(np.isnan(static), median, static)
        std = filled.std(axis=0)
        self.static_median, self.static_mean = median, filled.mean(axis=0)
        self.static_std = np.where(std > 1e-12, std, 1.0)
        yv = y.to_numpy(dtype=np.float64)
        self.y_mean, self.y_std, self.y_median = float(yv.mean()), float(yv.std() or 1.0), float(np.median(yv))

    def _arrays(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        seq = X[self.seq_columns].to_numpy(dtype=np.float64)
        seq = (np.where(np.isnan(seq), self.y_median, seq) - self.y_mean) / self.y_std
        static = X[self.static_columns].to_numpy(dtype=np.float64)
        static = (np.where(np.isnan(static), self.static_median, static) - self.static_mean) / self.static_std
        return seq.astype(np.float32), static.astype(np.float32)

    def _target(self, y: pd.Series) -> np.ndarray:
        return ((y.to_numpy(dtype=np.float64) - self.y_mean) / self.y_std).astype(np.float32)

    # ------------------------------------------------------------------ training and prediction
    def fit(self, X: pd.DataFrame, y: pd.Series, fit_rows: np.ndarray, stop_rows: np.ndarray) -> dict[str, Any]:
        """1. Early stopping: train on `fit_rows`, choose the epoch count on `stop_rows` (both
        inside the training split, purged; see algorithms.inner_split). 2. Refit on all rows
        given (the training split) for that many epochs. Nothing else is seen."""
        started = time.time()
        self._columns(X)
        self._scalers(X[fit_rows], y[fit_rows])                      # probe scaled on its own rows
        probe = (*self._arrays(X[fit_rows]), self._target(y[fit_rows]))
        stop = (*self._arrays(X[stop_rows]), y[stop_rows].to_numpy(dtype=np.float64), self.y_mean, self.y_std)
        self._scalers(X, y)                                          # refit scaled on the training split
        full = (*self._arrays(X), self._target(y))
        out = _call("fit", self.kind, self.config, self.seed, probe, stop, full)
        self.state = out["state"]
        history = out["history"]
        return {"epochs": out["epochs"], "inner_best_mae": float(min(history)) if history else None,
                "inner_epochs_run": len(history), "inner_fit_rows": int(fit_rows.sum()),
                "inner_stop_rows": int(stop_rows.sum()), "parameters": int(sum(v.size for v in self.state.values())),
                "fit_seconds": round(time.time() - started, 1)}

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        seq, static = self._arrays(X)
        z = _call("predict", self.kind, self.config, self.state, seq, static)
        return z.astype(np.float64) * self.y_std + self.y_mean
