"""The five detectors, one interface: fit(X_train) on scaled training rows, score(X) -> higher is
more anomalous, contributions(X) -> per-feature share used for explanations.

- threshold: robust z-score of the watched columns (levels for energy only, residuals against the
  context baseline for context-aware); score = largest |z|.
- isolation_forest: scikit-learn IsolationForest; score = -score_samples.
- one_class_svm: RBF One-Class SVM on at most 8,000 training rows (O(n^2) fit); score =
  -decision_function.
- autoencoder: small dense PyTorch autoencoder; score = mean squared reconstruction error.
- lstm_autoencoder: PyTorch LSTM encoder-decoder over the last 16 steps (4 h); score = the
  reconstruction error of the last step. Needs 16 consecutive scorable steps, else no score.

Networks are stored as numpy weights, rebuilt on load; training is seeded and CPU only.
Hyperparameters (config): contamination-free; the alarm threshold is set separately on
validation scores (training.calibrate).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM

HYPERPARAMETERS: dict[str, dict[str, tuple[bool, float, float | None]]] = {  # (integer, min, max)
    "threshold": {},
    "isolation_forest": {"n_estimators": (True, 10, 2000), "max_samples": (True, 64, 100000)},
    "one_class_svm": {"nu": (False, 0.001, 0.5), "max_train_rows": (True, 500, 50000)},
    "autoencoder": {"epochs": (True, 1, 200), "bottleneck": (True, 1, 64), "max_train_rows": (True, 1000, 500000)},
    "lstm_autoencoder": {"epochs": (True, 1, 100), "hidden": (True, 2, 128), "sequence_length": (True, 4, 96),
                         "max_train_rows": (True, 1000, 200000)},
}
SEED = 42


class Threshold:
    def __init__(self, columns: list[int], config: dict[str, Any]):
        self.columns = list(columns)

    def fit(self, X: np.ndarray, sequence_ok: np.ndarray | None = None) -> Threshold:
        return self   # X is already robustly scaled: |value| is the robust z-score

    def score(self, X: np.ndarray, sequence_ok: np.ndarray | None = None) -> np.ndarray:
        return np.max(np.abs(X[:, self.columns]), axis=1)

    def contributions(self, X: np.ndarray) -> np.ndarray:
        c = np.zeros_like(X)
        c[:, self.columns] = np.abs(X[:, self.columns])
        return c


class IForest:
    def __init__(self, columns: list[int], config: dict[str, Any]):
        self.model = IsolationForest(n_estimators=int(config.get("n_estimators", 200)),
                                     max_samples=int(config.get("max_samples", 4096)), random_state=SEED, n_jobs=-1)

    def fit(self, X: np.ndarray, sequence_ok: np.ndarray | None = None) -> IForest:
        self.model.max_samples = min(self.model.max_samples, len(X))
        self.model.fit(X)
        return self

    def score(self, X: np.ndarray, sequence_ok: np.ndarray | None = None) -> np.ndarray:
        return -self.model.score_samples(X)

    def contributions(self, X: np.ndarray) -> np.ndarray:
        return np.abs(X)


class OCSVM:
    def __init__(self, columns: list[int], config: dict[str, Any]):
        self.max_rows = int(config.get("max_train_rows", 8000))
        self.model = OneClassSVM(kernel="rbf", gamma="scale", nu=float(config.get("nu", 0.05)))

    def fit(self, X: np.ndarray, sequence_ok: np.ndarray | None = None) -> OCSVM:
        rng = np.random.default_rng(SEED)
        rows = rng.choice(len(X), size=min(self.max_rows, len(X)), replace=False)
        self.model.fit(X[np.sort(rows)])
        return self

    def score(self, X: np.ndarray, sequence_ok: np.ndarray | None = None) -> np.ndarray:
        return -self.model.decision_function(X)

    def contributions(self, X: np.ndarray) -> np.ndarray:
        return np.abs(X)


# ---------------------------------------------------------------- neural detectors (PyTorch)
def _torch():
    import torch
    torch.manual_seed(SEED)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    return torch


def _dense(torch, d: int, bottleneck: int):
    nn = torch.nn
    hidden = max(bottleneck * 2, min(32, d))
    return nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Linear(hidden, bottleneck), nn.ReLU(),
                         nn.Linear(bottleneck, hidden), nn.ReLU(), nn.Linear(hidden, d))


def _lstm(torch, d: int, hidden: int):
    nn = torch.nn

    class LstmAE(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.LSTM(d, hidden, batch_first=True)
            self.decoder = nn.LSTM(hidden, hidden, batch_first=True)
            self.out = nn.Linear(hidden, d)

        def forward(self, x):
            _, (h, _) = self.encoder(x)
            z = h[-1].unsqueeze(1).repeat(1, x.shape[1], 1)
            y, _ = self.decoder(z)
            return self.out(y)

    return LstmAE()


def _state(module) -> dict[str, np.ndarray]:
    return {k: v.detach().cpu().numpy().copy() for k, v in module.state_dict().items()}


def _load_state(torch, module, state: dict[str, np.ndarray]):
    module.load_state_dict({k: torch.from_numpy(np.asarray(v)) for k, v in state.items()})
    module.eval()
    return module


def _train(torch, module, batches, epochs: int, lr: float = 3e-3) -> list[float]:
    opt = torch.optim.Adam(module.parameters(), lr=lr)
    losses = []
    module.train()
    for _ in range(epochs):
        total, n = 0.0, 0
        for xb in batches():
            opt.zero_grad()
            loss = ((module(xb) - xb) ** 2).mean()
            loss.backward()
            opt.step()
            total, n = total + loss.item() * len(xb), n + len(xb)
        losses.append(total / max(n, 1))
    module.eval()
    return losses


class Autoencoder:
    def __init__(self, columns: list[int], config: dict[str, Any]):
        self.epochs = int(config.get("epochs", 20))
        self.bottleneck = int(config.get("bottleneck", 4))
        self.max_rows = int(config.get("max_train_rows", 60000))
        self.d = 0
        self.state: dict[str, np.ndarray] = {}
        self.losses: list[float] = []

    def fit(self, X: np.ndarray, sequence_ok: np.ndarray | None = None) -> Autoencoder:
        torch = _torch()
        rng = np.random.default_rng(SEED)
        rows = rng.choice(len(X), size=min(self.max_rows, len(X)), replace=False)
        data = torch.from_numpy(np.ascontiguousarray(X[rows], dtype=np.float32))
        self.d = X.shape[1]
        module = _dense(torch, self.d, min(self.bottleneck, max(1, self.d - 1)))
        gen = torch.Generator().manual_seed(SEED)

        def batches():
            order = torch.randperm(len(data), generator=gen)
            for i in range(0, len(data), 256):
                yield data[order[i:i + 256]]

        self.losses = _train(torch, module, batches, self.epochs)
        self.state = _state(module)
        return self

    def _errors(self, X: np.ndarray) -> np.ndarray:
        torch = _torch()
        module = _load_state(torch, _dense(torch, self.d, min(self.bottleneck, max(1, self.d - 1))), self.state)
        out = []
        with torch.no_grad():
            for i in range(0, len(X), 65536):
                xb = torch.from_numpy(np.ascontiguousarray(X[i:i + 65536], dtype=np.float32))
                out.append(((module(xb) - xb) ** 2).numpy())
        return np.concatenate(out) if out else np.zeros((0, self.d))

    def score(self, X: np.ndarray, sequence_ok: np.ndarray | None = None) -> np.ndarray:
        return self._errors(X).mean(axis=1)

    def contributions(self, X: np.ndarray) -> np.ndarray:
        return self._errors(X)


class LstmAutoencoder:
    def __init__(self, columns: list[int], config: dict[str, Any]):
        self.epochs = int(config.get("epochs", 8))
        self.hidden = int(config.get("hidden", 16))
        self.length = int(config.get("sequence_length", 16))
        self.max_rows = int(config.get("max_train_rows", 30000))
        self.d = 0
        self.state: dict[str, np.ndarray] = {}
        self.losses: list[float] = []

    def _windows(self, X: np.ndarray, ends: np.ndarray) -> np.ndarray:
        idx = ends[:, None] - np.arange(self.length - 1, -1, -1)[None, :]
        return X[idx]

    def ends(self, ok: np.ndarray) -> np.ndarray:
        """Row indices whose previous `length` rows (itself included) are all scorable."""
        run = np.convolve(ok.astype(int), np.ones(self.length, dtype=int), mode="full")[:len(ok)]
        return np.flatnonzero(run == self.length)

    def fit(self, X: np.ndarray, sequence_ok: np.ndarray | None = None) -> LstmAutoencoder:
        torch = _torch()
        ok = np.ones(len(X), bool) if sequence_ok is None else sequence_ok
        ends = self.ends(ok)
        if len(ends) < 100:
            raise ValueError(f"too few complete {self.length}-step sequences to train the LSTM autoencoder: {len(ends)}")
        rng = np.random.default_rng(SEED)
        ends = np.sort(rng.choice(ends, size=min(self.max_rows, len(ends)), replace=False))
        data = torch.from_numpy(np.ascontiguousarray(self._windows(X, ends), dtype=np.float32))
        self.d = X.shape[1]
        module = _lstm(torch, self.d, self.hidden)
        gen = torch.Generator().manual_seed(SEED)

        def batches():
            order = torch.randperm(len(data), generator=gen)
            for i in range(0, len(data), 128):
                yield data[order[i:i + 128]]

        self.losses = _train(torch, module, batches, self.epochs)
        self.state = _state(module)
        return self

    def _errors(self, X: np.ndarray, sequence_ok: np.ndarray | None) -> np.ndarray:
        torch = _torch()
        ok = np.ones(len(X), bool) if sequence_ok is None else sequence_ok
        ends = self.ends(ok)
        err = np.full((len(X), self.d), np.nan)
        if len(ends) == 0:
            return err
        module = _load_state(torch, _lstm(torch, self.d, self.hidden), self.state)
        with torch.no_grad():
            for i in range(0, len(ends), 8192):
                e = ends[i:i + 8192]
                xb = torch.from_numpy(np.ascontiguousarray(self._windows(X, e), dtype=np.float32))
                err[e] = ((module(xb)[:, -1, :] - xb[:, -1, :]) ** 2).numpy()
        return err

    def score(self, X: np.ndarray, sequence_ok: np.ndarray | None = None) -> np.ndarray:
        if not self.d:
            return np.full(len(X), np.nan)
        err = self._errors(X, sequence_ok)
        out = np.full(len(X), np.nan)
        rows = ~np.isnan(err).all(axis=1)   # rows without a complete sequence stay unscored (NaN)
        out[rows] = err[rows].mean(axis=1)
        return out

    def contributions(self, X: np.ndarray, sequence_ok: np.ndarray | None = None) -> np.ndarray:
        return np.nan_to_num(self._errors(X, sequence_ok))


CLASSES = {"threshold": Threshold, "isolation_forest": IForest, "one_class_svm": OCSVM, "autoencoder": Autoencoder,
           "lstm_autoencoder": LstmAutoencoder}


def make(name: str, columns: list[int], config: dict[str, Any]):
    return CLASSES[name](columns, config)
