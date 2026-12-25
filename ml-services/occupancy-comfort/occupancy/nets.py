"""PyTorch networks of the deep occupancy models; runs only in deep.py's helper process.

Kept apart from the service on purpose: on macOS, PyTorch and XGBoost cannot share a process
(whichever OpenMP runtime starts second crashes or hangs). This module imports numpy and torch
only. Inputs arrive scaled. The structure follows S1's networks; the code is S2's own.
"""

from __future__ import annotations

if __name__ == "__main__":
    # Move the reply channel off fd 1 before torch loads, so nothing torch or a C library prints
    # can corrupt it; fd 1 then points at stderr.
    import os as _os
    _CHANNEL = _os.fdopen(_os.dup(1), "wb")
    _os.dup2(2, 1)

from typing import Any

import numpy as np
import torch

THREADS = 4            # fixed: results depend on the thread count, not on the machine
PREDICT_BATCH = 8192
WEIGHT_DECAY = 1e-4
# Presence: cross-entropy on the logit. Count: absolute error on the scaled change.
LOSSES = {"presence": torch.nn.functional.binary_cross_entropy_with_logits, "count": torch.nn.functional.l1_loss}


class Net(torch.nn.Module):
    """A recurrent layer reads the recent sequence, a small dense layer the rest of the row."""

    def __init__(self, kind: str, channels: int, n_static: int, c: dict[str, Any]):
        super().__init__()
        nn, hidden = torch.nn, c["hidden"]
        layer = {"lstm": nn.LSTM, "gru": nn.GRU}[kind]
        self.seq = layer(channels, hidden, c["layers"], batch_first=True, dropout=c["dropout"] if c["layers"] > 1 else 0.0)
        self.static = nn.Sequential(nn.Linear(n_static, hidden), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Dropout(c["dropout"]), nn.Linear(hidden, 1))

    def forward(self, seq, static):
        encoded = self.seq(seq)[0][:, -1]      # state after the newest step
        return self.head(torch.cat([encoded, self.static(static)], dim=1)).squeeze(-1)


def _run(net: Net, seq: np.ndarray, static: np.ndarray) -> np.ndarray:
    net.eval()
    with torch.no_grad():
        out = [net(torch.from_numpy(seq[i:i + PREDICT_BATCH]), torch.from_numpy(static[i:i + PREDICT_BATCH])).numpy()
               for i in range(0, len(seq), PREDICT_BATCH)]
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


def _train(kind: str, task: str, c: dict[str, Any], seed: int, data, epochs: int, stop=None) -> tuple[Net, list[float], int]:
    """Up to `epochs` epochs. With `stop` rows, returns the loss on them per epoch and the best epoch,
    and ends after `patience` epochs without improvement."""
    seq, static, target = (torch.from_numpy(a) for a in data)
    torch.manual_seed(seed)
    net = Net(kind, seq.shape[2], static.shape[1], c)
    opt = torch.optim.AdamW(net.parameters(), lr=c["learning_rate"], weight_decay=WEIGHT_DECAY)
    order = torch.Generator().manual_seed(seed)
    history: list[float] = []
    best = 0
    for epoch in range(1, epochs + 1):
        net.train()
        for idx in torch.randperm(len(target), generator=order).split(c["batch_size"]):
            opt.zero_grad()
            LOSSES[task](net(seq[idx], static[idx]), target[idx]).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        if stop is None:
            continue
        history.append(float(LOSSES[task](torch.from_numpy(_run(net, stop[0], stop[1])), torch.from_numpy(stop[2]))))
        if best == 0 or history[-1] < history[best - 1] - 1e-9:
            best = epoch
        elif epoch - best >= c["patience"]:
            break
    return net, history, best


def fit(kind: str, task: str, c: dict[str, Any], seed: int, probe, stop, full, fallback_epochs: int) -> dict[str, Any]:
    """1. The number of epochs, by early stopping inside the training rows (without enough rows for
    that, `fallback_epochs`). 2. A new network on all training rows for that many epochs."""
    torch.set_num_threads(THREADS)
    torch.use_deterministic_algorithms(True)
    history: list[float] = []
    epochs = fallback_epochs
    if probe is not None:
        _, history, epochs = _train(kind, task, c, seed, probe, c["max_epochs"], stop)
    net, _, _ = _train(kind, task, c, seed, full, max(1, epochs))
    return {"state": {k: v.detach().numpy().copy() for k, v in net.state_dict().items()}, "epochs": max(1, epochs),
            "history": history}


def predict(kind: str, c: dict[str, Any], state: dict[str, np.ndarray], seq: np.ndarray, static: np.ndarray) -> np.ndarray:
    torch.set_num_threads(THREADS)
    net = Net(kind, seq.shape[2], static.shape[1], c)
    net.load_state_dict({k: torch.from_numpy(np.asarray(v)) for k, v in state.items()})
    return _run(net, seq, static)


def serve() -> None:
    """Reads (function name, args) pickles from stdin and answers ("ok", result) or ("error",
    message) pickles. Only deep.py starts it and writes to it."""
    import pickle
    import sys
    calls = {"fit": fit, "predict": predict}
    while True:
        try:
            name, args = pickle.load(sys.stdin.buffer)
        except EOFError:
            return
        try:
            reply = ("ok", calls[name](*args))
        except Exception as e:  # noqa: BLE001 - reported to the caller, which raises it
            reply = ("error", f"{type(e).__name__}: {e}")
        pickle.dump(reply, _CHANNEL, protocol=pickle.HIGHEST_PROTOCOL)
        _CHANNEL.flush()


if __name__ == "__main__":
    serve()
