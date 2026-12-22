"""PyTorch networks of the deep forecasting models; runs only in deep.py's helper process.

Kept apart from the rest of the service on purpose: on macOS, PyTorch 2.15 and XGBoost 3.4
cannot share a process (whichever OpenMP runtime starts second crashes or deadlocks, even with
one shared libomp). This module imports numpy and torch only, never XGBoost, and deep.py calls
it in a separate process. Inputs arrive already scaled; outputs are in scaled target units.
"""

from __future__ import annotations

if __name__ == "__main__":
    # Helper process: move the reply channel off fd 1 before torch loads, so that nothing torch
    # or a C library prints can corrupt it; fd 1 then points at stderr.
    import os as _os
    _CHANNEL = _os.fdopen(_os.dup(1), "wb")
    _os.dup2(2, 1)

from typing import Any

import numpy as np
import torch

THREADS = 4          # fixed, so results do not depend on the machine's core count
PREDICT_BATCH = 8192   # rows per prediction batch at 32 steps; scaled down for longer windows (_predict_batch)


def _heads(hidden: int) -> int:
    return next(n for n in (4, 2, 1) if hidden % n == 0)


def build(kind: str, n_static: int, seq_len: int, hidden: int, layers: int, dropout: float) -> torch.nn.Module:
    nn = torch.nn
    rnn_dropout = dropout if layers > 1 else 0.0

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            if kind == "lstm":
                self.seq = nn.LSTM(1, hidden, layers, batch_first=True, dropout=rnn_dropout)
            elif kind == "gru":
                self.seq = nn.GRU(1, hidden, layers, batch_first=True, dropout=rnn_dropout)
            elif kind == "cnn_lstm":
                self.conv = nn.Sequential(nn.Conv1d(1, hidden, 3, padding=1), nn.ReLU(),
                                          nn.Conv1d(hidden, hidden, 3, padding=1), nn.ReLU())
                self.seq = nn.LSTM(hidden, hidden, layers, batch_first=True, dropout=rnn_dropout)
            elif kind == "transformer":
                self.embed = nn.Linear(1, hidden)
                self.position = nn.Parameter(torch.zeros(1, seq_len, hidden))
                layer = nn.TransformerEncoderLayer(hidden, _heads(hidden), dim_feedforward=2 * hidden, dropout=dropout,
                                                   batch_first=True)
                self.seq = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
            else:
                raise ValueError(kind)
            self.static = nn.Sequential(nn.Linear(n_static, hidden), nn.ReLU()) if n_static else None
            width = hidden * (2 if n_static else 1)
            self.head = nn.Sequential(nn.Linear(width, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1))

        def forward(self, seq, static):
            x = seq.unsqueeze(-1)                       # (batch, time, 1), oldest step first
            if kind == "cnn_lstm":
                x = self.conv(x.transpose(1, 2)).transpose(1, 2)
            if kind == "transformer":
                encoded = self.seq(self.embed(x) + self.position)[:, -1]
            else:
                encoded = self.seq(x)[0][:, -1]         # state after the most recent step
            parts = [encoded] if self.static is None else [encoded, self.static(static)]
            return self.head(torch.cat(parts, dim=1)).squeeze(-1)

    return Net()


def _network(kind: str, c: dict[str, Any], n_static: int) -> torch.nn.Module:
    return build(kind, n_static, c["sequence_steps"], c["hidden"], c["layers"], c["dropout"])


def _run(net, kind: str, seq: np.ndarray, static: np.ndarray) -> np.ndarray:
    net.eval()
    out = []
    with torch.no_grad():
        step = _predict_batch(kind, seq.shape[1])
        for i in range(0, len(seq), step):
            out.append(net(torch.from_numpy(seq[i:i + step]), torch.from_numpy(static[i:i + step])).numpy())
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


def _train(kind: str, c: dict[str, Any], seed: int, data, epochs: int, stop=None):
    """Trains for up to `epochs`. With `stop` = (seq, static, target, y_mean, y_std), keeps the
    epoch with the lowest MAE (target units) there and stops after `patience` epochs without
    improvement."""
    seq, static, target = (torch.from_numpy(a) for a in data)
    torch.manual_seed(seed)
    net = _network(kind, c, static.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=c["learning_rate"], weight_decay=c["weight_decay"])
    gen = torch.Generator().manual_seed(seed)
    history, best, best_epoch, best_state = [], float("inf"), 0, None
    for epoch in range(1, epochs + 1):
        net.train()
        for idx in torch.randperm(len(target), generator=gen).split(c["batch_size"]):
            opt.zero_grad()
            loss = torch.nn.functional.l1_loss(net(seq[idx], static[idx]), target[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        if stop is None:
            continue
        s_seq, s_static, s_y, y_mean, y_std = stop
        mae = float(np.mean(np.abs(_run(net, kind, s_seq, s_static).astype(np.float64) * y_std + y_mean - s_y)))
        history.append(mae)
        if mae < best - 1e-9:
            best, best_epoch = mae, epoch
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        elif epoch - best_epoch >= c["patience"]:
            break
    if best_state is not None:
        net.load_state_dict(best_state)
    return net, history, best_epoch


def fit(kind: str, c: dict[str, Any], seed: int, probe, stop, full) -> dict[str, Any]:
    """1. Probe on the inner fitting rows, epoch count by early stopping on the inner stop rows.
    2. Refit on all training rows for that many epochs. Returns the weights as numpy arrays."""
    torch.set_num_threads(THREADS)
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        _, history, best_epoch = _train(kind, c, seed, probe, c["max_epochs"], stop)
        epochs = max(1, best_epoch)
        net, _, _ = _train(kind, c, seed, full, epochs)
    finally:
        torch.use_deterministic_algorithms(previous)
    state = {k: v.detach().numpy().copy() for k, v in net.state_dict().items()}
    return {"state": state, "epochs": epochs, "history": history}


def _predict_batch(kind: str, steps: int) -> int:
    """Memory grows with steps (recurrent) or steps^2 (attention); keep it near the 32-step cost."""
    scale = (32 / max(steps, 1)) ** (2 if kind == "transformer" else 1)
    return max(64, min(PREDICT_BATCH, int(PREDICT_BATCH * scale)))


def predict(kind: str, c: dict[str, Any], state: dict[str, np.ndarray], seq: np.ndarray, static: np.ndarray) -> np.ndarray:
    torch.set_num_threads(THREADS)
    net = _network(kind, c, static.shape[1])
    net.load_state_dict({k: torch.from_numpy(np.asarray(v)) for k, v in state.items()})
    return _run(net, kind, seq, static)


def serve() -> None:
    """Helper-process loop: reads (function name, args) pickles from stdin, writes
    ("ok", result) or ("error", message) pickles to stdout. Only deep.py starts it, and only
    deep.py writes to it."""
    import pickle
    import sys
    inp = sys.stdin.buffer
    out = _CHANNEL if "_CHANNEL" in globals() else sys.stdout.buffer
    sys.stdout = sys.stderr                     # stray prints must not corrupt the channel
    calls = {"fit": fit, "predict": predict}
    while True:
        try:
            name, args = pickle.load(inp)
        except EOFError:
            return
        try:
            reply = ("ok", calls[name](*args))
        except Exception as e:  # reported to the caller, which raises it
            reply = ("error", f"{type(e).__name__}: {e}")
        pickle.dump(reply, out, protocol=pickle.HIGHEST_PROTOCOL)
        out.flush()


if __name__ == "__main__":
    serve()
