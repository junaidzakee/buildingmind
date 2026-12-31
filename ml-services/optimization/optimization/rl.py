"""DQN and PPO against exhaustive search: an investigation, not used by live decisions (S5_AGENTIC_AI.md section 3).

One decision is one episode: the agent sees the building's state, picks one of the nine actions of two zones (each zone
left alone, or HVAC_REDUCE 0.75 or 0.5 for 60 minutes) and gets -J, or -1 when the action is infeasible. The twin is
deterministic, so all nine answers of every decision time are simulated once and the agents learn from that table; what
they see is exactly what the twin would have answered. With one step per episode there is no next state to bootstrap from:
the target of DQN is the reward, and the advantage of PPO is the reward minus the critic's estimate.

    docker compose run --rm -v ./data/derived:/repo/data/derived optimization python -m optimization.rl table train
    docker compose run --rm -v ./data/derived:/repo/data/derived optimization python -m optimization.rl table test
    ./infrastructure/scripts/run-ml.sh optimization optimization.rl train     # needs torch; result in ops.job

torch is imported only where it is used, so the service image does not need it.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import socket
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bm_common import db, jobs
from bm_common.problems import ApiError
from bm_common.settings import get_settings
from optimization import clients
from optimization.objective import evaluate
from optimization.problem import Weights

log = logging.getLogger(__name__)
JOB = "optimization.rl"
BUILDING, ZONES = "b-solace", ("z-solace-living", "z-solace-office")
KEPT = (1.0, 0.75, 0.5)
ACTIONS = tuple((a, b) for a in KEPT for b in KEPT)             # index 0 does nothing, the last halves both
WEIGHTS = Weights(0.6, 0.3, 0.1)
THRESHOLD_PCT = 2.0
HORIZON_MIN, ACTION_MIN = 240, 60
TEST_WEEKS = ("2020-08-17", "2020-11-23", "2021-02-08", "2021-05-10")
TRAIN = ("2019-07-01", "2020-07-01")                            # end excluded
SEEDS = (1, 2, 3, 4, 5)
STEPS, BATCH, HIDDEN = 6000, 64, 64
MODES = ("HEATING", "COOLING")


def times(split: str) -> list[pd.Timestamp]:
    """Hourly 00:00 to 20:00, as in the comparison; training takes every third hour of every day of its year."""
    days = [d for w in TEST_WEEKS for d in pd.date_range(w, periods=7, tz="UTC")] if split == "test" \
        else pd.date_range(*TRAIN, tz="UTC", inclusive="left")
    return [d + pd.Timedelta(hours=h) for d in days for h in range(0, 21, 1 if split == "test" else 3)]


def features(state: dict[str, Any], at: pd.Timestamp) -> list[float]:
    """What is known at the decision: weather, HVAC power, time and per zone temperature, setpoint, mode, valve, presence."""
    def num(x: Any) -> float:
        return float("nan") if x is None else float(x)

    hour, year = 2 * math.pi * at.hour / 24, 2 * math.pi * at.day_of_year / 365
    b, w = state["building"], state["weather"]
    out = [math.sin(hour), math.cos(hour), math.sin(year), math.cos(year), float(at.day_of_week >= 5), num(w["outdoor_temperature_degc"]),
           num(w["solar_irradiance_wm2"]), num(b["heating_power_kw"]), num(b["cooling_power_kw"])]
    zones = {z["zone_id"]: z for z in state["zones"]}
    for zone in ZONES:
        z = zones[zone]
        presence = z["occupancy"]["presence"]
        out += [num(z["air_temperature_degc"]), num(z["setpoint_degc"]), num(z["valve_position"]), *(float(z["hvac_mode"] == m) for m in MODES),
                float(presence is True), float(presence is None)]
    return out


def one_time(at: pd.Timestamp) -> dict[str, Any] | None:
    """State and the reward, feasibility and saving of all nine actions; None when the twin cannot simulate this time."""
    start = at.strftime("%Y-%m-%dT%H:%M:%SZ")
    try:
        state = clients.building_state(BUILDING, start)
        limits = {z: clients.comfort_limits(z, start) for z in ZONES}
        answer = clients.simulate(BUILDING, start, HORIZON_MIN, [{"candidate_id": str(i), "actions": [
            {"zone_id": z, "action_type": "NO_ACTION", "duration_min": 0} if v == 1.0 else
            {"zone_id": z, "action_type": "HVAC_REDUCE", "value": v, "duration_min": ACTION_MIN} for z, v in zip(ZONES, a)]} for i, a in enumerate(ACTIONS)])
    except ApiError as exc:
        if exc.code == "DEPENDENCY_UNAVAILABLE":
            raise
        return None
    outcomes = [evaluate(r, HORIZON_MIN, limits) for r in answer["results"]]
    empty = [next(z for z in state["zones"] if z["zone_id"] == zone)["occupancy"]["presence"] is False for zone in ZONES]
    return {"at": start, "x": features(state, at), "J": [o.objective(WEIGHTS) for o in outcomes], "feasible": [i == 0 or o.feasible for i, o in enumerate(outcomes)],
            "saving": [o.saving_pct for o in outcomes], "rule": ACTIONS.index(tuple(0.5 if e else 1.0 for e in empty))}


def path(split: str) -> Path:
    return get_settings().artefact_root / "optimization" / f"rl-{BUILDING}-{split}.json"


def build_table(split: str) -> dict[str, Any]:
    wanted = times(split)
    with ThreadPoolExecutor(4) as pool:
        rows = [r for r in pool.map(one_time, wanted) if r]
    path(split).parent.mkdir(parents=True, exist_ok=True)
    path(split).write_text(json.dumps(rows))
    return {"split": split, "asked": len(wanted), "simulated": len(rows)}


class Table:
    """Rows of a split as arrays; missing inputs take the training mean and are scaled by the training spread."""

    def __init__(self, rows: list[dict[str, Any]], like: Table | None = None):
        x = np.array([r["x"] for r in rows], dtype=float)
        self.mean = like.mean if like else np.nan_to_num(np.nanmean(x, axis=0))
        self.std = like.std if like else np.maximum(np.nan_to_num(np.nanstd(x, axis=0)), 1e-3)
        self.x = np.where(np.isnan(x), 0.0, (x - self.mean) / self.std).clip(-5, 5).astype(np.float32)
        self.J, self.feasible = np.array([r["J"] for r in rows]), np.array([r["feasible"] for r in rows], dtype=bool)
        self.saving, self.rule = np.array([r["saving"] for r in rows]), np.array([r["rule"] for r in rows])
        self.reward = np.where(self.feasible, -self.J, -1.0).astype(np.float32)

    def score(self, chosen: np.ndarray) -> dict[str, float]:
        i = np.arange(len(chosen))
        best = np.where(self.feasible, self.J, np.inf).min(axis=1)
        good = self.feasible[i, chosen] & (self.J[i, chosen] <= best + WEIGHTS.alpha * THRESHOLD_PCT / 100 + 1e-9)
        return {"mean_reward": round(float(self.reward[i, chosen].mean()), 4), "decision_accuracy_pct": round(100 * float(good.mean()), 1),
                "infeasible_pct": round(100 * float((~self.feasible[i, chosen]).mean()), 1),
                "mean_saving_4h_pct": round(float(self.saving[i, chosen].mean()), 2), "acts_pct": round(100 * float((chosen > 0).mean()), 1)}


def _net(inputs: int, outputs: int):
    from torch import nn
    return nn.Sequential(nn.Linear(inputs, HIDDEN), nn.Tanh(), nn.Linear(HIDDEN, HIDDEN), nn.Tanh(), nn.Linear(HIDDEN, outputs))


def dqn(train: Table, seed: int, steps: int = STEPS):
    """Epsilon-greedy choices into a replay memory; the network regresses the reward of the chosen action."""
    import torch
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = _net(train.x.shape[1], len(ACTIONS))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    x, reward = torch.from_numpy(train.x), torch.from_numpy(train.reward)
    memory: list[tuple[np.ndarray, np.ndarray]] = []
    for step in range(steps):
        epsilon = max(0.05, 1 - step / (0.6 * steps))
        rows = rng.integers(len(train.x), size=BATCH)
        with torch.no_grad():
            greedy = net(x[rows]).argmax(1).numpy()
        memory.append((rows, np.where(rng.random(BATCH) < epsilon, rng.integers(len(ACTIONS), size=BATCH), greedy)))
        if len(memory) > 500:
            memory.pop(0)
        r, a = memory[rng.integers(len(memory))]
        loss = torch.nn.functional.smooth_l1_loss(net(x[r])[torch.arange(BATCH), torch.from_numpy(a)], reward[r, a], beta=0.1)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net


def ppo(train: Table, seed: int, steps: int = STEPS, clip: float = 0.2, epochs: int = 4, entropy: float = 0.01):
    """Clipped policy gradient with a critic; as many decisions sampled as DQN."""
    import torch
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    actor, critic = _net(train.x.shape[1], len(ACTIONS)), _net(train.x.shape[1], 1)
    opt = torch.optim.Adam([*actor.parameters(), *critic.parameters()], lr=1e-3)
    x, reward = torch.from_numpy(train.x), torch.from_numpy(train.reward)
    size = 4 * BATCH
    for _ in range(steps // 4):
        rows = rng.integers(len(train.x), size=size)
        with torch.no_grad():
            before = torch.distributions.Categorical(logits=actor(x[rows]))
            a = before.sample()
            old, r = before.log_prob(a), reward[rows, a]
            gain = r - critic(x[rows])[:, 0]
            gain = (gain - gain.mean()) / (gain.std() + 1e-6)
        for _ in range(epochs):
            now = torch.distributions.Categorical(logits=actor(x[rows]))
            ratio = (now.log_prob(a) - old).exp()
            loss = (-torch.min(ratio * gain, ratio.clamp(1 - clip, 1 + clip) * gain).mean() + 0.5 * ((critic(x[rows])[:, 0] - r) ** 2).mean()
                    - entropy * now.entropy().mean())
            opt.zero_grad()
            loss.backward()
            opt.step()
    return actor


def choose(net, table: Table) -> np.ndarray:
    import torch
    with torch.no_grad():
        return net(torch.from_numpy(table.x)).argmax(1).numpy()


def compare(train: Table, test: Table, seeds: tuple[int, ...] = SEEDS, steps: int = STEPS) -> tuple[dict[str, Any], dict[str, Any]]:
    """(scores on the four weeks, trained networks)."""
    n = len(test.x)
    out: dict[str, Any] = {"exhaustive": test.score(np.where(test.feasible, test.J, np.inf).argmin(axis=1)), "always_half": test.score(np.full(n, len(ACTIONS) - 1)),
                           "never": test.score(np.zeros(n, dtype=int)), "rule": test.score(test.rule)}
    nets: dict[str, Any] = {}
    for name, learn in (("DQN", dqn), ("PPO", ppo)):
        runs = []
        for seed in seeds:
            nets[f"{name}-{seed}"] = net = learn(train, seed, steps)
            runs.append(test.score(choose(net, test)))
        out[name] = {k: {"mean": round(float(np.mean([r[k] for r in runs])), 4), "min": min(r[k] for r in runs), "max": max(r[k] for r in runs)} for k in runs[0]}
    return out, nets


def train_and_record(steps: int = STEPS) -> dict[str, Any]:
    import torch
    torch.set_num_threads(2)
    train = Table(json.loads(path("train").read_text()))
    test = Table(json.loads(path("test").read_text()), like=train)
    scores, nets = compare(train, test, steps=steps)
    for name, net in nets.items():
        torch.save({"state": net.state_dict(), "mean": train.mean, "std": train.std}, path("train").with_name(f"rl-{BUILDING}-{name}.pt"))
    result = {"building_id": BUILDING, "train": {"start": TRAIN[0], "end": TRAIN[1], "decisions": len(train.x)},
              "test": {"weeks": list(TEST_WEEKS), "decisions": len(test.x)}, "actions": [list(a) for a in ACTIONS], "seeds": list(SEEDS),
              "steps": steps, "scores": scores, "notes": ["Simulated with the digital twin; nothing was measured or controlled."]}
    record(result)
    return result


def record(result: dict[str, Any]) -> str:
    """The result as a finished job, so that GET /jobs/{id} shows it. No worker handles this job type."""
    worker = f"{socket.gethostname()}:{os.getpid()}"
    with db.connect() as conn:
        job_id = jobs.enqueue(conn, JOB, {"building_id": result["building_id"], "steps": result["steps"]})
    jobs.claim([JOB], worker)
    jobs.complete(job_id, worker, result)
    log.info("recorded as job %s", job_id)
    return job_id


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("table").add_argument("split", choices=["train", "test"])
    sub.add_parser("train")
    args = parser.parse_args()
    print(json.dumps(build_table(args.split) if args.command == "table" else train_and_record(), indent=2))


if __name__ == "__main__":
    main()
