"""Additions to a frozen control model: energy (research doc 13.21, E1 and E2) and carried error (13.22, E5).

upgrade() saves a NEW control model. Its controllers are those of the base model, unchanged; the base model and the
thermal model are only read. New are
  E1  a power model where the base has none, fitted on heating_power - cooling_power (SolAce, UMAR);
  E2  the daily energy weights (twin.daily_energy) for the buildings in DAILY_ENERGY, where the remedy passed its
      rule on the training folds. SolAce failed it.
Fitted on the training split, scored on validation; the test split is not read. The new model serves nothing until it
is test-scored, listed in twin.manifest and part of an ACTIVE pairing: three steps that need the owner.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from bm_common import db, registry
from bm_common.problems import ApiError
from twin import SERVICE, carry, control_training as ct, daily_energy, rc, training
from twin.data import LOOKBACK, building_info, load, window

DAILY_ENERGY = ("b-dfab", "b-umar")
PROTOCOL = "m2.1"


def upgrade(base_control_id: str, daily: bool | None = None) -> dict[str, Any]:
    with db.connect() as conn:
        base = registry.get(conn, SERVICE, base_control_id)
        metrics = base["metrics"] or {}
        if metrics.get("kind") != ct.KIND or metrics.get("protocol") != PROTOCOL:
            raise ApiError("VALIDATION_FAILED", f"model {base_control_id} is not a control model of protocol {PROTOCOL}")
        bundle = registry.load(base)
        tbundle = registry.load(registry.get(conn, SERVICE, bundle["thermal_model_id"]))
        building = base["building_id"]
        info = building_info(conn, building)
        (tr0, tr1), (va0, va1) = window(info.split, "train"), window(info.split, "validation")
        loaded = load(conn, info, tr0 - LOOKBACK, va1)
        source = ct.with_net_meter(conn, info, loaded)
    if source is None:
        raise ApiError("CAPABILITY_MISSING", f"'{building}' has no HVAC power meter", missing=["hvac_power"])
    daily = building in DAILY_ENERGY if daily is None else daily
    train, val = training.mask(loaded.grid, tr0, tr1), training.mask(loaded.grid, va0, va1)
    zones = bundle["zones"]
    frames = {z: rc.zone_frame(loaded.weather, loaded.zones[z]) for z in zones}
    ctrls = {z: p["controller"] for z, p in zones.items()}
    fitted = bundle["power"] is None
    if fitted:                                                       # only rooms the twin can simulate
        power = ct.fit_power(loaded, train, val, {**tbundle, "zones": {z: tbundle["zones"][z] for z in zones}}, PROTOCOL)
        if power is None:
            raise ApiError("VALIDATION_FAILED", f"'{building}': too few complete steps to fit a power model")
    else:
        power = dict(bundle["power"])
    if daily:
        runs: dict[str, np.ndarray] = {}
        ct.score_power(loaded, train, tbundle, power, ctrls, frames, arrays=runs)
        if not runs:
            raise ApiError("VALIDATION_FAILED", f"'{building}': no complete 24-h training run")
        power["daily_energy"] = daily_energy.fit(runs["twin"], runs["yesterday"], runs["change"], runs["metered"])
    power["validation"] = ct.score_power(loaded, val, tbundle, power, ctrls, frames, whatif=True)

    version = ct.model_version()
    out = {k: v for k, v in metrics.items() if not k.startswith("test_") and "_test_" not in k}   # the base's test scores stay its own
    out.update(ct.summarise(zones, power["validation"], "val"))
    out.update({"energy_basis": "HVAC_THERMAL", "meter_source": source, "base_control_model_id": base["model_id"],
                "power_model": "fitted" if fitted else "base", "daily_energy": float(daily)})
    with db.connect() as conn:
        row = registry.save(conn, SERVICE, {**bundle, "version": version, "power": power}, building_id=building,
                            dataset_id=info.dataset_id, algorithm=ct.ALGORITHM, name=f"{building}-twin-control",
                            version=version, feature_set=ct.FEATURE_SET, metrics=registry.clean(out),
                            config={"thermal_model_id": bundle["thermal_model_id"], "protocol": PROTOCOL,
                                    "base_control_model_id": base["model_id"], "amendment": 9}, split="validation", job_id=None)
    return row


def add_carry(base_control_id: str) -> dict[str, Any]:
    """A NEW control model equal to the base but for the carried error of each room (twin.carry), fitted on train."""
    with db.connect() as conn:
        base = registry.get(conn, SERVICE, base_control_id)
        metrics, building = base["metrics"] or {}, base["building_id"]
        if metrics.get("kind") != ct.KIND or metrics.get("protocol") != PROTOCOL:
            raise ApiError("VALIDATION_FAILED", f"model {base_control_id} is not a control model of protocol {PROTOCOL}")
        bundle = registry.load(base)
        tbundle = registry.load(registry.get(conn, SERVICE, bundle["thermal_model_id"]))
        info = building_info(conn, building)
        (tr0, tr1), (va0, va1) = window(info.split, "train"), window(info.split, "validation")
        loaded = load(conn, info, tr0 - LOOKBACK, va1)
    train, val = training.mask(loaded.grid, tr0, tr1), training.mask(loaded.grid, va0, va1)
    frames = {z: rc.zone_frame(loaded.weather, loaded.zones[z]) for z in bundle["zones"]}
    zones = {z: {**p, "carry": carry.fit(frames[z], train, tbundle["zones"][z])} for z, p in bundle["zones"].items()}
    version = ct.model_version()
    new = {**bundle, "version": version, "zones": zones}
    out = {k: v for k, v in metrics.items() if not k.startswith("test_") and "_test_" not in k}
    out.update(ct.carried_errors(new, tbundle, frames, val, "val"))
    out["base_control_model_id"] = base["model_id"]
    with db.connect() as conn:
        return registry.save(conn, SERVICE, new, building_id=building, dataset_id=info.dataset_id, algorithm=ct.ALGORITHM,
                             name=f"{building}-twin-control", version=version, feature_set=ct.FEATURE_SET,
                             metrics=registry.clean(out), config={"thermal_model_id": bundle["thermal_model_id"], "protocol": PROTOCOL,
                             "base_control_model_id": base["model_id"], "amendment": 10}, split="validation", job_id=None)
