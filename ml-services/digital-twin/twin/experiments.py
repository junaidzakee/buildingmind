"""Research runs for the S4 thermal twin, run as the service's own DB login:

    ./infrastructure/scripts/run-ml.sh twin twin.experiments train --building b-dfab [--activate]
    ./infrastructure/scripts/run-ml.sh twin twin.experiments test --building b-dfab      # once per model
    ./infrastructure/scripts/run-ml.sh twin twin.experiments filters --building b-umar
    ./infrastructure/scripts/run-ml.sh twin twin.experiments table --building b-dfab

Milestone 2 (controllers and HVAC power, fitted against the building's ACTIVE thermal model, which is
read only):

    ./infrastructure/scripts/run-ml.sh twin twin.experiments control-train --building b-dfab
    ./infrastructure/scripts/run-ml.sh twin twin.experiments control-test --building b-dfab   # once per model
    ./infrastructure/scripts/run-ml.sh twin twin.experiments control-table --building b-dfab

`train --activate` activates the new model: selection uses validation only, never test.
"""

from __future__ import annotations

import argparse
import json
import logging

from bm_common import db, registry
from twin import SERVICE, rc, training
from twin.data import building_info, filter_report


def newest(conn, building: str, kind: str = training.KIND) -> dict:
    row = conn.execute(f"""SELECT {registry.COLUMNS} FROM ml.model WHERE module = %s AND building_id = %s
                             AND status IN ('READY', 'ACTIVE') AND metrics ->> 'kind' = %s
                           ORDER BY trained_at DESC LIMIT 1""", (SERVICE, building, kind)).fetchone()
    if row is None:
        raise SystemExit(f"no {kind} twin model for {building}")
    return row


def control_table(building: str) -> None:
    with db.connect() as conn:
        row = newest(conn, building, "control")
    b = registry.load(row)
    m = row["metrics"]
    print(f"control model {row['model_id']} {row['version']} status {row['status']}, thermal model {b['thermal_model_id']}, "
          f"protocol {b['spec'].get('protocol', 'm2')}")
    for z, p in b["zones"].items():
        pl, c = p["plausibility"], p["controller"]
        print(f"\n{z}: {p['structure']} kp={c['kp']:.3f} ki={c['ki']:.4f} u0={c['u0']:.3f} plausible={pl['plausible']} "
              f"radius={pl['closed_loop_spectral_radius']} Ti_h={pl['integral_time_h']} evidence={p['setpoint_evidence']}")
        if p.get("lag"):
            lg = p["lag"]
            print("  valve lag (m2.1):", {"selected": lg["selected"], "plausible": lg["plausible"], "alpha": round(lg["alpha"], 4),
                                          "tau_h": round(lg["valve_time_constant_h"], 2),
                                          "criterion": {k: round(v, 4) if v is not None else None for k, v in lg["closed_loop_criterion"].items()},
                                          "valve_rmse": {k: round(v, 4) if v is not None else None for k, v in lg["valve_replay_rmse"].items()}})
        print("  selection:", {k: (round(v, 3) if v is not None else None) for k, v in p["selection"]["values"].items()},
              "plausible:", p["selection"]["plausible"])
        for split in ("val", "test"):
            for h in rc.HORIZONS:
                cells = [f"{x} {m[k]:.3f}" if isinstance(m.get(k := f"{z}_{split}_{x}_rmse_{h}"), float) else f"{x} -"
                         for x in ("closed_loop", "closed_loop_instant", "open_loop", "persistence", "closed_loop_constant_ref")]
                print(f"  {split:4s} {h:>3s} T RMSE: " + " | ".join(cells))
            vals = {x: m.get(f"{z}_{split}_valve_{x}_rmse") for x in ("controller", "controller_instant", "constant_ref", "persistence",
                                                                      "controller_departure", "constant_ref_departure")}
            print(f"  {split:4s} valve RMSE:", {k: (round(v, 3) if v is not None else None) for k, v in vals.items()},
                  "departure steps", m.get(f"{z}_{split}_valve_departure_steps"))
        print("  what-if (validation, extrapolated):", {k: {kk: (round(vv, 3) if isinstance(vv, float) else vv)
                                                          for kk, vv in w.items()} for k, w in p["whatif"].items()})
    if b["skipped"]:
        print("\nskipped:", b["skipped"])
    if b["power"]:
        pw = b["power"]
        print("\npower:", pw["structure"], {s: {"C_kwh_per_k": [round(x, 3) for x in f["C_kwh_per_k"]], "p0_kw": round(f["p0_kw"], 3)}
                                           for s, f in pw["fits"].items()}, "selection", pw["selection"])
    print("\npooled:", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()
                                   if not k.startswith("z-")}, indent=1))


def table(building: str) -> None:
    with db.connect() as conn:
        row = newest(conn, building)
    bundle = registry.load(row)
    m = row["metrics"]
    print(f"model {row['model_id']} {row['version']} status {row['status']}")
    for z, p in bundle["zones"].items():
        pl = p["plausibility"]
        print(f"\n{z}: {p['structure']} (valve {p['kind']}), plausible={pl['plausible']}, tau_h={pl['time_constants_h']}, "
              f"at_bounds={pl['at_bounds']}, params={ {k: round(v, 5) for k, v in p['params'].items()} }")
        print("  selection (mean val RMSE 1h/6h/24h):", {k: (round(v, 3) if v is not None else None) for k, v in p["selection"]["values"].items()})
        for split in ("val", "test"):
            for h in rc.HORIZONS:
                cells = []
                for model in ("selected", "persistence", "arx", "direct"):
                    v = m.get(f"{z}_{split}_{model}_rmse_{h}")
                    cells.append(f"{model} {v:.3f}" if isinstance(v, (int, float)) else f"{model} -")
                runs = m.get(f"{z}_{split}_runs_{h}")
                print(f"  {split:4s} {h:>3s} RMSE: " + " | ".join(cells) + (f"  (runs {int(runs)})" if runs else ""))
    if bundle["skipped"]:
        print("\nskipped:", bundle["skipped"])
    print("\npooled:", json.dumps({k: round(v, 4) for k, v in m.items() if isinstance(v, float)
                                   and (k.startswith("val_") or k.startswith("test_"))}, indent=1))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["train", "test", "filters", "table", "control-train", "control-test",
                                            "control-table"])
    parser.add_argument("--building", required=True)
    parser.add_argument("--activate", action="store_true")
    args = parser.parse_args()
    if args.command == "train":
        summary = training.train({"building_id": args.building, "algorithm": "rc"})
        print(json.dumps({k: summary[k] for k in ("model_id", "version", "status")}))
        if args.activate:
            with db.connect() as conn:
                training.activate(conn, summary["model_id"])
            print("activated")
    elif args.command == "test":
        with db.connect() as conn:
            row = newest(conn, args.building)
        result = training.evaluate([row["model_id"]], "test")
        print(json.dumps({k: v for k, v in result["results"][0]["metrics"].items() if k.startswith("test_")}, indent=1))
    elif args.command == "filters":
        with db.connect() as conn:
            info = building_info(conn, args.building)
            for r in filter_report(conn, info):
                if r["status"] in ("quality", "implausible"):
                    print(r)
    elif args.command == "control-train":
        summary = training.train({"building_id": args.building, "algorithm": "pi"})
        print(json.dumps({k: summary[k] for k in ("model_id", "version", "status")}))
    elif args.command == "control-test":
        with db.connect() as conn:
            row = newest(conn, args.building, "control")
        result = training.evaluate([row["model_id"]], "test")
        print(json.dumps({k: v for k, v in result["results"][0]["metrics"].items() if not k.startswith("z-")}, indent=1))
    elif args.command == "control-table":
        control_table(args.building)
    else:
        table(args.building)


if __name__ == "__main__":
    main()
