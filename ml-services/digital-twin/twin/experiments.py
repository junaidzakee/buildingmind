"""Research runs for the S4 thermal twin, run as the service's own DB login:

    ./infrastructure/scripts/run-ml.sh twin twin.experiments train --building b-dfab [--activate]
    ./infrastructure/scripts/run-ml.sh twin twin.experiments test --building b-dfab      # once per model
    ./infrastructure/scripts/run-ml.sh twin twin.experiments filters --building b-umar
    ./infrastructure/scripts/run-ml.sh twin twin.experiments table --building b-dfab

`train --activate` activates the new model: selection uses validation only, never test.
"""

from __future__ import annotations

import argparse
import json
import logging

from bm_common import db, registry
from twin import SERVICE, rc, training
from twin.data import building_info, filter_report


def newest(conn, building: str) -> dict:
    row = conn.execute(f"""SELECT {registry.COLUMNS} FROM ml.model WHERE module = %s AND building_id = %s
                             AND status IN ('READY', 'ACTIVE') AND metrics ->> 'kind' = %s
                           ORDER BY trained_at DESC LIMIT 1""", (SERVICE, building, training.KIND)).fetchone()
    if row is None:
        raise SystemExit(f"no thermal twin model for {building}")
    return row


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
    parser.add_argument("command", choices=["train", "test", "filters", "table"])
    parser.add_argument("--building", required=True)
    parser.add_argument("--activate", action="store_true")
    args = parser.parse_args()
    if args.command == "train":
        summary = training.train({"building_id": args.building, "algorithm": "rc"})
        print(json.dumps({k: summary[k] for k in ("model_id", "version", "status")}))
        if args.activate:
            with db.connect() as conn:
                registry.activate(conn, SERVICE, summary["model_id"])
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
    else:
        table(args.building)


if __name__ == "__main__":
    main()
