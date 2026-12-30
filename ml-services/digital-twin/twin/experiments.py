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

Milestone 3 (scenario engine), stage 1: thermal-controller pairings (twin/pairing.py). Every command
names its models or pairing explicitly; none picks the newest model or uses ml.model's ACTIVE flag:

    ./infrastructure/scripts/run-ml.sh twin twin.experiments pairing-list [--building b-dfab] [--status DRAFT]
    ./infrastructure/scripts/run-ml.sh twin twin.experiments pairing-create --building b-dfab --thermal <id> --control <id> [--note ...]
    ./infrastructure/scripts/run-ml.sh twin twin.experiments pairing-compose --pairing <id>     # scope + training envelope
    ./infrastructure/scripts/run-ml.sh twin twin.experiments pairing-validate --pairing <id>
    ./infrastructure/scripts/run-ml.sh twin twin.experiments pairing-activate --pairing <id> [--replace]
    ./infrastructure/scripts/run-ml.sh twin twin.experiments pairing-retire --pairing <id>
    ./infrastructure/scripts/run-ml.sh twin twin.experiments pairing-show --pairing <id>

Remediation step R1 (protocol m2.2, research doc section 13): training-year cross-validation of a
frozen control model's recipe against persistence (diagnostic; reads training rows only, writes a JSON
file under the artefact root, never a model row):

    ./infrastructure/scripts/run-ml.sh twin twin.experiments eval-cv --building b-dfab --control <id> [--boot 1000]

Remediation step R2 (research doc 13.10): cross-validated decision for the meter-mode candidate, then (only
for a building that passes) the candidate fitted on the training split with its validation confirmation,
and the single test scoring of a confirmed candidate, always by explicit model id. r2-train and r2-test are
refused (FORBIDDEN) unless m2.2 is in control_training.RESEARCH_TRAINING_APPROVED, which is empty:

    ./infrastructure/scripts/run-ml.sh twin twin.experiments eval-cv --building b-dfab --control <m2.1 id> --r2
    ./infrastructure/scripts/run-ml.sh twin twin.experiments r2-train --building b-dfab --control <m2.1 id>
    ./infrastructure/scripts/run-ml.sh twin twin.experiments r2-test --building b-dfab --model <candidate id>
    ./infrastructure/scripts/run-ml.sh twin twin.experiments eval-cv --building b-dfab --control <m2.1 id> --r3

R3 validation confirmation (research doc 13.12), once, by explicit ids, for the only approved pair
(b-dfab, r3_gate_B; any other pair is refused before anything is read); it
reads the validation year (never the test year), fits nothing and writes a JSON file, never a model row:

    ./infrastructure/scripts/run-ml.sh twin twin.experiments r3-validate --building b-dfab --control <m2.1 id> --candidate r3_gate_B

`train --activate` activates the new model: selection uses validation only, never test.
"""

from __future__ import annotations

import argparse
import json
import logging

from bm_common import db, registry
from bm_common.problems import ApiError
from twin import SERVICE, energy_upgrade, evaluation, pairing, rc, training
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


PAIRING_COMMANDS = ("pairing-list", "pairing-create", "pairing-compose", "pairing-validate", "pairing-activate",
                    "pairing-retire", "pairing-show")


def _print(x) -> None:
    print(json.dumps(x, indent=1, default=str))


def pairing_command(args: argparse.Namespace) -> None:
    """Pairing management (milestone 3, CLI only). An ApiError ends the command with its code and detail."""
    cmd = args.command
    need = {"pairing-create": ("building", "thermal", "control")}.get(cmd, () if cmd == "pairing-list" else ("pairing",))
    missing = [f"--{n}" for n in need if not getattr(args, n)]
    if missing:
        raise SystemExit(f"{cmd} needs {', '.join(missing)}")
    try:
        if cmd == "pairing-create":
            row = pairing.create_and_compose(args.building, args.thermal, args.control, args.note, "cli")
            _print(pairing.summary(row))
            return
        with db.connect() as conn:
            if cmd == "pairing-list":
                _print([pairing.summary(r) for r in pairing.list_pairings(conn, args.building, args.status)])
            elif cmd == "pairing-compose":
                _print(pairing.summary(pairing.compose(conn, args.pairing)))
            elif cmd == "pairing-validate":
                report = pairing.validate(conn, args.pairing)
                _print(report)
                if not report["ok"]:
                    conn.commit()                                    # keep the stored report
                    raise SystemExit(f"pairing {args.pairing} failed: {', '.join(report['failed'])}")
            elif cmd == "pairing-activate":
                _print(pairing.summary(pairing.activate(conn, args.pairing, replace=args.replace)))
            elif cmd == "pairing-retire":
                _print(pairing.summary(pairing.retire(conn, args.pairing)))
            else:
                _print(pairing.get(conn, args.pairing))
    except ApiError as exc:
        raise SystemExit(f"{exc.code}: {exc.detail}") from None


def eval_cv(building: str, control_id: str, boot: int, r2: bool = False, r3: bool = False) -> None:
    try:
        result = evaluation.cross_validate(building, control_id, boot, r2=r2, r3=r3)
    except ApiError as exc:
        raise SystemExit(f"{exc.code}: {exc.detail}") from None
    path = evaluation.save(result)
    print(f"saved {path}")
    for name, c in result["comparisons"].items():
        a = c["average"]
        dirs = "  ".join(f"{k} {d.get('rel', float('nan')) * 100:+.1f}% [{d['rel_ci95'][0] * 100:+.1f}, "
                         f"{d['rel_ci95'][1] * 100:+.1f}] {d['verdict']}" if d.get("rel") is not None else f"{k} n/a"
                         for k, d in c["directions"].items())
        avg = (f"avg {a['rel'] * 100:+.1f}% [{a['rel_ci95'][0] * 100:+.1f}, {a['rel_ci95'][1] * 100:+.1f}] {a['verdict']}"
               f"{'' if a['consistent'] else ' (directions disagree)'}") if a.get("rel") is not None else "avg n/a"
        print(f"{name:55s} {dirs}  |  {avg}")
    if "r2_decision" in result:
        d = result["r2_decision"]
        print(f"R2 decision for {building}: {'PASSED' if d['passed'] else 'FAILED'}")
        for k, v in d.get("checks", {}).items():
            print(f"  {'ok  ' if v else 'FAIL'} {k}")
    for name, d in result.get("r3_decision", {}).items():
        print(f"R3 decision for {building}, {name}: {'PASSED' if d['passed'] else 'FAILED'} "
              f"(training-year cross-validation only; nothing trained, validated or test-scored)")
        for k, v in d.get("checks", {}).items():
            print(f"  {'ok  ' if v else 'FAIL'} {k}")


def r3_validate(building: str, control_id: str, cand: str, boot: int) -> None:
    try:
        result = evaluation.validate_r3(building, control_id, cand, boot)
    except ApiError as exc:
        raise SystemExit(f"{exc.code}: {exc.detail}") from None
    path = evaluation.save(result, tag="val")
    print(f"saved {path}")
    for name, c in result["comparisons"].items():
        print(f"{name:55s} {c['rel'] * 100:+.1f}% [{c['rel_ci95'][0] * 100:+.1f}, {c['rel_ci95'][1] * 100:+.1f}] "
              f"{c['verdict']}" if c.get("rel") is not None else f"{name:55s} n/a")
    d = result["r3_validation_decision"]
    print(f"R3 validation confirmation for {building}, {cand}: {'PASSED' if d['passed'] else 'FAILED'} (point values)")
    for k, v in d.get("checks", {}).items():
        print(f"  {'ok  ' if v else 'FAIL'} {k}")
    for k, v in d.get("reported_not_deciding", {}).items():
        print(f"  (reported) {k}: {v}")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["train", "test", "filters", "table", "control-train", "control-test",
                                            "control-table", "eval-cv", "r2-train", "r2-test", "r3-validate", "energy-upgrade", "carry-upgrade",
                                            *PAIRING_COMMANDS])
    parser.add_argument("--building")
    parser.add_argument("--activate", action="store_true")
    parser.add_argument("--thermal", help="thermal model id (pairing-create)")
    parser.add_argument("--control", help="control model id (pairing-create)")
    parser.add_argument("--pairing", help="pairing id")
    parser.add_argument("--status", choices=pairing.STATUSES, help="pairing-list filter")
    parser.add_argument("--note")
    parser.add_argument("--replace", action="store_true", help="pairing-activate: retire the building's ACTIVE pairing")
    parser.add_argument("--boot", type=int, default=evaluation.BOOTSTRAP, help="eval-cv: bootstrap resamples")
    parser.add_argument("--r2", action="store_true", help="eval-cv: also the R2 meter-mode candidate and its decision")
    parser.add_argument("--r3", action="store_true", help="eval-cv: also the R3 closure-gate candidates A and B and their decisions")
    parser.add_argument("--model", help="r2-test: the candidate control model id")
    parser.add_argument("--candidate", choices=sorted(evaluation.R3_CANDIDATES), help="r3-validate: the R3 candidate")
    args = parser.parse_args()
    if args.command in PAIRING_COMMANDS:
        pairing_command(args)
        return
    if not args.building:
        parser.error(f"{args.command} needs --building")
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
    elif args.command == "eval-cv":
        if not args.control:
            parser.error("eval-cv needs --control (an explicit control model id)")
        eval_cv(args.building, args.control, args.boot, args.r2, args.r3)
    elif args.command == "carry-upgrade":
        if not args.control:
            parser.error("carry-upgrade needs --control (the control model to extend)")
        row = energy_upgrade.add_carry(args.control)
        print(json.dumps({k: row[k] for k in ("model_id", "version", "status", "artefact_sha256")}
                         | {k: v for k, v in row["metrics"].items() if k.startswith("val_closed_loop_")}, indent=1))
    elif args.command == "energy-upgrade":
        if not args.control:
            parser.error("energy-upgrade needs --control (the frozen m2.1 control model id)")
        row = energy_upgrade.upgrade(args.control)
        print(json.dumps({k: row[k] for k in ("model_id", "version", "status", "artefact_sha256")}
                         | {k: v for k, v in row["metrics"].items() if k.startswith(("val_power", "val_energy"))}, indent=1))
    elif args.command == "r3-validate":
        if not args.control or not args.candidate:
            parser.error("r3-validate needs --control (the frozen m2.1 control model id) and --candidate")
        r3_validate(args.building, args.control, args.candidate, args.boot)
    elif args.command == "r2-train":
        if not args.control:
            parser.error("r2-train needs --control (the frozen m2.1 control model id)")
        try:
            summary = training.train({"building_id": args.building, "algorithm": "pi",
                                      "config": {"protocol": "m2.2", "mode_source": "meter",
                                                 "base_control_model_id": args.control}})
        except ApiError as exc:
            raise SystemExit(f"{exc.code}: {exc.detail}") from None
        with db.connect() as conn:
            row = registry.get(conn, SERVICE, summary["model_id"])
        m = row["metrics"]
        print(json.dumps({"model_id": row["model_id"], "version": row["version"], "status": row["status"],
                          "artefact_sha256": row["artefact_sha256"],
                          "validation_confirmation_passed": bool(m.get("val_r2_confirmation_passed")),
                          "val_v1_rel": m.get("val_r2_v1_rel"), "val_closed_loop_rel": m.get("val_r2_closed_loop_rel")}, indent=1))
    elif args.command == "r2-test":
        if not args.model:
            parser.error("r2-test needs --model (an explicit candidate id)")
        with db.connect() as conn:
            row = registry.get(conn, SERVICE, args.model)
        if (row["metrics"] or {}).get("protocol") != "m2.2" or row["building_id"] != args.building:
            raise SystemExit(f"{args.model} is not an m2.2 candidate of {args.building}")
        try:
            result = training.evaluate([args.model], "test")
        except ApiError as exc:
            raise SystemExit(f"{exc.code}: {exc.detail}") from None
        print(json.dumps({k: v for k, v in result["results"][0]["metrics"].items() if not k.startswith("z-")}, indent=1))
    elif args.command == "control-table":
        control_table(args.building)
    else:
        table(args.building)


if __name__ == "__main__":
    main()
