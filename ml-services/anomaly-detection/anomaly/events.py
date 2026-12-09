"""From flagged steps to anomaly events: grouping, type, severity, waste and explanation.

Grouping: flagged steps with at most one unflagged step between them form one event.

Type (detector events take the first that applies; rule events carry their rule's type):
SENSOR_FAULT (a sensor rule fired) > HVAC_INEFFICIENCY (an HVAC rule fired) > EMPTY_ROOM_LOAD
(measured occupancy zero for most of the event and load above expected) > UNEXPECTED_CONSUMPTION
(load above expected) > OTHER (load at or below expected: an unusual pattern, not waste).

Severity (project rule; E_day = mean daily absolute energy of the scope in training, so net-of-PV
and signed meters get a meaningful scale; deviation % only where the expected load is clearly
positive, at least a quarter of the mean absolute load):
- SENSOR_FAULT: HIGH if it lasts 24 h or more, else MEDIUM.
- CRITICAL: waste >= 50 % of E_day, or |deviation| >= 100 % for 4 h or more.
- HIGH: waste >= 20 % of E_day, or |deviation| >= 50 % for 1 h or more, or an HVAC fault lasting 24 h.
- MEDIUM: waste >= 5 % of E_day, or |deviation| >= 25 % for 30 min or more, or a duration of 2 h or more.
  (A single 15-min step is at most LOW unless its waste is large: at a 1 % alarm rate such
  blips are expected false alarms.)
- LOW: otherwise.

Waste (kWh, net energy above a reference over the event, floored at zero): EMPTY_ROOM_LOAD above
the scope's median empty-room load; UNEXPECTED_CONSUMPTION and HVAC_INEFFICIENCY above expected
consumption; none for SENSOR_FAULT and OTHER. Steps below the reference offset steps above it:
summing only the positive steps would count residual noise as waste and grow with the event's
length. On a net meter (more than 1 % negative training load, e.g. net of PV) waste is "more net
import than the reference": extra consumption and lower on-site generation cannot be separated.

Rule incidents (`build`): a rule run longer than the detector events inside it is the incident;
those detector events are folded into it (their score and main driver become evidence), so a short
alarm never hides a multi-day condition. A detector event spanning the whole run reports it alone.

Merging (`merge`): one incident seen in several detection windows is one event. Its span is the
union of the parts, its waste the stored waste plus the new detection's waste outside the stored
span, observed and expected load are duration-weighted means, the type is the highest-priority
type of the parts, and the severity is re-rated on the merged event (never lowered).
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd

from anomaly import STEP_MIN
from anomaly.rules import RULES

HOURS = STEP_MIN / 60
HVAC_RULES = ("simultaneous_heat_cool", "setpoint_unmet", "season_mismatch")
SENSOR_RULES = ("negative_or_implausible", "flatline")
TYPE_PRIORITY = ("SENSOR_FAULT", "HVAC_INEFFICIENCY", "EMPTY_ROOM_LOAD", "UNEXPECTED_CONSUMPTION", "OTHER")
SEVERITIES = ("LOW", "MEDIUM", "HIGH", "CRITICAL")
NO_WASTE = ("SENSOR_FAULT", "OTHER")
LABELS = {"load": "load", "electric_power_total": "electric load", "hvac_power": "HVAC power",
          "heating_power": "heating power", "cooling_power": "cooling power", "lighting_power": "lighting power",
          "plug_power": "plug load", "fan_power": "fan power", "outdoor_temperature": "outdoor temperature",
          "occupancy_count": "occupancy count", "occupied": "occupied", "occupancy_schedule": "occupancy schedule"}


def runs(mask: np.ndarray, gap: int = 1, min_steps: int = 1) -> list[tuple[int, int]]:
    """[start, end] index pairs (inclusive) of True runs, bridging gaps of up to `gap` steps."""
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return []
    out, start, prev = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - prev > gap + 1:
            out.append((start, prev))
            start = i
        prev = i
    out.append((start, prev))
    return [(a, b) for a, b in out if mask[a:b + 1].sum() >= min_steps]


def severity(anomaly_type: str, deviation_pct: float | None, wasted_kwh: float | None, hours: float,
             daily_kwh: float | None) -> str:
    if anomaly_type == "SENSOR_FAULT":
        return "HIGH" if hours >= 24 else "MEDIUM"
    share = (wasted_kwh / daily_kwh) if wasted_kwh is not None and daily_kwh and daily_kwh > 0 else 0.0
    dev = abs(deviation_pct) if deviation_pct is not None else 0.0
    if share >= 0.5 or (dev >= 100 and hours >= 4):
        return "CRITICAL"
    if share >= 0.2 or (dev >= 50 and hours >= 1) or (anomaly_type == "HVAC_INEFFICIENCY" and hours >= 24):
        return "HIGH"
    if share >= 0.05 or (dev >= 25 and hours >= 0.5) or hours >= 2:
        return "MEDIUM"
    return "LOW"


def _mean(s: pd.Series | None) -> float | None:
    if s is None or s.notna().sum() == 0:
        return None
    return float(s.mean())


def _hvac_state(f: pd.DataFrame) -> str | None:
    heat, cool = _mean(f.get("heating_power")), _mean(f.get("cooling_power"))
    if heat is not None or cool is not None:
        if (heat or 0) > 0.1 and (heat or 0) >= (cool or 0):
            return "HEATING"
        if (cool or 0) > 0.1:
            return "COOLING"
        return "OFF"
    for col, on in (("hvac_power", 0.1), ("fan_power", 0.01), ("valve_mean", 0.05), ("cooling_valve", 0.05)):
        v = _mean(f[col].abs()) if col in f else None   # hvac_power is signed on DFAB (cooling negative)
        if v is not None:
            return "ON" if v > on else "OFF"
    return None


def context(f: pd.DataFrame, source: str | None) -> dict[str, Any]:
    count = _mean(f.get("occupancy_count"))
    if count is None and source == "SYNTHETIC_SCHEDULE":
        count = _mean(f.get("occupancy_schedule"))
    light = _mean(f.get("lighting_power"))
    t_out = _mean(f.get("outdoor_temperature"))
    return {"occupancy_count": None if count is None else round(count, 2),
            "occupancy_source": source if (count is not None or _mean(f.get("occupied")) is not None) else None,
            "outdoor_temperature_degc": None if t_out is None else round(t_out, 1),
            "hvac_state": _hvac_state(f),
            "lighting_state": None if light is None else ("ON" if light > 0.01 else "OFF")}


def build(*, scope, frame: pd.DataFrame, expected: pd.DataFrame, rule_masks: dict[str, np.ndarray],
          stats: dict[str, Any], flags: np.ndarray | None, scores: np.ndarray | None, threshold: float | None,
          contributions: np.ndarray | None, scaled: np.ndarray | None, columns: list[str], raw: pd.DataFrame | None,
          detector: str, expected_from: dict[str, Any], window_start: pd.Timestamp) -> list[dict[str, Any]]:
    """Events of one scope whose start lies at or after window_start (earlier rows are history)."""
    events: list[dict[str, Any]] = []
    in_window = (frame.index >= window_start)
    detected: list[tuple[int, int, dict[str, Any]]] = []
    if flags is not None:
        for a, b in runs(flags & in_window):
            rows = slice(a, b + 1)
            fired = [r for r, m in rule_masks.items() if m[rows].any()]
            ev = _event(scope, frame, expected, stats, rows, fired, None, expected_from)
            _explain_detector(ev, rows, detector, scores, threshold, contributions, scaled, columns, raw)
            detected.append((a, b, ev))
    folded: set[int] = set()
    for rule, m in rule_masks.items():
        spec = RULES[rule]
        for a, b in runs(m & in_window, gap=1, min_steps=spec["min_steps"]):
            inside = [i for i, (da, db, ev) in enumerate(detected)
                      if ev["anomaly_type"] == spec["type"] and da <= b and db >= a]
            if any(detected[i][0] <= a and detected[i][1] >= b for i in inside):
                continue   # the detector event spans the whole run and lists this rule as evidence
            # A longer rule run is the incident: detector events inside it are folded into it, so a short
            # detector alarm never hides a multi-day rule condition (or its severity).
            fold = [i for i in inside if i not in folded]
            lo, hi = min([a] + [detected[i][0] for i in fold]), max([b] + [detected[i][1] for i in fold])
            rows = slice(lo, hi + 1)
            fired = sorted({rule} | {r for i in fold for r in detected[i][2]["rules"]})
            ev = _event(scope, frame, expected, stats, rows, fired, rule, expected_from)
            ev["explanation"]["evidence"].insert(0, {"factor": "rule", "value": rule, "unit": None,
                                                     "effect": spec["effect"]})
            for i in fold:
                ev["explanation"]["evidence"] += [dict(x, effect=f"{x['effect']} (detector alarm at "
                                                                 f"{detected[i][2]['started_at']:%Y-%m-%d %H:%M} UTC)")
                                                  for x in detected[i][2]["explanation"]["evidence"]
                                                  if x["factor"] in ("anomaly_score", "main_driver")]
                folded.add(i)
            if fold:
                ev["explanation"]["summary"] = _summary(ev["anomaly_type"], ev["observed_kw"], ev["expected_kw"],
                                                        ev["deviation_pct"], (hi - lo + 1) * HOURS, ev["wasted_kwh"],
                                                        ev["context"], scope, ev["rules"], ev["rating"],
                                                        _driver(ev["explanation"]["evidence"]))
            events.append(ev)
    events += [ev for i, (_, _, ev) in enumerate(detected) if i not in folded]
    return sorted(events, key=lambda e: e["started_at"])


def _event(scope, frame: pd.DataFrame, expected: pd.DataFrame, stats: dict[str, Any], rows: slice, fired: list[str],
           rule: str | None, expected_from: dict[str, Any]) -> dict[str, Any]:
    f = frame.iloc[rows]
    e = expected.iloc[rows]
    obs, exp = _mean(f["load"]), _mean(e["load"]) if "load" in e else None
    n_steps = rows.stop - rows.start
    hours = n_steps * HOURS
    diff = None if obs is None or exp is None else obs - exp
    dev = None   # a percentage only against a clearly positive expected load (not near zero or negative net load)
    scale = stats.get("load_scale") or 0.0
    dev_floor = max(0.05, 0.25 * scale)
    if diff is not None and exp > dev_floor:
        dev = diff / exp * 100
    empty_share = float((f["occupied"] == 0).mean()) if "occupied" in f and f["occupied"].notna().any() else 0.0
    if rule is not None:
        kind = RULES[rule]["type"]
    elif any(r in fired for r in SENSOR_RULES):
        kind = "SENSOR_FAULT"
    elif any(r in fired for r in HVAC_RULES):
        kind = "HVAC_INEFFICIENCY"
    elif ("empty_load" in fired or empty_share >= 0.5) and diff is not None and diff > 0 and scope.occupancy_source in (
            "MEASURED_COUNT", "MEASURED_PRESENCE"):
        kind = "EMPTY_ROOM_LOAD"
    elif diff is not None and diff > 0:
        kind = "UNEXPECTED_CONSUMPTION"
    else:
        kind = "OTHER"
    wasted = None
    if kind == "EMPTY_ROOM_LOAD" and "empty_median_kw" in stats:
        wasted = max(0.0, float(np.nansum(f["load"] - stats["empty_median_kw"])) * HOURS)
    elif kind in ("UNEXPECTED_CONSUMPTION", "HVAC_INEFFICIENCY") and "load" in e:
        wasted = max(0.0, float(np.nansum(f["load"] - e["load"])) * HOURS)
    sev = severity(kind, dev, wasted, hours, stats.get("daily_kwh"))
    ctx = context(f, scope.occupancy_source)
    evidence: list[dict[str, Any]] = []
    if obs is not None:
        evidence.append({"factor": "observed_load", "value": round(obs, 3), "unit": "kW",
                         "effect": f"mean load over {hours:g} h"})
    if exp is not None:
        evidence.append({"factor": "expected_load", "value": round(exp, 3), "unit": "kW",
                         "effect": "expected for this weather, time and occupancy"})
    if ctx["occupancy_count"] is not None or ctx["occupancy_source"]:
        occ_val = ctx["occupancy_count"] if ctx["occupancy_count"] is not None else round(1 - empty_share, 2)
        what = "people (mean)" if ctx["occupancy_count"] is not None else "share of steps occupied"
        evidence.append({"factor": "occupancy", "value": occ_val, "unit": None,
                         "effect": f"{what}; source {ctx['occupancy_source']}"})
    if kind == "EMPTY_ROOM_LOAD" and "empty_median_kw" in stats:
        evidence.append({"factor": "empty_room_load", "value": round(stats["empty_median_kw"], 3), "unit": "kW",
                         "effect": "usual load of this scope when empty (training median)"})
    for r in fired:
        if r != rule:
            evidence.append({"factor": "rule", "value": r, "unit": None, "effect": RULES[r]["effect"]})
    rating = {"daily_kwh": stats.get("daily_kwh"), "dev_floor": dev_floor,
              "net": bool(stats.get("negative_share", 0.0) > 0.01 or (obs is not None and obs < 0)
                          or (exp is not None and exp < 0))}
    summary = _summary(kind, obs, exp, dev, hours, wasted, ctx, scope, fired, rating)
    return {"zone_id": scope.zone_id, "anomaly_type": kind, "severity": sev,
            "started_at": frame.index[rows.start], "ended_at": frame.index[rows.stop - 1] + pd.Timedelta(minutes=STEP_MIN),
            "observed_kw": None if obs is None else round(obs, 4), "expected_kw": None if exp is None else round(exp, 4),
            "deviation_pct": None if dev is None else round(dev, 1), "wasted_kwh": None if wasted is None else round(wasted, 3),
            "context": ctx, "explanation": {"summary": summary, "evidence": evidence, "expected_from": expected_from},
            "source": f"rule:{rule}" if rule else "detector", "rules": fired,
            "rating": rating}


def _ts(v) -> pd.Timestamp:
    return pd.Timestamp(v).tz_convert("UTC") if pd.Timestamp(v).tzinfo else pd.Timestamp(v).tz_localize("UTC")


def _h(a, b) -> float:
    return max(0.0, (_ts(b) - _ts(a)).total_seconds() / 3600)


def merge(stored: list[dict[str, Any]], new: dict[str, Any]) -> dict[str, Any]:
    """One event from stored events (disjoint, sorted by start) and a new detection that overlaps or
    touches them. Returns the fields to write on the first stored event."""
    spans = [(_ts(r["started_at"]), _ts(r["ended_at"] if r["ended_at"] is not None else r["started_at"])) for r in stored]
    ns, ne = _ts(new["started_at"]), _ts(new["ended_at"])
    new_h = _h(ns, ne)
    out_h = max(0.0, new_h - sum(_h(max(ns, a), min(ne, b)) for a, b in spans))   # new hours outside stored spans
    parts = [(r["observed_kw"], r["expected_kw"], _h(a, b)) for r, (a, b) in zip(stored, spans)]
    parts.append((new["observed_kw"], new["expected_kw"], out_h))

    def wmean(i: int) -> float | None:
        vals = [(p[i], p[2]) for p in parts if p[i] is not None and p[2] > 0]
        if not vals:
            vals = [(p[i], 1.0) for p in parts if p[i] is not None]
        return sum(v * w for v, w in vals) / sum(w for _, w in vals) if vals else None

    obs, exp = wmean(0), wmean(1)
    kind = min([r["anomaly_type"] for r in stored] + [new["anomaly_type"]], key=TYPE_PRIORITY.index)
    wasted = None
    if kind not in NO_WASTE:
        w = [r["wasted_kwh"] for r in stored if r["wasted_kwh"] is not None]
        if new["wasted_kwh"] is not None:
            w.append(new["wasted_kwh"] * (out_h / new_h if new_h else 0.0))
        wasted = round(sum(w), 3) if w else None
    rating = new.get("rating") or {}
    dev = None
    if obs is not None and exp is not None and exp > rating.get("dev_floor", 0.05):
        dev = (obs - exp) / exp * 100
    start, end = min([ns] + [a for a, _ in spans]), max([ne] + [b for _, b in spans])
    hours = _h(start, end)
    sev = max([severity(kind, dev, wasted, hours, rating.get("daily_kwh"))] + [r["severity"] for r in stored]
              + [new["severity"]], key=SEVERITIES.index)
    first = stored[0]
    explanation = dict(first["explanation"])
    evidence = [dict(x) for x in explanation.get("evidence", [])]
    for x in evidence:
        if x.get("factor") == "observed_load" and obs is not None:
            x["value"], x["effect"] = round(obs, 3), f"mean load over {hours:g} h"
        elif x.get("factor") == "expected_load" and exp is not None:
            x["value"] = round(exp, 3)
    seen = {(x.get("factor"), x.get("value")) for x in evidence}
    for x in new["explanation"]["evidence"]:
        if x["factor"] in ("rule", "expected_source", "main_driver") and (x["factor"], x["value"]) not in seen:
            evidence.append(x)
    explanation["evidence"] = evidence
    rules = sorted({x["value"] for x in evidence if x.get("factor") == "rule"} | set(new.get("rules") or []))
    rating = dict(rating, net=bool(rating.get("net")) or any((r["observed_kw"] or 0) < 0 or (r["expected_kw"] or 0) < 0
                                                              for r in stored))
    explanation["summary"] = _summary(kind, obs, exp, dev, hours, wasted, first["context"] or {},
                                      SimpleNamespace(zone_id=new["zone_id"]), rules, rating, _driver(evidence))
    return {"started_at": start, "ended_at": end, "anomaly_type": kind, "severity": sev,
            "observed_kw": None if obs is None else round(obs, 4), "expected_kw": None if exp is None else round(exp, 4),
            "deviation_pct": None if dev is None else round(dev, 1), "wasted_kwh": wasted, "explanation": explanation}


def _driver(evidence: list[dict[str, Any]]) -> str | None:
    """The main-driver phrase of the first detector alarm in the evidence, if any."""
    for x in evidence:
        if x.get("factor") == "main_driver":
            return x["effect"]
    return None


def _summary(kind: str, obs, exp, dev, hours: float, wasted, ctx: dict[str, Any], scope, rules=(), rating=None,
             driver: str | None = None) -> str:
    where = f"zone {scope.zone_id}" if scope.zone_id else "the building"
    net = bool((rating or {}).get("net"))
    loads = ""
    if obs is not None and exp is not None:
        if net and obs < 0 and exp < 0:
            loads = f" (net export {-obs:.2f} kW observed vs {-exp:.2f} kW expected)"
        elif net:
            loads = f" (net load {obs:.2f} kW observed vs {exp:.2f} kW expected; negative is export)"
        else:
            loads = f" ({obs:.2f} kW observed vs {exp:.2f} kW expected)"
    if not wasted:
        waste = ""
    elif net:
        waste = (f"; about {wasted:.1f} kWh more net import than the reference (extra consumption or lower on-site "
                 f"generation: a net meter cannot tell them apart)")
    else:
        waste = f"; about {wasted:.1f} kWh above the reference"
    tail = f" The detector reacted mainly to {driver}." if driver else ""
    if kind == "SENSOR_FAULT":
        return f"A sensor in {where} reported implausible or frozen values for {hours:g} h; treat its readings as unreliable.{tail}"
    if kind == "EMPTY_ROOM_LOAD":
        return f"Energy use in {where} stayed high for {hours:g} h while measured occupancy was zero{loads}{waste}.{tail}"
    if kind == "HVAC_INEFFICIENCY":
        why = "; ".join(RULES[r]["effect"] for r in rules if r in HVAC_RULES)
        return f"Possible HVAC inefficiency in {where} for {hours:g} h{f' ({why})' if why else ''}{loads}{waste}.{tail}"
    what = "Net load" if net else "Energy use"
    if kind == "UNEXPECTED_CONSUMPTION" and dev is not None:
        return (f"{what} in {where} was {dev:.0f}% higher than expected for the weather, time and occupancy "
                f"for {hours:g} h{loads}{waste}.{tail}")
    if kind == "UNEXPECTED_CONSUMPTION" and obs is not None and exp is not None:
        return (f"{what} in {where} was {obs - exp:.2f} kW higher than expected for the weather, time and "
                f"occupancy for {hours:g} h{loads}{waste}.{tail}")
    if dev is not None and dev < 0:
        return f"{what} in {where} was {abs(dev):.0f}% lower than expected for {hours:g} h{loads}; unusual, not waste.{tail}"
    if obs is not None and exp is not None and obs < exp:
        return (f"{what} in {where} was {exp - obs:.2f} kW lower than expected for {hours:g} h{loads}; "
                f"unusual, not waste.{tail}")
    return f"Unusual operating pattern in {where} for {hours:g} h{loads}.{tail}"


SUFFIXES = (("_resid", "deviation from expected"), ("_diff", "step change"), ("_std_1h", "1-h variability"),
            ("_mean_1h", "1-h mean"))


def _signal(column: str) -> tuple[str, str]:
    """(signal, aspect) of a feature column, e.g. hvac_power_diff -> (hvac_power, step change)."""
    for suffix, aspect in SUFFIXES:
        if column.endswith(suffix):
            return column[: -len(suffix)], aspect
    return column, "level"


def _explain_detector(ev: dict[str, Any], rows: slice, detector: str, scores, threshold, contributions, scaled,
                      columns: list[str], raw: pd.DataFrame | None) -> None:
    peak = float(np.nanmax(scores[rows])) if scores is not None else None
    ev["explanation"]["evidence"].insert(0, {"factor": "anomaly_score", "value": None if peak is None else round(peak, 4),
                                             "unit": None, "effect": f"{detector} score above its alarm threshold "
                                                                     f"{threshold:.4g} (set on validation data)"})
    if contributions is None or raw is None:
        return
    share = np.nanmean(contributions[rows], axis=0)
    total = np.nansum(share)
    if total > 0:
        by_signal: dict[str, list[tuple[float, str]]] = {}
        for j, c in enumerate(np.nan_to_num(share)):
            if c > 0:
                sig, aspect = _signal(columns[j])
                by_signal.setdefault(sig, []).append((float(c), aspect))
        sig, parts = max(by_signal.items(), key=lambda kv: sum(c for c, _ in kv[1]))
        pct = sum(c for c, _ in parts) / total * 100
        aspects = ", ".join(a for c, a in sorted(parts, reverse=True) if c / total >= 0.05) or "level"
        label = LABELS.get(sig, sig.replace("_", " "))
        if sig == "load" and (ev.get("rating") or {}).get("net"):
            label = "net load"
        phrase = f"{label} ({pct:.0f}% of the anomaly score: {aspects})"
        ev["explanation"]["evidence"].insert(1, {"factor": "main_driver", "value": sig, "unit": None, "effect": phrase})
        h = (rows.stop - rows.start) * HOURS
        ev["explanation"]["summary"] = _summary(ev["anomaly_type"], ev["observed_kw"], ev["expected_kw"],
                                                ev["deviation_pct"], h, ev["wasted_kwh"], ev["context"],
                                                SimpleNamespace(zone_id=ev["zone_id"]), ev["rules"], ev["rating"], phrase)
    for j in np.argsort(-np.nan_to_num(share))[:3]:
        if not np.isfinite(share[j]) or share[j] <= 0:
            continue
        name = columns[j]
        value = raw.iloc[rows][name].mean()
        z = float(np.nanmean(scaled[rows, j])) if scaled is not None else None
        ev["explanation"]["evidence"].append({
            "factor": name, "value": None if pd.isna(value) else round(float(value), 3), "unit": None,
            "effect": f"{share[j] / total * 100:.0f}% of the anomaly score; {z:+.1f} robust SD from the training median"
            if total > 0 and z is not None else "contributes to the anomaly score"})
