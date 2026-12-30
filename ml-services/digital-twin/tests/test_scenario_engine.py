"""M3 stage 2b.5: in-memory scenario orchestrator (twin.scenario_engine), end to end on synthetic models.

The session's synthetic b-twin thermal and m2.1 control models (trained by the real training code on the
synthetic data of tests/conftest.py, test-scored on its synthetic test split) are paired, composed and
activated, and approved in a monkeypatched manifest for the test only; the production manifest stays empty.
Everything runs through the real execution guard, verified loader, 2b.3 builder, 2b.1 simulator and 2b.4
KPIs. Results are simulated quantities of synthetic models: software behaviour, never intervention
accuracy or savings.
"""

from __future__ import annotations

import dataclasses
import uuid
from concurrent.futures import ThreadPoolExecutor
from types import MappingProxyType

import numpy as np
import pytest

from bm_common import db
from bm_common.problems import ApiError
from tests.test_pairing import scored  # noqa: F401  (fixture)
from twin import execution_guard, manifest, pairing
from twin import scenario_engine as se
from twin import scenario_inputs as si
from twin import scenario_kpis as kp
from twin.scenario_timeline import Timeline, simulate_timeline

START = "2022-02-14T06:00:00Z"
DATES = [{"field": "start", "message": "not permitted by the split policy"}]
HISTORY = [{"field": "start", "message": "insufficient measured history at this start"}]


@pytest.fixture()
def active(env, pg, scored, monkeypatch):  # noqa: F811
    """An ACTIVE b-twin pairing (thermal + m2.1 control), approved only in this test's manifest."""
    admin = pg["admin"]
    admin.execute("DELETE FROM twin.model_pairing WHERE building_id = 'b-twin'")
    with db.connect() as conn:
        row = pairing.create(conn, "b-twin", scored["thermal"], scored["m21"])
        conn.commit()
        pairing.compose(conn, row["pairing_id"])
        conn.commit()
        pairing.activate(conn, row["pairing_id"])
        conn.commit()
    rows = {r[0]: r for r in admin.execute(
        "SELECT id::text, building_id, version, artefact_sha256, metrics ->> 'protocol' FROM ml.model "
        "WHERE id = ANY(%s::uuid[])", ([scored["thermal"], scored["m21"]],)).fetchall()}
    t, c = rows[scored["thermal"]], rows[scored["m21"]]
    entries = {t[0]: manifest.ApprovedModel(model_id=t[0], module="digital-twin", kind="thermal", building_id=t[1],
                                            version=t[2], protocol=None, artefact_sha256=t[3]),
               c[0]: manifest.ApprovedModel(model_id=c[0], module="digital-twin", kind="control", building_id=c[1],
                                            version=c[2], protocol=c[4] or "m2", artefact_sha256=c[3])}
    monkeypatch.setattr(manifest, "APPROVED_SCENARIO_MODELS", MappingProxyType(entries))
    scope = admin.execute("SELECT scope FROM twin.model_pairing WHERE id = %s", (row["pairing_id"],)).fetchone()[0]
    yield {"pairing_id": row["pairing_id"], "scope": scope, "thermal": t[0], "control": c[0], "admin": admin}
    admin.execute("DELETE FROM twin.model_pairing WHERE building_id = 'b-twin'")


def _raw(actions=(), start=START, horizon_min=480, **over):
    raw = {"building_id": "b-twin", "start": start, "horizon_min": horizon_min, "actions": list(actions)}
    raw.update(over)
    return raw


def _off(zone="z-1r", offset=60, duration=120):
    return {"zone_id": zone, "action_type": "HVAC_OFF", "start_offset_min": offset, "duration_min": duration}


def _guarded(active, fn):
    return execution_guard.run_guarded(active["pairing_id"], fn)


# ---------------------------------------------------------------- end to end

def test_baseline_only_scenario(active):
    out = se.run_scenario(_raw(), active["pairing_id"])
    assert out.engine_version == se.ENGINE_VERSION and out.pairing_id == active["pairing_id"]
    assert (out.thermal_model_id, out.control_model_id, out.protocol) == (active["thermal"], active["control"], "m2.1")
    assert [z.zone_id for z in out.zones] == ["z-1r", "z-2r"]           # every power zone is simulated
    assert not any(z.has_actions for z in out.zones)
    assert out.baseline == out.result and out.baseline.energy_basis == "HVAC_THERMAL"
    assert out.baseline.energy_kwh > 0 and out.baseline.peak_kw > 0
    assert (out.delta.energy_kwh, out.delta.energy_pct, out.delta.peak_kw) == (0.0, 0.0, 0.0)
    assert out.in_distribution and out.inputs.membership_split == "train" and out.inputs.target_row == "structural_nan"
    for note in (kp.SIMULATED_NOTE, se.ENGINE_NOTE, se.NOT_APPLIED, si.REPLAY_NOTE):
        assert note in out.notes
    assert all(z.max_abs_pmv is None and z.baseline_T is None for z in out.zones)


def test_hvac_off_changes_only_its_zone_and_window(active):
    out = se.run_scenario(_raw([_off()], include_trajectories=True), active["pairing_id"])
    z1, z2 = out.zones
    assert z1.has_actions and not z2.has_actions
    assert np.array_equal(z1.result_u[4:12], np.zeros(8))               # 60-180 min: no delivered valve
    assert z1.result_T[:4].tobytes() == z1.baseline_T[:4].tobytes()       # identical before the action
    assert z1.result_T.tobytes() != z1.baseline_T.tobytes()
    assert z2.result_T.tobytes() == z2.baseline_T.tobytes() and z2.result_u.tobytes() == z2.baseline_u.tobytes()
    assert (z1.min_temp_degc, z1.max_temp_degc) == (float(z1.result_T.min()), float(z1.result_T.max()))
    assert (z1.min_temp_degc, z1.max_temp_degc) != (float(z1.baseline_T.min()), float(z1.baseline_T.max()))
    d = out.delta
    assert d.energy_kwh == out.result.energy_kwh - out.baseline.energy_kwh
    assert d.peak_kw == out.result.peak_kw - out.baseline.peak_kw
    for a in (z1.result_T, z1.result_u, z1.baseline_T, z1.baseline_u):
        assert not a.flags.writeable and a.shape == (32,)


def test_outcome_equals_an_independent_assembly_of_the_stages(active):
    """The same request assembled by hand from the verified views, the 2b.3 builder, the 2b.1 simulator and
    the 2b.4 KPIs gives byte-identical numbers."""
    from twin import scenario_actions as sa
    from twin.scenario_request import parse_request
    raw = _raw([_off(), {"zone_id": "z-2r", "action_type": "HVAC_REDUCE", "value": 0.4, "start_offset_min": 0,
                         "duration_min": 240}])
    out = se.run_scenario(raw, active["pairing_id"])
    req = parse_request(raw)

    def by_hand(cp):
        with db.connect() as conn:
            inputs = si.load_inputs(conn, req, {"z-1r": "mixed", "z-2r": "mixed"})
        hb, hr = {}, {}
        for z in ("z-1r", "z-2r"):
            tz, cz, r = cp.thermal.zones[z], cp.control.zones[z], inputs.zones[z].runs
            sim = lambda tl: simulate_timeline(tz.structure, tz.params, cz.kind, cz.controller, r, tl,
                                               controller_structure=cz.structure)
            hb[z] = kp.valve_heat(sim(Timeline.constant(1, req.steps)).u, tz.params, r.seg.Trm)
            hr[z] = kp.valve_heat(sim(sa.zone_timeline(req, z, 1, r.sp)).u, tz.params, r.seg.Trm)
        spec = se.power_spec(cp)
        return kp.kpis(spec, hb), kp.kpis(spec, hr)

    base, result = _guarded(active, by_hand)
    assert out.baseline == base and out.result == result
    assert out.delta == kp.delta(base, result)


def test_repeated_and_concurrent_runs_are_identical(active):
    raw = _raw([_off()], include_trajectories=True)
    first = se.run_scenario(raw, active["pairing_id"])
    with ThreadPoolExecutor(max_workers=3) as pool:
        others = list(pool.map(lambda _: se.run_scenario(raw, active["pairing_id"]), range(3)))
    for other in others:
        assert other.baseline == first.baseline and other.result == first.result and other.delta == first.delta
        for a, b in zip(first.zones, other.zones):
            assert a.result_T.tobytes() == b.result_T.tobytes() and a.result_u.tobytes() == b.result_u.tobytes()


def test_action_order_does_not_change_the_outcome(active):
    acts = [_off("z-1r"), _off("z-2r", 0, 60)]
    a = se.run_scenario(_raw(acts), active["pairing_id"])
    b = se.run_scenario(_raw(acts[::-1]), active["pairing_id"])
    assert a.baseline == b.baseline and a.result == b.result and a.zones == b.zones


def test_simulation_ignores_seg_y(active):
    """Outcome boundary: replacing seg.Y (structural target included) with anything changes nothing."""
    from twin import control, rc
    from twin.scenario_request import parse_request
    req = parse_request(_raw([_off()]))
    from twin import scenario_actions as sa
    validity = sa.assess_validity(req)

    def loader_with(value):
        def loader(request, kinds):
            out = se.load(request, kinds)
            zones = {}
            for z, zi in out.zones.items():
                s = zi.runs.seg
                seg = rc.Segments(s.starts, s.T0, s.Tw, s.uw, s.Trmw, s.To, s.I, s.u, s.Trm, np.full_like(s.Y, value))
                zones[z] = si.ZoneInputs(z, zi.kind, control.Runs(seg, zi.runs.sp, zi.runs.spw, zi.runs.Tr))
            return dataclasses.replace(out, zones=MappingProxyType(zones))
        return loader

    outs = [_guarded(active, lambda cp, v=v: se.execute(req, validity, cp, loader=loader_with(v)))
            for v in (np.nan, 0.0, 1e6)]
    assert outs[0].result == outs[1].result == outs[2].result and outs[0].zones == outs[1].zones == outs[2].zones


# ---------------------------------------------------------------- refusals

def _forbid_guard(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("the guard must not be reached")
    monkeypatch.setattr(execution_guard, "run_guarded", boom)


def test_set_setpoint_is_refused_before_any_database_access(active, monkeypatch):
    _forbid_guard(monkeypatch)
    with pytest.raises(ApiError) as exc:
        se.run_scenario(_raw([{"zone_id": "z-1r", "action_type": "SET_SETPOINT", "value": 21.0,
                               "duration_min": 60}]), active["pairing_id"])
    assert exc.value.code == "CAPABILITY_MISSING" and exc.value.errors == [
        {"field": "actions", "message": "SET_SETPOINT is not enabled for scenario execution"}]


@pytest.mark.parametrize("raw, code", [
    ({"building_id": "b-twin", "start": START, "horizon_min": 480, "actions": [], "extra": 1}, "VALIDATION_FAILED"),
    ({"building_id": "b-twin", "start": "2022-02-14T06:05:00Z", "horizon_min": 480, "actions": []}, "VALIDATION_FAILED"),
    ({"building_id": "b-twin", "start": START, "horizon_min": 1500, "actions": [],
      "reject_out_of_distribution": True}, "OUT_OF_DISTRIBUTION"),
    ("not a request", "VALIDATION_FAILED"),
])
def test_request_errors_are_raised_before_the_guard(active, monkeypatch, raw, code):
    _forbid_guard(monkeypatch)
    with pytest.raises(ApiError) as exc:
        se.run_scenario(raw, active["pairing_id"])
    assert exc.value.code == code


def test_pairing_id_type(active):
    with pytest.raises(TypeError):
        se.run_scenario(_raw(), None)


@pytest.mark.parametrize("start, errors", [("2022-03-05T00:00:00Z", DATES), ("2022-03-30T00:00:00Z", DATES),
                                           ("2022-01-01T00:00:00Z", HISTORY)])
def test_split_policy_and_history_refusals_pass_through(active, start, errors):
    with pytest.raises(ApiError) as exc:
        se.run_scenario(_raw(start=start), active["pairing_id"])
    assert exc.value.code == "VALIDATION_FAILED" and exc.value.errors == errors


def test_out_of_distribution_is_flagged_not_refused_by_default(active):
    out = se.run_scenario(_raw(horizon_min=1500), active["pairing_id"])
    assert not out.in_distribution and any("out of distribution" in n for n in out.validity_notes)


def test_the_empty_production_manifest_refuses(active, monkeypatch):
    monkeypatch.setattr(manifest, "APPROVED_SCENARIO_MODELS", MappingProxyType({}))
    with pytest.raises(ApiError) as exc:
        se.run_scenario(_raw(), active["pairing_id"])
    assert exc.value.code == "MODEL_NOT_READY" and exc.value.detail == execution_guard.GUARD_DETAIL


def test_unknown_and_retired_pairings_are_refused(active):
    with pytest.raises(ApiError) as exc:
        se.run_scenario(_raw(), "00000000-0000-4000-8000-000000000000")
    assert exc.value.code == "MODEL_NOT_READY"
    active["admin"].execute("UPDATE twin.model_pairing SET status = 'RETIRED' WHERE id = %s", (active["pairing_id"],))
    with pytest.raises(ApiError) as exc:
        se.run_scenario(_raw(), active["pairing_id"])
    assert exc.value.code == "MODEL_NOT_READY"


def _tampered(active, **change):
    scope = {**active["scope"], **change}
    return scope


@pytest.mark.parametrize("change", [
    {"building_id": "b-other"},
    {"protocol": "m2"},
    {"zones": "not a mapping"},
    "kind", "thermal", "controller", "unknown zone", "not a mapping",
])
def test_a_scope_that_disagrees_with_the_verified_models_is_refused(active, change):
    from twin import scenario_actions as sa
    from twin.scenario_request import parse_request
    req = parse_request(_raw())
    scope = dict(active["scope"])
    zones = {z: dict(v) for z, v in scope["zones"].items()}
    if isinstance(change, dict):
        scope.update(change)
    elif change == "kind":
        zones["z-1r"]["valve_kind"] = "heating"
    elif change == "thermal":
        zones["z-1r"]["thermal_structure"] = "2r2c"
    elif change == "controller":
        zones["z-1r"]["controller_structure"] = "p"
    elif change == "unknown zone":
        zones["z-ghost"] = dict(zones["z-1r"])
    if not isinstance(change, dict):
        scope["zones"] = zones
    if change == "not a mapping":
        scope = ["z-1r"]
    with pytest.raises(ApiError) as exc:
        _guarded(active, lambda cp: se.execute(req, sa.assess_validity(req), cp, scope_reader=lambda _: scope))
    assert exc.value.code == "MODEL_NOT_READY" and exc.value.detail == execution_guard.GUARD_DETAIL
    assert exc.value.errors == [] and exc.value.extra == {}


def test_a_power_zone_outside_the_scope_refuses_building_energy(active):
    from twin import scenario_actions as sa
    from twin.scenario_request import parse_request
    req = parse_request(_raw([_off()]))
    scope = {**active["scope"], "zones": {"z-1r": active["scope"]["zones"]["z-1r"]}}
    with pytest.raises(ApiError) as exc:
        _guarded(active, lambda cp: se.execute(req, sa.assess_validity(req), cp, scope_reader=lambda _: scope))
    assert exc.value.code == "CAPABILITY_MISSING" and exc.value.errors[0]["field"] == "energy"


def test_capability_errors_pass_through(active):
    with pytest.raises(ApiError) as exc:
        se.run_scenario(_raw([_off("z-nov")]), active["pairing_id"])
    assert exc.value.code in ("VALIDATION_FAILED", "CAPABILITY_MISSING")
    with pytest.raises(ApiError) as exc:
        se.run_scenario(_raw(weather_override={"x": 1}), active["pairing_id"])
    assert exc.value.code == "CAPABILITY_MISSING"


def test_a_failing_input_load_leaves_no_result_and_releases_the_locks(active):
    from twin import scenario_actions as sa
    from twin.scenario_request import parse_request
    req = parse_request(_raw())

    def failing(request, kinds):
        raise si.history_refused()

    with pytest.raises(ApiError):
        _guarded(active, lambda cp: se.execute(req, sa.assess_validity(req), cp, loader=failing))
    held = active["admin"].execute("SELECT count(*) FROM pg_locks l JOIN pg_class c ON c.oid = l.relation "
                                   "WHERE c.relname = 'model_pairing' AND l.mode = 'RowShareLock'").fetchone()[0]
    assert held == 0
    assert se.run_scenario(_raw(), active["pairing_id"]).baseline.energy_kwh > 0     # the next run works


def test_inputs_built_for_another_valve_kind_are_a_broken_invariant(active):
    from twin import scenario_actions as sa
    from twin.scenario_request import parse_request
    req = parse_request(_raw())

    def relabelled(request, kinds):
        out = se.load(request, kinds)
        zones = {z: si.ZoneInputs(z, "heating", zi.runs) for z, zi in out.zones.items()}
        return dataclasses.replace(out, zones=MappingProxyType(zones))

    with pytest.raises(AssertionError):
        _guarded(active, lambda cp: se.execute(req, sa.assess_validity(req), cp, loader=relabelled))


# ---------------------------------------------------------------- input consistency (audit F1)
# The inputs a loader returns must be exactly the ones the request needs: its start, and exactly the zones
# to simulate. Any mismatch refuses the whole request (the broken-invariant AssertionError, fixed message)
# before any simulation or KPI; there is never a partial or UNAVAILABLE result.

def _no_power(cp):
    return dataclasses.replace(cp, control=dataclasses.replace(cp.control, power=None))


def _only(out, keep):
    return dataclasses.replace(out, zones=MappingProxyType({z: zi for z, zi in out.zones.items() if z in keep}))


def _refused(active, req, loader, *, power=True, monkeypatch=None):
    """Run execute with the loader; the request must be refused before any simulation or KPI."""
    from twin import scenario_actions as sa
    calls = []
    if monkeypatch is not None:
        def spy(name, fn):
            def wrapped(*a, **k):
                calls.append(name)
                return fn(*a, **k)
            return wrapped
        monkeypatch.setattr(se, "simulate_timeline", spy("simulate_timeline", se.simulate_timeline))
        monkeypatch.setattr(kp, "valve_heat", spy("valve_heat", kp.valve_heat))
        monkeypatch.setattr(kp, "kpis", spy("kpis", kp.kpis))
    with pytest.raises(AssertionError) as exc:
        _guarded(active, lambda cp: se.execute(req, sa.assess_validity(req), cp if power else _no_power(cp),
                                               loader=loader))
    assert str(exc.value) == "inputs do not belong to the request"
    assert calls == []
    return exc


@pytest.mark.parametrize("other", ["2022-02-15T06:00:00Z", "2022-02-14T06:15:00Z"])
def test_inputs_for_another_start_are_refused(active, monkeypatch, other):
    """Inputs really built for another (permitted, training-split) start, same building and horizon."""
    from twin.scenario_request import parse_request
    req, req_other = parse_request(_raw([_off()])), parse_request(_raw([_off()], start=other))
    _refused(active, req, lambda request, kinds: se.load(req_other, kinds), monkeypatch=monkeypatch)


def test_inputs_relabelled_with_another_start_are_refused(active, monkeypatch):
    from twin.scenario_request import parse_request
    req = parse_request(_raw())

    def relabelled(request, kinds):
        out = se.load(request, kinds)
        return dataclasses.replace(out, start=out.start + np.timedelta64(15, "m"))

    _refused(active, req, relabelled, monkeypatch=monkeypatch)


@pytest.mark.parametrize("keep", [{"z-1r"}, {"z-2r"}, set()])
def test_inputs_missing_a_requested_zone_are_refused(active, monkeypatch, keep):
    """With the power model, both power zones are requested; dropping either (or both) is refused."""
    from twin.scenario_request import parse_request
    req = parse_request(_raw([_off()]))
    _refused(active, req, lambda request, kinds: _only(se.load(request, kinds), keep), monkeypatch=monkeypatch)


def test_inputs_with_an_unexpected_extra_zone_are_refused(active, monkeypatch):
    """Without a power model only the action zone z-1r is requested; inputs that also carry z-2r (loaded
    for real, valid in themselves) are refused rather than simulated."""
    from twin.scenario_request import parse_request
    req = parse_request(_raw([_off()]))

    def extra(request, kinds):
        assert dict(kinds) == {"z-1r": kinds["z-1r"]}
        return se.load(request, {**kinds, "z-2r": active["scope"]["zones"]["z-2r"]["valve_kind"]})

    _refused(active, req, extra, power=False, monkeypatch=monkeypatch)


def test_a_missing_zone_without_a_power_model_is_not_an_unavailable_result(active, monkeypatch):
    """Before F1 this returned zones [] with energy UNAVAILABLE; it must be a refusal."""
    from twin.scenario_request import parse_request
    req = parse_request(_raw([_off()]))
    _refused(active, req, lambda request, kinds: _only(se.load(request, kinds), set()), power=False,
             monkeypatch=monkeypatch)


def test_inputs_for_a_substituted_zone_are_refused(active, monkeypatch):
    """Without a power model only z-1r is requested; inputs loaded for real for z-2r instead have the same
    zone count, so only a zone-set comparison (not a count) refuses them (independent re-audit N1)."""
    from twin.scenario_request import parse_request
    req = parse_request(_raw([_off()]))

    def substituted(request, kinds):
        assert set(kinds) == {"z-1r"}
        out = se.load(request, {"z-2r": active["scope"]["zones"]["z-2r"]["valve_kind"]})
        assert set(out.zones) == {"z-2r"} and len(out.zones) == len(kinds)
        return out

    _refused(active, req, substituted, power=False, monkeypatch=monkeypatch)


def test_matching_inputs_through_the_loader_seam_give_the_same_outcome(active):
    """A pass-through loader (the inputs the request needs) is accepted and gives exactly the default path's
    outcome, with and without a power model."""
    from twin import scenario_actions as sa
    from twin.scenario_request import parse_request
    raw = _raw([_off(), _off("z-2r", 0, 480)], include_trajectories=True)
    req = parse_request(raw)
    seen = []

    def passthrough(request, kinds):
        seen.append(dict(kinds))
        return se.load(request, kinds)

    via_seam = _guarded(active, lambda cp: se.execute(req, sa.assess_validity(req), cp, loader=passthrough))
    default = se.run_scenario(raw, active["pairing_id"])
    assert seen == [{"z-1r": seen[0]["z-1r"], "z-2r": seen[0]["z-2r"]}]
    assert [z.zone_id for z in via_seam.zones] == ["z-1r", "z-2r"]
    for f in dataclasses.fields(se.ScenarioOutcome):
        if f.name != "zones":
            assert getattr(via_seam, f.name) == getattr(default, f.name), f.name
    for a, b in zip(via_seam.zones, default.zones, strict=True):
        for f in dataclasses.fields(se.ZoneResult):
            va, vb = getattr(a, f.name), getattr(b, f.name)
            assert (np.array_equal(va, vb) if isinstance(va, np.ndarray) else va == vb), f.name
    no_power = _guarded(active, lambda cp: se.execute(req, sa.assess_validity(req), _no_power(cp),
                                                      loader=passthrough))
    assert [z.zone_id for z in no_power.zones] == ["z-1r", "z-2r"]
    assert no_power.baseline.energy_basis == "UNAVAILABLE"


def test_without_a_power_model_energy_is_unavailable(active):
    """A verified control view whose power model is removed (test-only construction through
    dataclasses.replace): no power zones are added, energy and peak are null with basis UNAVAILABLE."""
    from twin import scenario_actions as sa
    from twin.scenario_request import parse_request
    req = parse_request(_raw([_off()]))

    def no_power(cp):
        cp2 = dataclasses.replace(cp, control=dataclasses.replace(cp.control, power=None))
        return se.execute(req, sa.assess_validity(req), cp2)

    out = _guarded(active, no_power)
    assert [z.zone_id for z in out.zones] == ["z-1r"]
    assert out.baseline.energy_basis == out.result.energy_basis == "UNAVAILABLE"
    assert (out.delta.energy_kwh, out.delta.energy_pct, out.delta.peak_kw) == (None, None, None)


def test_no_zone_and_no_power_model_is_refused(active):
    from twin import scenario_actions as sa
    from twin.scenario_request import parse_request
    req = parse_request(_raw())

    def no_power(cp):
        cp2 = dataclasses.replace(cp, control=dataclasses.replace(cp.control, power=None))
        return se.execute(req, sa.assess_validity(req), cp2)

    with pytest.raises(ApiError) as exc:
        _guarded(active, no_power)
    assert exc.value.code == "CAPABILITY_MISSING"


# ---------------------------------------------------------------- types and immutability

def test_type_checks(active):
    from twin import scenario_actions as sa
    from twin.scenario_request import parse_request
    req = parse_request(_raw())
    with pytest.raises(TypeError):
        se.enabled_actions(_raw())
    with pytest.raises(TypeError):
        se.check_scope(active["scope"], object())
    with pytest.raises(TypeError):
        se.execute(req, sa.assess_validity(req), object())
    with pytest.raises(TypeError):
        _guarded(active, lambda cp: se.simulate(_raw(), sa.assess_validity(req), cp, active["scope"], None, None))


def test_outcome_is_frozen(active):
    out = se.run_scenario(_raw([_off()], include_trajectories=True), active["pairing_id"])
    for obj, field in ((out, "baseline"), (out.zones[0], "min_temp_degc"), (out.baseline, "energy_kwh"),
                       (out.inputs, "option")):
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(obj, field, None)
    with pytest.raises(ValueError):
        out.zones[0].result_T[0] = 0.0


def test_nothing_is_written(active):
    before = active["admin"].execute(
        "SELECT (SELECT count(*) FROM twin.scenario), (SELECT count(*) FROM twin.scenario_result), "
        "(SELECT md5(string_agg(id::text || status || coalesce(checks::text, ''), ',' ORDER BY id)) FROM twin.model_pairing), "
        "(SELECT md5(string_agg(id::text || metrics::text, ',' ORDER BY id)) FROM ml.model)").fetchone()
    se.run_scenario(_raw([_off()]), active["pairing_id"])
    after = active["admin"].execute(
        "SELECT (SELECT count(*) FROM twin.scenario), (SELECT count(*) FROM twin.scenario_result), "
        "(SELECT md5(string_agg(id::text || status || coalesce(checks::text, ''), ',' ORDER BY id)) FROM twin.model_pairing), "
        "(SELECT md5(string_agg(id::text || metrics::text, ',' ORDER BY id)) FROM ml.model)").fetchone()
    assert before == after


# ---------------------------------------------------------------- audit follow-ups (PR #31 audit F2-F6)

def test_outcome_carries_the_verified_model_versions(active):
    """PR #31 audit F2: thermal_version and control_version are the approved models' versions (the manifest
    entries built from ml.model), each in its own field."""
    rows = dict(active["admin"].execute("SELECT id::text, version FROM ml.model WHERE id = ANY(%s::uuid[])",
                                        ([active["thermal"], active["control"]],)).fetchall())
    out = se.run_scenario(_raw(), active["pairing_id"])
    assert out.thermal_version == rows[active["thermal"]] and out.control_version == rows[active["control"]]
    assert out.thermal_version != out.control_version                   # a swap of the two fields would show


def test_a_power_zone_without_a_verified_controller_is_refused_with_422(active, monkeypatch):
    """PR #31 audit F3: simulation_zones refuses a power zone that is in the scope but has no verified
    controller with 422 CAPABILITY_MISSING (field energy), not a KeyError (500), before any simulation or KPI.
    execute's scope cross-check already refuses a scope zone without a controller, so this branch is reached
    only through simulation_zones itself or a direct simulate call; both are exercised."""
    from twin import scenario_actions as sa
    from twin.scenario_request import parse_request
    req = parse_request(_raw([_off()]))
    scope = active["scope"]
    capability = sa.check_capability(req, scope)
    calls = []
    for name, mod in (("simulate_timeline", se), ("valve_heat", kp), ("kpis", kp)):
        monkeypatch.setattr(mod, name, lambda *a, _n=name, **k: calls.append(_n))

    def check(cp):
        assert "z-2r" in cp.control.power.zones and "z-2r" in scope["zones"]
        zones = {z: v for z, v in cp.control.zones.items() if z != "z-2r"}
        cp2 = dataclasses.replace(cp, control=dataclasses.replace(cp.control, zones=MappingProxyType(zones)))
        for call in (lambda: se.simulation_zones(capability, cp2, scope),
                     lambda: se.simulate(req, sa.assess_validity(req), cp2, scope, capability,
                                         se.load(req, {"z-1r": zones["z-1r"].kind}))):
            with pytest.raises(ApiError) as exc:
                call()
            assert exc.value.code == "CAPABILITY_MISSING" and exc.value.status == 422
            assert [e["field"] for e in exc.value.errors] == ["energy"]

    _guarded(active, check)
    assert calls == []


@pytest.mark.parametrize("how", ["built for another horizon", "relabelled"])
def test_inputs_with_another_step_count_are_refused(active, monkeypatch, how):
    """PR #31 audit F4: same building, start and zones; only the step count differs from the request's."""
    from twin.scenario_request import parse_request
    req = parse_request(_raw())                                          # 480 min = 32 steps
    other = parse_request(_raw(horizon_min=240))                         # 16 steps, same start

    def loader(request, kinds):
        if how == "relabelled":
            out = se.load(request, kinds)
            return dataclasses.replace(out, steps=out.steps - 1)
        out = se.load(other, kinds)
        assert out.start == se.pd.Timestamp(request.start) and set(out.zones) == set(kinds)
        return out

    _refused(active, req, loader, monkeypatch=monkeypatch)


def test_capability_notes_reach_the_outcome(active):
    """PR #31 audit F5: the outcome's notes begin with check_capability's notes for the stored scope (here
    the composed scope's own note, the 'no intervention ground truth' note of 2b.2)."""
    from twin import scenario_actions as sa
    from twin.scenario_request import parse_request
    raw = _raw([_off()])
    capability = sa.check_capability(parse_request(raw), active["scope"])
    assert capability.notes == (sa.NO_GROUND_TRUTH,)
    out = se.run_scenario(raw, active["pairing_id"])
    assert out.notes[:len(capability.notes)] == capability.notes
    assert sa.NO_GROUND_TRUTH not in (*out.inputs.notes, *out.baseline.notes, se.ENGINE_NOTE, se.NOT_APPLIED)


@pytest.mark.parametrize("pairing_id", [None, 1, b"id", uuid.UUID(int=1)])
def test_the_engine_checks_the_pairing_id_type_first(active, monkeypatch, pairing_id):
    """PR #31 audit F6: run_scenario's own type check, isolated. The request is malformed (parsing would
    raise ApiError VALIDATION_FAILED) and the guard is forbidden, so only the engine's first check can
    raise this TypeError with its own message."""
    _forbid_guard(monkeypatch)
    with pytest.raises(TypeError, match="^pairing_id must be a str$"):
        se.run_scenario("not a request", pairing_id)


def test_production_manifest_is_still_empty():
    """Read in a fresh interpreter: the monkeypatched test manifests never leak into the code."""
    import os
    import subprocess
    import sys
    from pathlib import Path
    code = ("import twin.manifest as m; print(dict(m.APPROVED_SCENARIO_MODELS) == {}, m.SCENARIO_CONTROL_PROTOCOLS)")
    root = Path(__file__).resolve().parents[1]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(root), str(root.parent / "common")])}
    out = subprocess.run([sys.executable, "-c", code], cwd=root, env=env, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "True ('m2', 'm2.1')"
