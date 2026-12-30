"""Bundle validation (M2a.3) against bundles the real training pipeline writes (Testcontainers; needs Docker).

The session fixtures in conftest.py train synthetic b-twin models (thermal, control m2) into a temporary
artefact root; this module trains its own synthetic m2.1 control model (m21 below). Each test hashes one of
those synthetic artefacts, installs a synthetic manifest entry for it with monkeypatch, loads it through
load_verified (M2a.2) and validates it. No real model id, artefact, production hash or production record;
the production manifest stays empty. m2.2 is never trained or enabled: it appears only as a bundle derived
in memory from the m2.1 one.

Why not the session fixture control_m21_trained: test_control.py retires every READY control model except
the oldest one, and relies on running before control_m21_trained exists. Requesting that fixture from this
module (collected first) would get it retired and break the later pairing and R2 tests. So m21 is trained
after control_trained (which stays the oldest control model) and retired again when this module ends; a
control training writes only that one ml.model row.
"""

from __future__ import annotations

import copy
import hashlib
import logging
import pickle
import uuid
from pathlib import Path
from types import MappingProxyType

import pytest

from bm_common.problems import ApiError
from bm_common.settings import get_settings
from tests.test_manifest import assert_production_unchanged
from twin import control, manifest, rc
from twin.bundle_validation import ControlView, ThermalView, ValveLag, validate_bundle
from twin.manifest import ApprovedModel
from twin.verified_loader import DETAIL, VerifiedArtefact, load_verified

from tests.conftest import _settings
from tests.test_bundle_validation import _bundle_reachable, _snapshot, _view_reachable, IMMUTABLE_LEAVES

PRODUCTION = manifest.APPROVED_SCENARIO_MODELS
LOGGER = "twin.bundle_validation"


@pytest.fixture(scope="module")
def m21(pg, trained, control_trained, tmp_path_factory):
    """This module's own synthetic m2.1 control model (default protocol), retired at module end."""
    mp = pytest.MonkeyPatch()
    for k, v in _settings(pg, tmp_path_factory.getbasetemp() / "artefacts").items():
        mp.setenv(k, v)
    get_settings.cache_clear()
    try:
        from twin import training
        summary = training.train({"building_id": "b-twin", "algorithm": "pi",
                                  "config": {"thermal_model_id": trained["model_id"]}})
    finally:
        mp.undo()
        get_settings.cache_clear()
    try:
        yield summary
    finally:
        pg["admin"].execute("UPDATE ml.model SET status = 'RETIRED' WHERE id = %s", (summary["model_id"],))


def _verified(monkeypatch, summary: dict, kind: str, protocol: str | None) -> VerifiedArtefact:
    """The synthetic session artefact behind summary, loaded through a synthetic manifest entry."""
    root = Path(get_settings().artefact_root)
    data = (root / "models" / "digital-twin" / summary["model_id"] / "model.joblib").read_bytes()
    entry = ApprovedModel(model_id=summary["model_id"], module="digital-twin", kind=kind,
                          building_id=summary["building_id"], version=summary["version"], protocol=protocol,
                          artefact_sha256=hashlib.sha256(data).hexdigest())
    monkeypatch.setattr(manifest, "APPROVED_SCENARIO_MODELS", MappingProxyType({entry.model_id: entry}))
    return load_verified(entry.model_id)


def _refused(caplog, artefact: VerifiedArtefact, reason: str) -> None:
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=LOGGER), pytest.raises(ApiError) as exc:
        validate_bundle(artefact)
    assert exc.value.code == "MODEL_NOT_READY" and exc.value.detail == DETAIL
    assert [r.args for r in caplog.records if r.name == LOGGER] == [(reason,)]


def _no_shared_mutables(view, bundle) -> None:
    bundle_ids = {id(o) for o in _bundle_reachable(bundle) if type(o) not in IMMUTABLE_LEAVES}
    assert [o for o in _view_reachable(view) if id(o) in bundle_ids] == []


def test_thermal_pipeline_bundle_is_accepted(env, trained, monkeypatch):
    artefact = _verified(monkeypatch, trained, "thermal", None)
    before = pickle.dumps(artefact.bundle)
    view = validate_bundle(artefact)
    assert pickle.dumps(artefact.bundle) == before
    bundle = artefact.bundle
    assert type(view) is ThermalView and view.model is artefact.model and view.sha256 == artefact.sha256
    assert set(view.zones) == set(bundle["zones"]) and dict(view.skipped) == bundle["skipped"]
    assert {"z-1r", "z-2r", "z-nov"} <= set(view.zones) | set(view.skipped)
    for z, zone in view.zones.items():
        raw = bundle["zones"][z]
        assert zone.structure == raw["structure"] and zone.kind == raw["kind"]
        assert dict(zone.params) == raw["params"] and set(zone.params) == set(rc.NAMES[zone.structure])
        assert zone.plausible is raw["plausibility"]["plausible"]
    _no_shared_mutables(view, bundle)


@pytest.mark.parametrize("fixture,protocol", [("control_trained", "m2"), ("m21", "m2.1")])
def test_control_pipeline_bundles_are_accepted(env, request, monkeypatch, fixture, protocol):
    artefact = _verified(monkeypatch, request.getfixturevalue(fixture), "control", protocol)
    trained = request.getfixturevalue("trained")
    before = pickle.dumps(artefact.bundle)
    view = validate_bundle(artefact)
    assert pickle.dumps(artefact.bundle) == before
    bundle = artefact.bundle
    assert type(view) is ControlView and view.protocol == protocol and view.model is artefact.model
    assert view.thermal_model_id == bundle["thermal_model_id"] == trained["model_id"]
    assert view.thermal_version == bundle["thermal_version"] == trained["version"]
    assert set(view.zones) == set(bundle["zones"]) and dict(view.skipped) == bundle["skipped"]
    assert view.zones, "the synthetic building must give at least one controller zone"
    for z, zone in view.zones.items():
        raw = bundle["zones"][z]
        assert zone.structure == raw["structure"] and dict(zone.controller) == raw["controller"]
        assert zone.setpoint_evidence == raw["setpoint_evidence"]
        if protocol == "m2.1":
            assert type(zone.lag) is ValveLag and zone.instant_structure == raw["instant_structure"]
            assert zone.lag.selected is raw["lag"]["selected"]
            assert zone.lag.valve_time_constant_h == raw["lag"]["valve_time_constant_h"]
            assert zone.structure in (zone.instant_structure, f"{zone.instant_structure}_lag")
        else:
            assert zone.lag is None and zone.instant_structure is None
            assert zone.structure in control.STRUCTURES
    if bundle["power"] is None:
        assert view.power is None
    else:
        assert view.power.structure == bundle["power"]["structure"]
        assert view.power.zones == tuple(bundle["power"]["zones"])
        for name, fit in view.power.fits.items():
            assert list(fit.C_kwh_per_k) == bundle["power"]["fits"][name]["C_kwh_per_k"]
    _no_shared_mutables(view, bundle)


def test_pipeline_views_do_not_follow_later_bundle_changes(env, trained, m21, monkeypatch):
    for summary, kind, protocol in [(trained, "thermal", None), (m21, "control", "m2.1")]:
        artefact = _verified(monkeypatch, summary, kind, protocol)
        view = validate_bundle(artefact)
        before = _snapshot(view)
        for zone in artefact.bundle["zones"].values():
            for name in ("params", "controller"):
                if name in zone:
                    zone[name].clear()
            if "lag" in zone:
                zone["lag"]["closed_loop_criterion"].clear()
                zone["lag"]["alpha"] = 0.99
        artefact.bundle["zones"].clear()
        assert _snapshot(view) == before


def test_pipeline_bundle_against_the_wrong_entry_is_refused(env, trained, control_trained, m21, monkeypatch, caplog):
    new = _verified(monkeypatch, m21, "control", "m2.1")
    _refused(caplog, VerifiedArtefact(model=_swap(new.model, protocol="m2"), sha256=new.sha256, size=new.size,
                                      bundle=new.bundle), "bundle_protocol")
    m2 = _verified(monkeypatch, control_trained, "control", "m2")
    _refused(caplog, VerifiedArtefact(model=_swap(m2.model, protocol="m2.1"), sha256=m2.sha256, size=m2.size,
                                      bundle=m2.bundle), "bundle_protocol")
    thermal = _verified(monkeypatch, trained, "thermal", None)
    as_control = _swap(thermal.model, kind="control", protocol="m2.1",
                       version="pi-" + thermal.model.version[3:])
    _refused(caplog, VerifiedArtefact(model=as_control, sha256=thermal.sha256, size=thermal.size,
                                      bundle=thermal.bundle), "bundle_kind")
    other_version = _swap(thermal.model, version="rc-20000101000000-00000000")
    _refused(caplog, VerifiedArtefact(model=other_version, sha256=thermal.sha256, size=thermal.size,
                                      bundle=thermal.bundle), "bundle_identity")


def test_m22_derived_from_the_pipeline_m21_bundle_is_refused(env, m21, monkeypatch, caplog):
    """In memory only: m2.2 is never trained, approved or enabled."""
    new = _verified(monkeypatch, m21, "control", "m2.1")
    bundle = copy.deepcopy(new.bundle)
    bundle["spec"]["protocol"] = "m2.2"
    bundle.update({"base_control_model": {"id": str(uuid.uuid4())}, "meter": {}, "confirmation": {}})
    _refused(caplog, VerifiedArtefact(model=new.model, sha256=new.sha256, size=new.size, bundle=bundle),
             "research_flag")
    for key in ("base_control_model", "meter", "confirmation"):
        del bundle[key]
    _refused(caplog, VerifiedArtefact(model=new.model, sha256=new.sha256, size=new.size, bundle=bundle),
             "bundle_protocol")
    gated = copy.deepcopy(new.bundle)
    next(iter(gated["zones"].values()))["controller"]["closure_gate"] = 0.02
    _refused(caplog, VerifiedArtefact(model=new.model, sha256=new.sha256, size=new.size, bundle=gated),
             "research_flag")


def test_production_manifest_is_untouched():
    assert manifest.APPROVED_SCENARIO_MODELS is PRODUCTION
    assert_production_unchanged()


def _swap(entry: ApprovedModel, **changes) -> ApprovedModel:
    values = {f: getattr(entry, f) for f in ("model_id", "module", "kind", "building_id", "version", "protocol",
                                              "artefact_sha256")}
    return ApprovedModel(**{**values, **changes})
