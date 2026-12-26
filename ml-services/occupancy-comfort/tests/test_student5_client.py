"""examples/student5_client.py against the real S2 application, over HTTP."""

from __future__ import annotations

import importlib.util
import socket
import sys
import threading
import time
from contextlib import contextmanager

import pandas as pd
import pytest
import uvicorn

from bm_common.service_token import TokenError
from tests.conftest import REPO
from tests.test_phase1_regression import active

spec = importlib.util.spec_from_file_location("student5_client", REPO / "ml-services/occupancy-comfort/examples/student5_client.py")
s5 = sys.modules[spec.name] = importlib.util.module_from_spec(spec)   # dataclasses look their module up there
spec.loader.exec_module(s5)

NOON, NIGHT = "2022-02-14T03:22:00Z", "2022-02-14T15:22:00Z"   # Monday 11:22 and 23:22 local time
MORNING = "2022-02-15T00:34:00Z"                                # Tuesday 08:34, z-b was empty until 08:30


class Tokens:
    def __init__(self):
        self.asked, self.dropped = [], 0

    def token(self, *scopes):
        self.asked.append(scopes)
        return "test"

    def invalidate(self):
        self.dropped += 1


@pytest.fixture(scope="module")
def url(session_env):
    from occupancy.main import app
    sock = socket.create_server(("127.0.0.1", 0))
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.02)
    yield f"http://127.0.0.1:{sock.getsockname()[1]}"
    server.should_exit = True
    thread.join(10)


@pytest.fixture()
def client(env, trained, url):
    with active(env, trained[("linear", "CALENDAR_LAGS")]["model_id"]):
        yield s5.Student5Client(url, Tokens())


def advise(client, zone, now):
    return client.advise("b-room", zone, pd.Timestamp(now).to_pydatetime())


@contextmanager
def occupancy_at(admin, zone, step, change):
    """The zone's occupancy readings of one step are changed, and put back afterwards."""
    where = "point_id IN (SELECT id FROM core.point WHERE zone_id = %s AND point_type LIKE 'occupancy%%') AND ts = %s"
    rows = admin.execute(f"SELECT point_id, ts, value, quality FROM ts.observation WHERE {where}", (zone, step)).fetchall()
    assert rows
    admin.execute(change.format(where=where), (zone, step))
    try:
        yield
    finally:
        admin.execute(f"DELETE FROM ts.observation WHERE {where}", (zone, step))
        for r in rows:
            admin.execute("INSERT INTO ts.observation (point_id, ts, value, quality) VALUES (%s, %s, %s, %s)", r)


def test_people_present(client):
    d = advise(client, "z-a", NOON)
    assert d.state == "COMFORT" and "measured" in d.reason
    assert d.limits["strictness"].startswith("OCCUPIED") and (d.limits["pmv_min"], d.limits["pmv_max"]) == (-0.5, 0.5)
    assert d.data_through == "2022-02-14T03:15:00Z" and d.data_age_min == 7
    assert set(client.tokens.asked) == {("comfort:evaluate",)}        # the smallest permission that does the job


def test_empty_with_an_arrival_expected(client):
    d = advise(client, "z-b", MORNING)
    assert d.state == "PRECONDITION" and "presence_prob" in d.reason
    assert d.limits["strictness"].startswith("OCCUPIED")              # the limits of the step in which people are expected


def test_empty_with_nobody_expected(client):
    d = advise(client, "z-b", NIGHT)
    assert d.state == "SETBACK" and d.limits["strictness"] == "UNOCCUPIED"


@pytest.mark.parametrize("change", ["DELETE FROM ts.observation WHERE {where}", "UPDATE ts.observation SET quality = 1 WHERE {where}"],
                         ids=["missing", "filled in"])
def test_missing_data_is_unknown_and_never_setback(client, env, change):
    """At night, when the same zone with a measured value gets SETBACK."""
    with occupancy_at(env, "z-b", "2022-02-14T15:00:00Z", change):
        d = advise(client, "z-b", NIGHT)
    assert d.state == "UNKNOWN"
    assert d.limits["strictness"] == "OCCUPIED_HIGH"                  # unknown gets the strictest band, never the setback band
    assert advise(client, "z-b", NIGHT).state == "SETBACK"


def test_old_data_is_unknown(client):
    answer = client.ask("b-room", "z-b", pd.Timestamp(NIGHT).to_pydatetime())
    fresh = pd.Timestamp("2022-02-14T15:45:00Z").to_pydatetime()
    assert s5.decide(answer, "z-b", fresh).state == "SETBACK"
    for now in ("2022-02-14T15:46:00Z", "2022-02-15T03:00:00Z", "2022-02-14T15:14:00Z"):   # too old, a day old, from the future
        assert s5.decide(answer, "z-b", pd.Timestamp(now).to_pydatetime()).state == "UNKNOWN", now


def test_after_the_data_end_it_is_unknown(client):
    assert advise(client, "z-b", "2022-03-20T15:22:00Z").state == "UNKNOWN"


def test_no_model(client, env):
    env.execute("UPDATE ml.model SET status = 'READY' WHERE status = 'ACTIVE' AND building_id = 'b-room'")
    d = advise(client, "z-b", NIGHT)
    assert d.state == "UNKNOWN" and "409 MODEL_NOT_READY" in d.reason and d.limits["strictness"] == "OCCUPIED_HIGH"


def test_a_zone_without_occupancy_sensor(client):
    d = advise(client, "z-c", NIGHT)
    assert d.state == "UNKNOWN" and "422 CAPABILITY_MISSING" in d.reason


def test_s2_or_keycloak_down(client):
    with socket.create_server(("127.0.0.1", 0)) as s:
        port = s.getsockname()[1]
    d = advise(s5.Student5Client(f"http://127.0.0.1:{port}", Tokens()), "z-b", NIGHT)
    assert (d.state, d.limits, d.data_age_min) == ("UNKNOWN", None, None) and "S2 does not answer" in d.reason

    class NoToken(Tokens):
        def token(self, *scopes):
            raise TokenError("token endpoint unreachable")
    d = advise(s5.Student5Client(client.url, NoToken()), "z-b", NIGHT)
    assert d.state == "UNKNOWN" and d.limits is None and "token" in d.reason


@pytest.mark.parametrize("answer", [{}, [], None, {"data_through": "2022-02-14T15:15:00Z", "forecasts": []},
                                    {"data_through": "2022-02-14T15:15:00Z", "forecasts": [{"zone_id": "z-b", "current": {"occupancy": {"presence": False}}, "forecast": []}]},
                                    {"data_through": "2022-02-14T15:15:00Z", "forecasts": [{"zone_id": "z-b", "current": {"occupancy": {"presence": None, "measured": True}},
                                                                                           "forecast": [{"horizon_min": 30, "presence_prob": 0.1}]}]},
                                    {"data_through": "2022-02-14T15:15:00Z", "forecasts": [{"zone_id": "z-b", "current": {"occupancy": {"presence": False, "measured": True}},
                                                                                           "forecast": [{"horizon_min": 15, "presence_prob": 0.1}, {"horizon_min": 30, "presence_prob": None}]}]}])
def test_an_answer_that_makes_no_sense_is_unknown(answer):
    assert s5.decide(answer, "z-b", pd.Timestamp(NIGHT).to_pydatetime()).state == "UNKNOWN"


def test_a_predicted_departure_is_not_followed():
    """Someone is there, nobody is expected in 30 minutes: comfort stays."""
    answer = {"data_through": "2022-02-14T09:15:00Z", "forecasts": [{"zone_id": "z", "current": {"occupancy": {"presence": True, "measured": True, "count": 1}},
              "forecast": [{"horizon_min": h, "target_time": "t", "presence_prob": 0.01, "limits": {}} for h in (15, 30)]}]}
    assert s5.decide(answer, "z", pd.Timestamp("2022-02-14T09:20:00Z").to_pydatetime()).state == "COMFORT"


def test_the_last_completed_step():
    for now, step in (("09:15:00", "09:00"), ("09:29:59", "09:00"), ("09:30:00", "09:15"), ("00:05:00", "23:45")):
        assert s5.last_completed_step(pd.Timestamp(f"2022-02-14T{now}Z").to_pydatetime())[11:16] == step
    with pytest.raises(ValueError):
        s5.last_completed_step(pd.Timestamp("2022-02-14T09:15").to_pydatetime())
