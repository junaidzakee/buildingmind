"""Example for Student 5: from S2's answers to a plain decision input for one zone.

It recommends and never acts. Rule (docs/research/S2_OCCUPANCY_COMFORT.md, sections 12 and 13): measured
occupancy now decides, a predicted arrival adds preconditioning, a predicted departure changes nothing.
UNKNOWN is not "empty": treat the zone as occupied and do not set it back.

    export BM_CLIENT_ID=bm-agentic-ai BM_CLIENT_SECRET=...      # create-service-clients.sh
    export BM_S2_URL=http://localhost:8102 BM_TOKEN_URL=http://localhost:8081/realms/buildingmind/protocol/openid-connect/token
    python examples/student5_client.py b-robod z-robod-room1 --now 2021-09-29T04:20:00Z
"""

from __future__ import annotations

import argparse
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from bm_common.service_token import ClientCredentials, TokenError

STEP = timedelta(minutes=15)
LEAD_MIN = 30        # look this far ahead for arrivals, as in the energy study
LIKELY = 0.5         # presence_prob from here on means "someone is expected", as in S2's own limits
MAX_AGE_MIN = 30     # older data say nothing about now


@dataclass(frozen=True)
class DecisionInput:
    state: str                       # COMFORT, PRECONDITION, SETBACK or UNKNOWN
    reason: str
    limits: dict[str, Any] | None    # S2's ComfortConstraints; None only when S2 could not be asked
    data_through: str | None
    data_age_min: float | None


class S2Error(Exception):
    """S2 or Keycloak gave no usable answer."""


def last_completed_step(now: datetime) -> str:
    """S2 labels a step by its start: at 09:17 the last completed step is 09:00."""
    if now.tzinfo is None:
        raise ValueError("now needs a time zone")
    now = now.astimezone(timezone.utc)
    start = now.replace(minute=now.minute - now.minute % 15, second=0, microsecond=0) - STEP
    return start.isoformat().replace("+00:00", "Z")


def decide(answer: Any, zone_id: str, now: datetime) -> DecisionInput:
    """The decision input from an answer of POST /v1/comfort/forecast. Any doubt gives UNKNOWN."""
    through = age = None

    def unknown(reason: str) -> DecisionInput:
        return DecisionInput("UNKNOWN", reason, None, through, age)

    try:
        end = datetime.fromisoformat(answer["data_through"])
        through, age = answer["data_through"], round((now - end).total_seconds() / 60, 1)
        zone = next(z for z in answer["forecasts"] if z["zone_id"] == zone_id)
        present, measured = zone["current"]["occupancy"]["presence"], zone["current"]["occupancy"].get("measured")
        ahead = [p for p in zone["forecast"] if p["horizon_min"] <= LEAD_MIN]
        if not 0 <= age <= MAX_AGE_MIN:
            return unknown(f"the data end {age:g} min before now; 0 to {MAX_AGE_MIN} is usable")
        if measured is not True:
            return unknown("occupancy now was filled in over a gap, not measured")
        if present is True:
            return DecisionInput("COMFORT", "someone was measured present in the last completed step", None, through, age)
        if present is not False or not ahead:
            return unknown("the answer has no occupancy now or no forecast")
        arrival = next((p for p in ahead if p["presence_prob"] >= LIKELY), None)
        if arrival:
            return DecisionInput("PRECONDITION", f"empty now, someone expected at {arrival['target_time']} "
                                 f"(presence_prob {arrival['presence_prob']})", arrival["limits"], through, age)
        return DecisionInput("SETBACK", f"measured empty, nobody expected within {LEAD_MIN} min (highest presence_prob "
                             f"{max(p['presence_prob'] for p in ahead)})", None, through, age)
    except (KeyError, TypeError, ValueError, AttributeError, StopIteration) as exc:
        return unknown(f"S2's answer could not be read ({type(exc).__name__})")


class Student5Client:
    def __init__(self, url: str, tokens: ClientCredentials, timeout_s: float = 30.0) -> None:
        self.url, self.tokens, self.timeout_s = url.rstrip("/"), tokens, timeout_s

    def advise(self, building_id: str, zone_id: str, now: datetime | None = None) -> DecisionInput:
        now = now or datetime.now(timezone.utc)
        try:
            d = decide(self.ask(building_id, zone_id, now), zone_id, now)
        except S2Error as exc:
            d = DecisionInput("UNKNOWN", str(exc), None, None, None)
        if d.limits is None:
            # UNKNOWN sends no time, so S2 answers with the strictest band; else the band of the measured step
            step = {} if d.state == "UNKNOWN" else {"time": last_completed_step(now)}
            try:
                d = DecisionInput(d.state, d.reason, self._call("/v1/comfort/constraints?" + urllib.parse.urlencode({"zone_id": zone_id, **step})),
                                  d.data_through, d.data_age_min)
            except S2Error as exc:
                d = DecisionInput("UNKNOWN", d.reason if d.state == "UNKNOWN" else str(exc), None, d.data_through, d.data_age_min)
        return d

    def ask(self, building_id: str, zone_id: str, now: datetime) -> Any:
        """Occupancy now, the presence forecast and the comfort forecast, in one answer."""
        return self._call("/v1/comfort/forecast", {"building_id": building_id, "zone_ids": [zone_id],
                                                   "issue_time": last_completed_step(now), "horizons_min": [15, LEAD_MIN]})

    def _call(self, path: str, body: dict[str, Any] | None = None) -> Any:
        try:
            request = urllib.request.Request(self.url + path, data=None if body is None else json.dumps(body).encode(), headers={
                "Authorization": f"Bearer {self.tokens.token('comfort:evaluate')}", "Content-Type": "application/json"})
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                return json.loads(response.read())
        except TokenError as exc:
            raise S2Error(f"no token: {exc}") from None
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403):
                self.tokens.invalidate()      # the next call asks Keycloak again
            try:
                problem = json.loads(exc.read())
                text = f"{problem['code']}: {problem['detail']}"
            except (ValueError, KeyError, TypeError):
                text = "without an explanation"
            raise S2Error(f"S2 answered {exc.code} {text}") from None
        except (OSError, ValueError) as exc:   # refused, timed out, not JSON
            raise S2Error(f"S2 does not answer ({type(exc).__name__})") from None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("building_id")
    p.add_argument("zone_id")
    p.add_argument("--now", type=datetime.fromisoformat, help="replay a past moment, with time zone (default: now)")
    a = p.parse_args()
    env = os.environ
    client = Student5Client(env["BM_S2_URL"], ClientCredentials(env["BM_TOKEN_URL"], env["BM_CLIENT_ID"], env["BM_CLIENT_SECRET"]))
    print(json.dumps(asdict(client.advise(a.building_id, a.zone_id, a.now)), indent=2))


if __name__ == "__main__":
    main()
