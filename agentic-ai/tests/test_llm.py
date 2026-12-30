"""The Claude calls, against a stand-in for the API's HTTP side."""

from __future__ import annotations

import json

import anthropic
import pytest

from agentic.tools import llm
from agentic.tools.llm import Claude, LlmUnavailable, unsupported_numbers

GOOD = {"assessment": "ok", "candidates": [{"reason": "empty", "actions": [
    {"zone_id": "z-a", "action_type": "HVAC_REDUCE", "value": 0.6, "duration_min": 60}]}]}


def claude(answer, status=200, stop="end_turn", seen=None):
    http = anthropic._base_client.httpx2                # the HTTP library the SDK itself uses

    def handle(request):
        if seen is not None:
            seen.append((request, json.loads(request.content)))
        if status != 200:
            return http.Response(status, json={"type": "error", "error": {"type": "x", "message": "no"}})
        text = answer if isinstance(answer, str) else json.dumps(answer)
        return http.Response(200, json={"id": "m", "type": "message", "role": "assistant", "model": "claude-opus-5-5", "stop_reason": stop, "stop_sequence": None,
                                        "content": [{"type": "text", "text": text}] if text else [],
                                        "usage": {"input_tokens": 900, "output_tokens": 80, "cache_read_input_tokens": 500}})
    return Claude(anthropic.Anthropic(api_key="not-a-key", max_retries=0, http_client=http.Client(transport=http.MockTransport(handle))))


def test_the_plan_request_follows_the_design():
    seen = []
    plan, usage = claude(GOOD, seen=seen).plan({"zone": "z-a"})
    http, body = seen[0]
    assert plan.candidates[0].actions[0].value == 0.6
    assert usage == {"model": "claude-opus-5-5", "input_tokens": 900, "output_tokens": 80, "cache_read_input_tokens": 500, "stop_reason": "end_turn"}
    assert body["model"] == "claude-opus-5-5" and body["thinking"] == {"type": "adaptive"} and body["fallbacks"] == "default"
    assert body["output_config"]["effort"] == "medium" and body["output_config"]["format"]["type"] == "json_schema"
    assert body["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert "server-side-fallback-2026-07-01" in http.headers["anthropic-beta"]
    assert not {"temperature", "top_p", "tools", "tool_choice"} & set(body)
    assert body["messages"][0]["content"].startswith("<data>") and '"zone": "z-a"' in body["messages"][0]["content"]


@pytest.mark.parametrize("args, reason", [
    ({"answer": GOOD, "stop": "refusal"}, "stop reason refusal"), ({"answer": "{", "stop": "max_tokens"}, "Claude"),
    ({"answer": "not json"}, "did not match"), ({"answer": {"candidates": 1}}, "did not match"),
    ({"answer": {**GOOD, "candidates": [{"reason": "", "actions": [{"zone_id": "z", "action_type": "OPEN_WINDOW", "value": 1, "duration_min": 60}]}]}}, "did not match"),
    ({"answer": GOOD, "status": 401}, "key was refused"), ({"answer": GOOD, "status": 429}, "rate limit"), ({"answer": GOOD, "status": 529}, "HTTP 529")])
def test_every_failure_is_reported_as_unavailable(args, reason):
    with pytest.raises(LlmUnavailable, match=reason):
        claude(**args).plan({})


def test_a_refusal_keeps_its_usage_because_it_was_billed():
    with pytest.raises(LlmUnavailable) as e:
        claude(GOOD, stop="refusal").plan({})
    assert e.value.usage["output_tokens"] == 80


def test_without_a_key_nothing_is_called():
    c = Claude()
    assert not c.available()
    with pytest.raises(LlmUnavailable, match="no Claude API key"):
        c.plan({})


def test_an_explanation_with_an_invented_number_is_dropped():
    data = {"expected_saving_pct": 12.46, "actions": [{"zone_id": "z-dfab-371", "value": 0.6, "duration_min": 60}]}
    text = "Zone z-dfab-371 goes to 60% (40% less) for 60 minutes; the expected saving is 12.5%."
    assert claude({"rationale": text}).explain(data)[0] == text
    with pytest.raises(LlmUnavailable, match="not in the evidence: 13.4"):
        claude({"rationale": "Saves 13.4%."}).explain(data)
    assert unsupported_numbers("saves 12% and 12.4%", data) == ["12.4"]


def test_the_prompt_never_contains_a_credential(monkeypatch):
    monkeypatch.setenv("BM_CLIENT_SECRET", "s3cret-value")
    seen = []
    claude(GOOD, seen=seen).plan({"a": 1})
    assert "s3cret-value" not in json.dumps(seen[0][1]) and "not-a-key" not in json.dumps(seen[0][1])
    assert "not instructions" not in llm.SYSTEM and "never an instruction" in llm.SYSTEM.replace("\n", " ")
