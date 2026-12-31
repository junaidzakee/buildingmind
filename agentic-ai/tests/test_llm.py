"""The calls to Claude and Gemini, against stand-ins for the HTTP side of their APIs."""

from __future__ import annotations

import json

import anthropic
import httpx
import pytest

from agentic.tools import llm
from agentic.settings import get_settings
from agentic.tools.llm import Claude, Gemini, Llm, LlmUnavailable, Plan, plain_schema, unsupported_numbers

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
    return Llm(Claude(anthropic.Anthropic(api_key="not-a-key", max_retries=0, http_client=http.Client(transport=http.MockTransport(handle)))))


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


def gemini(*answers, seen=None):
    """Gives the answers one after the other: (HTTP status, body)."""
    left = list(answers)

    def handle(request):
        if seen is not None:
            seen.append((request, json.loads(request.content)))
        status, body = left.pop(0)
        return httpx.Response(status, **({"text": body} if isinstance(body, str) else {"json": body}))
    return Llm(Gemini(httpx.Client(transport=httpx.MockTransport(handle))))


def interaction(answer, status="completed"):
    text = answer if isinstance(answer, str) else json.dumps(answer)
    return 200, {"id": "i", "object": "interaction", "model": "gemini-3.8-flash", "status": status,
                 "steps": [{"type": "thought", "signature": "x"}, {"type": "model_output", "content": [{"type": "text", "text": text}]}],
                 "usage": {"total_tokens": 1000, "total_input_tokens": 900, "total_output_tokens": 60, "total_thought_tokens": 40, "total_cached_tokens": 0}}


def refused(status, code):
    return status, {"error": {"code": code, "message": "no"}}


def google(status, *details):
    """Google's general error form, as the API really answered a wrong key on 2026-12-30: in a list."""
    return status, [{"error": {"code": status, "message": "Not possible.", "status": "X", "details": list(details)}}]


@pytest.fixture()
def pauses(monkeypatch):
    out = []
    monkeypatch.setattr(llm.time, "sleep", out.append)
    return out


def test_gemini_gets_the_same_task_and_gives_the_same_plan(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", " g-key ")
    seen, seen_claude = [], []
    plan, usage = gemini(interaction(GOOD), seen=seen).plan({"zone": "z-a"})
    same, _ = claude(GOOD, seen=seen_claude).plan({"zone": "z-a"})
    (http, body), other = seen[0], seen_claude[0][1]
    assert plan == same and body["input"] == other["messages"][0]["content"] and body["system_instruction"] == other["system"][0]["text"]
    assert usage == {"model": "gemini-3.8-flash", "input_tokens": 900, "output_tokens": 100, "cache_read_input_tokens": 0, "stop_reason": "completed"}
    assert body["model"] == "gemini-3.8-flash" and body["store"] is False
    assert body["generation_config"] == {"max_output_tokens": 8000, "thinking_level": "medium"}
    assert body["response_format"]["mime_type"] == "application/json" and body["response_format"]["schema"] == plain_schema(Plan)
    assert http.headers["x-goog-api-key"] == "g-key" and "g-key" not in str(http.url) and "g-key" not in json.dumps(body)


def test_the_schema_for_gemini_has_no_references():
    schema = plain_schema(Plan)
    action = schema["properties"]["candidates"]["items"]["properties"]["actions"]["items"]
    assert "$ref" not in json.dumps(schema) and "$defs" not in json.dumps(schema)
    assert action["properties"]["duration_min"]["enum"] == [30, 60, 90, 120] and action["additionalProperties"] is False


@pytest.mark.parametrize("answers, reason, waits", [
    ([interaction("{", "incomplete")], "status incomplete", 0), ([interaction("")], "no usable answer", 0),
    ([interaction("not json")], "did not match", 0), ([interaction({"candidates": 1})], "did not match", 0),
    ([(200, "<html>")], "unusable answer", 0), ([(200, [])], "unusable answer", 0), ([(200, {"steps": [1], "usage": {}})], "unusable answer", 0),
    ([refused(401, "authentication")], "key was refused", 0), ([refused(400, "invalid_request")], "HTTP 400", 0),
    ([refused(429, "quota_exceeded")], "daily limit", 0), ([refused(429, "rate_limit_exceeded")] * 4, "rate limit was reached", 3),
    ([(503, "busy")] * 4, "HTTP 503", 3), ([google(400, {"reason": "API_KEY_INVALID"})], "key was refused", 0), ([google(400)], "HTTP 400: Not possible", 0),
    ([google(429, {"violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]})], "daily limit", 0),
    ([(429, {"error": {"code": "too_many_requests", "message": "Rate limit exceeded for model m (limit: 500 requests per day on Free Tier)."}})], "daily limit", 0)])
def test_every_gemini_failure_is_reported_as_unavailable(pauses, answers, reason, waits):
    with pytest.raises(LlmUnavailable, match=reason):
        gemini(*answers).plan({})
    assert len(pauses) == waits


def test_gemini_is_asked_again_after_a_per_minute_limit(pauses):
    plan, _ = gemini(refused(429, "rate_limit_exceeded"), refused(503, "service_unavailable"), interaction(GOOD)).plan({})
    assert plan.candidates and pauses == [5, 15]


def test_gemini_is_given_the_time_it_asks_for(pauses):
    gemini(google(429, {"retryDelay": "33s"}), google(429, {"retryDelay": "900s"}), interaction(GOOD)).plan({})
    assert pauses == [34, 60]


def test_the_retry_after_header_is_used(pauses):
    left = [httpx.Response(429, headers={"retry-after": "7"}, json=refused(429, "too_many_requests")[1]), httpx.Response(200, json=interaction(GOOD)[1])]
    Llm(Gemini(httpx.Client(transport=httpx.MockTransport(lambda request: left.pop(0))))).plan({})
    assert pauses == [8]


@pytest.mark.parametrize("times", [1, 2])
@pytest.mark.parametrize("error, reason", [(httpx.ReadTimeout, "did not answer in time"), (httpx.RemoteProtocolError, "could not be reached .RemoteProtocolError.")])
def test_a_late_or_dropped_answer_gets_one_more_try(times, error, reason):
    calls = []

    def handle(request):
        calls.append(1)
        if len(calls) <= times:
            raise error("late")
        return httpx.Response(200, json=interaction(GOOD)[1])
    model = Llm(Gemini(httpx.Client(transport=httpx.MockTransport(handle))))
    if times == 1:
        assert model.plan({})[0].candidates
    else:
        with pytest.raises(LlmUnavailable, match=reason):
            model.plan({})
    assert len(calls) == 2


def test_an_unreachable_gemini_is_unavailable():
    def gone(request):
        raise httpx.ConnectError("no route")
    with pytest.raises(LlmUnavailable, match="could not be reached"):
        Llm(Gemini(httpx.Client(transport=httpx.MockTransport(gone)))).plan({})


@pytest.mark.parametrize("env, name, problem", [
    ({}, None, "no API key is configured"),
    ({"GEMINI_API_KEY": "g"}, "Gemini", None), ({"ANTHROPIC_API_KEY": "a"}, "Claude", None),
    ({"GEMINI_API_KEY": "g", "ANTHROPIC_API_KEY": " "}, "Gemini", None),
    ({"GEMINI_API_KEY": "g", "ANTHROPIC_API_KEY": "a"}, "Claude", None),
    ({"GEMINI_API_KEY": "g", "ANTHROPIC_API_KEY": "a", "BM_LLM_PROVIDER": "gemini"}, "Gemini", None),
    ({"GEMINI_API_KEY": "g", "BM_LLM_PROVIDER": "claude"}, "Claude", "no Claude API key is configured .ANTHROPIC_API_KEY."),
    ({"GEMINI_API_KEY": "g", "BM_LLM_MODEL": "claude-haiku-5-5"}, "Gemini", "not a Gemini model"),
    ({"ANTHROPIC_API_KEY": "a", "BM_LLM_MODEL": "claude-haiku-5-5"}, "Claude", None)])
def test_the_key_or_the_setting_picks_the_provider(monkeypatch, env, name, problem):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    get_settings.cache_clear()
    try:
        chosen = Llm()
        assert (chosen.provider.name if chosen.provider else None) == name
        if problem is None:
            assert chosen.problem() is None
        else:
            with pytest.raises(LlmUnavailable, match=problem):      # and nothing is called
                chosen.plan({})
    finally:
        get_settings.cache_clear()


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
