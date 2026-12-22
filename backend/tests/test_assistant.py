import json
from types import SimpleNamespace

import httpx
import pytest

from medidt import assistant

from .conftest import PATIENT

P = SimpleNamespace(
    **{"smoker": False, "hypertension": False, "copd": False, "heart_failure": False, "ckd": False} | PATIENT,
    observations=[],
)


@pytest.mark.parametrize("question, expected", [
    ("What if they walk 6,000 steps a day?", {"daily_steps": 6000}),
    ("what if she walks 2000 more steps", {"daily_steps": 4500}),
    ("What if he sleeps 8 hours and walks 5000 steps?", {"sleep_hours": 8, "daily_steps": 5000}),
    ("What if they got an hour more sleep?", {"sleep_hours": 7}),
    ("what if sleep went up to 8 hours", {"sleep_hours": 8}),
    ("1000 fewer steps?", {"daily_steps": 1500}),
    ("What if pain drops to 2?", {"pain": 2}),
    ("What if pain falls by 2?", {"pain": 3}),
    ("How long will recovery take?", {}),
    ("Will they recover within 30 days?", {}),
])  # fmt: skip
def test_rules_read_common_questions(question, expected):
    assert assistant.parse_changes(question, P) == expected


def test_works_without_a_key():
    r = assistant.ask(P, "What if they walk 6000 steps?")
    assert r["source"] == "rules"
    assert r["steps"] == [{"tool": "run_what_if", "arguments": {"daily_steps": 6000}}]
    assert "shortens recovery" in r["answer"]
    assert "must be between" in assistant.ask(P, "What if they walk 90000 steps?")["answer"]


def _fake_groq(monkeypatch, *replies):
    """Plays back `replies` and records what was sent."""
    monkeypatch.setenv("GROQ_API_KEY", "test")
    sent, queue = [], list(replies)

    def handler(request):
        sent.append(json.loads(request.content))
        reply = queue.pop(0)
        if callable(reply):
            reply = reply(sent[-1])
        if isinstance(reply, int):
            return httpx.Response(reply)
        return httpx.Response(200, json={"choices": [{"message": reply}]})

    return httpx.Client(transport=httpx.MockTransport(handler)), sent


def _call(name, **arguments):
    function = {"name": name, "arguments": json.dumps(arguments)}
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"id": "c1", "type": "function", "function": function}],
    }


def test_model_answer_uses_tool_numbers(monkeypatch):
    def answer(request):
        result = json.loads(request["messages"][-1]["content"])
        return {"content": f"About {result['scenario']['days']} days, {result['days_saved']} sooner."}

    client, sent = _fake_groq(monkeypatch, _call("run_what_if", daily_steps=6000), answer)
    r = assistant.ask(P, "What if they walk more?", client=client)
    assert r["source"] == "llm"
    assert r["steps"] == [{"tool": "run_what_if", "arguments": {"daily_steps": 6000}}]
    assert PATIENT["name"] not in json.dumps(sent)  # the name never leaves the server


@pytest.mark.parametrize("replies", [
    [_call("get_forecast"), {"content": "They will recover in 1234 days."}],  # invented number
    [{"content": "They will be fine."}],  # no tool used
    [500],
    [_call("get_forecast")] * 4,  # never answers
])  # fmt: skip
def test_bad_model_output_falls_back_to_rules(monkeypatch, replies):
    client, _ = _fake_groq(monkeypatch, *replies)
    r = assistant.ask(P, "How long will recovery take?", client=client)
    assert r["source"] == "rules"
    assert "1234" not in r["answer"]


def test_tool_errors_go_back_to_the_model(monkeypatch):
    client, sent = _fake_groq(
        monkeypatch, _call("run_what_if", age=20), _call("get_forecast"), {"content": "Uncertain."}
    )
    assert assistant.ask(P, "Make them younger", client=client)["source"] == "llm"
    assert "cannot be simulated" in sent[1]["messages"][-1]["content"]


def test_whole_number_versions_count_as_supported():
    assert (
        assistant.ungrounded_numbers("51 to 52 days, 9,040 steps", ['{"low": 51.9, "steps": 9040}']) == set()
    )
    assert assistant.ungrounded_numbers("53 days", ['{"low": 51.9}']) == {53}


def test_first_request_must_use_a_tool(monkeypatch):
    client, sent = _fake_groq(monkeypatch, _call("get_forecast"), {"content": "**Uncertain.**"})
    assert assistant.ask(P, "How are they?", client=client)["answer"] == "Uncertain."
    assert [r["tool_choice"] for r in sent] == ["required", "auto"]
