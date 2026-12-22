"""Plain-English questions about one patient.

The language model never does arithmetic on the forecast. It can only call the two
read-only tools below, and any number in its answer that did not come from a tool
or the question causes the answer to be thrown away. Without a GROQ_API_KEY, or if
the call fails, a small rule-based reader answers the common questions instead.
"""

import json
import logging
import math
import os
import re

import httpx

from .predictor import LABELS, forecast, what_if
from .simulate import MODIFIABLE

log = logging.getLogger(__name__)
API = "https://api.groq.com/openai/v1/chat/completions"
LIMITS = {
    "daily_steps": (0, 20000), "sleep_hours": (0, 14), "sleep_quality": (1, 10), "pain": (0, 10),
}  # fmt: skip

SYSTEM = """You explain a patient's recovery forecast to a clinician.
Use the tools for every fact. Never estimate or calculate a number yourself.
For a hypothetical change, call run_what_if with absolute target values, not differences.
If a question adds to an earlier change ("and also"), pass the earlier target values again, unchanged.
Say how uncertain the forecast is. The effects are associations learned from synthetic data,
so do not promise an outcome, diagnose, or recommend treatment.
If asked for a care decision such as discharge, say only that the clinician must decide, and give the forecast.
Answer in at most 90 words of plain prose, with numbers written as digits and no Markdown.

Current values: """

TOOLS = [
    {"type": "function", "function": {
        "name": "get_forecast",
        "description": "Current recovery forecast, readings, main drivers, risk and lifestyle values.",
        "parameters": {"type": "object", "properties": {}},
    }},
    {"type": "function", "function": {
        "name": "run_what_if",
        "description": "Recovery forecast if lifestyle factors changed to new absolute values from today.",
        "parameters": {
            "type": "object",
            "properties": {
                f: {"type": "number", "minimum": lo, "maximum": hi} for f, (lo, hi) in LIMITS.items()
            },
        },
    }},
]  # fmt: skip


def _facts(patient):
    f = forecast(patient)
    return {
        "days_to_recovery": f["current"], "original_forecast": f["original"],
        "last_reading_day": f["today"], "status": f["status"], "readings": f["observations"][-10:],
        "complication_risk_percent": round(100 * f["risk"]["probability"]),
        "risk_band": f["risk"]["band"], "drivers": f["drivers"],
        "driver_effects": [
            f"{d['label']} {'lengthens' if d['days'] > 0 else 'shortens'} the forecast by {abs(d['days'])} days"
            for d in f["drivers"]
        ],
        "current_values": {m: getattr(patient, m) for m in MODIFIABLE},
        "note": "Ranges are 80% intervals. Recovered means a score of 90 out of 100.",
    }  # fmt: skip


def _simulate(patient, arguments):
    changes = {}
    for name, value in arguments.items():
        if value is None:
            continue
        if name not in LIMITS or isinstance(value, bool) or not isinstance(value, int | float):
            raise ValueError(f"{name} cannot be simulated.")
        lo, hi = LIMITS[name]
        if not lo <= value <= hi:
            raise ValueError(f"{LABELS[name]} must be between {lo} and {hi}.")
        changes[name] = float(value)
    if not changes:
        raise ValueError("Give at least one value to change.")
    result = what_if(patient, changes)
    del result["trajectory"]
    return result


def _numbers(text):
    return {round(abs(float(n.replace(",", ""))), 1) for n in re.findall(r"\d[\d,]*(?:\.\d+)?", text)}


def ungrounded_numbers(answer, sources):
    """Numbers in the answer that appear in no source, allowing whole-number versions."""
    known = set().union(*(_numbers(s) for s in sources))
    known |= {f(n) for n in known for f in (math.floor, round, math.ceil)}
    return _numbers(answer) - known


def _ask_groq(patient, question, history, client):
    system = SYSTEM + json.dumps({m: getattr(patient, m) for m in MODIFIABLE})
    model = os.getenv("GROQ_MODEL") or "openai/gpt-oss-120b"
    options = {"reasoning_effort": "low"} if "gpt-oss" in model else {}
    messages = [{"role": "system", "content": system}, *history, {"role": "user", "content": question}]
    sources, steps = [question, system, *(m["content"] for m in history)], []
    for _ in range(4):
        response = client.post(
            API,
            headers={"Authorization": f"Bearer {os.environ['GROQ_API_KEY']}"},
            json={
                "model": model,
                "messages": messages, "tools": TOOLS,
                # The first reply must use a tool, so no answer is given without looking.
                "tool_choice": "auto" if steps else "required", "temperature": 0.2, "max_completion_tokens": 800,
                **options,
            },
        )  # fmt: skip
        response.raise_for_status()
        message = response.json()["choices"][0]["message"]
        calls = message.get("tool_calls")
        if not calls:
            answer = (message.get("content") or "").replace("**", "").strip()
            invented = ungrounded_numbers(answer, sources)
            if not answer or not steps or invented:
                raise ValueError(f"answer rejected: tools used={len(steps)}, unsupported numbers={invented}")
            return answer, steps
        messages.append({"role": "assistant", "content": message.get("content") or "", "tool_calls": calls})
        for call in calls:
            name = call["function"]["name"]
            arguments = {}
            try:
                arguments = json.loads(call["function"].get("arguments") or "{}") or {}
                if name == "get_forecast":
                    result = _facts(patient)
                    del result["drivers"]  # worded in driver_effects, so signs cannot be misread
                elif name == "run_what_if":
                    result = _simulate(patient, arguments)
                else:
                    raise ValueError(f"There is no tool called {name}.")
                steps.append({"tool": name, "arguments": arguments})
            except (ValueError, AttributeError) as error:  # let the model correct itself
                result = {"error": str(error)}
            content = json.dumps(result)
            sources.append(content)
            messages.append({"role": "tool", "tool_call_id": call["id"], "name": name, "content": content})
    raise ValueError("no answer after 4 rounds")


# --- Rule-based fallback -----------------------------------------------------------

NUMBER = r"(\d[\d,]*(?:\.\d+)?)"
MORE, LESS = r"(?:more|extra|additional|longer)", r"(?:less|fewer|lower)"


def parse_changes(question, patient):
    """Read targets such as "6,000 steps", "an hour more sleep" or "pain down to 2"."""
    q = re.sub(r"\b(an?|one)(?= (?:\w+ )?hour)", "1", question.lower())
    found = {}

    def read(field, unit, near=""):
        for clause in re.split(r"\band\b|;|,(?!\d)", q):
            if not re.search(near or unit, clause):
                continue
            match = re.search(NUMBER + rf"\s*{MORE}?\s*{LESS}?\s*(?:{unit})", clause)
            if not match:
                continue
            value = float(match[1].replace(",", ""))
            if re.search(rf"\bto {re.escape(match[1])}", clause):
                pass
            elif re.search(rf"\b{MORE}\b", clause):
                value += getattr(patient, field)
            elif re.search(rf"\b{LESS}\b", clause):
                value = getattr(patient, field) - value
            found[field] = value

    read("daily_steps", "steps?")
    read("sleep_hours", "hours?|hrs?|h\\b", near="sle[ep]+|slept")
    pain = re.search(r"pain\D{0,30}?" + NUMBER, q)
    if pain:
        value = float(pain[1])
        found["pain"] = (
            patient.pain - value if re.search(rf"by {pain[1]}|{pain[1]} points? {LESS}", q) else value
        )
    quality = re.search(r"sleep quality\D{0,20}?" + NUMBER, q)
    if quality:
        found["sleep_quality"] = float(quality[1])
    return found


def _rule_based(patient, question):
    changes = parse_changes(question, patient)
    if changes:
        try:
            r = _simulate(patient, changes)
        except ValueError as error:
            return str(error), []
        listed = ", ".join(f"{LABELS[f].lower()} {v:,g}" for f, v in changes.items())
        saved = r["days_saved"]
        effect = (
            "makes almost no difference" if abs(saved) < 0.1
            else f"{'shortens' if saved > 0 else 'lengthens'} recovery by about {abs(saved):g} days"
        )  # fmt: skip
        answer = (
            f"With {listed} from day {r['today']}, the model {effect}: "
            f"{r['scenario']['days']:g} days instead of {r['baseline']['days']:g} "
            f"(80% range {r['scenario']['low']:g} to {r['scenario']['high']:g}). "
            "This is an association learned from synthetic data, not a promised effect."
        )
        return " ".join([answer, *r["warnings"]]), [{"tool": "run_what_if", "arguments": changes}]
    f = _facts(patient)
    now, first = f["days_to_recovery"], f["original_forecast"]
    slower = [d["label"].lower() for d in f["drivers"] if d["days"] > 0 and d["feature"] != "procedure"]
    status = {
        "no_data": "No readings have been recorded yet.",
        "on_track": f"The latest reading, on day {f['last_reading_day']}, is within the expected range.",
        "ahead": f"The latest reading, on day {f['last_reading_day']}, is better than expected.",
        "behind": f"The latest reading, on day {f['last_reading_day']}, is below the expected range.",
    }[f["status"]]
    answer = (
        f"Recovery is forecast at {now['days']:g} days, with an 80% range of {now['low']:g} to {now['high']:g}. "
        f"The original forecast was {first['days']:g} days. {status} "
        f"Estimated complication risk is {f['complication_risk_percent']}% ({f['risk_band']})."
    )
    if slower:
        answer += f" Main factors slowing recovery: {', '.join(slower[:3])}."
    return answer, [{"tool": "get_forecast", "arguments": {}}]


def ask(patient, question, history=(), client=None):
    if os.getenv("GROQ_API_KEY"):
        try:
            with client or httpx.Client(timeout=30) as http:
                answer, steps = _ask_groq(patient, question, list(history), http)
            return {"answer": answer, "steps": steps, "source": "llm"}
        except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as error:
            log.warning("Language model unavailable, using rules: %s", error)
    answer, steps = _rule_based(patient, question)
    return {"answer": answer, "steps": steps, "source": "rules"}
