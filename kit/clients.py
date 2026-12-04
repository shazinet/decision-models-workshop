"""Decision-model calls (AGENT-BRIEF.md section 5): retries, credit failures, token and cost counting.

Standard library only. Importing this file makes no API call.
"""
import json
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PRICE_PER_M_INPUT = 0.042  # USD per 1M input tokens; output is free
MAX_RETRIES = 4
BACKOFF = [1, 2, 4, 8]
CREDIT_WORDS = ("insufficient_quota", "credit_balance_exhausted", "insufficient credit",
                "insufficient_credit", "insufficient balance", "insufficient funds")

# In order of preference: the first one with a key in .env is used.
ROUTES = [
    {"name": "typesafe", "key": "TYPESAFE_API_KEY", "model": "jev-1.14.0",
     "url": "https://api.typesafe.ai/v1/systemone"},
    {"name": "openrouter", "key": "OPENROUTER_API_KEY", "model": "typesafe/jev-1.14",
     "url": "https://openrouter.ai/api/alpha/decisions"},
    {"name": "aimlapi", "key": "AIMLAPI_API_KEY", "model": "typesafe/jev-1.14",
     "url": "https://api.aimlapi.com/v1/decisions"},
]


class StopRun(Exception):
    """An error that would hit every row (bad key, no credit, wrong request). Never retried.

    When raised by decide_many, `partial` holds the rows that were already answered.
    """
    partial = None


class RowFailed(Exception):
    """One row failed after all retries."""


def load_env():
    env = {}
    path = ROOT / ".env"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                name, value = line.split("=", 1)
                env[name.strip()] = value.strip().strip("\"'")
    return env


def get_route(name=None):
    """Return (route, key). Without a name, the first route that has a key."""
    env = load_env()
    for route in ROUTES:
        if (name is None or route["name"] == name) and env.get(route["key"]):
            return route, env[route["key"]]
    raise StopRun("No Jev key found in .env" + (f" for the route {name}" if name else ""))


def load_intents():
    """{label: description} from data/intents.md, in file order."""
    text = (ROOT / "data" / "intents.md").read_text(encoding="utf-8")
    return dict(re.findall(r"^\| `([a-z_]+)` \| (.+?) \|\s*$", text, re.M))


def _retry_wait(headers, attempt):
    try:
        return min(max(float(headers.get("retry-after")), 0), 60)
    except (TypeError, ValueError, AttributeError):
        return BACKOFF[attempt]


def _post(url, key, body):
    """POST with retries. Returns the parsed response."""
    data = json.dumps(body).encode("utf-8")
    for attempt in range(MAX_RETRIES + 1):
        request = urllib.request.Request(url, data=data, method="POST", headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "User-Agent": "decision-kit/1.0",
        })
        headers = None
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            text = error.read().decode("utf-8", "replace").replace(key, "[key hidden]")
            code, headers = error.code, error.headers
            if code == 402 or (code < 500 and any(w in text.lower() for w in CREDIT_WORDS)):
                raise StopRun(f"HTTP {code}: no credit left, top up. {text[:500]}") from None
            if code in (401, 403):
                raise StopRun(f"HTTP {code}: the key was refused. {text[:500]}") from None
            if code != 429 and code < 500:
                try:
                    text = json.dumps(json.loads(text)["detail"])
                except (ValueError, KeyError, TypeError):
                    pass
                raise StopRun(f"HTTP {code}: the request is wrong. {text[:1000]}") from None
            problem = f"HTTP {code}: {text[:300]}"
        except (OSError, ValueError) as error:  # network problem, timeout, unreadable reply
            problem = f"{type(error).__name__}: {error}".replace(key, "[key hidden]")
        if attempt < MAX_RETRIES:
            time.sleep(_retry_wait(headers, attempt))
    raise RowFailed(f"gave up after {MAX_RETRIES} retries. {problem}")


def decide(text, options, instructions, state_template, model=None, route_name=None):
    """Ask Jev one question about one message.

    Returns pred, confidence, probabilities, tokens_in, tokens_out, cost_usd, error
    (error is None when the answer is usable).
    """
    route, key = get_route(route_name)
    response = _post(route["url"], key, {
        "model": model or route["model"],
        "state": state_template.replace("{text}", text),
        "questions": {"intent": {"type": "choice", "instructions": instructions,
                                 "criteria": options}},
    })
    usage = response.get("usage") or {}
    tokens_in = usage.get("input_tokens") or 0
    cost = usage.get("cost")
    result = {"pred": None, "confidence": 0.0, "probabilities": {},
              "tokens_in": tokens_in, "tokens_out": usage.get("output_tokens") or 0,
              "cost_usd": cost if cost is not None else tokens_in * PRICE_PER_M_INPUT / 1e6,
              "model": response.get("model"), "error": None}
    answer = (response.get("answers") or {}).get("intent") or {}
    if answer.get("type") == "refusal":
        result["error"] = "refusal"
    elif answer.get("choice") not in options:
        result["error"] = f"unexpected answer: {json.dumps(answer)[:200]}"
    else:
        result.update(pred=answer["choice"], confidence=answer.get("confidence") or 0.0,
                      probabilities=answer.get("probabilities") or {})
    return result


def decide_many(rows, options, instructions, state_template, model=None, route_name=None,
                workers=8):
    """Run decide() on [{id, text}, ...] in parallel. Returns results in row order, each with its id.

    A row may carry its own state_template (used for versions that show train examples).
    """
    stop = threading.Event()
    stopped = []

    def one(row):
        if stop.is_set():
            return None
        try:
            result = decide(row["text"], options, instructions, row.get("state_template", state_template),
                            model, route_name)
        except RowFailed as error:
            result = {"pred": None, "confidence": 0.0, "probabilities": {}, "tokens_in": 0,
                      "tokens_out": 0, "cost_usd": 0.0, "model": None, "error": str(error)}
        except StopRun as error:
            stopped.append(error)
            stop.set()
            return None
        return {"id": row["id"], **result}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(one, rows))
    if stopped:
        stopped[0].partial = [r for r in results if r]
        raise stopped[0]
    return results
