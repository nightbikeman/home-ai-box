"""
laya_benchmark.py -- on-box sanity check for laya-service (see ansible/backend.yml
and ansible/templates/laya-service.service.j2) before wiring it into
voice_assistant.py's tool-forcing decision.

Not a systemd service, not part of the deployed pipeline -- a one-off,
manually-run check, in the same spirit as validate_orientation_model.py: this
box's own numbers are what matter, not laya-ai.com's own benchmark (measured
on a "CPU (4-core EPYC)" -- a materially newer/faster CPU than this box's
AMD FX-8120, which has no AVX2/FMA).

It has two jobs, and the first one matters more than it looks:

1. Print the RAW response from POST /v1/systemone. Laya's docs never publish
   the actual response JSON shape (only a vague "choice/score/noul answers
   plus an {input_tokens, output_tokens} usage block" description), so this
   script's parse_response() below is a best-effort guess across a few
   plausible key paths, not a confirmed implementation. Read the raw output
   this script prints and fix parse_response() to match reality before
   trusting anything else it reports.
2. Once parsing is confirmed to work, measure real on-box latency and
   classification accuracy against a small hand-labeled test set, including
   weather phrasings the *current* voice_assistant.py regex
   (FORCE_TOOL_PATTERNS) already misses -- that gap is the actual reason to
   add Laya, so it's called out separately rather than averaged into the
   overall score.

Run with (needs `requests`, already a voice_assistant.py dependency):

    python3 laya_benchmark.py [--host HOST] [--port 8097] [--repeats 3]
                               [--timeout 10] [--max-p95-ms 800]

The criteria payload below is a hand-kept copy of voice_assistant.py's TOOLS
list plus a "none" option -- the two can't share an import (this script runs
from wherever steve is checking the box from; voice_assistant.py runs on the
Pi), so keep them in sync by hand if either changes.
"""

import argparse
import statistics
import time

import requests

CRITERIA = {
    "web_search": "Search the web for current, up-to-date information",
    "get_weather": (
        "Get the current weather and today's forecast for a location. "
        "If the user doesn't specify a location, omit it -- it defaults "
        "to our home location."
    ),
    "none": "No tool is needed -- a general-knowledge or conversational question answerable directly.",
}

# (utterance, expected_label, category) -- category groups the summary output.
TEST_CASES = [
    # Clear web_search
    ("who is the current US president", "web_search", "web_search"),
    ("what's the latest news on the election", "web_search", "web_search"),
    ("what year is it right now", "web_search", "web_search"),
    ("who is the UK's prime minister", "web_search", "web_search"),
    # get_weather -- phrasings the CURRENT regex already catches
    ("what's the weather like today", "get_weather", "weather_regex_catches"),
    ("what's the forecast for tomorrow", "get_weather", "weather_regex_catches"),
    ("is it sunny outside", "get_weather", "weather_regex_catches"),
    # get_weather -- phrasings the CURRENT regex MISSES (the actual point of adding Laya)
    ("will it rain tomorrow", "get_weather", "weather_regex_misses"),
    ("is it going to be sunny this weekend", "get_weather", "weather_regex_misses"),
    ("should I bring an umbrella", "get_weather", "weather_regex_misses"),
    ("do I need a coat today", "get_weather", "weather_regex_misses"),
    # Clear no-tool-needed
    ("what's 2 plus 2", "none", "none"),
    ("tell me a joke", "none", "none"),
    ("what's your name", "none", "none"),
    ("can you set a timer for five minutes", "none", "none"),
]


def build_payload(text):
    return {
        "state": {"body": text},
        "questions": {
            "tool_choice": {
                "type": "choice",
                "instructions": "which tool (if any) is needed to answer this?",
                "criteria": CRITERIA,
            }
        },
    }


def parse_response(resp_json):
    """Best-effort extraction of the chosen label from an unconfirmed
    response shape. Tries a few plausible key paths in order; raises
    ValueError if none match so callers can tell "parsed but wrong" apart
    from "couldn't even find a label"."""
    candidates = [
        lambda r: r["questions"]["tool_choice"]["answer"],
        lambda r: r["answers"]["tool_choice"]["choice"],
        lambda r: r["answers"]["tool_choice"],
        lambda r: r["tool_choice"]["answer"],
        lambda r: r["tool_choice"],
        lambda r: r["choice"],
    ]
    for get in candidates:
        try:
            value = get(resp_json)
        except (KeyError, TypeError):
            continue
        if isinstance(value, str):
            return value
        if isinstance(value, dict) and isinstance(value.get("label"), str):
            return value["label"]
    raise ValueError("could not auto-parse a label from the response -- update parse_response()")


def probe(session, url, timeout):
    print("=== RAW /v1/systemone RESPONSE -- confirm shape before trusting anything below ===")
    resp = session.post(url, json=build_payload("what's the weather like today"), timeout=timeout)
    resp.raise_for_status()
    body = resp.json()
    print(body)
    print()
    try:
        label = parse_response(body)
        print(f"parse_response() extracted: {label!r}\n")
    except ValueError as e:
        print(f"parse_response() FAILED: {e}")
        print("Fix parse_response() to match the shape printed above before trusting the results below.\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="192.168.1.109")
    parser.add_argument("--port", type=int, default=8097)
    parser.add_argument("--repeats", type=int, default=3, help="requests per utterance, for latency variance")
    parser.add_argument("--timeout", type=float, default=10.0, help="per-request timeout, seconds")
    parser.add_argument(
        "--max-p95-ms",
        type=float,
        default=800.0,
        help="guessed default -- adjust once you've seen this box's real numbers",
    )
    args = parser.parse_args()

    url = f"http://{args.host}:{args.port}/v1/systemone"
    session = requests.Session()

    probe(session, url, args.timeout)

    latencies_ms = []
    correct = 0
    parse_failures = 0
    category_totals = {}
    category_correct = {}

    print(f"{'utterance':<45} {'expected':<12} {'got':<12} {'ms':>7}  result")
    for utterance, expected, category in TEST_CASES:
        category_totals[category] = category_totals.get(category, 0) + 1
        best_of_repeats = None
        for _ in range(args.repeats):
            start = time.monotonic()
            resp = session.post(url, json=build_payload(utterance), timeout=args.timeout)
            elapsed_ms = (time.monotonic() - start) * 1000
            resp.raise_for_status()
            latencies_ms.append(elapsed_ms)
            if best_of_repeats is None:
                try:
                    best_of_repeats = parse_response(resp.json())
                except ValueError:
                    best_of_repeats = None
                    parse_failures += 1

        got = best_of_repeats
        is_correct = got == expected
        if is_correct:
            correct += 1
            category_correct[category] = category_correct.get(category, 0) + 1
        mark = "PASS" if is_correct else "FAIL"
        print(f"{utterance:<45} {expected:<12} {str(got):<12} {elapsed_ms:>7.0f}  {mark}")

    total = len(TEST_CASES)
    avg_ms = statistics.mean(latencies_ms)
    p95_ms = statistics.quantiles(latencies_ms, n=20)[18] if len(latencies_ms) >= 20 else max(latencies_ms)

    print("\n=== Laya on-box validation summary ===")
    print(f"Total utterances: {total}   Correct: {correct}/{total} ({correct / total:.1%})")
    miss_total = category_totals.get("weather_regex_misses", 0)
    miss_correct = category_correct.get("weather_regex_misses", 0)
    if miss_total:
        print(
            f"Weather utterances the OLD regex misses -- Laya accuracy: "
            f"{miss_correct}/{miss_total} ({miss_correct / miss_total:.1%})"
        )
    print(
        f"Latency: avg {avg_ms:.0f}ms, p95 {p95_ms:.0f}ms  "
        f"(laya-ai.com's own docs claim 193-580ms on a 4-core EPYC -- NOT this box's FX-8120)"
    )

    if parse_failures:
        print(
            f"\nVerdict: INCONCLUSIVE -- parse_response() failed on {parse_failures} response(s). "
            "Fix it to match the raw shape printed above, then re-run."
        )
    elif p95_ms > args.max_p95_ms:
        print(f"\nVerdict: FAIL -- p95 latency {p95_ms:.0f}ms exceeds --max-p95-ms {args.max_p95_ms:.0f}ms.")
    elif correct < total:
        print(f"\nVerdict: FAIL -- {total - correct} misclassification(s), see FAIL rows above.")
    else:
        print("\nVerdict: PASS -- safe to wire into voice_assistant.py (see CLAUDE.md's Tool calling section).")


if __name__ == "__main__":
    main()
