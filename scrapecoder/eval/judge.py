"""
LLM-as-judge evaluation: compare ScrapeCoder outputs vs a Claude baseline on test pairs.
Requires ANTHROPIC_API_KEY in environment.

Usage:
    python eval/judge.py \
        --scrapecoder-outputs eval/results/scrapecoder_outputs.jsonl \
        --baseline claude-sonnet-4-6
"""

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))
from dotenv import load_dotenv
load_dotenv(Path(__file__).parents[2] / ".env")
from scrapecoder.logging_config import get_logger

log = get_logger("judge", log_to_file=True, subdir="eval")

RESULTS_DIR = Path(__file__).parent / "results"
TEST_PATH = Path(__file__).parents[1] / "data" / "processed" / "test.jsonl"

ANTHROPIC_API_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_VERSION = "2023-06-01"
JUDGE_MODEL = "claude-sonnet-4-6"

JUDGE_PROMPT = """You are evaluating two Python web scraping code outputs for the same task.

Task:
{instruction}

Input context:
{input}

--- Output A ---
{output_a}

--- Output B ---
{output_b}

Rate each output on these criteria (1-5 each):
1. Correctness: Does the code correctly solve the stated task?
2. Completeness: Are all required fields extracted? Are imports included?
3. Code quality: Is the code idiomatic, readable, and properly structured?
4. Selector specificity: Are CSS/XPath selectors precise (not overly broad)?

Respond with valid JSON only:
{{
  "a_correctness": <1-5>,
  "a_completeness": <1-5>,
  "a_quality": <1-5>,
  "a_selector": <1-5>,
  "b_correctness": <1-5>,
  "b_completeness": <1-5>,
  "b_quality": <1-5>,
  "b_selector": <1-5>,
  "winner": "A" | "B" | "tie",
  "reasoning": "<one sentence>"
}}"""


def _call_claude(prompt: str, model: str, api_key: str, max_tokens: int = 1024, max_retries: int = 3) -> str:
    payload = json.dumps({
        "model": model,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}],
    }).encode()

    req = urllib.request.Request(
        ANTHROPIC_API_URL,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "x-api-key": api_key,
            "anthropic-version": ANTHROPIC_VERSION,
        },
    )

    for attempt in range(max_retries):
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read())
                content = data.get("content")
                if not content or content[0].get("type") != "text":
                    raise ValueError(f"Unexpected Anthropic response: {list(data.keys())}")
                return content[0]["text"]
        except urllib.error.HTTPError as e:
            if e.code in (429, 529) and attempt < max_retries - 1:
                wait = 2 ** attempt
                log.warning("Rate limited (HTTP %d) attempt %d/%d. Retrying in %ds...", e.code, attempt + 1, max_retries, wait)
                time.sleep(wait)
            else:
                body = e.read().decode("utf-8", errors="replace")
                log.error("HTTP %d after %d attempts: %s", e.code, attempt + 1, body)
                raise
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt < max_retries - 1:
                wait = 2 ** attempt
                log.warning("Network error attempt %d/%d (%s). Retrying in %ds...", attempt + 1, max_retries, e, wait)
                time.sleep(wait)
            else:
                log.error("Network error after %d attempts: %s", max_retries, e)
                raise

    raise RuntimeError(f"Claude call failed after {max_retries} retries")


def generate_baseline(pair: dict, model: str, api_key: str) -> str:
    prompt = pair["instruction"]
    if pair.get("input", "").strip():
        prompt += f"\n\n{pair['input']}"
    log.debug("Generating baseline for pair %s using %s", pair["id"], model)
    return _call_claude(prompt, model, api_key, max_tokens=512)


def run_judge(scrapecoder_path: str, baseline_model: str):
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        log.error("ANTHROPIC_API_KEY not set in environment")
        raise SystemExit(
            "ERROR: ANTHROPIC_API_KEY not set in environment.\n"
            "Add it to your .env file: ANTHROPIC_API_KEY=sk-ant-..."
        )
    log.info("ANTHROPIC_API_KEY detected (starts with: %s...)", api_key[:10])

    if not TEST_PATH.exists():
        log.error("Test set not found: %s", TEST_PATH)
        raise SystemExit(
            f"ERROR: Test set not found at {TEST_PATH}.\n"
            "Run `python data/processors/quality_filter.py --finalize` first."
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    sc_outputs: dict[str, str] = {}
    with open(scrapecoder_path) as f:
        for line in f:
            obj = json.loads(line)
            sc_outputs[obj["id"]] = obj.get("generated_output", obj.get("output", ""))
    log.info("Loaded %d ScrapeCoder outputs from %s", len(sc_outputs), scrapecoder_path)

    test_pairs = []
    with open(TEST_PATH) as f:
        for line in f:
            obj = json.loads(line)
            if obj["id"] in sc_outputs:
                test_pairs.append(obj)
    log.info("Matched %d test pairs with ScrapeCoder outputs (of %d total)", len(test_pairs), len(sc_outputs))

    results = []
    sc_wins = baseline_wins = ties = skipped = 0

    out_path = RESULTS_DIR / f"judge_vs_{baseline_model.replace('/', '_')}.jsonl"
    with open(out_path, "w") as out_file:
        for i, pair in enumerate(test_pairs):
            pid = pair["id"]
            log.info("Processing pair %d/%d: %s", i + 1, len(test_pairs), pid)

            sc_output = sc_outputs[pid]

            log.debug("Generating baseline for pair %s", pid)
            try:
                baseline_output = generate_baseline(pair, baseline_model, api_key)
            except Exception as e:
                log.error("Baseline generation failed for %s: %s — skipping", pid, e)
                skipped += 1
                continue
            time.sleep(0.5)

            prompt = JUDGE_PROMPT.format(
                instruction=pair["instruction"],
                input=pair.get("input", ""),
                output_a=sc_output,
                output_b=baseline_output,
            )

            log.debug("Calling judge for pair %s", pid)
            try:
                raw = _call_claude(prompt, JUDGE_MODEL, api_key, max_tokens=1024)
            except Exception as e:
                log.error("Judge call failed for %s: %s — skipping", pid, e)
                skipped += 1
                continue
            time.sleep(0.5)

            try:
                verdict = json.loads(raw)
            except json.JSONDecodeError:
                log.warning("JSON parse failed for verdict on pair %s — attempting extraction", pid)
                import re
                match = re.search(r'\{.*\}', raw, re.DOTALL)
                if match:
                    try:
                        verdict = json.loads(match.group())
                    except json.JSONDecodeError:
                        skipped += 1
                        continue
                else:
                    skipped += 1
                    continue

            verdict["id"] = pid
            winner = verdict.get("winner", "tie")
            if winner == "A":
                sc_wins += 1
            elif winner == "B":
                baseline_wins += 1
            else:
                ties += 1

            results.append(verdict)
            out_file.write(json.dumps(verdict) + "\n")
            out_file.flush()

    n = len(results)
    if n == 0:
        log.error("No results collected — check API key and test set.")
        return

    log.info("=== Judge Results vs %s ===", baseline_model)
    log.info("Evaluated:         %d pairs (%d skipped)", n, skipped)
    log.info("ScrapeCoder wins:  %d/%d (%.1f%%)", sc_wins, n, sc_wins / n * 100)
    log.info("Baseline wins:     %d/%d (%.1f%%)", baseline_wins, n, baseline_wins / n * 100)
    log.info("Ties:              %d/%d (%.1f%%)", ties, n, ties / n * 100)
    log.info("Results saved to:  %s", out_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scrapecoder-outputs", required=True)
    parser.add_argument("--baseline", default="claude-sonnet-4-6")
    args = parser.parse_args()
    run_judge(args.scrapecoder_outputs, args.baseline)
