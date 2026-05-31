"""
Collect scraping-related Q&A pairs from Stack Overflow via the Stack Exchange API v2.3.
Output: data/raw/stackoverflow_raw.jsonl
Each line: {question_id, title, body, tags, score, accepted_answer_id, answer_body, answer_score}
"""

import json
import os
import re
import sys
import time
from pathlib import Path

import requests
from dotenv import find_dotenv, load_dotenv
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parents[2]))
from scrapecoder.logging_config import get_logger

load_dotenv(find_dotenv(usecwd=False))

log = get_logger("stackoverflow_collector", log_to_file=True, subdir="collectors")


def _require_env(key: str) -> str:
    value = os.environ.get(key)
    if not value:
        raise SystemExit(
            f"ERROR: '{key}' not found in environment.\n"
            f"Create a .env file in the project root with:\n  {key}=your_key_here"
        )
    return value


API_KEY = _require_env("stackapp_api_key")
BASE_URL = "https://api.stackexchange.com/2.3"
OUT_PATH = Path(__file__).parents[2] / "data" / "raw" / "stackoverflow_raw.jsonl"

TAGS = [
    "scrapy",
    "beautifulsoup4",
    "web-scraping",
    "playwright-python",
    "xpath",
    "css-selectors",
]

# Tags that guarantee a question is Python-related
PYTHON_TAGS = frozenset({
    "python", "python-3.x", "python-2.7", "python-3",
    "scrapy", "beautifulsoup4", "playwright-python",
    "xpath", "css-selectors",  # selector questions: XPath/CSS expressions are valid training data
})

# Python code signals — accept if any of these appear in the answer body
PYTHON_CODE = re.compile(
    r"import \w|from \w+ import|def \w+\(|BeautifulSoup|scrapy|requests\.|"
    r"response\.|find_all\(|\.xpath\(|\.css\(|driver\.|WebDriver|playwright|"
    r"lxml|urllib|httpx|pyppeteer|mechanize|bs4|Selector\(",
    re.IGNORECASE,
)

CODE_BLOCK = re.compile(r"```python|<code>", re.IGNORECASE)


def _get(endpoint: str, params: dict, max_retries: int = 4) -> dict:
    params.update({"key": API_KEY, "site": "stackoverflow"})
    for attempt in range(max_retries):
        try:
            resp = requests.get(f"{BASE_URL}{endpoint}", params=params, timeout=30)

            # Respect backoff_seconds even on a 200 response (API embeds it in body)
            try:
                body = resp.json()
                backoff = body.get("backoff_seconds", 0)
                if backoff:
                    log.warning("API backoff in response body: sleeping %ds", backoff + 1)
                    time.sleep(backoff + 1)
            except Exception:
                body = None

            if resp.status_code == 429:
                wait = 2 ** attempt * 5  # 5s, 10s, 20s, 40s
                log.warning("429 Too Many Requests on %s (attempt %d/%d). Sleeping %ds...",
                            endpoint, attempt + 1, max_retries, wait)
                time.sleep(wait)
                continue  # retry

            resp.raise_for_status()
            return body if body is not None else resp.json()

        except requests.HTTPError as e:
            se_msg = (body or {}).get("error_message", "")
            if se_msg:
                log.error("HTTP error on %s: %s — SE says: %s", endpoint, e, se_msg)
            else:
                log.error("HTTP error on %s: %s", endpoint, e)
            raise
        except requests.RequestException as e:
            if attempt < max_retries - 1:
                wait = 2 ** attempt
                log.warning("Network error on %s (attempt %d/%d): %s. Retrying in %ds...",
                            endpoint, attempt + 1, max_retries, e, wait)
                time.sleep(wait)
            else:
                log.error("Network error on %s after %d attempts: %s", endpoint, max_retries, e)
                raise

    raise RuntimeError(f"_get({endpoint}) failed after {max_retries} retries")


def _questions_cache_path(tag: str) -> Path:
    cache_dir = OUT_PATH.parent / ".questions_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / f"{tag}.jsonl"


def fetch_questions(tag: str) -> list[dict]:
    """Fetch questions for a tag, using a disk cache to avoid re-hitting the API on resume."""
    cache_path = _questions_cache_path(tag)

    if cache_path.exists():
        questions = []
        with open(cache_path) as f:
            for line in f:
                try:
                    questions.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
        if questions:
            log.info("Loaded %d questions for tag '%s' from cache (no API calls)", len(questions), tag)
            return questions
        # Cache exists but is empty (fetch was interrupted before any pages were saved)
        log.warning("Cache for '%s' is empty — deleting and re-fetching from API", tag)
        cache_path.unlink()

    # Cache miss — fetch from API and save to cache
    questions = []
    page = 1
    log.info("Fetching questions for tag: %s (will cache to %s)", tag, cache_path)
    pbar = tqdm(desc=f"SO [{tag}]", unit="page")

    while True:
        data = _get(
            "/questions",
            {
                "tagged": tag,
                "filter": "withbody",
                "has_accepted_answer": "true",
                "sort": "votes",
                "order": "desc",
                "pagesize": 100,
                "page": page,
            },
        )
        quota = data.get("quota_remaining", 9999)

        if quota < 100:
            log.warning("Quota low (%d remaining) — stopping collection for tag: %s", quota, tag)
            break

        if page % 10 == 0:
            log.info("Tag: %s | Page: %d | Quota remaining: %d | Collected: %d", tag, page, quota, len(questions))

        for q in data.get("items", []):
            if q.get("score", 0) >= 1:
                questions.append(q)
                log.debug("Question accepted: id=%d score=%d tag=%s", q["question_id"], q.get("score", 0), tag)

        pbar.update(1)
        pbar.set_postfix({"total": len(questions), "quota": quota})

        backoff = data.get("backoff_seconds", 0)
        if backoff:
            log.warning("API backoff requested: sleeping %ds", backoff + 1)
            time.sleep(backoff + 1)
        else:
            time.sleep(0.5)  # conservative: 2 req/s for bulk page fetching

        if not data.get("has_more", False):
            break
        page += 1

    pbar.close()
    log.info("Tag %s complete: %d questions fetched across %d pages", tag, len(questions), page)

    if questions:
        with open(cache_path, "w") as f:
            for q in questions:
                f.write(json.dumps(q) + "\n")
        log.info("Question cache saved: %s (%d questions)", cache_path, len(questions))
    else:
        log.warning(
            "Tag %s: 0 questions fetched (quota issue or API returned no results). "
            "Cache NOT saved — will retry from scratch on next run.", tag
        )

    return questions


ANSWER_BATCH_SIZE = 30  # 30 = SE API default pagesize; safer than 100 for vectorized endpoint


def fetch_answers_batch(answer_ids: list[int]) -> tuple[dict[int, dict], bool]:
    """
    Fetch up to 100 answers in a single API call using /answers/{ids}.
    Returns (answer_map, success):
      - answer_map: {answer_id: answer_dict} for answers that exist
      - success: True if the API call succeeded (False = transient failure, retry next run)
    Deleted/404 answers are simply absent from the map — not an error.
    """
    ids_str = ";".join(str(aid) for aid in answer_ids)
    try:
        data = _get(
            f"/answers/{ids_str}",
            {"filter": "withbody"},
        )
        answer_map = {item["answer_id"]: item for item in data.get("items", [])}
        missing = len(answer_ids) - len(answer_map)
        if missing:
            log.debug("Batch: %d/%d answers found (%d deleted/missing)", len(answer_map), len(answer_ids), missing)
        return answer_map, True
    except Exception as e:
        log.warning("Batch answer fetch failed (%d answers): %s — will retry next run", len(answer_ids), e)
        return {}, False


def is_usable(question: dict, answer: dict) -> tuple[bool, str]:
    """Returns (usable, reason_if_rejected)."""
    answer_body = answer.get("body_markdown") or answer.get("body", "")
    if not CODE_BLOCK.search(answer_body):
        return False, "no_code_block"
    # Accept if the question has a Python-specific tag, OR the answer contains Python code.
    # This rejects Java/PHP/C# XPath answers while keeping all Python scraping answers.
    question_tags = set(question.get("tags", []))
    if not (question_tags & PYTHON_TAGS) and not PYTHON_CODE.search(answer_body):
        return False, "not_python"
    return True, ""


def collect():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    seen_ids: set[int] = set()

    if OUT_PATH.exists():
        corrupted = 0
        with open(OUT_PATH) as f:
            for lineno, line in enumerate(f, 1):
                try:
                    obj = json.loads(line)
                    seen_ids.add(obj["question_id"])
                except (json.JSONDecodeError, KeyError):
                    log.warning("Corrupted line %d in existing output — skipping", lineno)
                    corrupted += 1
        log.info("Resuming — %d already collected (%d corrupted lines skipped)", len(seen_ids), corrupted)

    total_written = 0
    total_skipped_no_code = 0
    total_skipped_not_python = 0
    total_skipped_missing = 0

    with open(OUT_PATH, "a", buffering=1) as out:  # line-buffered: auto-flush on every newline
        for tag in TAGS:
            questions = fetch_questions(tag)
            question_map = {q["question_id"]: q for q in questions}

            answer_ids = []
            for q in questions:
                if q["question_id"] in seen_ids:
                    continue
                aid = q.get("accepted_answer_id")
                if aid is None:
                    # API returns has_accepted_answer=true but field can still be absent
                    # (e.g. answer was unaccepted between index time and fetch time)
                    log.debug("Question %d has no accepted_answer_id — skipped", q["question_id"])
                    total_skipped_missing += 1
                    continue
                answer_ids.append((q["question_id"], aid))

            n_batches = (len(answer_ids) + ANSWER_BATCH_SIZE - 1) // ANSWER_BATCH_SIZE
            log.info("Tag %s: %d new answers to fetch in %d batches", tag, len(answer_ids), n_batches)
            tag_written = 0

            for batch_start in tqdm(range(0, len(answer_ids), ANSWER_BATCH_SIZE),
                                    desc=f"Batches [{tag}]", total=n_batches):
                batch = answer_ids[batch_start : batch_start + ANSWER_BATCH_SIZE]
                aids_in_batch = [aid for _, aid in batch]

                answer_map, batch_ok = fetch_answers_batch(aids_in_batch)

                for qid, aid in batch:
                    answer = answer_map.get(aid)

                    if batch_ok:
                        # Batch succeeded: answers absent from map are deleted — mark as done
                        seen_ids.add(qid)
                    # If batch failed (transient error), don't mark seen — will retry next run

                    if answer is None:
                        total_skipped_missing += 1
                        continue

                    # Verify the answer actually belongs to this question
                    answer_qid = answer.get("question_id")
                    if answer_qid is not None and answer_qid != qid:
                        log.warning(
                            "Answer %d belongs to question %d, not %d — mismatched pair skipped",
                            aid, answer_qid, qid,
                        )
                        total_skipped_missing += 1
                        continue

                    question = question_map.get(qid)
                    if question is None:
                        log.debug("Question %d not in question_map — skipped", qid)
                        total_skipped_missing += 1
                        continue

                    usable, reason = is_usable(question, answer)
                    if not usable:
                        log.debug("Question %d rejected: %s", qid, reason)
                        if reason == "no_code_block":
                            total_skipped_no_code += 1
                        else:
                            total_skipped_not_python += 1
                        continue

                    record = {
                        "question_id": qid,
                        "title": question.get("title", ""),
                        "body": question.get("body_markdown") or question.get("body", ""),
                        "tags": question.get("tags", []),
                        "score": question.get("score", 0),
                        "accepted_answer_id": aid,
                        "answer_body": answer.get("body_markdown") or answer.get("body", ""),
                        "answer_score": answer.get("score", 0),
                        "source": "stackoverflow",
                    }
                    out.write(json.dumps(record) + "\n")
                    out.flush()
                    tag_written += 1
                    total_written += 1

                time.sleep(1.0)  # 1 batch per second — well within API limits

            log.info("Tag %s: wrote %d pairs", tag, tag_written)

    log.info(
        "Collection complete. Written: %d | Skipped (no code): %d | Skipped (not Python): %d | Skipped (missing): %d",
        total_written, total_skipped_no_code, total_skipped_not_python, total_skipped_missing,
    )
    log.info("Output: %s", OUT_PATH)


if __name__ == "__main__":
    collect()
