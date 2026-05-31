"""
Score and filter raw collected pairs, then (with --finalize) split into train/val/test.

Usage:
    python quality_filter.py              # filter raw → filtered_pairs.jsonl
    python quality_filter.py --finalize   # split filtered → train/val/test JSONL
    python quality_filter.py --finalize --skip-review  # skip manual review requirement
"""

import argparse
import html as _html
import json
import os
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[2]))
from scrapecoder.logging_config import get_logger

log = get_logger("quality_filter")

def clean_html_to_text(raw: str) -> str:
    """Convert Stack Overflow HTML body to clean text with markdown code fences.

    SO bodies are HTML. This strips formatting tags while preserving:
    - <pre><code> blocks → ``` fences (so code is still readable/learnable)
    - <code> inline spans → `backticks`
    - HTML examples inside code blocks (e.g. <div class="product">) are preserved
    """
    # Multi-line code blocks: <pre><code>...</code></pre> → ``` fences
    raw = re.sub(r"<pre[^>]*>\s*<code[^>]*>", "\n```\n", raw, flags=re.IGNORECASE)
    raw = re.sub(r"</code>\s*</pre>", "\n```\n", raw, flags=re.IGNORECASE)
    # Inline code: <code>...</code> → `backtick`
    raw = re.sub(r"<code[^>]*>(.*?)</code>", r"`\1`", raw, flags=re.DOTALL | re.IGNORECASE)
    # Strip all remaining HTML tags
    raw = re.sub(r"<[^>]+>", "", raw)
    # Decode HTML entities (&amp; → &, &lt; → <, &gt; → >, &quot; → ", etc.)
    raw = _html.unescape(raw)
    # Collapse 3+ consecutive blank lines into 2
    raw = re.sub(r"\n{3,}", "\n\n", raw)
    return raw.strip()


# Python language filters — used to discard Java/PHP/C# records from the raw file
_PYTHON_TAGS = frozenset({
    "python", "python-3.x", "python-2.7", "python-3",
    "scrapy", "beautifulsoup4", "playwright-python",
})
_PYTHON_CODE = re.compile(
    r"import \w|from \w+ import|def \w+\(|BeautifulSoup|scrapy|requests\.|"
    r"response\.|find_all\(|\.xpath\(|\.css\(|driver\.|WebDriver|playwright|"
    r"lxml|urllib|httpx|pyppeteer|mechanize|bs4|Selector\(",
    re.IGNORECASE,
)

RAW_DIR = Path(__file__).parents[2] / "data" / "raw"
PROCESSED_DIR = Path(__file__).parents[2] / "data" / "processed"

SO_RAW = RAW_DIR / "stackoverflow_raw.jsonl"
GH_RAW = RAW_DIR / "github_raw.jsonl"
FILTERED = PROCESSED_DIR / "filtered_pairs.jsonl"
REVIEWED = PROCESSED_DIR / "reviewed_pairs.jsonl"

HTML_PATTERN = re.compile(r"<[a-zA-Z][^>]*>|<\/[a-zA-Z]+>")
STRUCTURED_EXTRACTION = re.compile(r"\byield\b|\{['\"][^'\"]+['\"]:\s*response\.")
MULTIPLE_SELECTORS = re.compile(
    r"(response\.css.*response\.xpath|response\.xpath.*response\.css|"
    r"find\(.*select\(|select\(.*find\()",
    re.DOTALL,
)
GENERIC_CONTENT = re.compile(
    r"\b(example\.com|foo\.com|bar\.com|test\.com|lorem|ipsum|placeholder|dummy)\b",
    re.IGNORECASE,
)
NAMED_FIELDS = re.compile(r"['\"][a-zA-Z_][a-zA-Z0-9_]*['\"]:")


def score_pair(inp: str, out: str, community_score: int = 0) -> tuple[int, list[str]]:
    """Returns (score, list_of_rules_applied)."""
    score = 0
    rules: list[str] = []

    if HTML_PATTERN.search(inp):
        score += 2
        rules.append("+2 html_in_input")
    if STRUCTURED_EXTRACTION.search(out) or (
        re.search(r"\byield\b", out) and re.search(r"\{", out)
    ):
        score += 2
        rules.append("+2 structured_extraction")
    if community_score >= 5:
        score += 1
        rules.append("+1 community_score>=5")
    field_matches = NAMED_FIELDS.findall(out)
    unique_fields = {m.strip("'\":") for m in field_matches}
    if len(unique_fields) >= 2:
        score += 1
        rules.append(f"+1 named_fields({len(unique_fields)})")
    if len(out) > 150:
        score += 1
        rules.append("+1 output_length>150")
    if MULTIPLE_SELECTORS.search(out):
        score += 1
        rules.append("+1 multiple_selectors")
    if len(out.strip().splitlines()) < 3:
        score -= 2
        rules.append("-2 output_too_short")
    if len(inp.strip()) < 50:
        score -= 1
        rules.append("-1 input_too_short")
    if GENERIC_CONTENT.search(inp) or GENERIC_CONTENT.search(out):
        score -= 1
        rules.append("-1 generic_content")

    return score, rules


def load_so_pairs() -> list[dict]:
    if not SO_RAW.exists():
        log.warning("SO raw file not found: %s", SO_RAW)
        return []

    pairs = []
    dropped = 0
    dup_ids = 0
    non_python = 0
    seen_raw_ids: set[str] = set()
    score_dist: dict[int, int] = defaultdict(int)

    log.info("Loading Stack Overflow raw data from %s", SO_RAW)
    with open(SO_RAW) as f:
        for lineno, line in enumerate(f, 1):
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                log.warning("Malformed JSON at line %d in %s: %s", lineno, SO_RAW.name, e)
                continue

            pid = str(obj["question_id"])
            if pid in seen_raw_ids:
                log.warning("Duplicate SO question_id=%s at line %d — skipping", pid, lineno)
                dup_ids += 1
                continue
            seen_raw_ids.add(pid)

            # Skip non-Python records (Java/PHP/C#/Ruby XPath, CSS, Selenium answers)
            question_tags = set(obj.get("tags", []))
            if not (question_tags & _PYTHON_TAGS) and not _PYTHON_CODE.search(obj.get("answer_body", "")):
                log.debug("SO skip non-Python qid=%s tags=%s", pid, sorted(question_tags))
                non_python += 1
                continue

            inp = f"{obj['title']}\n\n{clean_html_to_text(obj['body'])}"
            out = clean_html_to_text(obj["answer_body"])
            s, rules = score_pair(inp, out, obj.get("score", 0))
            score_dist[s] += 1

            if s >= 4:
                pairs.append({
                    "instruction": "Write Python code to solve this scraping problem.",
                    "input": inp,
                    "output": out,
                    "score": s,
                    "source": "stackoverflow",
                    "id": pid,
                })
                log.debug("SO keep qid=%s score=%d rules=[%s]", pid, s, ", ".join(rules))
            else:
                log.debug("SO drop qid=%s score=%d rules=[%s]", pid, s, ", ".join(rules))
                dropped += 1

    if dup_ids:
        log.warning("SO: %d duplicate question_ids removed from raw file", dup_ids)
    if non_python:
        log.info("SO: %d non-Python records removed (Java/PHP/C#/Ruby)", non_python)
    log.info("SO: %d kept, %d dropped (score<4), %d skipped (not Python)", len(pairs), dropped, non_python)
    _log_score_dist("SO", score_dist)
    return pairs


def load_gh_pairs() -> list[dict]:
    if not GH_RAW.exists():
        log.warning("GitHub raw file not found: %s", GH_RAW)
        return []

    pairs = []
    dropped = 0
    dup_ids = 0
    seen_raw_ids: set[str] = set()
    score_dist: dict[int, int] = defaultdict(int)

    log.info("Loading GitHub raw data from %s", GH_RAW)
    with open(GH_RAW) as f:
        for lineno, line in enumerate(f, 1):
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                log.warning("Malformed JSON at line %d in %s: %s", lineno, GH_RAW.name, e)
                continue

            pid = f"{obj['repo']}::{obj['file_path']}"
            if pid in seen_raw_ids:
                log.warning("Duplicate GH entry %s at line %d — skipping", pid, lineno)
                dup_ids += 1
                continue
            seen_raw_ids.add(pid)

            inp = obj["input_text"]
            out = obj["parse_method_code"]
            s, rules = score_pair(inp, out, community_score=3)
            score_dist[s] += 1

            if s >= 4:
                pairs.append({
                    "instruction": "Write Python code to solve this scraping problem.",
                    "input": inp,
                    "output": out,
                    "score": s,
                    "source": "github",
                    "id": pid,
                })
                log.debug("GH keep %s score=%d", pid, s)
            else:
                log.debug("GH drop %s score=%d rules=[%s]", pid, s, ", ".join(rules))
                dropped += 1

    if dup_ids:
        log.warning("GH: %d duplicate entries removed from raw file", dup_ids)
    log.info("GH: %d kept, %d dropped (score<4)", len(pairs), dropped)
    _log_score_dist("GH", score_dist)
    return pairs


def _log_score_dist(source: str, dist: dict[int, int]):
    buckets = {"<4": 0, "4-5": 0, "6-7": 0, "8+": 0}
    for score, count in dist.items():
        if score < 4:
            buckets["<4"] += count
        elif score <= 5:
            buckets["4-5"] += count
        elif score <= 7:
            buckets["6-7"] += count
        else:
            buckets["8+"] += count
    log.info("%s score distribution: %s", source, buckets)


def _dedup_by_content(pairs: list[dict]) -> list[dict]:
    """Remove cross-source duplicates by (input, output) content hash. Keeps highest score."""
    seen_hashes: dict[int, str] = {}  # content_hash → id of kept pair
    deduped: list[dict] = []
    content_dups = 0

    for pair in pairs:
        h = hash((pair["input"].strip(), pair["output"].strip()))
        if h in seen_hashes:
            log.warning(
                "Content duplicate: '%s' has same input+output as '%s' — dropped",
                pair["id"], seen_hashes[h]
            )
            content_dups += 1
            continue
        seen_hashes[h] = pair["id"]
        deduped.append(pair)

    if content_dups:
        log.warning("Removed %d cross-source content duplicates", content_dups)
    return deduped


def _atomic_write_jsonl(path: Path, pairs: list[dict]):
    """Write pairs to a temp file then atomically rename to the real path."""
    tmp_path = path.with_suffix(".jsonl.tmp")
    with open(tmp_path, "w") as f:
        for pair in pairs:
            f.write(json.dumps(pair) + "\n")
    os.replace(tmp_path, path)  # atomic on POSIX; safe on Windows since Python 3.3


def run_filter():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    so_pairs = load_so_pairs()
    gh_pairs = load_gh_pairs()

    # Sort by score descending so higher-quality pairs win in content dedup
    all_pairs = sorted(so_pairs + gh_pairs, key=lambda x: x["score"], reverse=True)

    # Cross-source content deduplication
    all_pairs = _dedup_by_content(all_pairs)

    _atomic_write_jsonl(FILTERED, all_pairs)
    log.info(
        "Filtered: %d SO + %d GH = %d total (after dedup)",
        len(so_pairs), len(gh_pairs), len(all_pairs)
    )
    log.info("Output: %s", FILTERED)


def finalize(skip_review: bool = False):
    """Merge reviewed decisions with auto-approved pairs, then split 80/10/10."""
    reviewed_ids: dict[str, str] = {}
    edited: dict[str, dict] = {}

    if not REVIEWED.exists():
        if not skip_review:
            raise SystemExit(
                "ERROR: reviewed_pairs.jsonl not found.\n"
                "Run `python data/review/review_samples.py` first to manually review pairs.\n"
                "Or pass --skip-review to finalize without manual review (not recommended)."
            )
        log.warning("Skipping manual review — all filtered pairs will pass as-is (--skip-review)")
    else:
        with open(REVIEWED) as f:
            for line in f:
                obj = json.loads(line)
                reviewed_ids[obj["id"]] = obj["decision"]
                if obj["decision"] == "keep":
                    edited[obj["id"]] = obj
        log.info(
            "Loaded %d reviewed decisions (%d keep, %d drop)",
            len(reviewed_ids),
            sum(1 for v in reviewed_ids.values() if v == "keep"),
            sum(1 for v in reviewed_ids.values() if v == "drop"),
        )

    # Load FILTERED and check for REVIEWED/FILTERED mismatch
    all_pairs = []
    filtered_ids: set[str] = set()
    with open(FILTERED) as f:
        for line in f:
            obj = json.loads(line)
            filtered_ids.add(obj["id"])
            pid = obj["id"]
            decision = reviewed_ids.get(pid, "keep")
            if decision == "drop":
                log.debug("Dropped by review: %s", pid)
                continue
            if pid in edited:
                all_pairs.append(edited[pid])
            else:
                all_pairs.append(obj)

    # Warn if a significant portion of reviewed IDs don't exist in current FILTERED
    if reviewed_ids:
        orphaned = [rid for rid in reviewed_ids if rid not in filtered_ids]
        orphan_pct = len(orphaned) / len(reviewed_ids) * 100
        if orphan_pct > 10:
            log.warning(
                "%d/%d reviewed IDs (%.0f%%) not found in filtered_pairs.jsonl. "
                "FILTERED may have been rebuilt — consider re-running review.",
                len(orphaned), len(reviewed_ids), orphan_pct
            )

    random.seed(42)
    random.shuffle(all_pairs)

    n = len(all_pairs)
    n_train = int(n * 0.8)
    n_val = int(n * 0.1)

    splits = {
        "train": all_pairs[:n_train],
        "val": all_pairs[n_train : n_train + n_val],
        "test": all_pairs[n_train + n_val :],
    }

    # Atomic write: write all splits to .tmp files, then rename all at once
    tmp_paths: list[tuple[Path, Path]] = []
    for split_name, pairs in splits.items():
        real_path = PROCESSED_DIR / f"{split_name}.jsonl"
        tmp_path = real_path.with_suffix(".jsonl.tmp")
        with open(tmp_path, "w") as f:
            for pair in pairs:
                f.write(json.dumps(pair) + "\n")
        tmp_paths.append((tmp_path, real_path))

    # All temp files written successfully — now atomically promote them
    for tmp_path, real_path in tmp_paths:
        os.replace(tmp_path, real_path)
        log.info("Split %s: %d pairs → %s", real_path.stem, len(splits[real_path.stem]), real_path)

    log.info(
        "Finalize complete. Total: %d | Train: %d | Val: %d | Test: %d (frozen)",
        n, len(splits["train"]), len(splits["val"]), len(splits["test"])
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--finalize", action="store_true", help="Split into train/val/test")
    parser.add_argument("--skip-review", action="store_true", help="Skip manual review requirement (not recommended)")
    args = parser.parse_args()

    if args.finalize:
        finalize(skip_review=args.skip_review)
    else:
        run_filter()
