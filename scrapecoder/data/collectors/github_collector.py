"""
Collect Scrapy spider files from public GitHub repos via the GitHub Search API.
Output: data/raw/github_raw.jsonl
Each line: {repo, file_path, license, input_text, parse_method_code}
"""

import ast
import base64
import json
import os
import sys
import textwrap
import time
import warnings
from pathlib import Path

import requests
from dotenv import find_dotenv, load_dotenv
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parents[2]))
from scrapecoder.logging_config import get_logger

load_dotenv(find_dotenv(usecwd=False))

log = get_logger("github_collector", log_to_file=True, subdir="collectors")


def _require_env(key: str) -> str:
    value = os.environ.get(key)
    if not value:
        raise SystemExit(
            f"ERROR: '{key}' not found in environment.\n"
            f"Create a .env file in the project root with:\n  {key}=your_token_here"
        )
    return value


TOKEN = _require_env("git_hub_token")
HEADERS = {
    "Authorization": f"Bearer {TOKEN}",
    "Accept": "application/vnd.github+json",
    "X-GitHub-Api-Version": "2022-11-28",
}
BASE_URL = "https://api.github.com"
OUT_PATH = Path(__file__).parents[2] / "data" / "raw" / "github_raw.jsonl"

ALLOWED_LICENSES = {
    None,           # no license file — public repo, code is publicly accessible
    # Permissive
    "mit",
    "apache-2.0",
    "bsd-2-clause",
    "bsd-3-clause",
    "isc",
    "unlicense",
    "cc0-1.0",
    "wtfpl",
    # Weak copyleft
    "lgpl-2.1",
    "lgpl-3.0",
    "mpl-2.0",
    # Strong copyleft
    "gpl-2.0",
    "gpl-3.0",
    "agpl-3.0",
    "eupl-1.2",
}
# Licenses that indicate truly proprietary/unrecognized terms — always skip
BLOCKED_LICENSES = {"noassertion"}

SPIDER_BASES = {
    "Spider",
    "scrapy.Spider",
    "CrawlSpider",
    "scrapy.CrawlSpider",
    "scrapy.spiders.Spider",
    "scrapy.spiders.CrawlSpider",
}

SEARCH_QUERIES = [
    "class Spider scrapy.Spider language:Python",
    "response.css response.xpath language:Python",
    "from scrapy import Spider language:Python",
]


def _get(url: str, params: dict | None = None) -> dict:
    resp = requests.get(url, headers=HEADERS, params=params, timeout=30)
    if resp.status_code == 403:
        reset = int(resp.headers.get("X-RateLimit-Reset", time.time() + 60))
        wait = max(reset - time.time(), 1)
        log.warning("Rate limited (403). Waiting %ds...", int(wait) + 1)
        time.sleep(wait + 1)
        resp = requests.get(url, headers=HEADERS, params=params, timeout=30)
    resp.raise_for_status()
    return resp.json()


def get_repo_license(full_name: str) -> str | None:
    try:
        data = _get(f"{BASE_URL}/repos/{full_name}")
        license_info = data.get("license") or {}
        spdx = license_info.get("spdx_id")
        return spdx.lower() if spdx else None
    except Exception as e:
        log.error("License fetch failed for repo %s: %s", full_name, e)
        return None


def get_file_content(full_name: str, path: str) -> str | None:
    try:
        data = _get(f"{BASE_URL}/repos/{full_name}/contents/{path}")
        encoded = data.get("content", "")
        return base64.b64decode(encoded).decode("utf-8", errors="replace")
    except Exception as e:
        log.error("File content fetch failed for %s/%s: %s", full_name, path, e)
        return None


def extract_spider_pairs(source: str, repo: str, path: str) -> list[dict]:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(source)
    except SyntaxError as e:
        log.debug("SyntaxError in %s/%s: %s", repo, path, e)
        return []

    pairs = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef):
            continue

        bases = [ast.unparse(b) for b in node.bases]
        if not any(b in SPIDER_BASES for b in bases):
            continue

        name = _get_attr(node, "name")
        start_urls = _get_start_urls(node)
        fields = _get_yielded_fields(node)
        parse_src = _get_method_source(node, "parse", source)

        if not parse_src:
            log.debug("No parse() method in class %s (%s/%s) — skipped", name, repo, path)
            continue
        if not fields:
            log.debug("No yielded fields in class %s (%s/%s) — skipped", name, repo, path)
            continue

        # start_urls is optional — spiders using start_requests() won't have it
        url_str = start_urls[0] if start_urls else "the target website"
        fields_str = ", ".join(fields)
        log.debug("Extracted spider: class=%s url=%s fields=%d (%s/%s)", name, url_str, len(fields), repo, path)
        input_text = (
            f"Write a Scrapy spider named '{name}' that scrapes {url_str}. "
            f"Extract: {fields_str}."
        )
        pairs.append({"input_text": input_text, "parse_method_code": parse_src})

    if not pairs:
        log.debug("No spider classes extracted from %s/%s", repo, path)

    return pairs


def _get_attr(class_node: ast.ClassDef, attr: str) -> str:
    for node in ast.walk(class_node):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == attr:
                    try:
                        return ast.literal_eval(node.value)
                    except Exception:
                        pass
    return class_node.name


def _get_start_urls(class_node: ast.ClassDef) -> list[str]:
    for node in ast.walk(class_node):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "start_urls":
                    try:
                        return ast.literal_eval(node.value)
                    except Exception:
                        pass
    return []


def _get_yielded_fields(class_node: ast.ClassDef) -> list[str]:
    """Extract extracted field names from parse() using three common Scrapy patterns:
    A) yield {"key": value}               — dict literal yield
    B) item['key'] = value; yield item    — subscript assignment then yield
    C) yield MyItem(key=value, ...)       — Item class with keyword args
    """
    fields: list[str] = []

    for node in ast.walk(class_node):
        if not isinstance(node, ast.FunctionDef) or node.name != "parse":
            continue

        for stmt in ast.walk(node):
            # Pattern A & C: expression statements that yield something
            if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Yield):
                yielded = stmt.value.value
                if yielded is None:
                    continue
                # Pattern A: yield {"key": value}
                if isinstance(yielded, ast.Dict):
                    for key in yielded.keys:
                        if isinstance(key, ast.Constant) and isinstance(key.value, str):
                            fields.append(key.value)
                # Pattern C: yield Item(key=value, ...)
                elif isinstance(yielded, ast.Call):
                    for kw in yielded.keywords:
                        if kw.arg:  # kw.arg is None for **kwargs unpacking
                            fields.append(kw.arg)

            # Pattern B: item['key'] = value  (dict/Item subscript assignment)
            elif isinstance(stmt, ast.Assign):
                for target in stmt.targets:
                    if (isinstance(target, ast.Subscript)
                            and isinstance(target.slice, ast.Constant)
                            and isinstance(target.slice.value, str)):
                        fields.append(target.slice.value)

    return list(dict.fromkeys(fields))


def _get_method_source(class_node: ast.ClassDef, method_name: str, source: str) -> str | None:
    lines = source.splitlines()
    for node in ast.walk(class_node):
        if isinstance(node, ast.FunctionDef) and node.name == method_name:
            start = node.lineno - 1
            end = node.end_lineno
            raw = "\n".join(lines[start:end])
            return textwrap.dedent(raw)
    return None


def search_code(query: str) -> list[dict]:
    results = []
    page = 1
    while page <= 10:
        data = _get(
            f"{BASE_URL}/search/code",
            {"q": query, "per_page": 100, "page": page},
        )
        items = data.get("items", [])
        if not items:
            break
        results.extend(items)
        if len(items) < 100:
            break
        page += 1
        time.sleep(0.5)

    if not results:
        log.warning("Query returned 0 results: %s", query)

    return results


def collect():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    seen: set[tuple[str, str]] = set()

    if OUT_PATH.exists():
        with open(OUT_PATH) as f:
            for line in f:
                try:
                    obj = json.loads(line)
                    seen.add((obj["repo"], obj["file_path"]))
                except (json.JSONDecodeError, KeyError):
                    pass
        log.info("Resuming — %d files already processed", len(seen))

    repo_license_cache: dict[str, str | None] = {}

    # Per-run counters
    total_written = 0
    total_skipped_license = 0
    total_skipped_no_pairs = 0
    total_skipped_content_fail = 0

    with open(OUT_PATH, "a", buffering=1) as out:  # line-buffered: auto-flush on every newline
        for query in SEARCH_QUERIES:
            log.info("Search query: %s", query)
            items = search_code(query)
            log.info("Found %d results for query", len(items))

            query_written = 0
            query_skipped_license = 0
            query_skipped_no_pairs = 0

            for item in tqdm(items, desc="Processing"):
                repo = item["repository"]["full_name"]
                path = item["path"]

                if (repo, path) in seen:
                    continue

                if repo not in repo_license_cache:
                    lic = get_repo_license(repo)
                    repo_license_cache[repo] = lic
                    log.debug("License for %s: %s", repo, lic)
                    time.sleep(0.2)

                lic = repo_license_cache[repo]
                if lic in BLOCKED_LICENSES or lic not in ALLOWED_LICENSES:
                    # Only warn for explicitly proprietary licenses, not just "no license"
                    if lic in BLOCKED_LICENSES:
                        log.warning("Skipping %s — proprietary license: %s", repo, lic)
                    else:
                        log.debug("Skipping %s — license not in allowlist: %s", repo, lic)
                    seen.add((repo, path))
                    query_skipped_license += 1
                    total_skipped_license += 1
                    continue

                content = get_file_content(repo, path)
                if not content:
                    # Do NOT add to seen: content fetch may have failed transiently.
                    # Allow retry on next run.
                    total_skipped_content_fail += 1
                    time.sleep(0.5)
                    continue

                pairs = extract_spider_pairs(content, repo, path)

                # Deduplicate pairs from the same file by parse method content hash
                seen_pair_hashes: set[int] = set()
                unique_pairs = []
                for pair in pairs:
                    h = hash(pair["parse_method_code"].strip())
                    if h in seen_pair_hashes:
                        log.debug("Duplicate parse method in %s/%s — skipped", repo, path)
                        continue
                    seen_pair_hashes.add(h)
                    unique_pairs.append(pair)

                if not unique_pairs:
                    query_skipped_no_pairs += 1
                    total_skipped_no_pairs += 1
                else:
                    for pair in unique_pairs:
                        # Track before writing: crash-safe ordering
                        seen.add((repo, path))
                        record = {
                            "repo": repo,
                            "file_path": path,
                            "license": lic,
                            "input_text": pair["input_text"],
                            "parse_method_code": pair["parse_method_code"],
                            "source": "github",
                        }
                        out.write(json.dumps(record) + "\n")
                        out.flush()
                        query_written += 1
                        total_written += 1

                # Mark file as fully processed (even if no pairs extracted)
                seen.add((repo, path))
                time.sleep(0.5)

            log.info(
                "Query complete. Written: %d | Skipped (license): %d | Skipped (no pairs): %d",
                query_written, query_skipped_license, query_skipped_no_pairs,
            )

    log.info(
        "Collection complete. Written: %d | Skipped (license): %d | Skipped (no pairs): %d | Skipped (content fail): %d",
        total_written, total_skipped_license, total_skipped_no_pairs, total_skipped_content_fail,
    )
    log.info("Output: %s", OUT_PATH)


if __name__ == "__main__":
    collect()
