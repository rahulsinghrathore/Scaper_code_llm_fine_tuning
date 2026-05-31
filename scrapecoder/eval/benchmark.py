"""
Run all automated evaluation metrics on the held-out test set.

Metrics:
  1. Syntax Pass Rate     — ast.parse() on each output
  2. Import Completeness  — required imports present, no hallucinated libs
  3. Selector Validity    — cssselect (CSS) and lxml.etree (XPath)

Usage:
    python eval/benchmark.py --model-outputs eval/results/scrapecoder_outputs.jsonl
"""

import argparse
import ast
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))
from scrapecoder.logging_config import get_logger

log = get_logger("benchmark")

PROCESSED_DIR = Path(__file__).parents[1] / "data" / "processed"
RESULTS_DIR = Path(__file__).parent / "results"

KNOWN_SCRAPING_LIBS = {
    "scrapy", "bs4", "beautifulsoup4", "requests", "lxml", "cssselect",
    "playwright", "selenium", "httpx", "aiohttp", "parsel", "itemloaders",
    "w3lib", "urllib", "urllib3", "re", "json", "os", "sys", "time",
    "collections", "typing", "dataclasses", "logging", "functools",
}


def extract_code(output: str) -> str:
    match = re.search(r'```(?:python)?\s*\n(.*?)```', output, re.DOTALL)
    if match:
        return match.group(1).strip()
    return output


def check_syntax(code: str) -> bool:
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False


def check_imports(code: str) -> dict:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return {"complete": False, "hallucinated": []}

    imported_libs = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_libs.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imported_libs.add(node.module.split(".")[0])

    hallucinated = [lib for lib in imported_libs if lib not in KNOWN_SCRAPING_LIBS]
    return {
        "complete": len(imported_libs) > 0,
        "hallucinated": hallucinated,
    }


def check_css_selector(selector: str) -> bool:
    try:
        import cssselect
        cssselect.parse(selector)
        return True
    except Exception:
        return False


def check_xpath(expression: str) -> bool:
    try:
        from lxml import etree
        etree.XPath(expression)
        return True
    except Exception:
        return False


def extract_selectors(code: str) -> dict[str, list[str]]:
    # Regex only matches string-literal selectors (.css("...") / .xpath("...")).
    # f-strings and variable selectors are silently skipped — counts are a lower bound.
    css_matches = re.findall(r'\.css\([\'"]([^\'"]+)[\'"]\)', code)
    xpath_matches = re.findall(r'\.xpath\([\'"]([^\'"]+)[\'"]\)', code)
    return {"css": css_matches, "xpath": xpath_matches}


def score_selector_validity(code: str) -> dict:
    selectors = extract_selectors(code)
    css_results = [check_css_selector(s) for s in selectors["css"]]
    xpath_results = [check_xpath(s) for s in selectors["xpath"]]

    for i, (s, ok) in enumerate(zip(selectors["css"], css_results)):
        if not ok:
            log.debug("Invalid CSS selector: %s", s)

    for i, (s, ok) in enumerate(zip(selectors["xpath"], xpath_results)):
        if not ok:
            log.debug("Invalid XPath: %s", s)

    css_rate = sum(css_results) / len(css_results) if css_results else None
    xpath_rate = sum(xpath_results) / len(xpath_results) if xpath_results else None

    return {
        "css_selectors": len(css_results),
        "css_valid": sum(css_results),
        "css_rate": css_rate,
        "xpath_expressions": len(xpath_results),
        "xpath_valid": sum(xpath_results),
        "xpath_rate": xpath_rate,
    }


def run_benchmark(outputs_path: str):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if not Path(outputs_path).exists():
        log.error("Model outputs file not found: %s", outputs_path)
        raise SystemExit(1)

    outputs = []
    with open(outputs_path) as f:
        for lineno, line in enumerate(f, 1):
            try:
                outputs.append(json.loads(line))
            except json.JSONDecodeError as e:
                log.warning("Malformed JSON at line %d in outputs file: %s", lineno, e)

    n = len(outputs)
    log.info("Loaded %d model outputs from %s", n, outputs_path)
    if n == 0:
        log.error("No valid outputs to evaluate.")
        return

    results = []
    syntax_pass = 0
    import_ok = 0
    no_hallucinations = 0
    css_valid_total = css_total = 0
    xpath_valid_total = xpath_total = 0

    for item in outputs:
        code = extract_code(item.get("generated_output", item.get("output", "")))

        syn = check_syntax(code)
        imp = check_imports(code)
        sel = score_selector_validity(code)

        if syn:
            syntax_pass += 1
        if imp["complete"] and not imp["hallucinated"]:
            import_ok += 1
        if not imp["hallucinated"]:
            no_hallucinations += 1

        css_total += sel["css_selectors"]
        css_valid_total += sel["css_valid"]
        xpath_total += sel["xpath_expressions"]
        xpath_valid_total += sel["xpath_valid"]

        log.debug(
            "Pair %s: syntax=%s imports=%s hallucinated=%s css=%s/%s xpath=%s/%s",
            item.get("id", "?"),
            "PASS" if syn else "FAIL",
            "ok" if imp["complete"] else "missing",
            imp["hallucinated"] or "none",
            sel["css_valid"], sel["css_selectors"],
            sel["xpath_valid"], sel["xpath_expressions"],
        )

        results.append({
            "id": item.get("id", ""),
            "syntax_pass": syn,
            "import_complete": imp["complete"],
            "hallucinated_libs": imp["hallucinated"],
            "css_selector_validity": sel["css_rate"],
            "xpath_validity": sel["xpath_rate"],
        })

    summary = {
        "total": n,
        "syntax_pass_rate": syntax_pass / n,
        "import_completeness": import_ok / n,
        "no_hallucination_rate": no_hallucinations / n,
        "css_selector_validity": css_valid_total / css_total if css_total else None,
        "xpath_validity": xpath_valid_total / xpath_total if xpath_total else None,
    }

    # Selector extraction coverage
    pairs_with_css = sum(1 for r in results if (r.get("css_selector_validity") is not None))
    pairs_with_xpath = sum(1 for r in results if (r.get("xpath_validity") is not None))
    log.info(
        "Selector extraction coverage: CSS in %d/%d pairs, XPath in %d/%d pairs",
        pairs_with_css, n, pairs_with_xpath, n,
    )
    if css_total + xpath_total == 0:
        log.warning("No selectors extracted — generated code may not use .css()/.xpath() string literals")

    log.info("=== Benchmark Results ===")
    log.info("Total pairs:           %d", n)
    log.info("Syntax pass rate:      %.1f%%", summary["syntax_pass_rate"] * 100)
    log.info("Import completeness:   %.1f%%", summary["import_completeness"] * 100)
    log.info("No hallucinations:     %.1f%%", summary["no_hallucination_rate"] * 100)
    if summary["css_selector_validity"] is not None:
        log.info("CSS selector valid:    %.1f%% (%d selectors)", summary["css_selector_validity"] * 100, css_total)
    if summary["xpath_validity"] is not None:
        log.info("XPath valid:           %.1f%% (%d expressions)", summary["xpath_validity"] * 100, xpath_total)

    out_path = RESULTS_DIR / "benchmark_results.json"
    with open(out_path, "w") as f:
        json.dump({"summary": summary, "per_pair": results}, f, indent=2)
    log.info("Full results saved to: %s", out_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-outputs", required=True, help="Path to JSONL with generated outputs")
    args = parser.parse_args()
    run_benchmark(args.model_outputs)
