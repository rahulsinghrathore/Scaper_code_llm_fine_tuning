# Dataset Card: scraping-code-dataset

## Overview

A curated dataset of (instruction, input, output) triples for training Python web scraping code generation models. Built from Stack Overflow Q&A and public GitHub Scrapy repositories.

- **Total pairs**: ~1,200 after quality filtering
- **Splits**: train (80%), validation (10%), test (10%) — approximately 960 / 120 / 120
- **Format**: Alpaca-style JSONL
- **License**: CC BY-SA 4.0 (inherits from Stack Overflow source)

---

## Data Fields

```json
{
  "id": "38917530",
  "instruction": "Write Python code to solve this scraping problem.",
  "input": "<task description + HTML context or question body>",
  "output": "<Python scraping code>",
  "score": 7,
  "source": "stackoverflow"
}
```

```json
{
  "id": "hyeyoungs/NKDB2::crawlNKDB/spiders/boardbotKinu1.py",
  "instruction": "Write a Scrapy spider that...",
  "input": "",
  "output": "def parse(self, response):\n    ...",
  "score": 6,
  "source": "github"
}
```

**Note on `id`**: Stack Overflow pairs use numeric question IDs; GitHub pairs use `repo::file_path`. Both are publicly available identifiers. The `id` field is used by `eval/benchmark.py` and `eval/judge.py` to join model outputs with ground truth. All data files are gitignored.

---

## Sources

### Stack Overflow (Primary, ~60% of pairs)

- **License**: CC BY-SA 4.0
- **Collection method**: Stack Exchange API v2.3
- **Tags**: `scrapy`, `beautifulsoup4`, `web-scraping`, `playwright-python`, `xpath`, `css-selectors`
- **Pair construction**: question title + body → accepted answer code block
- **Filters**: accepted answer required, answer score ≥ 1, Python code block in answer, scraping-related keywords in code

### GitHub (Secondary, ~40% of pairs)

- **License**: MIT and Apache-2.0 repos only (checked per-repo via API)
- **Collection method**: GitHub Search API — Scrapy spider files
- **Pair construction**: Spider class docstring/name → synthetic task description; `parse()` method body → output
- **Filters**: AST-parseable spider class, `parse()` method present, license confirmed

---

## Quality Scoring

Each pair is scored 0–10. Pairs scoring below 4 are dropped.

| Signal | Points |
|--------|--------|
| HTML content in input | +2 |
| Structured `yield` extraction in output | +2 |
| Community score ≥ 5 (SO only) | +1 |
| ≥ 2 named extracted fields | +1 |
| Output > 150 chars | +1 |
| Multiple selector types (.css + .xpath) | +1 |
| Output < 3 lines | -2 |
| Input < 50 chars | -1 |
| Generic placeholder content | -1 |

100 randomly sampled pairs also underwent manual review (keep / edit / drop) via `data/review/review_samples.py`.

---

## Known Limitations

1. **Stack Overflow outputs are not clean code.** SO answers are written for human readers: they contain explanation sentences like _"You can use the `.css()` selector to..."_ mixed with code snippets. Models trained on this data learn to generate explanatory text rather than pure code.

2. **GitHub outputs are method bodies, not complete files.** The `parse()` method extracted from GitHub spiders has no `import` statements, no class definition, and no `start_urls`. This causes low import completeness scores in evaluation.

3. **No HTML context for GitHub pairs.** The input for GitHub pairs is a synthetic description generated from the spider's class name and file path. Real HTML structure is not available.

4. **Implication**: In our experiment, 80/150 test outputs were markdown-wrapped and 39/150 were pure English text. Training on cleaner, complete Python files would substantially improve results.

---

## Intended Use

Fine-tuning small language models for web scraping code generation. The test split is held out for evaluation only — do not use it for training or hyperparameter selection.

---

## Citation

If you use data derived from Stack Overflow, please attribute per CC BY-SA 4.0:

> Stack Overflow contributors. Stack Overflow Q&A data, licensed under CC BY-SA 4.0.  
> https://stackoverflow.com
