# ScrapeCoder

A fine-tuning experiment: training a small language model to generate Python web scraping code from natural language descriptions.

**Base model**: Qwen2.5-Coder-7B-Instruct (4-bit quantized)
**Method**: QLoRA via MLX (Apple Silicon only)
**Hardware**: Apple M-series Mac

---

## Model on HuggingFace

**[rahulsinghrathore070/scrapecoder-qwen25-7b](https://huggingface.co/rahulsinghrathore070/scrapecoder-qwen25-7b)**

The published model (fused from the iter 400 adapter checkpoint, dequantized to full precision) is hosted on HuggingFace Hub. You can browse the model files, download it, or load it directly via `mlx-lm` or `transformers`.

```python
# Load with mlx-lm (Apple Silicon)
from mlx_lm import load, generate
model, tokenizer = load("rahulsinghrathore070/scrapecoder-qwen25-7b")

# Load with transformers (any platform)
from transformers import AutoModelForCausalLM, AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained("rahulsinghrathore070/scrapecoder-qwen25-7b")
model = AutoModelForCausalLM.from_pretrained("rahulsinghrathore070/scrapecoder-qwen25-7b")
```

> See the [Quick Start](#quick-start-inference-only) section below for the full inference command.

---

## What It Tries To Do

Given a natural language description of a scraping task, generate working Python code using Scrapy, BeautifulSoup, or Playwright. For example:

```
Input:  "Write a Scrapy spider to extract product titles and prices from
         an e-commerce page. The titles are in h2.product-title and prices
         in span.price."

Output: class ProductSpider(scrapy.Spider):
            def parse(self, response):
                for item in response.css('div.product'):
                    yield {
                        'title': item.css('h2.product-title::text').get(),
                        'price': item.css('span.price::text').get(),
                    }
```

---

## Actual Results

> The model did not meet its targets. Here is what was measured honestly.

### Automated Benchmark (150 test pairs)

| Metric | Result | Target | Status |
|--------|--------|--------|--------|
| Syntax Pass Rate | 28% | ≥ 85% | FAIL |
| Import Completeness | 8.7% | ≥ 80% | FAIL |
| No Hallucinations | 97.3% | ≥ 80% | PASS |
| CSS Selector Validity | 100% | ≥ 80% | PASS |
| XPath Validity | 100% | ≥ 75% | PASS |

### LLM-as-Judge (vs Claude Sonnet 4.6 as baseline)

| Criterion | ScrapeCoder (avg/5) | Claude Sonnet baseline (avg/5) |
|-----------|---------------------|-------------------------------|
| Correctness | 1.24 | 3.72 |
| Completeness | 1.36 | 3.73 |
| Code Quality | 1.15 | 4.08 |
| Selector Specificity | 1.68 | 3.38 |
| **Win Rate** | **0 / 149** | **149 / 149** |

### Why It Failed

The core problem was **training data quality**, not the training process.

- **80/150 outputs** were wrapped in markdown fences (` ```python ... ``` `) — the model imitated Stack Overflow's answer style (explanatory text + code blocks) instead of producing clean Python
- **39/150 outputs** were pure English text with no code at all
- **Many outputs** were repetition loops: the model got stuck repeating the same sentence
- Training **diverged at iter 540**: validation loss spiked from 1.089 → 10.928 (we used the iter 400 checkpoint as the best available)

Stack Overflow answers say things like _"You can use the `.css()` selector to..."_ — the model learned to explain, not to code.

---

## Tech Stack

### MLX (Apple ML framework)

Used for training and inference on Apple Silicon.

**Pros:**
- Uses the Mac's unified memory (CPU + GPU share the same RAM — no data copying overhead)
- `mlx-lm` makes QLoRA fine-tuning on a Mac straightforward
- Fast inference for quantized models (~65 tokens/sec on M4)

**Cons:**
- Mac-only — no Linux or Windows support
- Smaller ecosystem than PyTorch; fewer tutorials and debugging resources
- Full-precision (dequantized) inference is ~13× slower than 4-bit quantized

---

### QLoRA (Quantized Low-Rank Adaptation)

The fine-tuning method: load a 4-bit quantized model, attach small trainable adapter matrices (LoRA), train only the adapters.

**Pros:**
- Trains a 7B model on a consumer Mac (12–16 GB RAM)
- Fast: 600 iterations in ~3 hours on M4
- Adapters are small (88 MB vs 14 GB for the full model)

**Cons:**
- Training can diverge — our run diverged at iter 540 (loss spike to 13.9)
- The adapter sits on top of the quantized model; merging (fusing) requires dequantizing to ~14 GB
- Quality ceiling: a small adapter cannot fundamentally change how the model thinks

**Our config:**
```
LoRA rank: 16  |  alpha: 32  |  dropout: 0.05
LR: 2e-4  |  batch: 1 (grad accum: 4)  |  iters: 600  |  seq len: 4096
Checkpoints: every 200 iters
```

---

### Qwen2.5-Coder-7B-Instruct (Base Model)

A 7B parameter instruction-tuned coding model from Alibaba, loaded in 4-bit quantized form.

**Pros:**
- Strong coding baseline out of the box — already understands Python, Scrapy, XPath
- 7B is small enough to run on consumer hardware
- Instruction-tuned variant already knows how to follow task descriptions

**Cons:**
- 7B parameters is a relatively small model; complex multi-framework tasks hit a ceiling
- The quantized version already produces decent scraping code without any fine-tuning — making it hard to show improvement from a domain-specific LoRA

---

### Training Data (Stack Overflow + GitHub)

~1,200 (instruction, output) pairs from two sources.

**Stack Overflow** (primary):
- Tags: `scrapy`, `beautifulsoup4`, `web-scraping`, `playwright-python`, `xpath`, `css-selectors`
- Pairs: question → accepted answer code

**Pros:** Real-world tasks, diverse HTML structures, covers edge cases

**Cons:** SO answers are narrative — they contain explanations like _"You need to..."_ mixed with code. The model learned this style instead of producing clean code files. **This was the fatal flaw of this experiment.**

**GitHub** (secondary):
- MIT/Apache-2.0 Scrapy repos only
- Pairs: spider class metadata → `parse()` method body

**Pros:** Cleaner code, real production spiders
**Cons:** Only method bodies, not complete files — contributes to the low import completeness score

---

### HuggingFace Hub (Model Hosting)

Used to store and serve the fused model.

**Pros:** Free hosting, standard format, integrates with `mlx-lm` and `transformers`

**Cons:** `upload_folder()` stalls on large files (>5 GB). Workaround: use `upload_large_folder()` which uses chunked multipart upload with retry.

---

### Claude Sonnet 4.6 (LLM-as-Judge)

Used as both the baseline code generator and the judge in evaluation.

**Pros:** Strong enough to fairly evaluate code quality; JSON output is reliable for structured scoring

**Cons:** Costs API credits; model versions change (we originally used a non-existent model ID `claude-sonnet-4-5-20251001` before correcting it to `claude-sonnet-4-6`)

---

## Repository Structure

```
scrapecoder/
│
├── data/
│   ├── collectors/
│   │   ├── stackoverflow_collector.py   # Fetches Q&A pairs via Stack Exchange API
│   │   └── github_collector.py          # Fetches Scrapy spider code from GitHub API
│   ├── processors/
│   │   └── quality_filter.py            # Scores pairs 0-10, splits into train/val/test
│   └── review/
│       └── review_samples.py            # Interactive CLI to manually keep/edit/drop pairs
│
├── training/
│   ├── config.yaml                      # All hyperparameters (LoRA rank, LR, iters, etc.)
│   ├── finetune.sh                      # Wrapper: validates data, runs mlx_lm.lora, saves log
│   ├── prepare_mlx_data.py             # Converts JSONL pairs to MLX chat-template format
│   ├── upload_to_hub.py                 # Fuses adapters + uploads to HuggingFace
│   ├── adapters/                        # [gitignored] LoRA adapter weights (.safetensors)
│   └── fused_model/                     # [gitignored] Full dequantized model (~14 GB)
│
├── inference/
│   └── generate.py                      # Interactive REPL + batch generation for evaluation
│
├── eval/
│   ├── benchmark.py                     # 5 automated metrics (syntax, imports, selectors)
│   ├── judge.py                         # LLM-as-judge: generates baseline + scores both
│   └── results/                         # [gitignored] benchmark_results.json, judge outputs
│
├── scrapecoder/
│   ├── config.py                        # System prompt for the model
│   └── logging_config.py               # Structured logging to logs/ with timestamps
│
├── logs/                                # [gitignored] Timestamped run logs
├── .env                                 # [gitignored] API keys — never commit
├── .env.example                         # Safe template with placeholder values
├── requirements.txt
├── RUNBOOK.md                           # Step-by-step operational commands
└── DATASET_CARD.md                      # Dataset documentation
```

---

## Key Lessons Learned

1. **Data quality beats everything else.** Stack Overflow answers are written for humans, not for training code generators. A cleaner dataset of 200 complete, self-contained Python files would have outperformed 1,200 SO answers.

2. **Check your base model first.** Qwen2.5-Coder-7B-Instruct already generates reasonable scraping code without fine-tuning. Fine-tuning on noisy data made it worse.

3. **Training loss alone doesn't tell you much.** The validation loss looked okay at iter 400 (1.089) but outputs were still mostly wrong. Always inspect actual generated text during training.

4. **Use the quantized model for inference.** The fused full-precision model is 13× slower. For evaluation, use the quantized base + specific adapter checkpoint.

5. **Upload large files with `upload_large_folder()`, not `upload_folder()`.** The standard API call stalls on files > 5 GB without retry logic.

---

## Quick Start (Inference Only)

If you just want to run the model without cloning this repo:

```bash
pip install mlx-lm

# Interactive REPL — type a scraping task, press Enter twice to generate
python -c "
from mlx_lm import load, generate
model, tok = load('rahulsinghrathore070/scrapecoder-qwen25-7b')
prompt = input('Task: ')
print(generate(model, tok, prompt=prompt, max_tokens=512))
"
```

Or clone and use the inference script in this repo:

```bash
git clone https://huggingface.co/rahulsinghrathore070/scrapecoder-qwen25-7b
pip install mlx-lm
python inference/generate.py --model ./scrapecoder-qwen25-7b
```

**HuggingFace model page**: https://huggingface.co/rahulsinghrathore070/scrapecoder-qwen25-7b

To reproduce the full pipeline from scratch, see [RUNBOOK.md](RUNBOOK.md).

---

## License

- **Code**: MIT
- **Training data (Stack Overflow)**: CC BY-SA 4.0 — attribution required
- **Base model (Qwen2.5-Coder)**: Apache 2.0
