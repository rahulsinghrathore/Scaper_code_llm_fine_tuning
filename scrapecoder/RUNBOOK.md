# ScrapeCoder — Operational Runbook

Step-by-step commands to reproduce the full pipeline from a clean environment.

**All commands run from the workspace root:**
```bash
cd "/path/to/fine tuning"
```

---

## Quick Reference

```bash
# 0 — Setup
python3 -m venv .venv && source .venv/bin/activate
pip install -r scrapecoder/requirements.txt
cp scrapecoder/.env.example .env   # fill in your keys

# 1 — Collect data
.venv/bin/python scrapecoder/data/collectors/stackoverflow_collector.py
.venv/bin/python scrapecoder/data/collectors/github_collector.py

# 2 — Process data
.venv/bin/python scrapecoder/data/processors/quality_filter.py
.venv/bin/python scrapecoder/data/review/review_samples.py
.venv/bin/python scrapecoder/data/processors/quality_filter.py --finalize

# 3 — Prepare training data
.venv/bin/python scrapecoder/training/prepare_mlx_data.py

# 4 — Train
bash scrapecoder/training/finetune.sh

# 5 — Upload (login first)
hf auth login
.venv/bin/python scrapecoder/training/upload_to_hub.py \
  --repo your-username/scrapecoder-qwen25-7b \
  --adapter-file 0000400_adapters.safetensors

# 6 — Generate test outputs
.venv/bin/python scrapecoder/inference/generate.py \
  --batch-test \
  --adapter-file 0000400_adapters.safetensors

# 7 — Benchmark
.venv/bin/python scrapecoder/eval/benchmark.py \
  --model-outputs scrapecoder/eval/results/scrapecoder_outputs.jsonl

# 8 — LLM judge
.venv/bin/python scrapecoder/eval/judge.py \
  --scrapecoder-outputs scrapecoder/eval/results/scrapecoder_outputs.jsonl
```

---

## Phase 0 — Setup

### Install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r scrapecoder/requirements.txt
```

`mlx-lm` is Apple Silicon only. On Linux/Windows, remove it from `requirements.txt` — data collection and evaluation work everywhere.

### Configure API keys

```bash
cp scrapecoder/.env.example .env
```

Open `.env` (at the workspace root, **not** inside `scrapecoder/`) and fill in:

| Variable | Where to get it | Required for |
|----------|----------------|--------------|
| `stackapp_api_key` | [stackapps.com/apps/oauth/register](https://stackapps.com/apps/oauth/register) | SO collection |
| `git_hub_token` | [github.com/settings/tokens](https://github.com/settings/tokens) — `public_repo` read-only | GitHub collection |
| `HF_TOKEN` | [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) — Read role | Model download speedup |
| `ANTHROPIC_API_KEY` | [console.anthropic.com/settings/keys](https://console.anthropic.com/settings/keys) | LLM judge (Step 8) |

---

## Phase 1 — Data Collection

```bash
.venv/bin/python scrapecoder/data/collectors/stackoverflow_collector.py
.venv/bin/python scrapecoder/data/collectors/github_collector.py
```

Output: `data/raw/stackoverflow_raw.jsonl`, `data/raw/github_raw.jsonl`

Both files are gitignored — they contain GitHub usernames and Stack Overflow post IDs.

---

## Phase 2 — Data Processing

### Score and split

```bash
.venv/bin/python scrapecoder/data/processors/quality_filter.py
```

Scores each pair 0–10, drops pairs below threshold 4, writes `data/processed/filtered_pairs.jsonl`.

### Manual review (optional but recommended)

```bash
.venv/bin/python scrapecoder/data/review/review_samples.py
```

Interactive CLI: press `k` (keep), `e` (edit), `d` (drop). Progress is saved — you can resume mid-session.

### Finalize splits

```bash
.venv/bin/python scrapecoder/data/processors/quality_filter.py --finalize
```

Writes `train.jsonl`, `val.jsonl`, `test.jsonl` to `data/processed/`. Never use the test split for training.

---

## Phase 3 — Training Preparation

```bash
.venv/bin/python scrapecoder/training/prepare_mlx_data.py
```

Converts pairs into MLX chat-template format (`mlx_train.jsonl`, `mlx_valid.jsonl`).

---

## Phase 4 — Fine-Tuning (Apple Silicon Only)

```bash
bash scrapecoder/training/finetune.sh
```

Runs `mlx_lm.lora` with `training/config.yaml`. Saves adapter checkpoints every 200 iterations to `training/adapters/`.

**Watch the validation loss.** If it spikes after a checkpoint, the model is diverging — stop early and use the last stable checkpoint.

Check checkpoints:
```bash
ls -lh scrapecoder/training/adapters/
# 0000200_adapters.safetensors  — iter 200
# 0000400_adapters.safetensors  — iter 400
# 0000600_adapters.safetensors  — iter 600
# adapters.safetensors           — copy of final checkpoint (may be diverged)
```

In our run the best checkpoint was iter 400 (val loss 1.089). The final checkpoint at iter 600 had diverged (val loss 10.928) and was unusable.

---

## Phase 5 — Upload to HuggingFace

### Login

```bash
hf auth login
# Paste a Write-role token from huggingface.co/settings/tokens
# Say N to git credentials — not needed
```

> `huggingface-cli login` is deprecated. Use `hf auth login`.

### Fuse and upload

```bash
.venv/bin/python scrapecoder/training/upload_to_hub.py \
  --repo your-username/scrapecoder-qwen25-7b \
  --adapter-file 0000400_adapters.safetensors
```

`--adapter-file` picks the specific checkpoint to fuse. Without it the script uses `adapters.safetensors` (the final checkpoint) which may be diverged.

Already fused and just need to upload:
```bash
.venv/bin/python scrapecoder/training/upload_to_hub.py \
  --repo your-username/scrapecoder-qwen25-7b \
  --skip-fuse
```

The script uses `upload_large_folder()` (chunked, with retry) — reliable for the ~14 GB fused model.

---

## Phase 6 — Inference

### Batch generation (for evaluation)

```bash
.venv/bin/python scrapecoder/inference/generate.py \
  --batch-test \
  --adapter-file 0000400_adapters.safetensors
```

Uses the quantized 4-bit base model + specified adapter. Generates ~150 outputs in 20–60 min.

Do **not** use `--model scrapecoder/training/fused_model` for batch evaluation — the full-precision model is ~13× slower.

Output: `eval/results/scrapecoder_outputs.jsonl`

### Interactive mode

```bash
.venv/bin/python scrapecoder/inference/generate.py \
  --adapter-file 0000400_adapters.safetensors
```

Starts a REPL. Type your scraping task, press Enter twice to generate.

---

## Phase 7 — Benchmark

```bash
.venv/bin/python scrapecoder/eval/benchmark.py \
  --model-outputs scrapecoder/eval/results/scrapecoder_outputs.jsonl
```

Output: `eval/results/benchmark_results.json`

The benchmark automatically strips markdown code fences before evaluating syntax, because models often wrap output in ` ```python ... ``` `.

---

## Phase 8 — LLM Judge

```bash
.venv/bin/python scrapecoder/eval/judge.py \
  --scrapecoder-outputs scrapecoder/eval/results/scrapecoder_outputs.jsonl
```

Requires `ANTHROPIC_API_KEY` in `.env`. The script loads `.env` automatically via `python-dotenv`.

For each pair: generates a Claude Sonnet 4.6 baseline, then asks Claude to judge both outputs on 4 criteria. Costs ~$1–3 for 150 pairs.

Output: `eval/results/judge_vs_claude-sonnet-4-6.jsonl`

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `huggingface-cli: deprecated` | Use `hf auth login` instead |
| `401 Unauthorized` on HF upload | Token must be **Write** role, not Read |
| Upload stalls at 99% | Already fixed — script uses `upload_large_folder()` |
| `model: claude-sonnet-4-5-20251001` → 404 | That model doesn't exist; use `claude-sonnet-4-6` |
| `ANTHROPIC_API_KEY not set` | Check `.env` is at workspace root (not inside `scrapecoder/`) |
| Benchmark syntax rate near 0% | Run was done before `extract_code()` fix — re-run benchmark |
| Generation is very slow (>2 min/sample) | You're using the fused model; use `--adapter-file` with quantized base |
| Training loss spikes after a checkpoint | Use the last stable checkpoint with `--adapter-file` |
| `No valid outputs to evaluate` | Benchmark ran before generation finished; wait for `scrapecoder_outputs.jsonl` to have content |
