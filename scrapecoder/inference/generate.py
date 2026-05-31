"""
Generate scraping code with the fine-tuned ScrapeCoder model via MLX.

Usage:
    python inference/generate.py \
        --model mlx-community/Qwen2.5-Coder-7B-Instruct-4bit \
        --adapter training/adapters \
        --prompt "Write a Scrapy spider to scrape product titles and prices from books.toscrape.com"

    # Or batch-generate outputs for the test set (needed before running eval/benchmark.py):
    python inference/generate.py --batch-test --adapter training/adapters
"""

import argparse
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parents[1]))
from scrapecoder.config import SYSTEM_PROMPT
from scrapecoder.logging_config import get_logger

TEST_PATH = Path(__file__).parents[1] / "data" / "processed" / "test.jsonl"
RESULTS_DIR = Path(__file__).parents[1] / "eval" / "results"
ADAPTERS_DIR = Path(__file__).parents[1] / "training" / "adapters"


def _resolve_adapter_path(adapter: str | None, adapter_file: str | None, log) -> tuple[str | None, str | None]:
    """Return (adapter_path, tmp_dir_to_cleanup). If adapter_file is set, stage it in a temp dir."""
    if adapter_file is None:
        return adapter, None

    src = ADAPTERS_DIR / adapter_file
    if not src.exists():
        log.error("Adapter file not found: %s", src)
        raise SystemExit(1)

    tmp_dir = tempfile.mkdtemp(prefix="mlx_gen_")
    shutil.copy2(src, Path(tmp_dir) / "adapters.safetensors")
    shutil.copy2(ADAPTERS_DIR / "adapter_config.json", Path(tmp_dir) / "adapter_config.json")
    log.info("Using adapter checkpoint: %s", src.name)
    return tmp_dir, tmp_dir


def _make_logger(batch_mode: bool):
    return get_logger(
        "generate",
        log_to_file=batch_mode,
        subdir="inference",
    )


def _load_model(model_path: str, adapter_path: str | None, log):
    log.info("Loading model: %s", model_path)
    if adapter_path:
        log.info("Adapter path: %s", adapter_path)
    else:
        log.info("No adapter — running base model")

    t0 = time.time()
    try:
        from mlx_lm import load
        model, tokenizer = load(model_path, adapter_path=adapter_path)
    except Exception as e:
        log.error("Failed to load model '%s': %s", model_path, e)
        raise SystemExit(
            f"ERROR: Failed to load model '{model_path}'.\n"
            f"  {e}\n"
            f"  Ensure mlx-lm is installed and the model ID is valid."
        )

    elapsed = time.time() - t0
    log.info("Model loaded in %.1fs", elapsed)
    return model, tokenizer


def build_prompt(tokenizer, instruction: str, input_text: str = "") -> str:
    user_content = instruction
    if input_text.strip():
        user_content += f"\n\n{input_text}"
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


def generate_one(model, tokenizer, prompt_text: str, max_tokens: int = 512) -> str:
    from mlx_lm import generate
    return generate(model, tokenizer, prompt=prompt_text, max_tokens=max_tokens, verbose=False)


def run_interactive(model_path: str, adapter_path: str | None, adapter_file: str | None = None):
    log = _make_logger(batch_mode=False)
    adapter_path, tmp_dir = _resolve_adapter_path(adapter_path, adapter_file, log)
    model, tokenizer = _load_model(model_path, adapter_path, log)
    log.info("Ready. Type your scraping task (empty line to submit, Ctrl+C to exit).")

    try:
        while True:
            lines = []
            try:
                while True:
                    line = input()
                    if line == "":
                        break
                    lines.append(line)
            except (KeyboardInterrupt, EOFError):
                log.info("Exiting interactive mode.")
                break

            instruction = "\n".join(lines).strip()
            if not instruction:
                continue

            prompt_text = build_prompt(tokenizer, instruction)
            output = generate_one(model, tokenizer, prompt_text)
            print(f"\n{output}\n")
    finally:
        if tmp_dir:
            shutil.rmtree(tmp_dir, ignore_errors=True)


def run_batch_test(model_path: str, adapter_path: str | None, adapter_file: str | None = None):
    log = _make_logger(batch_mode=True)
    adapter_path, tmp_dir = _resolve_adapter_path(adapter_path, adapter_file, log)

    if not TEST_PATH.exists():
        log.error("Test set not found: %s", TEST_PATH)
        raise SystemExit(
            f"ERROR: Test set not found at {TEST_PATH}.\n"
            "Run `python data/processors/quality_filter.py --finalize` first."
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "scrapecoder_outputs.jsonl"

    model, tokenizer = _load_model(model_path, adapter_path, log)

    pairs = []
    with open(TEST_PATH) as f:
        for lineno, line in enumerate(f, 1):
            try:
                pairs.append(json.loads(line))
            except json.JSONDecodeError as e:
                log.error("Malformed JSON at line %d in test set: %s", lineno, e)

    log.info("Generating outputs for %d test pairs...", len(pairs))
    generated = 0
    failed = 0

    with open(out_path, "w") as out:
        for pair in tqdm(pairs, desc="Generating"):
            pid = pair["id"]
            log.debug("Generating pair: %s", pid)

            try:
                prompt_text = build_prompt(
                    tokenizer, pair["instruction"], pair.get("input", "")
                )
                output = generate_one(model, tokenizer, prompt_text)
            except Exception as e:
                log.error("Generation failed for pair %s: %s — skipping", pid, e)
                failed += 1
                continue

            if not output.strip():
                log.warning("Empty output for pair %s", pid)

            record = {
                "id": pid,
                "instruction": pair["instruction"],
                "input": pair.get("input", ""),
                "ground_truth": pair["output"],
                "generated_output": output,
            }
            out.write(json.dumps(record) + "\n")
            generated += 1

    if tmp_dir:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    log.info("Batch complete. Generated: %d | Failed: %d | Output: %s", generated, failed, out_path)
    log.info("Next: python eval/benchmark.py --model-outputs %s", out_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="mlx-community/Qwen2.5-Coder-7B-Instruct-4bit")
    parser.add_argument("--adapter", default=None, help="Path to LoRA adapter directory")
    parser.add_argument("--adapter-file", default=None, help="Specific adapter checkpoint, e.g. 0000400_adapters.safetensors")
    parser.add_argument("--prompt", default=None, help="Single prompt (non-interactive)")
    parser.add_argument("--batch-test", action="store_true", help="Generate outputs for full test set")
    args = parser.parse_args()

    if args.batch_test:
        run_batch_test(args.model, args.adapter, args.adapter_file)
    elif args.prompt:
        log = _make_logger(batch_mode=False)
        adapter_path, tmp_dir = _resolve_adapter_path(args.adapter, args.adapter_file, log)
        model, tokenizer = _load_model(args.model, adapter_path, log)
        prompt_text = build_prompt(tokenizer, args.prompt)
        output = generate_one(model, tokenizer, prompt_text)
        if tmp_dir:
            shutil.rmtree(tmp_dir, ignore_errors=True)
        print(output)
    else:
        run_interactive(args.model, args.adapter, args.adapter_file)
