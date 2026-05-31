"""
Convert Alpaca-format JSONL splits into MLX chat format expected by mlx_lm.lora.

Input:  data/processed/train.jsonl, val.jsonl
Output: training/mlx_train.jsonl, training/mlx_valid.jsonl

MLX expects lines with {"messages": [{"role": "user", ...}, {"role": "assistant", ...}]}

Writes atomically via temp file + rename: a crash mid-conversion leaves the previous
output intact rather than a truncated file.
"""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))
from scrapecoder.config import SYSTEM_PROMPT
from scrapecoder.logging_config import get_logger

log = get_logger("prepare_mlx_data")

PROCESSED_DIR = Path(__file__).parents[1] / "data" / "processed"
TRAINING_DIR = Path(__file__).parent


def alpaca_to_mlx(pair: dict) -> dict:
    user_content = pair["instruction"]
    if pair.get("input", "").strip():
        user_content += f"\n\n{pair['input']}"
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": pair["output"]},
        ]
    }


def convert(split_name: str, required: bool = False):
    src = PROCESSED_DIR / f"{split_name}.jsonl"
    dst_name = "valid.jsonl" if split_name == "val" else f"{split_name}.jsonl"
    dst = TRAINING_DIR / dst_name
    tmp = dst.with_suffix(".jsonl.tmp")

    if not src.exists():
        if required:
            log.error("Required source file missing: %s", src)
            raise SystemExit(
                f"ERROR: {src} not found.\n"
                "Run `python data/processors/quality_filter.py --finalize` first."
            )
        log.warning("Source file not found: %s — skipping %s split", src, split_name)
        return

    log.info("Converting %s → %s", src.name, dst_name)
    count = 0
    skipped = 0
    seen_ids: set[str] = set()  # failsafe: dedup by pair ID

    try:
        with open(src) as f_in, open(tmp, "w") as f_out:
            for lineno, line in enumerate(f_in, 1):
                try:
                    pair = json.loads(line)
                except json.JSONDecodeError as e:
                    log.warning("Malformed JSON at line %d in %s: %s", lineno, src.name, e)
                    skipped += 1
                    continue

                # Failsafe dedup: if quality_filter missed a duplicate, catch it here
                pid = pair.get("id", "")
                if pid and pid in seen_ids:
                    log.warning("Duplicate pair id=%s at line %d — skipping", pid, lineno)
                    skipped += 1
                    continue
                if pid:
                    seen_ids.add(pid)

                mlx_pair = alpaca_to_mlx(pair)
                f_out.write(json.dumps(mlx_pair) + "\n")
                count += 1

    except OSError as e:
        log.error("File I/O error during conversion of %s: %s", split_name, e)
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise

    # Atomic promotion: only rename if write completed successfully
    os.replace(tmp, dst)

    if skipped:
        log.warning("Skipped %d lines (malformed or duplicate) in %s", skipped, src.name)
    log.info("%s → %s: %d pairs written", split_name, dst_name, count)


if __name__ == "__main__":
    convert("train", required=True)
    convert("val", required=False)
    log.info("Done. Ready for: bash training/finetune.sh")
