"""
Fuse LoRA adapters into the base model and upload to HuggingFace Hub.

Usage:
    python training/upload_to_hub.py --repo your-username/scrapecoder-qwen25-7b
"""

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

MLX_FUSE = str(Path(sys.executable).parent / "mlx_lm.fuse")

sys.path.insert(0, str(Path(__file__).parents[1]))
from scrapecoder.logging_config import get_logger

log = get_logger("upload_to_hub")

BASE_MODEL = "mlx-community/Qwen2.5-Coder-7B-Instruct-4bit"
ADAPTERS = Path(__file__).parent / "adapters"
FUSED_DIR = Path(__file__).parent / "fused_model"


def fuse(adapter_file: Path | None = None):
    if not ADAPTERS.exists():
        log.error("Adapter directory not found: %s", ADAPTERS)
        raise SystemExit("Run training/finetune.sh first.")

    tmp_dir = None
    adapter_path = ADAPTERS

    if adapter_file is not None:
        src = ADAPTERS / adapter_file if not adapter_file.is_absolute() else adapter_file
        if not src.exists():
            log.error("Adapter file not found: %s", src)
            raise SystemExit(1)
        tmp_dir = Path(tempfile.mkdtemp(prefix="mlx_fuse_"))
        shutil.copy2(src, tmp_dir / "adapters.safetensors")
        shutil.copy2(ADAPTERS / "adapter_config.json", tmp_dir / "adapter_config.json")
        adapter_path = tmp_dir
        log.info("Using checkpoint: %s", src.name)

    log.info("Fusing adapters from %s", adapter_path)
    log.warning("--dequantize produces a full-precision model (~14GB). Ensure you have free disk space.")
    log.info("Fusing into: %s (this will take several minutes)", FUSED_DIR)

    result = subprocess.run(
        [
            MLX_FUSE,
            "--model", BASE_MODEL,
            "--adapter-path", str(adapter_path),
            "--save-path", str(FUSED_DIR),
            "--dequantize",
        ],
        capture_output=True,
        text=True,
    )

    if tmp_dir is not None:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    if result.stdout:
        for line in result.stdout.splitlines():
            log.info("[mlx_fuse] %s", line)
    if result.returncode != 0:
        log.error("Fuse failed (exit %d):\n%s", result.returncode, result.stderr)
        raise SystemExit(1)

    fused_files = list(FUSED_DIR.iterdir()) if FUSED_DIR.exists() else []
    log.info("Fuse complete. Output files (%d):", len(fused_files))
    for f in fused_files:
        log.info("  %s (%.1f MB)", f.name, f.stat().st_size / 1e6)


def upload(repo: str):
    if not FUSED_DIR.exists():
        log.error("Fused model directory not found: %s", FUSED_DIR)
        raise SystemExit("Run without --skip-fuse first.")

    log.info("Target repository: https://huggingface.co/%s", repo)
    confirm = input(f"Upload to https://huggingface.co/{repo}? [y/N]: ").strip().lower()
    if confirm != "y":
        log.info("Upload aborted by user.")
        return

    from huggingface_hub import HfApi

    api = HfApi()
    log.info("Creating/verifying HuggingFace repo: %s", repo)
    api.create_repo(repo, exist_ok=True)

    log.info("Uploading model folder to %s...", repo)
    api.upload_large_folder(
        folder_path=str(FUSED_DIR),
        repo_id=repo,
        repo_type="model",
    )
    log.info("Upload complete: https://huggingface.co/%s", repo)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True, help="HuggingFace repo ID, e.g. username/scrapecoder-qwen25-7b")
    parser.add_argument("--skip-fuse", action="store_true", help="Skip fusing (already done)")
    parser.add_argument("--adapter-file", default=None, help="Specific adapter checkpoint to fuse, e.g. 0000400_adapters.safetensors")
    args = parser.parse_args()

    if not args.skip_fuse:
        fuse(Path(args.adapter_file) if args.adapter_file else None)
    upload(args.repo)
