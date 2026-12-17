import os
from pathlib import Path

import modal

WEIGHTS = Path("/weights")
VOLUME = os.environ.get("GLINT_VOLUME", "glint-specdecode-v1")
SFT_PATH = WEIGHTS / "sft-draft"
PANEL_SFT_ROOT = WEIGHTS / "panel-sft-runs"
GRPO_PATH = WEIGHTS / "grpo-draft"
STEPS_PATH = WEIGHTS / "grpo_metrics.jsonl"
SGLANG = "0.5.9"
COMMON = (
    "datasets==4.4.1",
    "transformers==4.57.1",
    "huggingface-hub==0.36.0",
    "pydantic==2.12.5",
    "numpy==2.2.6",
    "safetensors==0.6.2",
    "aiohttp==3.13.3",
)
CACHE = {"HF_HOME": "/weights/cache", "HF_HUB_DISABLE_TELEMETRY": "1", "GLINT_VOLUME": VOLUME}
TRAIN_BASE = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgomp1")
    .pip_install(*COMMON, "torch==2.8.0", "accelerate==1.11.0", "trl==0.24.0")
    .env(CACHE)
)
TRAIN_IMAGE = TRAIN_BASE.add_local_python_source("src")


def verify_volume(volume: modal.Volume, directory: str, steps: int) -> None:
    from src.training import Checkpoint

    files = {Path(e.path).name: e.size for e in volume.listdir(f"/{directory}")}
    expected = ("glint.json", "model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json")
    for name in expected:
        if files.get(name, 0) <= 0:
            raise FileNotFoundError(f"Missing committed file: /weights/{directory}/{name}")
    manifest = Checkpoint.model_validate_json(b"".join(volume.read_file(f"/{directory}/glint.json")))
    if manifest.steps != steps or f"{manifest.stage}-draft" != Path(directory).name:
        raise ValueError("Committed checkpoint metadata disagrees with this run")
    print(f"{VOLUME}: /weights/{directory} ({steps} steps): {files}")
