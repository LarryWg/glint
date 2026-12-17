from pathlib import Path
from typing import TYPE_CHECKING, Literal, Self

from pydantic import PositiveInt, model_validator

from src.contracts import (
    DRAFT_MODEL,
    DRAFT_REVISION,
    MBPP_REVISION,
    TARGET_MODEL,
    TARGET_REVISION,
    StrictRecord,
)

if TYPE_CHECKING:
    from transformers import Qwen2ForCausalLM, Qwen2TokenizerFast

Stage = Literal["sft", "grpo"]


class Checkpoint(StrictRecord):
    stage: Stage
    steps: PositiveInt
    draft: str = DRAFT_REVISION
    target: str = TARGET_REVISION
    dataset: str = MBPP_REVISION

    @model_validator(mode="after")
    def validate_revisions(self) -> Self:
        if (self.draft, self.target, self.dataset) != (DRAFT_REVISION, TARGET_REVISION, MBPP_REVISION):
            raise ValueError("Checkpoint produced with incompatible model or dataset revisions")
        return self


def checkpoint(path: Path, stage: Stage) -> Checkpoint:
    for name in (
        "glint.json",
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "model.safetensors",
    ):
        file = path / name
        if not file.is_file() or not file.stat().st_size:
            raise FileNotFoundError(f"Missing or empty checkpoint file: {file}")
    metadata = Checkpoint.model_validate_json((path / "glint.json").read_bytes())
    if metadata.stage != stage:
        raise ValueError(f"Wrong checkpoint stage at {path}")
    return metadata


def save_checkpoint(
    folder: Path, model: "Qwen2ForCausalLM", tokenizer: "Qwen2TokenizerFast", stage: Stage, steps: int
) -> Checkpoint:
    folder.mkdir()
    model.save_pretrained(folder, safe_serialization=True)
    tokenizer.save_pretrained(folder)
    metadata = Checkpoint(stage=stage, steps=steps)
    (folder / "glint.json").write_text(metadata.model_dump_json() + "\n")
    return checkpoint(folder, stage)


def verify_hardware() -> str:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("This run requires a Modal A100-80GB")
    gpu = torch.cuda.get_device_properties(0)
    if "A100" not in gpu.name or gpu.total_memory < 75 * 1024**3:
        raise RuntimeError(f"Expected an A100-80GB, received {gpu.name}")
    return str(gpu.name)


def coding_prompts(tokenizer: "Qwen2TokenizerFast", split: Literal["train", "validation"]) -> list[str]:
    from datasets import load_dataset

    dataset = load_dataset(
        "google-research-datasets/mbpp", "sanitized", split=split, revision=MBPP_REVISION
    )
    prompts = []
    for example in dataset:
        task = example["prompt"]
        if not isinstance(task, str) or not task.strip():
            raise ValueError("Missing sanitized MBPP prompt")
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": f"Write only Python code, without Markdown.\n{task}"}],
            tokenize=False,
            add_generation_prompt=True,
        )
        if not isinstance(text, str):
            raise ValueError("Tokenizer did not return text")
        prompts.append(text)
    if not prompts:
        raise ValueError(f"Empty sanitized MBPP {split} split")
    return prompts


def verified_tokenizer(draft: Path | None = None) -> "Qwen2TokenizerFast":
    from transformers import Qwen2TokenizerFast

    target = Qwen2TokenizerFast.from_pretrained(TARGET_MODEL, revision=TARGET_REVISION)
    candidate: Qwen2TokenizerFast = (
        Qwen2TokenizerFast.from_pretrained(DRAFT_MODEL, revision=DRAFT_REVISION)
        if draft is None
        else Qwen2TokenizerFast.from_pretrained(draft, local_files_only=True)
    )
    if (
        target.get_vocab() != candidate.get_vocab()
        or target.chat_template != candidate.chat_template
        or target.eos_token_id != candidate.eos_token_id
        or target.pad_token_id != candidate.pad_token_id
    ):
        raise ValueError("Target and draft tokenizer mismatch")
    return candidate
