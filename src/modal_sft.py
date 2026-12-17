from __future__ import annotations

import hashlib
import json
import random
from typing import TYPE_CHECKING

import modal

from src.contracts import DRAFT_MODEL, DRAFT_REVISION, MBPP_REVISION, SEED, TARGET_MODEL, TARGET_REVISION
from src.runtime import PANEL_SFT_ROOT, SFT_PATH, TRAIN_IMAGE, VOLUME, WEIGHTS, verify_volume
from src.train_panel import (
    PANEL_DATASET,
    PROMPT_COUNT,
    PanelPayload,
    load_panel,
    panel_prompts,
    panel_run_id,
    source_identity,
)
from src.training import coding_prompts, save_checkpoint, verified_tokenizer, verify_hardware

if TYPE_CHECKING:
    from transformers import Qwen2ForCausalLM, Qwen2TokenizerFast

MAX_SFT_STEPS = 120
MAX_PROMPT_TOKENS = 512
ORIGINAL_COMPLETION_CAP = 192
PANEL_COMPLETION_CAPS = (192, 512, 1024)

app = modal.App("glint-sft")
volume = modal.Volume.from_name(VOLUME, create_if_missing=True)


def distill(
    teacher: Qwen2ForCausalLM,
    tokenizer: Qwen2TokenizerFast,
    prompts: list[str],
    max_new_tokens: int = ORIGINAL_COMPLETION_CAP,
    *, fixed_generation: bool = False,
) -> list[tuple[list[int], list[int]]]:
    import torch

    if not prompts or not 1 <= max_new_tokens <= max(PANEL_COMPLETION_CAPS):
        raise ValueError("Distillation requires a bounded non-empty workload")
    if any(
        not 1 <= len(tokenizer.encode(p, add_special_tokens=False)) <= MAX_PROMPT_TOKENS for p in prompts
    ):
        raise ValueError("Distillation prompt exceeds the untruncated context budget")
    teacher.train(False).requires_grad_(False)
    examples = []
    for start in range(0, len(prompts), 8):
        batch = tokenizer(
            prompts[start : start + 8],
            add_special_tokens=False,
            padding=True,
            padding_side="left",
            return_tensors="pt",
        ).to(teacher.device)
        with torch.inference_mode():
            output = teacher.generate(
                **batch,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                repetition_penalty=1.0,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                use_model_defaults=False if fixed_generation else None,
            )
        width = batch.input_ids.shape[1]
        for ids, mask, answer in zip(batch.input_ids, batch.attention_mask, output[:, width:], strict=True):
            prompt = ids[mask.bool()].tolist()
            completion = answer.tolist()
            if tokenizer.eos_token_id in completion:
                completion = completion[: completion.index(tokenizer.eos_token_id) + 1]
            if not completion:
                raise ValueError("Teacher produced no completion")
            if max(completion) >= len(tokenizer):
                raise ValueError("Teacher emitted a token outside the common vocabulary")
            examples.append((prompt, completion))
    return examples


def fit_draft(
    draft: Qwen2ForCausalLM,
    examples: list[tuple[list[int], list[int]]],
    steps: int,
    *,
    learning_rate: float = 1e-5,
) -> None:
    import torch

    if not examples or steps < 1:
        raise ValueError("Empty distillation run")
    draft.train()
    optimizer = torch.optim.AdamW(draft.parameters(), lr=learning_rate)
    for step in range(steps):
        prompt, answer = examples[step % len(examples)]
        inputs = torch.tensor([prompt + answer], device=draft.device)
        targets = inputs.clone()
        targets[:, : len(prompt)] = -100
        optimizer.zero_grad(set_to_none=True)
        loss = draft(input_ids=inputs, labels=targets, use_cache=False).loss
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite SFT loss at step {step + 1}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(draft.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        print(f"step={step + 1} loss={loss.item():.6f}")


def validate_sft_options(max_steps: int, run_id: str, payload: PanelPayload | None, completion_cap: int) -> None:
    if not 1 <= max_steps <= MAX_SFT_STEPS:
        raise ValueError(f"max_steps must be in 1..{MAX_SFT_STEPS}")
    if payload is None:
        if run_id or completion_cap != ORIGINAL_COMPLETION_CAP:
            raise ValueError("Named Stage 1 and non-default lengths require a verified panel")
        return
    panel_run_id(run_id)
    if max_steps > PROMPT_COUNT or completion_cap not in PANEL_COMPLETION_CAPS:
        raise ValueError("Panel Stage 1 requires at most 64 prompts and a fixed completion cap")


@app.function(
    image=TRAIN_IMAGE,
    volumes={str(WEIGHTS): volume},
    gpu="A100-80GB",
    cpu=(2, 4),
    memory=(16384, 49152),
    max_containers=1,
    retries=0,
    timeout=3600,
    single_use_containers=True,
)
def train(
    max_steps: int, run_id: str = "", payload: PanelPayload | None = None,
    completion_cap: int = ORIGINAL_COMPLETION_CAP,
) -> None:
    import torch
    from transformers import Qwen2ForCausalLM, set_seed

    validate_sft_options(max_steps, run_id, payload, completion_cap)
    destination = SFT_PATH if payload is None else PANEL_SFT_ROOT / run_id / "sft-draft"
    output_exists = destination.exists() if payload is None else destination.parent.exists()
    if output_exists:
        raise FileExistsError("Choose an unused immutable SFT output")
    print(verify_hardware())
    set_seed(SEED)
    tokenizer = verified_tokenizer()
    prompts = coding_prompts(tokenizer, "train") if payload is None else panel_prompts(tokenizer, payload)
    random.Random(SEED).shuffle(prompts)
    teacher = Qwen2ForCausalLM.from_pretrained(
        TARGET_MODEL,
        revision=TARGET_REVISION,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        use_safetensors=True,
    )
    selected = prompts[:max_steps]
    examples = distill(
        teacher, tokenizer, selected, max_new_tokens=completion_cap, fixed_generation=payload is not None
    )
    del teacher
    torch.cuda.empty_cache()
    draft = Qwen2ForCausalLM.from_pretrained(
        DRAFT_MODEL, revision=DRAFT_REVISION, dtype=torch.float32, device_map="cuda:0", use_safetensors=True
    )
    fit_draft(draft, examples, max_steps)
    draft.bfloat16()
    if payload is not None:
        destination.parent.mkdir(parents=True)
    save_checkpoint(
        destination, draft, tokenizer, "sft", max_steps,
        dataset=MBPP_REVISION if payload is None else PANEL_DATASET,
    )
    if payload is not None:
        with (destination / "model.safetensors").open("rb") as weights:
            checkpoint_digest = hashlib.file_digest(weights, "sha256").hexdigest()
        report = {
            "protocol": "glint-panel-sft-v1",
            "run_id": run_id,
            "training_input": source_identity(),
            "seed": SEED,
            "steps": max_steps,
            "checkpoint_weights_sha256": checkpoint_digest,
            "ordered_base_prompts_sha256": hashlib.sha256(
                json.dumps(selected, ensure_ascii=False, separators=(",", ":")).encode()
            ).hexdigest(),
            "completion_cap": completion_cap,
            "generation": "greedy; no checkpoint sampling or repetition defaults",
            "teacher_completion_lengths": [len(answer) for _, answer in examples],
        }
        (destination.parent / "run.json").write_text(json.dumps(report, sort_keys=True) + "\n")
    volume.commit()


@app.local_entrypoint()
def main(
    max_steps: int = MAX_SFT_STEPS, run_id: str = "", panel_train: str = "", panel_manifest: str = "",
    completion_cap: int = ORIGINAL_COMPLETION_CAP, execute: bool = False,
) -> None:
    payload = load_panel(panel_train, panel_manifest)
    validate_sft_options(max_steps, run_id, payload, completion_cap)
    run_timeout = 600 if max_steps <= 5 else (1800 if payload is not None else 3600)
    destination = SFT_PATH if payload is None else PANEL_SFT_ROOT / run_id / "sft-draft"
    if not execute:
        print(json.dumps({
            "execute": False, "stage": "sft", "steps": max_steps, "destination": str(destination),
            "completion_cap": completion_cap, "max_gpu_seconds": run_timeout,
        }, sort_keys=True))
        return
    train.with_options(timeout=run_timeout).remote(max_steps, run_id, payload, completion_cap)
    verify_volume(volume, str(destination.relative_to(WEIGHTS)), max_steps)
    if payload is not None:
        print(b"".join(volume.read_file(f"/{destination.parent.relative_to(WEIGHTS)}/run.json")).decode(), end="")
