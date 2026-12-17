from __future__ import annotations

import random
from typing import TYPE_CHECKING

import modal

from src.contracts import DRAFT_MODEL, DRAFT_REVISION, SEED, TARGET_MODEL, TARGET_REVISION
from src.runtime import SFT_PATH, TRAIN_IMAGE, VOLUME, WEIGHTS, verify_volume
from src.training import coding_prompts, save_checkpoint, verified_tokenizer, verify_hardware

if TYPE_CHECKING:
    from transformers import Qwen2ForCausalLM, Qwen2TokenizerFast

app = modal.App("glint-sft")
volume = modal.Volume.from_name(VOLUME, create_if_missing=True)


def distill(
    teacher: Qwen2ForCausalLM,
    tokenizer: Qwen2TokenizerFast,
    prompts: list[str],
    max_new_tokens: int = 192,
) -> list[tuple[list[int], list[int]]]:
    import torch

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
            )
        width = batch.input_ids.shape[1]
        for ids, mask, answer in zip(batch.input_ids, batch.attention_mask, output[:, width:], strict=True):
            prompt = ids[mask.bool()].tolist()
            completion = answer.tolist()
            if tokenizer.pad_token_id in completion:
                completion = completion[: completion.index(tokenizer.pad_token_id)]
            if not completion or completion[0] == tokenizer.eos_token_id:
                raise ValueError("Teacher produced no completion")
            if max(completion) >= len(tokenizer):
                raise ValueError("Teacher emitted a token outside the common vocabulary")
            examples.append((prompt, completion))
    return examples


def fit_draft(draft: Qwen2ForCausalLM, examples: list[tuple[list[int], list[int]]], steps: int) -> None:
    import torch

    if not examples or steps < 1:
        raise ValueError("Empty distillation run")
    draft.train()
    optimizer = torch.optim.AdamW(draft.parameters(), lr=1e-5)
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
def train(max_steps: int) -> None:
    import torch
    from transformers import Qwen2ForCausalLM, set_seed

    if SFT_PATH.exists() or max_steps <= 0:
        raise ValueError("Choose a fresh GLINT_VOLUME and a positive step count")
    print(verify_hardware())
    set_seed(SEED)
    tokenizer = verified_tokenizer()
    prompts = coding_prompts(tokenizer, "train")
    random.Random(SEED).shuffle(prompts)
    teacher = Qwen2ForCausalLM.from_pretrained(
        TARGET_MODEL,
        revision=TARGET_REVISION,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        use_safetensors=True,
    )
    examples = distill(teacher, tokenizer, prompts[:max_steps])
    del teacher
    torch.cuda.empty_cache()
    draft = Qwen2ForCausalLM.from_pretrained(
        DRAFT_MODEL, revision=DRAFT_REVISION, dtype=torch.float32, device_map="cuda:0", use_safetensors=True
    )
    fit_draft(draft, examples, max_steps)
    draft.bfloat16()
    save_checkpoint(SFT_PATH, draft, tokenizer, "sft", max_steps)
    volume.commit()


@app.local_entrypoint()
def main(max_steps: int = 120) -> None:
    if max_steps < 1:
        raise ValueError("max_steps must be positive")
    train.with_options(timeout=600 if max_steps <= 5 else 3600).remote(max_steps)
    verify_volume(volume, "sft-draft", max_steps)
