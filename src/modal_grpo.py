from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import modal

from src.contracts import SEED, TARGET_MODEL, TARGET_REVISION, Step, json_text, read_steps
from src.runtime import GRPO_PATH, SFT_PATH, STEPS_PATH, TRAIN_IMAGE, VOLUME, WEIGHTS, verify_volume
from src.training import checkpoint, coding_prompts, save_checkpoint, verified_tokenizer, verify_hardware

if TYPE_CHECKING:
    from transformers import Qwen2ForCausalLM, Qwen2TokenizerFast

app = modal.App("glint-grpo")
volume = modal.Volume.from_name(VOLUME)


def score_group(
    verifier: Qwen2ForCausalLM,
    tokenizer: Qwen2TokenizerFast,
    prompts: list[str],
    completion_ids: list[list[int]],
) -> list[float]:
    import torch
    from torch.nn.utils.rnn import pad_sequence

    from src.rewards import compute_acceptance_reward

    prefixes = [tokenizer.encode(prompt, add_special_tokens=False) for prompt in prompts]
    full = [
        torch.tensor(prefix + answer, dtype=torch.long, device=verifier.device)
        for prefix, answer in zip(prefixes, completion_ids, strict=True)
    ]
    if not full or any(not ids for ids in completion_ids):
        raise ValueError("Missing GRPO completions")
    batch = pad_sequence(full, batch_first=True, padding_value=tokenizer.pad_token_id)
    lengths = torch.tensor([seq.numel() for seq in full], device=batch.device)
    mask = torch.arange(batch.shape[1], device=batch.device)[None, :] < lengths[:, None]
    with torch.inference_mode():
        logits = verifier(input_ids=batch, attention_mask=mask, use_cache=False).logits
        return [
            compute_acceptance_reward(row[: seq.numel()], seq, len(prefix))
            for row, seq, prefix in zip(logits, full, prefixes, strict=True)
        ]


def refine(
    draft: Qwen2ForCausalLM,
    verifier: Qwen2ForCausalLM,
    tokenizer: Qwen2TokenizerFast,
    prompts: list[str],
    steps: int,
    metrics_path: Path,
    *,
    use_cpu: bool = False,
) -> None:
    from datasets import Dataset
    from transformers import TrainerCallback, TrainerControl, TrainerState, TrainingArguments
    from trl.trainer.grpo_config import GRPOConfig
    from trl.trainer.grpo_trainer import GRPOTrainer

    verifier.train(False).requires_grad_(False)
    tokenizer.padding_side = "left"

    def accept(
        prompts: list[str],
        completions: list[str],
        *,
        completion_ids: list[list[int]] | None = None,
        **kwargs: object,
    ) -> list[float]:
        if completion_ids is None or len(prompts) != 8 or len(completions) != 8:
            raise ValueError("Expected a single group of eight completions")
        return score_group(verifier, tokenizer, prompts, completion_ids)

    class RewardLog(TrainerCallback):
        def on_log(
            self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs: object
        ) -> None:
            logs = kwargs["logs"]
            if not isinstance(logs, dict):
                raise ValueError("Expected TRL metrics")
            if "train_runtime" in logs:
                return
            row = Step(
                step=state.global_step, mean_accept_length=logs["reward"], reward_std=logs["reward_std"]
            )
            with metrics_path.open("a") as stream:
                stream.write(json_text(row) + "\n")

    if metrics_path.exists() or steps < 1:
        raise ValueError("Choose a fresh metrics path and a positive step count")
    args = GRPOConfig(
        output_dir=str(metrics_path.parent / "trainer"),
        per_device_train_batch_size=8,
        gradient_accumulation_steps=1,
        num_generations=8,
        max_prompt_length=None,
        max_completion_length=32,
        learning_rate=1e-6,
        beta=0.0,
        temperature=0.8,
        bf16=not use_cpu,
        use_cpu=use_cpu,
        gradient_checkpointing=False,
        max_steps=steps,
        logging_steps=1,
        logging_nan_inf_filter=False,
        save_strategy="no",
        report_to="none",
        seed=SEED,
        data_seed=SEED,
    )
    trainer = GRPOTrainer(
        model=draft,
        args=args,
        train_dataset=Dataset.from_dict({"prompt": prompts}),
        processing_class=tokenizer,
        reward_funcs=accept,
        callbacks=[RewardLog()],
    )
    trainer.train()
    if trainer.state.global_step != steps or len(read_steps(metrics_path)) != steps:
        raise ValueError("Missing GRPO steps")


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

    checkpoint(SFT_PATH, "sft")
    if GRPO_PATH.exists() or STEPS_PATH.exists() or max_steps <= 0:
        raise ValueError("GRPO output already exists or invalid step count")
    print(verify_hardware())
    set_seed(SEED)
    tokenizer = verified_tokenizer(SFT_PATH)
    prompts = coding_prompts(tokenizer, "validation")
    draft = Qwen2ForCausalLM.from_pretrained(
        SFT_PATH, local_files_only=True, dtype=torch.float32, device_map="cuda:0", use_safetensors=True
    )
    verifier = Qwen2ForCausalLM.from_pretrained(
        TARGET_MODEL,
        revision=TARGET_REVISION,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        use_safetensors=True,
    )
    refine(draft, verifier, tokenizer, prompts, max_steps, STEPS_PATH)
    draft.bfloat16()
    save_checkpoint(GRPO_PATH, draft, tokenizer, "grpo", max_steps)
    volume.commit()


@app.local_entrypoint()
def main(max_steps: int = 43) -> None:
    if max_steps < 1:
        raise ValueError("max_steps must be positive")
    train.with_options(timeout=600 if max_steps <= 5 else 3600).remote(max_steps)
    verify_volume(volume, "grpo-draft", max_steps)
    log = b"".join(volume.read_file("/grpo_metrics.jsonl")).decode()
    if [Step.model_validate_json(line).step for line in log.splitlines()] != list(range(1, max_steps + 1)):
        raise ValueError("Committed GRPO metrics are incomplete")
    print(log, end="")
