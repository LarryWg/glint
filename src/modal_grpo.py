from __future__ import annotations

import hashlib
import json
import random
import re
import time
from collections.abc import Iterator
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

import modal

from src.contracts import (
    DRAFT_REVISION,
    MBPP_REVISION,
    SEED,
    TARGET_MODEL,
    TARGET_REVISION,
    Step,
    json_text,
    read_steps,
)
from src.modal_sft import MAX_PROMPT_TOKENS, distill, fit_draft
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
from src.training import checkpoint, coding_prompts, save_checkpoint, verified_tokenizer, verify_hardware

if TYPE_CHECKING:
    from transformers import GenerationConfig, Qwen2ForCausalLM, Qwen2TokenizerFast

Mode = Literal["grpo", "continued-sft"]
Context = Literal["prompt", "frozen-sft-prefix", "frozen-sft-interior"]
Profile = Literal["smoke", "study"]
GROUP = 8
BETA = 0.04
PREFIX_TOKENS = 4
INTERIOR_PREFIX_TOKENS = 24
MIN_INTERIOR_TOKENS = 12
DEVICE_HARD_TIMEOUT = 1800
MIN_STUDY_STEPS = 16
MAX_STUDY_STEPS = 86
RUNS_PATH = WEIGHTS / "grpo-runs"
DATA_SPLIT: Literal["validation"] = "validation"

app = modal.App("glint-grpo-v2")
volume = modal.Volume.from_name(VOLUME)


def run_options(
    run_id: str, profile: str, mode: str, context: str, steps: int, proposal_tokens: int
) -> tuple[Profile, Mode, Context]:
    if re.fullmatch(r"[a-z][a-z0-9-]{0,47}", run_id) is None:
        raise ValueError("Use a new run ID made of lowercase letters, digits, and hyphens")
    if type(proposal_tokens) is not int or not 5 <= proposal_tokens <= 8:
        raise ValueError("proposal_tokens must be in 5..8")
    if type(steps) is not int:
        raise ValueError("step count must be an integer")
    if profile == "smoke":
        if not 1 <= steps <= 5:
            raise ValueError("Smoke runs are limited to 1..5 optimizer steps")
    elif profile == "study":
        if not MIN_STUDY_STEPS <= steps <= MAX_STUDY_STEPS:
            raise ValueError(f"Study runs require {MIN_STUDY_STEPS}..{MAX_STUDY_STEPS} steps")
    else:
        raise ValueError("profile must be smoke or study")
    if mode not in ("grpo", "continued-sft") or context not in (
        "prompt", "frozen-sft-prefix", "frozen-sft-interior"
    ):
        raise ValueError("Invalid study mode or context")
    return cast(Profile, profile), cast(Mode, mode), cast(Context, context)


def prompt_tokens(tokenizer: Qwen2TokenizerFast, prompts: list[str]) -> list[list[int]]:
    encoded = [tokenizer.encode(prompt, add_special_tokens=False) for prompt in prompts]
    if not encoded or any(not 1 <= len(tokens) <= MAX_PROMPT_TOKENS for tokens in encoded):
        raise ValueError("Training prompts must fit the untruncated context budget")
    return encoded


def draft_contexts(
    draft: Qwen2ForCausalLM, tokenizer: Qwen2TokenizerFast, prompts: list[str], *, interior: bool = False
) -> list[str]:
    max_prefix_tokens = INTERIOR_PREFIX_TOKENS if interior else PREFIX_TOKENS
    examples = distill(draft, tokenizer, prompts, max_new_tokens=max_prefix_tokens)
    contexts: list[str] = []
    for prompt, (prefix, continuation) in zip(prompts, examples, strict=True):
        if tokenizer.eos_token_id in continuation:
            continuation = continuation[: continuation.index(tokenizer.eos_token_id)]
        if tokenizer.pad_token_id in continuation:
            continuation = continuation[: continuation.index(tokenizer.pad_token_id)]
        if interior and len(continuation) < MIN_INTERIOR_TOKENS:
            raise ValueError("Draft terminated before the training-only interior window")
        if not continuation:
            contexts.append(prompt)
            continue
        joined = tokenizer.decode(
            prefix + continuation, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        if tokenizer.encode(joined, add_special_tokens=False) != prefix + continuation:
            raise ValueError("Draft continuation does not round-trip to the same token prefix")
        contexts.append(joined)
    prompt_tokens(tokenizer, contexts)
    draft.requires_grad_(True)
    return contexts


def score_group(
    verifier: Qwen2ForCausalLM,
    tokenizer: Qwen2TokenizerFast,
    prompts: list[str],
    completion_ids: list[list[int]],
    *,
    proposal_tokens: int,
) -> list[float]:
    import torch
    from torch.nn.utils.rnn import pad_sequence

    from src.rewards import batch_acceptance_rewards

    prefixes = prompt_tokens(tokenizer, prompts)
    if not completion_ids or any(not 1 <= len(ids) <= proposal_tokens for ids in completion_ids):
        raise ValueError("Missing or oversized GRPO completions")
    full = [
        torch.tensor(prefix + answer, dtype=torch.long, device=verifier.device)
        for prefix, answer in zip(prefixes, completion_ids, strict=True)
    ]
    batch = pad_sequence(full, batch_first=True, padding_value=tokenizer.pad_token_id)
    lengths = torch.tensor([seq.numel() for seq in full], device=batch.device)
    mask = torch.arange(batch.shape[1], device=batch.device)[None, :] < lengths[:, None]
    with torch.inference_mode():
        logits = verifier(input_ids=batch, attention_mask=mask, use_cache=False).logits
        return batch_acceptance_rewards(
            logits,
            batch,
            mask,
            [len(p) for p in prefixes],
            proposal_tokens=proposal_tokens,
            eos_token_id=tokenizer.eos_token_id,
        )


@contextmanager
def controlled_rollout_config(
    draft: Qwen2ForCausalLM, rollout_config: GenerationConfig
) -> Iterator[None]:
    original = draft.generation_config
    draft.generation_config = deepcopy(rollout_config)
    try:
        yield
    finally:
        draft.generation_config = original


def refine(
    draft: Qwen2ForCausalLM,
    verifier: Qwen2ForCausalLM,
    tokenizer: Qwen2TokenizerFast,
    prompts: list[str],
    steps: int,
    metrics_path: Path,
    *,
    use_cpu: bool = False,
    proposal_tokens: int = 8,
) -> int:
    import torch
    from datasets import Dataset
    from transformers import TrainerCallback, TrainerControl, TrainerState, TrainingArguments
    from trl.trainer.grpo_config import GRPOConfig
    from trl.trainer.grpo_trainer import GRPOTrainer

    if metrics_path.exists() or not 1 <= steps <= MAX_STUDY_STEPS or not 5 <= proposal_tokens <= 8:
        raise ValueError("Invalid GRPO settings or metrics path exists")
    local_reference = Path(str(draft.config._name_or_path))
    checkpoint(local_reference, "sft")
    prompt_tokens(tokenizer, prompts)
    verifier.train(False).requires_grad_(False)
    tokenizer.padding_side = "left"
    sampled_tokens, sampled_groups, unique_proposals = 0, 0, 0

    def accept(
        prompts: list[str],
        completions: list[str],
        *,
        completion_ids: list[list[int]] | None = None,
        **kwargs: object,
    ) -> list[float]:
        nonlocal sampled_tokens, sampled_groups, unique_proposals
        if (
            completion_ids is None
            or len(prompts) != GROUP
            or len(set(prompts)) != 1
            or len(completions) != GROUP
        ):
            raise ValueError("Expected one group of eight completions sharing a prompt")
        scores = score_group(verifier, tokenizer, prompts, completion_ids, proposal_tokens=proposal_tokens)
        sampled_tokens += sum(map(len, completion_ids))
        sampled_groups += 1
        unique_proposals = len(set(map(tuple, completion_ids)))
        return scores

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
                step=state.global_step,
                mean_accept_length=logs["reward"],
                reward_std=logs["reward_std"],
                frac_reward_zero_std=logs["frac_reward_zero_std"],
                sampled_groups=sampled_groups,
                unique_proposals=unique_proposals,
            )
            if row.mean_accept_length > proposal_tokens:
                raise ValueError("Raw reward exceeds proposal budget")
            with metrics_path.open("a") as stream:
                stream.write(json_text(row) + "\n")

    args = GRPOConfig(
        output_dir=str(metrics_path.parent / "trainer"),
        per_device_train_batch_size=GROUP,
        gradient_accumulation_steps=1,
        steps_per_generation=1,
        num_generations=GROUP,
        num_iterations=1,
        max_prompt_length=None,
        max_completion_length=proposal_tokens,
        learning_rate=1e-6,
        beta=BETA,
        sync_ref_model=False,
        loss_type="grpo",
        scale_rewards="group",
        disable_dropout=True,
        shuffle_dataset=False,
        temperature=0.8,
        top_p=1.0,
        top_k=0,
        repetition_penalty=1.0,
        bf16=not use_cpu,
        use_cpu=use_cpu,
        gradient_checkpointing=False,
        mask_truncated_completions=False,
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
    reference = trainer.ref_model
    if (
        reference is None
        or reference is draft
        or Path(str(reference.config._name_or_path)).resolve() != (local_reference.resolve())
    ):
        raise RuntimeError(
            "Positive beta requires a separate frozen reference from the exact SFT checkpoint"
        )
    reference.train(False).requires_grad_(False)
    if any(
        not torch.equal(initial.detach(), frozen.detach())
        for initial, frozen in zip(draft.parameters(), reference.parameters(), strict=True)
    ):
        raise ValueError("Reference weights differ from the starting policy")
    with controlled_rollout_config(draft, trainer.generation_config):
        trainer.train()
    if (
        trainer.state.global_step != steps
        or len(read_steps(metrics_path)) != steps
        or sampled_groups != steps
    ):
        raise ValueError("Missing GRPO steps or inconsistent rollout group count")
    return sampled_tokens


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prompt_sha256(prompts: list[str]) -> str:
    return hashlib.sha256(
        json.dumps(prompts, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def resolve_sft_source(payload: PanelPayload | None, source_run: str, steps: int) -> Path:
    if payload is None:
        if source_run:
            raise ValueError("Named Stage 1 requires the frozen training panel")
        return SFT_PATH
    if not 1 <= steps <= PROMPT_COUNT:
        raise ValueError("Panel continuation cannot exceed its 64 training prompts")
    return PANEL_SFT_ROOT / panel_run_id(source_run) / "sft-draft"


@app.function(
    image=TRAIN_IMAGE,
    volumes={str(WEIGHTS): volume},
    gpu="A100-80GB",
    cpu=(2, 4),
    memory=(16384, 49152),
    max_containers=1,
    retries=0,
    timeout=DEVICE_HARD_TIMEOUT,
    single_use_containers=True,
)
def train(
    run_id: str, max_steps: int, proposal_tokens: int, profile: str, mode: str, context: str,
    payload: PanelPayload | None = None, source_run: str = "",
) -> None:
    import torch
    from transformers import Qwen2ForCausalLM, set_seed

    run_profile, run_mode, run_context = run_options(
        run_id, profile, mode, context, max_steps, proposal_tokens
    )
    source_path = resolve_sft_source(payload, source_run, max_steps)
    source = checkpoint(source_path, "sft")
    expected_dataset = MBPP_REVISION if payload is None else PANEL_DATASET
    if source.dataset != expected_dataset:
        raise ValueError("Stage 1 checkpoint was trained on a different dataset")
    source_digest = file_sha256(source_path / "model.safetensors")
    if payload is not None:
        provenance: object = json.loads((source_path.parent / "run.json").read_bytes())
        if (
            not isinstance(provenance, dict)
            or provenance.get("protocol") != "glint-panel-sft-v1"
            or provenance.get("run_id") != source_run
            or provenance.get("training_input") != source_identity()
            or provenance.get("seed") != SEED
            or provenance.get("steps") != source.steps
            or provenance.get("checkpoint_weights_sha256") != source_digest
        ):
            raise ValueError("Stage 1 panel provenance mismatch")
    root = RUNS_PATH / run_id
    if root.exists():
        raise FileExistsError("Choose an unused immutable V2 run ID")
    hardware = verify_hardware()
    print(hardware)
    set_seed(SEED)
    tokenizer = verified_tokenizer(source_path)
    prompts = coding_prompts(tokenizer, DATA_SPLIT) if payload is None else panel_prompts(tokenizer, payload)
    random.Random(SEED).shuffle(prompts)
    prompts = prompts[:max_steps]
    original_prompt_hash = prompt_sha256(prompts)
    prompt_tokens(tokenizer, prompts)
    draft = Qwen2ForCausalLM.from_pretrained(
        source_path, local_files_only=True, dtype=torch.float32, device_map="cuda:0", use_safetensors=True
    )
    if run_context in ("frozen-sft-prefix", "frozen-sft-interior"):
        prompts = draft_contexts(draft, tokenizer, prompts, interior=run_context == "frozen-sft-interior")
    verifier = Qwen2ForCausalLM.from_pretrained(
        TARGET_MODEL,
        revision=TARGET_REVISION,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        use_safetensors=True,
    )
    root.mkdir(parents=True)
    torch.cuda.synchronize()
    started = time.perf_counter()
    target_label_seconds: float | None = None
    optimizer_seconds: float | None = None
    if run_mode == "grpo":
        completion_tokens = refine(
            draft,
            verifier,
            tokenizer,
            prompts,
            max_steps,
            root / "grpo_metrics.jsonl",
            proposal_tokens=proposal_tokens,
        )
        stage: Literal["sft", "grpo"] = "grpo"
    else:
        examples = distill(
            verifier, tokenizer, prompts, max_new_tokens=proposal_tokens, fixed_generation=payload is not None
        )
        torch.cuda.synchronize()
        target_label_seconds = time.perf_counter() - started
        del verifier
        torch.cuda.empty_cache()
        optimizer_started = time.perf_counter()
        fit_draft(draft, examples, max_steps, learning_rate=1e-6)
        torch.cuda.synchronize()
        optimizer_seconds = time.perf_counter() - optimizer_started
        completion_tokens = sum(len(answer) for _, answer in examples)
        stage = "sft"
    torch.cuda.synchronize()
    training_wall_seconds = time.perf_counter() - started
    draft.bfloat16()
    destination = root / f"{stage}-draft"
    save_checkpoint(destination, draft, tokenizer, stage, max_steps, dataset=expected_dataset)
    report = {
        "protocol": "glint-training-v2",
        "run_id": run_id,
        "profile": run_profile,
        "mode": run_mode,
        "context": run_context,
        "proposal_tokens": proposal_tokens,
        "beta": BETA if run_mode == "grpo" else None,
        "steps": max_steps,
        "learning_rate": 1e-6,
        "hardware": hardware,
        "training_wall_seconds": training_wall_seconds,
        "target_label_wall_seconds": target_label_seconds,
        "optimizer_wall_seconds": optimizer_seconds,
        "training_wall_scope": "Training and target label generation after model loading/context preparation; excludes checkpointing and remote boot.",
        "training_completion_tokens": completion_tokens,
        "training_completion_token_kind": "on-policy proposals"
        if run_mode == "grpo"
        else "greedy target labels",
        "group_size": GROUP if run_mode == "grpo" else 1,
        "temperature": 0.8 if run_mode == "grpo" else None,
        "rollout_policy": {"top_p": 1.0, "top_k": 0, "repetition_penalty": 1.0}
        if run_mode == "grpo" else None,
        "seed": SEED,
        "mbpp_split": DATA_SPLIT if payload is None else None,
        "mbpp_revision": MBPP_REVISION if payload is None else None,
        "training_input": source_identity() if payload is not None else None,
        "sft_source_run": source_run or None,
        "ordered_base_prompts_sha256": original_prompt_hash,
        "ordered_contexts_sha256": prompt_sha256(prompts),
        "unique_prompts": len(set(prompts)),
        "target_revision": TARGET_REVISION,
        "draft_revision": DRAFT_REVISION,
        "sft_source_steps": source.steps,
        "sft_source_weights_sha256": source_digest,
        "checkpoint_directory": str(destination.relative_to(WEIGHTS)),
        "checkpoint_weights_sha256": file_sha256(destination / "model.safetensors"),
        "comparison_note": "Prompt order, horizon and updates matched; rollout count and compute not matched.",
    }
    (root / "run.json").write_text(json.dumps(report, allow_nan=False, sort_keys=True) + "\n")
    volume.commit()


@app.local_entrypoint()
def main(
    run_id: str,
    max_steps: int = 5,
    proposal_tokens: int = 8,
    profile: str = "smoke",
    mode: str = "grpo",
    context: str = "prompt",
    panel_train: str = "",
    panel_manifest: str = "",
    sft_source: str = "",
    execute: bool = False,
) -> None:
    run_profile, run_mode, _ = run_options(run_id, profile, mode, context, max_steps, proposal_tokens)
    payload = load_panel(panel_train, panel_manifest)
    source_path = resolve_sft_source(payload, sft_source, max_steps)
    run_timeout = 600 if run_profile == "smoke" else DEVICE_HARD_TIMEOUT
    if not execute:
        print(json.dumps({
            "execute": False, "mode": run_mode, "steps": max_steps, "run_id": run_id,
            "proposal_tokens": proposal_tokens, "source": str(source_path), "context": context,
            "max_gpu_seconds": run_timeout,
        }, sort_keys=True))
        return
    train.with_options(timeout=run_timeout).remote(
        run_id, max_steps, proposal_tokens, profile, mode, context, payload, sft_source
    )
    stage = "grpo" if run_mode == "grpo" else "sft"
    base = f"grpo-runs/{run_id}"
    verify_volume(volume, f"{base}/{stage}-draft", max_steps)
    if run_mode == "grpo":
        log = b"".join(volume.read_file(f"/{base}/grpo_metrics.jsonl")).decode()
        if [Step.model_validate_json(line).step for line in log.splitlines()] != list(
            range(1, max_steps + 1)
        ):
            raise ValueError("Committed GRPO metrics are incomplete")
        print(log, end="")
    print(b"".join(volume.read_file(f"/{base}/run.json")).decode(), end="")
