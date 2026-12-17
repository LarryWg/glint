import json
from hashlib import file_digest, sha256
from pathlib import Path
from typing import Literal

import modal

from src.contracts import DRAFT_MODEL, DRAFT_REVISION, StrictRecord
from src.frozen_oracle import ARMS, Context, Guess, paired_report
from src.long_prompts import authored
from src.runtime import TRAIN_BASE, VOLUME, WEIGHTS
from src.training import verified_tokenizer, verify_hardware

EXPECTED = "b2d606a5045e42db17e3e2d91975faa68badea61d134807d23dedf4c77b0b87c"
TASKS = ("GlintLongV2/interval-coverage", "GlintLongV2/inventory")
OFFSETS = (16, 80, 144, 208, 272, 336, 400, 464)
TIMEOUT = 300
CHECKPOINTS = {
    "initial-sft": ("sft-draft", "ef92e02fa211e9f351d2ce08901522aee547df75111d4dc5c4cef82a27399063"),
    "continued-sft": (
        "grpo-runs/v2-proof-sft-k7/sft-draft",
        "36504d42303c004cd2a0eb0b907adb4e1d3a93c36cb3e22871c4a5e41ce5d66a",
    ),
    "sampling-fixed-grpo": (
        "grpo-runs/v2-sampling-only-k7/grpo-draft",
        "3a70389d02b373a5c433e017a1ceb60a0cf66be7cf7623392003259961a11084",
    ),
}
app = modal.App("glint-frozen-oracle-replay")
ORACLE_IMAGE = TRAIN_BASE.env({"HF_HUB_OFFLINE": "1"}).add_local_python_source("src")
volume = modal.Volume.from_name(VOLUME).with_mount_options(read_only=True)


class Projection(StrictRecord):
    capture_sha256: str
    prompt_sha256: str
    targets: list[tuple[str, list[int], Literal["stop", "length"]]]


def load_projection(raw: bytes) -> Projection:
    if sha256(raw).hexdigest() != EXPECTED:
        raise ValueError("Expected exact frozen target-only development capture")
    value = Projection.model_validate_json(raw)
    if tuple(task_id for task_id, _, _ in value.targets) != TASKS:
        raise ValueError("Unexpected frozen target IDs")
    if any(len(ids) <= OFFSETS[-1] + 10 for _, ids, _ in value.targets):
        raise ValueError("Insufficient serial target horizon")
    return value


def build_contexts(projection: Projection, texts: list[str], prompt_ids: list[list[int]]) -> list[Context]:
    raw = json.dumps(texts, ensure_ascii=False, sort_keys=True).encode()
    if sha256(raw).hexdigest() != projection.prompt_sha256:
        raise ValueError("Rendered prompt differs from exact development capture")
    if len(prompt_ids) != len(TASKS) or len({tuple(ids) for ids in prompt_ids}) != len(TASKS):
        raise ValueError("Expected unique encoded prompts")
    return [
        Context(task, offset, tuple(prompt), tuple(target[:-1]))
        for (task, target, _), prompt in zip(projection.targets, prompt_ids, strict=True)
        for offset in OFFSETS
    ]


@app.function(
    image=ORACLE_IMAGE,
    volumes={str(WEIGHTS): volume},
    gpu="A100-80GB",
    cpu=(2, 4),
    memory=(16384, 49152),
    max_containers=1,
    retries=0,
    timeout=TIMEOUT,
)
def replay(raw: bytes) -> str:
    import torch
    from transformers import Qwen2ForCausalLM

    projection = load_projection(raw)
    hardware = verify_hardware()
    canonical = verified_tokenizer()
    texts = []
    for task, prompt in authored()[:2]:
        if task not in TASKS:
            raise ValueError("Expected authored development tasks only")
        text = canonical.apply_chat_template(
            [{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False,
        )
        if not isinstance(text, str):
            raise ValueError("Expected one rendered prompt")
        texts.append(text)
    contexts = build_contexts(projection, texts, [
        canonical.encode(text, add_special_tokens=False) for text in texts
    ])
    ordered_proposals: list[Guess] = []
    provenance: dict[str, str] = {}
    for arm in ARMS:
        if arm == "stock":
            origin = DRAFT_MODEL
            revision = DRAFT_REVISION
            snapshot = WEIGHTS / "cache" / "hub" / "models--Qwen--Qwen2.5-Coder-0.5B-Instruct" / "snapshots"
            path = snapshot / DRAFT_REVISION
            if not path.is_dir():
                raise ValueError("Pinned stock snapshot absent")
        else:
            directory, expected = CHECKPOINTS[arm]
            path = WEIGHTS / directory
            origin, revision = str(path), None
            verified_tokenizer(path)
            with (path / "model.safetensors").open("rb") as weights:
                if file_digest(weights, "sha256").hexdigest() != expected:
                    raise ValueError("Checkpoint weights differ from verified training artifact")
            provenance[arm] = expected
        model = Qwen2ForCausalLM.from_pretrained(
            origin, revision=revision, local_files_only=True, dtype=torch.bfloat16,
            device_map="cuda:0", use_safetensors=True,
        )
        model.eval()
        if arm == "stock":
            with (path / "model.safetensors").open("rb") as weights:
                provenance[arm] = str(revision) + ":" + file_digest(weights, "sha256").hexdigest()
        eos = [canonical.eos_token_id, canonical.pad_token_id]
        with torch.inference_mode():
            for context in contexts:
                prefix = context.prompt_ids + context.target_ids[:context.offset]
                ids = torch.tensor([prefix], dtype=torch.long, device=model.device)
                generated = model.generate(
                    input_ids=ids, attention_mask=torch.ones_like(ids), use_model_defaults=False,
                    max_new_tokens=10, do_sample=False, num_beams=1, eos_token_id=eos,
                    pad_token_id=canonical.pad_token_id, use_cache=True, return_dict_in_generate=False,
                    top_p=1.0, top_k=0, temperature=1.0, repetition_penalty=1.0,
                )[0].tolist()
                if tuple(generated[:len(prefix)]) != prefix:
                    raise ValueError("Model returned different input prefix")
                proposals = tuple(generated[len(prefix):])
                if not 1 <= len(proposals) <= 10 or any(token in eos for token in proposals[:-1]):
                    raise ValueError("Invalid autoregressive draft EOS sequence")
                ordered_proposals.append(Guess(arm, context.task_id, context.offset, context.prefix_sha, proposals))
        del model
        torch.cuda.empty_cache()
    return json.dumps({
        **paired_report(contexts, ordered_proposals),
        "frozen_capture_sha256": projection.capture_sha256,
        "projection_sha256": EXPECTED,
        "checkpoint_provenance": provenance,
        "hardware": hardware,
        "draft_calls": len(ordered_proposals),
        "raw_proposals": [
            {"arm": g.arm, "task_id": g.task_id, "offset": g.offset,
             "prefix_sha": g.prefix_sha, "ids": g.ids}
            for g in ordered_proposals
        ],
    }, sort_keys=True, indent=2)


@app.local_entrypoint()
def main(projection: str = "results/v2-dev/oracle-target-projection.json", execute: bool = False) -> None:
    raw = Path(projection).read_bytes()
    load_projection(raw)
    if execute:
        print(replay.remote(raw))
    else:
        print(json.dumps({"execute": False, "arms": ARMS, "tasks": TASKS, "offsets": OFFSETS,
                          "draft_calls": len(ARMS) * len(TASKS) * len(OFFSETS),
                          "max_gpu_seconds": TIMEOUT, "projection_sha": EXPECTED}, indent=2))
