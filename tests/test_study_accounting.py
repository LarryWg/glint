import json
from hashlib import sha256
from pathlib import Path

import pytest

from src.contracts import GRPO, SFT, Config
from src.modal_bench_v2 import training_accounting
from src.train_panel import source_identity


def test_training_accounting_distinguishes_work_and_rejects_mismatch(tmp_path: Path) -> None:
    comparison_fields = {
        "profile": "study",
        "context": "teacher-prefix",
        "proposal_tokens": 7,
        "steps": 50,
        "learning_rate": 1e-6,
        "seed": 42,
        "mbpp_split": "train",
        "mbpp_revision": "pinned",
        "ordered_base_prompts_sha256": "prompts",
        "ordered_contexts_sha256": "prefixes",
        "target_revision": "target",
        "draft_revision": "draft",
        "sft_source_steps": 100,
        "sft_source_weights_sha256": "parent",
        "training_wall_scope": "post-load training",
    }
    paths: dict[Config, Path] = {}
    for config, mode, stage, seconds, tokens, kind in (
        (SFT, "continued-sft", "sft", 100, 500, "greedy target labels"),
        (GRPO, "grpo", "grpo", 200, 4000, "on-policy proposals"),
    ):
        paths[config] = tmp_path / "grpo-runs" / mode / f"{stage}-draft"
        path = paths[config]
        path.mkdir(parents=True)
        data = config.encode()
        (path / "model.safetensors").write_bytes(data)
        (path.parent / "run.json").write_text(json.dumps({
            **comparison_fields,
            "protocol": "glint-training-v2",
            "run_id": mode,
            "mode": mode,
            "checkpoint_directory": str(path.relative_to(tmp_path)),
            "checkpoint_weights_sha256": sha256(data).hexdigest(),
            "training_wall_seconds": seconds,
            "training_completion_tokens": tokens,
            "training_completion_token_kind": kind,
        }))
    assert training_accounting(paths)["compute_matched"] is False
    path = paths[GRPO] / "model.safetensors"
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="weight digest"):
        training_accounting(paths)
    path.write_bytes(GRPO.encode())
    metadata = paths[GRPO].parent / "run.json"
    metadata.write_text(metadata.read_text().replace("prefixes", "different-contexts"))
    with pytest.raises(ValueError, match="context and update budget"):
        training_accounting(paths)


def test_panel_pair_requires_same_named_cold_start(tmp_path: Path) -> None:
    paths: dict[Config, Path] = {}
    for config, mode, stage in ((SFT, "continued-sft", "sft"), (GRPO, "grpo", "grpo")):
        path = tmp_path / "grpo-runs" / mode / f"{stage}-draft"
        path.mkdir(parents=True)
        paths[config] = path
        (path / "model.safetensors").write_bytes(config.encode())
        report = {
            "protocol": "glint-training-v2", "mode": mode, "run_id": mode,
            "checkpoint_directory": f"grpo-runs/{mode}/{stage}-draft",
            "checkpoint_weights_sha256": sha256(config.encode()).hexdigest(),
            "training_wall_seconds": 1, "training_completion_tokens": 7,
            "training_wall_scope": "training", "training_completion_token_kind": "fixture",
            "profile": "smoke", "context": "frozen-sft-interior", "proposal_tokens": 7, "steps": 5,
            "learning_rate": 1e-6, "seed": 42, "training_input": source_identity(),
            "ordered_base_prompts_sha256": "prompt-hash", "ordered_contexts_sha256": "context-hash",
            "target_revision": "target", "draft_revision": "draft",
            "sft_source_steps": 64, "sft_source_weights_sha256": "source-hash",
            "sft_source_run": "panel-cold",
        }
        (path.parent / "run.json").write_text(json.dumps(report))
    assert training_accounting(paths)["compute_matched"] is False
    line = paths[GRPO].parent / "run.json"
    line.write_text(line.read_text().replace("panel-cold", "another-panel"))
    with pytest.raises(ValueError, match="context and update budget"):
        training_accounting(paths)
