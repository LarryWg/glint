from collections.abc import Callable
from pathlib import Path

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM, Qwen2TokenizerFast

from src.contracts import read_steps
from src.modal_grpo import refine
from src.modal_sft import distill, fit_draft
from src.training import save_checkpoint


def test_tiny_local_qwen_training_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(13)
    fixture = Path(__file__).with_name("fixtures") / "tiny"
    tokenizer = Qwen2TokenizerFast.from_pretrained(fixture, local_files_only=True)
    config = Qwen2Config.from_pretrained(fixture, local_files_only=True)
    init_model: Callable[[Qwen2Config], Qwen2ForCausalLM] = Qwen2ForCausalLM
    teacher = init_model(config)
    draft = init_model(config)
    examples = distill(teacher, tokenizer, ["abcdef", "ghijk"] * 3, max_new_tokens=8)
    assert len(examples) == 6
    assert not any(p.requires_grad for p in teacher.parameters())
    initial = next(draft.parameters()).detach().clone()
    fit_draft(draft, examples, 5)
    assert not torch.equal(initial, next(draft.parameters()))
    sft = tmp_path / "sft-draft"
    assert save_checkpoint(sft, draft, tokenizer, "sft", 5).steps == 5
    draft = Qwen2ForCausalLM.from_pretrained(sft, local_files_only=True)
    tokenizer = Qwen2TokenizerFast.from_pretrained(sft, local_files_only=True)
    before = next(draft.parameters()).detach().clone()
    metrics = tmp_path / "grpo_metrics.jsonl"
    sampled = refine(
        draft, teacher, tokenizer, ["bca", "cde", "afg", "igh", "eac"], 5, metrics, use_cpu=True
    )
    assert 5 * 8 <= sampled <= 5 * 8 * 8
    rows = read_steps(metrics)
    assert len(rows) == 5
    assert any(row.reward_std > 0 for row in rows)
    assert not torch.equal(before, next(draft.parameters()))
    assert save_checkpoint(tmp_path / "grpo-draft", draft, tokenizer, "grpo", 5).steps == 5


def test_v2_study_budget_rejects_mixed_profiles_and_overrides() -> None:
    import pytest

    from src.modal_grpo import run_options

    assert run_options("prefix-grpo", "study", "grpo", "frozen-sft-prefix", 43, 5) == (
        "study",
        "grpo",
        "frozen-sft-prefix",
    )
    for run, profile, mode, context, steps, k in (
        ("../x", "study", "grpo", "prompt", 43, 8),
        ("fine", "smoke", "grpo", "prompt", 6, 8),
        ("fine", "study", "grpo", "prompt", 5, 8),
        ("fine", "study", "grpo", "prompt", 87, 8),
        ("fine", "smoke", "other", "prompt", 5, 8),
        ("fine", "smoke", "grpo", "unknown", 5, 8),
        ("fine", "smoke", "grpo", "prompt", 5, 9),
    ):
        with pytest.raises(ValueError):
            run_options(run, profile, mode, context, steps, k)
