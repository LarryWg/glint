import pytest

from src.wall_budget import WALL_SCOPE, compare_wall_budget


def study_reports() -> tuple[dict[str, object], dict[str, object]]:
    common: dict[str, object] = {
        "protocol": "glint-training-v2",
        "profile": "study",
        "hardware": "NVIDIA A100-SXM4-80GB",
        "context": "prompt",
        "training_wall_scope": WALL_SCOPE,
        "training_input": {"train_sha256": "frozen"},
        "sft_source_run": "seed",
        "sft_source_weights_sha256": "frozen",
        "sft_source_steps": 64,
        "learning_rate": 1e-6,
        "seed": 42,
        "proposal_tokens": 7,
        "target_revision": "fixed",
        "draft_revision": "fixed",
    }
    return (
        dict(common, mode="grpo", steps=16, unique_prompts=16, ordered_contexts_sha256="short",
             training_completion_tokens=896, training_wall_seconds=20.0),
        dict(common, mode="continued-sft", steps=32, unique_prompts=32, ordered_contexts_sha256="long",
             training_completion_tokens=224, training_wall_seconds=21.0,
             optimizer_wall_seconds=13.0, target_label_wall_seconds=7.0),
    )


def test_wall_matched_is_inclusive_and_not_compute_matched() -> None:
    grpo, sft = study_reports()
    report = compare_wall_budget(grpo, sft)
    assert report["training_wall_budget_matched"] is True
    assert report["compute_matched"] is False
    assert report["same_ordered_contexts"] is False
    assert (report["grpo_steps"], report["sft_steps"]) == (16, 32)
    assert report["sft_other_wall_seconds"] == 1.0
    sft["training_wall_seconds"] = 24.0
    assert compare_wall_budget(grpo, sft)["training_wall_budget_matched"] is False


@pytest.mark.parametrize(("key", "bad"), [
    ("target_label_wall_seconds", float("nan")),
    ("optimizer_wall_seconds", 19.0),
    ("hardware", "Different GPU"),
    ("sft_source_weights_sha256", "wrong ancestor"),
    ("profile", "smoke"),
    ("context", "frozen-sft-interior"),
    ("steps", True),
])
def test_wall_budget_fails_closed(key: str, bad: object) -> None:
    grpo, sft = study_reports()
    sft[key] = bad
    with pytest.raises(ValueError):
        compare_wall_budget(grpo, sft)
