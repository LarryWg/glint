import argparse
import json
import math
from pathlib import Path

WALL_SCOPE = (
    "Training and target label generation after model loading/context preparation; "
    "excludes checkpointing and remote boot."
)
TOLERANCE = 0.1


def positive_seconds(report: dict[str, object], key: str) -> float:
    value = report.get(key)
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        raise ValueError(f"Missing {key}")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"Invalid {key}")
    return float(value)


def compare_wall_budget(grpo: dict[str, object], sft: dict[str, object]) -> dict[str, object]:
    for report, mode in ((grpo, "grpo"), (sft, "continued-sft")):
        if (
            report.get("protocol") != "glint-training-v2"
            or report.get("profile") != "study"
            or report.get("mode") != mode
            or report.get("context") != "prompt"
            or report.get("training_wall_scope") != WALL_SCOPE
            or report.get("hardware") != "NVIDIA A100-SXM4-80GB"
            or not isinstance(report.get("training_input"), dict)
        ):
            raise ValueError("Expected a pinned same-A100, panel-study continuation from raw prompts")
        for key in ("steps", "training_completion_tokens", "unique_prompts"):
            value = report.get(key)
            if type(value) is not int or value <= 0:
                raise ValueError(f"Invalid {key}")
    for key in (
        "training_input", "sft_source_run", "sft_source_weights_sha256", "sft_source_steps",
        "learning_rate", "seed", "proposal_tokens", "target_revision", "draft_revision",
    ):
        if grpo.get(key) is None or grpo[key] != sft.get(key):
            raise ValueError(f"Training arms disagree on {key}")
    label = positive_seconds(sft, "target_label_wall_seconds")
    optimizer = positive_seconds(sft, "optimizer_wall_seconds")
    grpo_total = positive_seconds(grpo, "training_wall_seconds")
    sft_total = positive_seconds(sft, "training_wall_seconds")
    if label + optimizer > sft_total + 1e-9:
        raise ValueError("Supervised phase times exceed inclusive measured time")
    ratio = sft_total / grpo_total
    return {
        "comparison": "training-wall-budget-sft",
        "scope": WALL_SCOPE,
        "relative_tolerance": TOLERANCE,
        "training_wall_budget_matched": 1 - TOLERANCE <= ratio <= 1 + TOLERANCE,
        "compute_matched": False,
        "sft_to_grpo_wall_ratio": ratio,
        "grpo_combined_wall_seconds": grpo_total,
        "sft_combined_wall_seconds": sft_total,
        "sft_target_label_wall_seconds": label,
        "sft_optimizer_wall_seconds": optimizer,
        "sft_other_wall_seconds": max(0.0, sft_total - label - optimizer),
        "grpo_steps": grpo["steps"],
        "sft_steps": sft["steps"],
        "grpo_unique_prompts": grpo["unique_prompts"],
        "sft_unique_prompts": sft["unique_prompts"],
        "grpo_sampled_proposal_tokens": grpo["training_completion_tokens"],
        "sft_generated_label_tokens": sft["training_completion_tokens"],
        "same_ordered_contexts": grpo.get("ordered_contexts_sha256") is not None
        and grpo["ordered_contexts_sha256"] == sft.get("ordered_contexts_sha256"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare inclusive training wall budgets; not FLOPs")
    parser.add_argument("grpo", type=Path)
    parser.add_argument("sft", type=Path)
    args = parser.parse_args()
    report = compare_wall_budget(json.loads(args.grpo.read_bytes()), json.loads(args.sft.read_bytes()))
    print(json.dumps(report, allow_nan=False, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
