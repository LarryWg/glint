import json
from dataclasses import dataclass
from hashlib import sha256
from statistics import mean

DEPTHS = (3, 5, 7, 10)
ARMS = ("stock", "initial-sft", "continued-sft", "sampling-fixed-grpo")


def token_digest(ids: tuple[int, ...]) -> str:
    if not ids or any(type(i) is not int or i < 0 for i in ids):
        raise ValueError("Expected nonempty nonnegative token IDs")
    return sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True)
class Context:
    task_id: str
    offset: int
    prompt_ids: tuple[int, ...]
    target_ids: tuple[int, ...]

    def __post_init__(self) -> None:
        token_digest(self.prompt_ids)
        token_digest(self.target_ids)
        if not self.task_id or type(self.offset) is not int or not 0 <= self.offset <= len(self.target_ids) - 10:
            raise ValueError("Expected unique task ID and full ten-token target window")

    @property
    def prefix_sha(self) -> str:
        return token_digest(self.prompt_ids + self.target_ids[:self.offset])


@dataclass(frozen=True)
class Guess:
    arm: str
    task_id: str
    offset: int
    prefix_sha: str
    ids: tuple[int, ...]


def accepted_prefix(oracle: tuple[int, ...], proposals: tuple[int, ...], k: int) -> int:
    if k not in DEPTHS or len(oracle) < k or not 1 <= len(proposals) <= 10:
        raise ValueError("Invalid depth or sequence length")
    token_digest(oracle)
    token_digest(proposals)
    for index, (wanted, guessed) in enumerate(zip(oracle[:k], proposals[:k], strict=False)):
        if wanted != guessed:
            return index
    return min(k, len(proposals))


def paired_report(contexts: list[Context], guesses: list[Guess]) -> dict[str, object]:
    truth = {(c.task_id, c.offset): c for c in contexts}
    if len(truth) != len(contexts) or not truth:
        raise ValueError("Expected unique frozen task/offset keys")
    actual = {(g.arm, g.task_id, g.offset): g for g in guesses}
    expected = {(arm, task, off) for arm in ARMS for task, off in truth}
    if len(actual) != len(guesses) or set(actual) != expected:
        raise ValueError("Incomplete, extra or duplicate paired proposals")
    by_task: dict[str, dict[int, dict[str, list[int]]]] = {}
    for (task, offset), context in truth.items():
        scores = by_task.setdefault(task, {})
        for arm in ARMS:
            guess = actual[arm, task, offset]
            if guess.prefix_sha != context.prefix_sha:
                raise ValueError("Draft and target prefix hashes disagree")
            for k in DEPTHS:
                arms = scores.setdefault(k, {name: [] for name in ARMS})
                arms[arm].append(accepted_prefix(context.target_ids[offset:], guess.ids, k))
    blocks = {
        task: {k: {arm: mean(values) for arm, values in arms.items()} for k, arms in scores.items()}
        for task, scores in sorted(by_task.items())
    }
    aggregate: dict[int, dict[str, float]] = {}
    for k in DEPTHS:
        arm_means = {arm: mean(block[k][arm] for block in blocks.values()) for arm in ARMS}
        aggregate[k] = {
            **arm_means,
            "serial-target-oracle-ceiling": float(k),
            "grpo_minus_continued_sft": arm_means["sampling-fixed-grpo"] - arm_means["continued-sft"],
            "continued_sft_minus_stock": arm_means["continued-sft"] - arm_means["stock"],
        }
    return {
        "scope": "Frozen target-trajectory proxy; not native SGLang acceptance, throughput, or lossless serving.",
        "depths": DEPTHS,
        "paired_task_blocks": len(blocks),
        "contexts": len(contexts),
        "task_equal_weight_mean_matching_draft_tokens": aggregate,
        "per_task": blocks,
    }
