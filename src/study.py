from __future__ import annotations

import math
import random
from collections.abc import Sequence
from statistics import fmean, median
from typing import Literal, Self, get_args

from pydantic import Field, NonNegativeInt, PositiveFloat, PositiveInt, model_validator

from src.contracts import BASE, BASELINE, GRPO, SEED, SFT, Config, StrictRecord
from src.serving import Batch, Observation, Policy

Depth = Literal[3, 5, 7, 10]
Mode = Literal["greedy", "sampled"]
Workload = Literal["humaneval", "long", "stress", "livecodebench"]
DEPTHS: tuple[Depth, ...] = get_args(Depth)
PRIMARY_DEPTH: Depth = 7
PRIMARY_BATCH: Batch = 8
PRIMARY_SPEED_RATIO = 1.1
PRIMARY_MIN_REPEATS = 5


class Cell(StrictRecord):
    config: Config
    depth: Depth | None
    batch: Batch
    mode: Mode
    repeat: NonNegativeInt

    @model_validator(mode="after")
    def validate_depth(self) -> Self:
        if (self.config == BASELINE) != (self.depth is None):
            raise ValueError("Only the baseline has no lookahead")
        return self

    @property
    def seed(self) -> int:
        return SEED + self.repeat


class Study(StrictRecord):
    workload: Workload
    repeats: int = Field(ge=1, le=10)
    batches: list[Batch]
    depths: list[Depth]
    modes: list[Mode]
    max_new_tokens: Literal[256, 512, 1024]
    comparison: Literal["original-sft", "update-matched-sft", "compute-matched-sft"] = "original-sft"

    @model_validator(mode="after")
    def validate_lists(self) -> Self:
        for values in (self.batches, self.depths, self.modes):
            if not values or len(set(values)) != len(values):
                raise ValueError("Cell axes must be nonempty and unique")
        if self.workload == "humaneval" and self.max_new_tokens != 256:
            raise ValueError("HumanEval is the 256-token quality workload")
        if self.workload != "humaneval" and self.max_new_tokens == 256:
            raise ValueError("Long and fixed-length workloads need a 512/1024 token cap")
        return self

    def policy(self, mode: Mode) -> Policy:
        return Policy(
            temperature=0.0 if mode == "greedy" else 0.7,
            max_new_tokens=self.max_new_tokens,
            force_length=self.workload == "stress",
        )

    def groups(self) -> list[list[Cell]]:
        out: list[list[Cell]] = []
        all_axes: list[tuple[Config, Depth | None]] = [(BASELINE, None)]
        all_axes.extend((config, depth) for config in (BASE, SFT, GRPO) for depth in self.depths)
        for repeat in range(self.repeats):
            rng = random.Random(SEED + repeat)
            axes = list(all_axes)
            rng.shuffle(axes)
            for config, depth in axes:
                group = [
                    Cell(config=config, depth=depth, batch=batch, mode=mode, repeat=repeat)
                    for batch in self.batches
                    for mode in self.modes
                ]
                rng.shuffle(group)
                out.append(group)
        return out

    def cells(self) -> list[Cell]:
        return [cell for group in self.groups() for cell in group]

    def order(self, count: int, batch: Batch, repeat: int) -> list[int]:
        if count < 1:
            raise ValueError("Need at least one task")
        order = list(range(count))
        random.Random(SEED + repeat).shuffle(order)
        padded = batch * math.ceil(count / batch)
        return [order[i % count] for i in range(padded)]


class Capture(StrictRecord):
    cell: Cell
    seconds: PositiveFloat
    samples: list[Observation]


class Stats(StrictRecord):
    requests: PositiveInt
    output_tokens: PositiveInt
    tok_per_sec: PositiveFloat
    output_length_p50: PositiveFloat
    output_length_p95: PositiveInt
    ttft_p50_ms: PositiveFloat
    ttft_p95_ms: PositiveFloat
    pooled_itl_ms: PositiveFloat | None
    length_stops: NonNegativeInt
    verifications: NonNegativeInt
    zero_verifications: NonNegativeInt
    native_completion_per_verify: PositiveFloat | None
    native_accepted_per_verify: float | None


def stats(capture: Capture) -> Stats:
    if not capture.samples:
        raise ValueError("Missing measured requests")
    if any(not s.output_ids or s.stop_type is None for s in capture.samples):
        raise ValueError("Missing native output token ID or finish reason")
    speculative = capture.cell.config != BASELINE
    exact = [s for s in capture.samples if s.verifications is not None]
    if not speculative and exact:
        raise ValueError("Missing or unexpected native verification")
    if speculative and any(s.verifications is None and s.tokens != 1 for s in capture.samples):
        raise ValueError("Only a single-token prefill completion may omit verification")
    checks = sum(s.verifications or 0 for s in exact)
    if any(
        s.accepted is None or s.drafted != (s.verifications or 0) * (capture.cell.depth or 0)
        for s in exact
    ):
        raise ValueError("Native drafted-token count disagrees with lookahead")
    lengths = sorted(s.tokens for s in capture.samples)
    ttft = sorted(s.ttft_ns / 1e6 for s in capture.samples)
    gaps = sum(s.gaps for s in capture.samples)
    return Stats(
        requests=len(capture.samples),
        output_tokens=sum(lengths),
        tok_per_sec=sum(lengths) / capture.seconds,
        output_length_p50=median(lengths),
        output_length_p95=lengths[math.ceil(0.95 * len(lengths)) - 1],
        ttft_p50_ms=median(ttft),
        ttft_p95_ms=ttft[math.ceil(0.95 * len(ttft)) - 1],
        pooled_itl_ms=sum(s.decode_ns for s in capture.samples) / (gaps * 1e6) if gaps else None,
        length_stops=sum(s.stop_type == "length" for s in capture.samples),
        verifications=checks,
        zero_verifications=len(capture.samples) - len(exact) if speculative else 0,
        native_completion_per_verify=sum(s.tokens for s in exact) / checks if checks else None,
        native_accepted_per_verify=sum(s.accepted or 0 for s in exact) / checks if checks else None,
    )


def same_greedy_tokens(a: Capture, b: Capture) -> bool:
    if (a.cell.batch, a.cell.mode, a.cell.repeat) != (b.cell.batch, b.cell.mode, b.cell.repeat):
        raise ValueError("Expected paired cells")
    if a.cell.mode != "greedy":
        raise ValueError("Sampled requests have no seed-wise token-equality requirement")
    return all(
        a.output_ids is not None and a.output_ids == b.output_ids and a.stop_type == b.stop_type
        for a, b in zip(a.samples, b.samples, strict=True)
    )


def paired_interval(ratios: Sequence[float]) -> tuple[float, float]:
    if len(ratios) < PRIMARY_MIN_REPEATS or any(not math.isfinite(x) or x <= 0 for x in ratios):
        raise ValueError("Five or more paired positive measured repeats required")
    rng = random.Random(SEED)
    draws = sorted(fmean(rng.choices(ratios, k=len(ratios))) for _ in range(10_000))
    return draws[249], draws[9749]


class Primary(StrictRecord):
    speed_ratio: float | None
    interval_95: tuple[float, float] | None
    greedy_token_equality: bool | None
    natural_length_gate: bool | None
    compute_matched_control: bool
    meets_target: bool


def primary(study: Study, captures: list[Capture]) -> Primary:
    matched = study.comparison == "compute-matched-sft"
    if (
        study.workload not in ("long", "livecodebench") or PRIMARY_DEPTH not in study.depths
        or PRIMARY_BATCH not in study.batches or "greedy" not in study.modes
    ):
        return Primary(
            speed_ratio=None, interval_95=None, greedy_token_equality=None,
            natural_length_gate=None, compute_matched_control=matched, meets_target=False,
        )
    rows = {(c.cell.config, c.cell.depth, c.cell.batch, c.cell.mode, c.cell.repeat): c for c in captures}
    ratios: list[float] = []
    same = True
    lengths = True
    for n in range(study.repeats):
        a = rows[BASELINE, None, PRIMARY_BATCH, "greedy", n]
        b = rows[SFT, PRIMARY_DEPTH, PRIMARY_BATCH, "greedy", n]
        t = rows[GRPO, PRIMARY_DEPTH, PRIMARY_BATCH, "greedy", n]
        refs, trained = stats(b), stats(t)
        same = same and same_greedy_tokens(a, b) and same_greedy_tokens(a, t)
        lengths = lengths and refs.output_length_p50 >= 512 and refs.length_stops < refs.requests
        ratios.append(trained.tok_per_sec / refs.tok_per_sec)
    point = fmean(ratios)
    interval = paired_interval(ratios) if len(ratios) >= PRIMARY_MIN_REPEATS else None
    return Primary(
        speed_ratio=point, interval_95=interval, greedy_token_equality=same, natural_length_gate=lengths,
        compute_matched_control=matched,
        meets_target=matched and same and lengths and interval is not None and interval[0] > 1
        and point >= PRIMARY_SPEED_RATIO,
    )
