import json
from pathlib import Path
from typing import Annotated, Literal, Self, get_args

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeFloat,
    PositiveFloat,
    PositiveInt,
    model_validator,
)

Config = Literal["7B_baseline", "7B_base_draft", "7B_sft_draft", "7B_grpo_draft"]
CONFIGS: tuple[Config, ...] = get_args(Config)
BATCHES = (1, 8, 32)
BASELINE, BASE, SFT, GRPO = CONFIGS
SEED = 42
DRAFT_MODEL = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
TARGET_MODEL = "Qwen/Qwen2.5-Coder-7B-Instruct"
DRAFT_REVISION = "ea3f2471cf1b1f0db85067f1ef93848e38e88c25"
TARGET_REVISION = "c03e6d358207e414f1eca0bb1891e29f1db0e242"
MBPP_REVISION = "4bb6404fdc6cacfda99d4ac4205087b89d32030c"
EVAL_REVISION = "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544"


class StrictRecord(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False, frozen=True)


class Step(StrictRecord):
    step: PositiveInt
    mean_accept_length: Annotated[float, Field(ge=0, le=32)]
    reward_std: NonNegativeFloat
    frac_reward_zero_std: Annotated[float, Field(ge=0, le=1)] | None = None
    sampled_groups: PositiveInt | None = None
    unique_proposals: Annotated[int, Field(ge=1, le=8)] | None = None


class Measurement(StrictRecord):
    config: Config
    batch_size: Literal[1, 8, 32]
    tok_per_sec: PositiveFloat
    mean_accept_length: PositiveFloat | None
    ttft_ms: PositiveFloat
    itl_ms: PositiveFloat
    pass_at_1: Annotated[float, Field(ge=0, le=1)]
    passed: list[str]
    request_count: PositiveInt
    output_tokens: PositiveInt
    repeat_changes: Annotated[int, Field(ge=0)] = 0
    prefill_only: Annotated[int, Field(ge=0)] = 0
    seconds: PositiveFloat

    @model_validator(mode="after")
    def validate_metrics(self) -> Self:
        if (self.config == BASELINE) != (self.mean_accept_length is None):
            raise ValueError("Only the no-draft baseline has no speculative acceptance length")
        if self.prefill_only >= self.request_count or (self.config == BASELINE and self.prefill_only):
            raise ValueError("Invalid prefill-only count or no verification steps")
        if self.request_count % self.batch_size:
            raise ValueError("A reported batch must be full")
        if len(set(self.passed)) != len(self.passed):
            raise ValueError("Duplicate passing tasks")
        if abs(self.output_tokens / self.seconds - self.tok_per_sec) > 1e-6 * self.tok_per_sec:
            raise ValueError("Token rate disagrees with elapsed time")
        return self


class Report(StrictRecord):
    source: Literal["modal", "synthetic"]
    hardware: str
    sglang_version: str
    task_ids: list[str]
    measurements: list[Measurement]
    sft_steps: PositiveInt
    grpo_steps: PositiveInt
    target_revision: str = TARGET_REVISION
    draft_revision: str = DRAFT_REVISION
    evaluation_revision: str = EVAL_REVISION

    @model_validator(mode="after")
    def validate_report(self) -> Self:
        identities = {(r.config, r.batch_size) for r in self.measurements}
        expected = {(config, batch) for config in CONFIGS for batch in BATCHES}
        if identities != expected or len(identities) != len(self.measurements):
            raise ValueError("Expected each configuration and batch size exactly once")
        task_count = len(self.task_ids)
        if task_count == 0 or len(set(self.task_ids)) != task_count:
            raise ValueError("Expected unique evaluation tasks")
        if self.source == "modal":
            if "A100" not in self.hardware or self.task_ids != [
                f"HumanEval/{i}" for i in range(task_count)
            ]:
                raise ValueError("Expected A100 hardware and the ordered HumanEval test slice")
            if (self.target_revision, self.draft_revision, self.evaluation_revision) != (
                TARGET_REVISION,
                DRAFT_REVISION,
                EVAL_REVISION,
            ):
                raise ValueError("Unexpected model or evaluation revision")
        for r in self.measurements:
            if not set(r.passed).issubset(self.task_ids) or len(r.passed) / task_count != r.pass_at_1:
                raise ValueError("pass@1 does not match the paired task IDs")
            if r.repeat_changes > r.request_count - task_count:
                raise ValueError("Invalid repeat divergence count")
            if r.request_count != 32 * ((task_count + 31) // 32):
                raise ValueError("Expected identical request counts rounded up to 32")
        return self

    def get(self, config: Config, batch: int) -> Measurement:
        return next(m for m in self.measurements if m.config == config and m.batch_size == batch)

    def acceptance(self, config: Config, batch: int) -> float:
        value = self.get(config, batch).mean_accept_length
        if value is None:
            raise ValueError(f"No speculative acceptance metric for {config}")
        return value

    @property
    def same_pass_results(self) -> bool:
        return all(set(m.passed) == set(self.measurements[0].passed) for m in self.measurements)

    @property
    def meets_claim(self) -> bool:
        return (
            self.source == "modal"
            and bool(self.measurements[0].passed)
            and self.same_pass_results
            and all(self.acceptance(GRPO, b) > self.acceptance(BASE, b) for b in BATCHES)
        )


def read_steps(path: Path) -> list[Step]:
    data = [Step.model_validate_json(row) for row in path.read_text().splitlines()]
    if not data or [s.step for s in data] != list(range(1, len(data) + 1)):
        raise ValueError("GRPO metrics must start at one and include every step in order")
    return data


def json_text(record: StrictRecord) -> str:
    return json.dumps(record.model_dump(), allow_nan=False, sort_keys=True)
