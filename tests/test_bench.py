from pathlib import Path

import pytest

from src.contracts import BASE, BASELINE, CONFIGS
from src.evaluation import Problem, summarize
from src.serving import Event, Meta, StreamTrace, Trial, requests_for, server_args
from src.training import checkpoint


def test_real_batches_are_full_and_paired() -> None:
    prompts = [f"task{i}" for i in range(16)]
    assert requests_for(prompts) == prompts * 2
    assert len(requests_for(["x"] * 164)) == 192
    for config in CONFIGS:
        args = server_args(config)
        assert ("--speculative-algorithm" in args) == (config != BASELINE)
        assert "--disable-radix-cache" in args
        assert "--disable-overlap-schedule" in args


def test_no_missing_checkpoint_fallback(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Missing or empty"):
        checkpoint(tmp_path, "sft")


def test_streaming_units_and_iterative_acceptance() -> None:
    trace = StreamTrace(10_000, True)
    trace.observe(Event(text="a", meta_info=Meta(completion_tokens=1, finish_reason=None)), 1_010_000)
    trace.observe(Event(text="abc", meta_info=Meta(completion_tokens=3, finish_reason=None)), 3_010_000)
    trace.observe(
        Event(
            text="abcdef",
            meta_info=Meta(
                completion_tokens=6,
                finish_reason={"type": "length"},
                spec_accept_length=3,
                spec_verify_ct=2,
            ),
        ),
        11_010_000,
    )
    results = trace.result()
    assert results.ttft_ns == 1_000_000
    assert results.gaps == 5
    problem = Problem(task_id="a", prompt="x", entry_point="task", test="test")
    sample = Trial(config=BASE, batch_size=8, seconds=2, samples=[results] * 32)
    row = summarize(sample, [problem], {problem.program("abcdef"): True})
    assert row.ttft_ms == 1
    assert row.itl_ms == 2
    assert row.pass_at_1 == 1
    assert row.tok_per_sec == 96
    assert row.mean_accept_length == 3
    assert row.passed == ["a"]


@pytest.mark.parametrize("acceptance", [None, 1.25])
def test_missing_or_inconsistent_sglang_metrics_raise(acceptance: float | None) -> None:
    trace = StreamTrace(0, True)
    trace.observe(
        Event(
            text="a",
            meta_info=Meta(
                completion_tokens=4,
                finish_reason={"type": "stop"},
                spec_accept_length=acceptance,
                spec_verify_ct=2,
            ),
        ),
        10,
    )
    with pytest.raises(ValueError):
        trace.result()


def test_no_partial_stream_is_counted() -> None:
    trace = StreamTrace(0, False)
    trace.observe(Event(text="a", meta_info=Meta(completion_tokens=1, finish_reason=None)), 10)
    with pytest.raises(ValueError):
        trace.result()
    with pytest.raises(RuntimeError):
        trace.observe(
            Event(text="a", meta_info=Meta(completion_tokens=1, finish_reason={"type": "abort"})), 11
        )


def test_actual_waves_match_cohort_and_prompt_order(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio

    import aiohttp

    from src import serving
    from src.contracts import Config

    prompts = [f"task{i}" for i in range(16)]

    async def evaluate(batch: serving.Batch) -> None:
        active, peak = 0, 0
        received: list[str] = []

        async def simulate(
            session: aiohttp.ClientSession, prompt: str, config: Config, *, warmup: bool = False
        ) -> serving.Observation:
            nonlocal active, peak
            if not warmup:
                active += 1
                peak = max(peak, active)
                received.append(prompt)
            await asyncio.sleep(0)
            if not warmup:
                active -= 1
            return serving.Observation(
                text=prompt, tokens=8 if warmup else 3, ttft_ns=10, decode_ns=20, gaps=2, verifications=None
            )

        monkeypatch.setattr(serving, "generate", simulate)
        async with aiohttp.ClientSession() as session:
            trial = await serving.measure(session, BASELINE, batch, prompts)
        assert peak == batch
        assert active == 0
        assert received == prompts * 2
        assert [s.text for s in trial.samples] == received

    for size in (1, 8, 32):
        asyncio.run(evaluate(size))


def test_prefill_only_is_not_a_speculative_zero_or_a_missing_counter() -> None:
    trace = StreamTrace(0, True)
    trace.observe(Event(text="a", meta_info=Meta(completion_tokens=1, finish_reason={"type": "stop"})), 10)
    first = trace.result()
    assert first.verifications is None
    second = first.model_copy(update={"tokens": 4, "verifications": 2, "gaps": 3, "decode_ns": 5})
    task = Problem(task_id="a", prompt="x", entry_point="task", test="test")
    trial = Trial(config=BASE, batch_size=8, seconds=1.0, samples=[first, second] * 16)
    row = summarize(trial, [task], {task.program("a"): True})
    assert row.prefill_only == 16
    assert row.mean_accept_length == 2
    assert row.output_tokens == 80
    explicit_null = StreamTrace(0, True)
    explicit_null.observe(
        Event(
            text="a",
            meta_info=Meta(completion_tokens=1, finish_reason={"type": "stop"}, spec_accept_length=None),
        ),
        10,
    )
    with pytest.raises(ValueError):
        explicit_null.result()


def test_invalid_token_sentinel_is_not_a_stop() -> None:
    trace = StreamTrace(0, False)
    with pytest.raises(ValueError, match="invalid token"):
        trace.observe(
            Event(
                text="",
                meta_info=Meta(
                    completion_tokens=1,
                    finish_reason={"type": "stop", "matched": "NaN happened"},
                ),
            ),
            10,
        )


def test_saved_matrix_must_be_complete_ordered_and_bound_to_input(tmp_path: Path) -> None:
    from hashlib import sha256

    from src.modal_bench import Matrix, digest_tasks, validate_matrix
    from src.runtime import SGLANG
    from src.serving import Batch, Observation

    sizes: tuple[Batch, ...] = (1, 8, 32)
    tasks = [Problem(task_id=f"task-{i}", prompt=str(i), entry_point="task", test="") for i in range(2)]
    order = [task.task_id for task in tasks]
    metrics = tmp_path / "grpo_metrics.jsonl"
    metrics.write_text('{"step":1,"mean_accept_length":4,"reward_std":2}\n')
    sample = Observation(text="x", tokens=3, ttft_ns=20, decode_ns=30, gaps=2, verifications=None)
    measured = [
        Trial(
            config=c,
            batch_size=b,
            seconds=1.0,
            samples=[sample if c == BASELINE else sample.model_copy(update={"verifications": 1})] * 32,
        )
        for c in CONFIGS
        for b in sizes
    ]
    matrix = Matrix(
        task_ids=order,
        task_digest=digest_tasks(tasks),
        log_digest=sha256(metrics.read_bytes()).hexdigest(),
        request_order=requests_for(order),
        trials=measured,
        hardware="NVIDIA A100-SXM4-80GB",
        sft_steps=1,
        grpo_steps=1,
        sglang_version=SGLANG,
    )
    validate_matrix(Matrix.model_validate_json(matrix.model_dump_json()), tasks, metrics)
    with pytest.raises(ValueError, match="Task slice"):
        validate_matrix(matrix, [tasks[0], tasks[1].model_copy(update={"prompt": "changed"})], metrics)
    with pytest.raises(ValueError, match="request order"):
        validate_matrix(matrix.model_copy(update={"request_order": order}), tasks, metrics)
    for broken in (measured[:-1], measured[::-1], measured[:1] * len(measured)):
        with pytest.raises(ValueError, match="captures"):
            validate_matrix(matrix.model_copy(update={"trials": broken}), tasks, metrics)
    matrix.trials[-1].samples.pop()
    with pytest.raises(ValueError, match="samples"):
        validate_matrix(matrix, tasks, metrics)
    matrix.trials[-1].samples.append(sample)
    metrics.write_text('{"step":1,"mean_accept_length":3,"reward_std":2}\n')
    with pytest.raises(ValueError, match="log changed"):
        validate_matrix(matrix, tasks, metrics)


def test_grading_limits_concurrency_reuses_only_identical_pairs(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio

    import modal

    from src import evaluation
    from src.serving import Observation

    tasks = [Problem(task_id=str(i), prompt=str(i), entry_point="task", test="") for i in range(16)]
    sample = Observation(text="a", tokens=3, ttft_ns=40, decode_ns=50, gaps=2, verifications=None)
    first = Trial(config=BASELINE, batch_size=1, seconds=2.0, samples=[sample] * 32)
    second = Trial(config=BASELINE, batch_size=8, seconds=2.0, samples=[sample] * 32)
    second.samples[0] = sample.model_copy(update={"text": "b"})
    second.samples[23] = sample.model_copy(update={"text": "c"})
    visited: set[str] = set()
    active, peak = 0, 0

    async def evaluate(app: modal.App, source: str) -> bool:
        nonlocal active, peak
        assert source not in visited
        visited.add(source)
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0)
        active -= 1
        return source != tasks[0].program("b")

    monkeypatch.setattr(evaluation, "check_in_sandbox", evaluate)
    a, b = asyncio.run(evaluation.grade(modal.App(), tasks, [first, second]))
    assert peak == 4 and active == 0 and len(visited) == 17
    assert a.pass_at_1 == 1.0 and b.pass_at_1 == 15 / 16
    assert a.repeat_changes == 0 and b.repeat_changes == 2
    assert tasks[7].program("c") not in visited


def test_native_event_stream_requires_done_and_a_final_reason(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio
    from collections.abc import AsyncIterator
    from contextlib import asynccontextmanager
    from types import SimpleNamespace

    import aiohttp

    from src import serving

    events = [
        b'data: {"text":"h","meta_info":{"finish_reason":null,"completion_tokens":1}}\n',
        b"\n",
        b'data: {"text":"hello","meta_info":{"finish_reason":{"type":"stop"},"completion_tokens":4,"spec_accept_length":2.0,"spec_verify_ct":2}}\n',
        b"data: [DONE]\n",
    ]

    async def chunks() -> AsyncIterator[bytes]:
        for event in events:
            yield event

    @asynccontextmanager
    async def endpoint(
        session: aiohttp.ClientSession, url: str, *, json: dict[str, object]
    ) -> AsyncIterator[SimpleNamespace]:
        assert url.endswith("/generate")
        assert json["stream"] is True
        yield SimpleNamespace(content=chunks(), raise_for_status=lambda: None)

    monkeypatch.setattr(aiohttp.ClientSession, "post", endpoint)

    async def run() -> None:
        async with aiohttp.ClientSession() as session:
            result = await serving.generate(session, "input", BASE)
            assert (result.text, result.tokens, result.verifications) == ("hello", 4, 2)
            done = events.pop()
            with pytest.raises(ValueError, match="Truncated"):
                await serving.generate(session, "input", BASE)
            events[-1] = done
            with pytest.raises(ValueError, match="No completed"):
                await serving.generate(session, "input", BASE)

    asyncio.run(run())


def test_wave_cancels_remaining_requests_on_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio

    import aiohttp

    from src import serving
    from src.contracts import Config

    drained: list[str] = []

    async def interrupted(
        session: aiohttp.ClientSession, prompt: str, config: Config, *, warmup: bool = False
    ) -> serving.Observation:
        try:
            if prompt == "fail":
                await asyncio.sleep(0)
                raise ValueError("malformed native event")
            await asyncio.Future[None]()
            raise AssertionError("Expected cancellation")
        finally:
            drained.append(prompt)

    monkeypatch.setattr(serving, "generate", interrupted)

    async def run() -> None:
        async with aiohttp.ClientSession() as session:
            with pytest.raises(ExceptionGroup) as failure:
                await asyncio.wait_for(serving.wave(session, BASE, ["start", "fail", "last"]), 1)
            assert len(failure.value.exceptions) == 1
            assert isinstance(failure.value.exceptions[0], ValueError)
            assert sorted(drained) == ["fail", "last", "start"]

    asyncio.run(run())


def test_hidden_checker_context_only_uses_official_prompt_helpers() -> None:
    import json

    task = Problem(
        task_id="HumanEval/32",
        prompt="import math\n\ndef helper(n):\n    return math.fabs(n)\n\ndef solve(n):\n    pass\n",
        entry_point="solve",
        test="def check(candidate):\n    assert helper(-1) == candidate(1)\n",
    )
    first = json.loads(task.program("    return n\n"))
    second = json.loads(task.program("    return -n\n"))
    assert first["test"] == second["test"]
    assert "def helper" in first["test"]
    assert "def solve" not in first["test"]
    assert "return -n" not in second["test"]
    assert first["test"].endswith(task.test)
    assert first["candidate"] != second["candidate"]
    with pytest.raises(ValueError, match="Unexpected HumanEval entry point"):
        task.model_copy(update={"entry_point": "wrong"}).assertion_source()
