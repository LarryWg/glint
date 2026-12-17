import json
from pathlib import Path

import pytest

from src.contracts import BASE, BASELINE, GRPO, SFT
from src.modal_bench_v2 import MatrixV2, main
from src.serving import Event, Meta, Observation, StreamTrace, server_args
from src.study import DEPTHS, Capture, Cell, Study, paired_interval, primary, same_greedy_tokens, stats


def plan(repeats: int = 3) -> Study:
    return Study(
        workload="long", repeats=repeats, batches=[8], depths=[7], modes=["greedy"],
        max_new_tokens=1024, comparison="original-sft",
    )


def sample(speculative: bool = True) -> Observation:
    return Observation(
        text="pass", tokens=512, ttft_ns=1_000_000, decode_ns=400_000, gaps=510,
        verifications=100 if speculative else None, accepted=410 if speculative else None,
        drafted=700 if speculative else None, output_ids=[400, 500], stop_type="stop",
    )


def test_verified_depth_settings() -> None:
    for k in DEPTHS:
        args = server_args(BASE, guesses=k, context=4096)
        assert args[args.index("--speculative-num-steps") + 1] == str(k)
        assert args[args.index("--speculative-num-draft-tokens") + 1] == str(k + 1)
    with pytest.raises(ValueError, match="depth"):
        server_args(BASELINE, guesses=7)
    with pytest.raises(ValueError, match="configuration"):
        server_args(BASE, draft_path="/weights/never")


def test_repeat_pairing_and_policy() -> None:
    p = plan()
    assert len(p.cells()) == 12
    assert len({(c.config, c.repeat) for c in p.cells()}) == 12
    order = p.order(11, 8, 0)
    assert len(order) == 16 and len(set(order[:11])) == 11 and order[:5] == order[11:]
    assert p.order(11, 8, 1) != order
    assert p.policy("greedy").temperature == 0
    assert p.policy("sampled").temperature == .7
    assert not p.policy("sampled").force_length
    assert p.model_copy(update={"workload": "stress"}).policy("sampled").force_length


def test_output_ids_and_actual_accepted_separate_from_native_tau() -> None:
    s = sample()
    row = Capture(cell=Cell(config=GRPO, depth=7, batch=8, mode="greedy", repeat=0), seconds=2, samples=[s])
    result = stats(row)
    assert result.native_completion_per_verify == 5.12
    assert result.native_accepted_per_verify == 4.10
    assert result.zero_verifications == 0
    with pytest.raises(ValueError, match="lookahead"):
        stats(row.model_copy(update={"samples": [s.model_copy(update={"drafted": 800})]}))
    with pytest.raises(ValueError, match="native output"):
        stats(row.model_copy(update={"samples": [s.model_copy(update={"output_ids": None})]}))
    other = row.model_copy(update={"samples": [s.model_copy(update={"output_ids": [400, 501]})]})
    assert not same_greedy_tokens(row, other)
    assert same_greedy_tokens(row, row)


def test_require_cumulative_native_token_ids() -> None:
    trace = StreamTrace(0, False)
    trace.observe(Event(text="a", output_ids=[1], meta_info=Meta(completion_tokens=1, finish_reason=None)), 1)
    with pytest.raises(ValueError, match="cumulative"):
        trace.observe(
            Event(text="ab", output_ids=[2], meta_info=Meta(completion_tokens=2, finish_reason={"type": "stop"})),
            2,
        )


def test_repeated_primary_interval_never_claims_original_sft_as_compute_match() -> None:
    p = plan(5)
    rows = [
        Capture(cell=c, seconds=2.0 if c.config == GRPO else 2.4, samples=[sample(c.config != BASELINE)])
        for c in p.cells()
    ]
    r = primary(p, rows)
    assert r.speed_ratio == 1.2 and r.interval_95 == (1.2, 1.2)
    assert r.greedy_token_equality and r.natural_length_gate
    assert not r.compute_matched_control and not r.meets_target
    shorter = plan(3)
    assert primary(shorter, rows).interval_95 is None
    with pytest.raises(ValueError, match="Five"):
        paired_interval([1.2])


def test_manifest_needs_every_capture_and_exact_request_count() -> None:
    p = plan(1)
    rows = [
        Capture(cell=c, seconds=1.0, samples=[sample(c.config != BASELINE)] * 8) for c in p.cells()
    ]
    found = MatrixV2(
        run="example", study=p, task_ids=["task"], prompts_sha256="hash", input_tasks_sha256="hash",
        hardware="NVIDIA A100-SXM4-80GB", sglang="0.5.9", manifests={SFT: "a", GRPO: "b"},
        captures=rows,
    )
    found.validate_matrix()
    with pytest.raises(ValueError, match="Incomplete"):
        found.model_copy(update={"captures": [*rows[:-1]]}).validate_matrix()
    with pytest.raises(ValueError, match="request order"):
        rows[0].samples.pop()
        found.validate_matrix()


def test_local_entrypoint_defaults_to_no_jobs(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    main(name="dry-run", output_dir=str(tmp_path))
    captured = json.loads(capsys.readouterr().out)
    assert captured["server_starts"] == 4
    assert captured["measured_requests"] == 32
    assert captured["max_gpu_only_usd"] == 0
    assert not list(tmp_path.iterdir())
    with pytest.raises(ValueError, match="compute matching"):
        main(name="dry-run", compute_matched=True)


def test_speculative_prefill_only_excluded_from_acceptance_pool() -> None:
    first_token_eos = sample().model_copy(update={
        "tokens": 1, "output_ids": [500], "gaps": 0, "verifications": None,
        "accepted": None, "drafted": None,
    })
    row = Capture(
        cell=Cell(config=GRPO, depth=7, batch=1, mode="greedy", repeat=0),
        seconds=2, samples=[first_token_eos],
    )
    result = stats(row)
    assert result.zero_verifications == 1
    assert result.native_completion_per_verify is None
    assert result.native_accepted_per_verify is None
    with pytest.raises(ValueError, match="single-token"):
        stats(row.model_copy(update={"samples": [first_token_eos.model_copy(update={"tokens": 2})]}))
