from pathlib import Path

import pytest

from src.frozen_oracle import ARMS, Context, Guess, paired_report
from src.modal_oracle_replay import OFFSETS, TASKS, TIMEOUT, load_projection


def test_exact_projection_and_cap() -> None:
    raw = Path("results/v2-dev/oracle-target-projection.json").read_bytes()
    value = load_projection(raw)
    assert tuple(item[0] for item in value.targets) == TASKS
    assert len(TASKS) * len(OFFSETS) * len(ARMS) == 64
    assert TIMEOUT == 300
    with pytest.raises(ValueError, match="exact frozen target"):
        load_projection(raw + b" ")


def test_paired_scoring_uses_only_consecutive_guesses() -> None:
    oracle = tuple(range(20))
    context = Context("foo", 0, (99,), oracle)
    good = [Guess(a, "foo", 0, context.prefix_sha, oracle[:10]) for a in ARMS]
    broken = Guess(ARMS[0], "foo", 0, context.prefix_sha, (0, 23, *oracle[2:10]))
    report = paired_report([context], [broken, *good[1:]])
    assert report["paired_task_blocks"] == 1
    with pytest.raises(ValueError, match="paired proposals"):
        paired_report([context], good[1:])
