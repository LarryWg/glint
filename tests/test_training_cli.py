import json

import pytest

from src.modal_grpo import main as plan_grpo
from src.modal_sft import main as plan_sft


def test_training_plans_do_not_execute_by_default(capsys: pytest.CaptureFixture[str]) -> None:
    plan_sft(max_steps=5)
    sft = json.loads(capsys.readouterr().out)
    assert sft["execute"] is False
    assert sft["stage"] == "sft"
    assert sft["max_gpu_seconds"] == 600
    plan_grpo(run_id="local-check", max_steps=5)
    grpo = json.loads(capsys.readouterr().out)
    assert grpo["execute"] is False
    assert grpo["mode"] == "grpo"
    assert grpo["max_gpu_seconds"] == 600
