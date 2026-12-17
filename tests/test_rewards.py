import pytest
import torch
from torch import Tensor

from src.rewards import compute_acceptance_reward


def logits(picks: list[int]) -> Tensor:
    return torch.nn.functional.one_hot(torch.tensor(picks), num_classes=8).float()


@pytest.mark.parametrize(
    ("predictions", "expected"),
    [
        ([2, 3, 4, 5], 4.0),
        ([3, 3, 4, 5], 0.0),
        ([2, 3, 7, 5], 2.0),
        ([2, 3, 4, 6], 3.0),
    ],
)
def test_first_mismatch_stops_count(predictions: list[int], expected: float) -> None:
    ids = torch.tensor([1, 6, 2, 3, 4, 5])
    rows = logits([0, *predictions, 0])
    assert compute_acceptance_reward(rows, ids, 2) == expected
    assert compute_acceptance_reward(rows[:-1].unsqueeze(0), ids.unsqueeze(0), 2) == expected


def test_no_continuation() -> None:
    assert compute_acceptance_reward(logits([0]), torch.tensor([2]), 1) == 0.0


def test_ties_use_first_argmax_and_inputs_are_not_mutated() -> None:
    values = torch.zeros((2, 8), requires_grad=True)
    ids = torch.tensor([4, 0, 1])
    assert compute_acceptance_reward(values, ids, 1) == 1.0
    assert values.grad is None
    assert torch.equal(ids, torch.tensor([4, 0, 1]))
    assert values.count_nonzero().item() == 0


@pytest.mark.parametrize("bad_prompt", [-1, 0, 4, True])
def test_prompt_must_be_nonempty_prefix(bad_prompt: int) -> None:
    with pytest.raises(ValueError):
        compute_acceptance_reward(logits([0, 0]), torch.tensor([1, 2, 3]), bad_prompt)


@pytest.mark.parametrize(
    ("rows", "ids"),
    [
        (torch.zeros((2, 2, 4)), torch.tensor([1, 2])),
        (torch.zeros((2, 4)), torch.ones((2, 2), dtype=torch.long)),
        (torch.zeros((1, 4)), torch.tensor([1, 2, 3])),
        (torch.zeros((2, 0)), torch.tensor([1, 2])),
        (torch.full((2, 3), torch.nan), torch.tensor([0, 1])),
        (logits([1, 3]), torch.tensor([1, 8])),
        (logits([1, 3]), torch.tensor([1, -1])),
    ],
)
def test_malformed_input_is_not_scored(rows: Tensor, ids: Tensor) -> None:
    with pytest.raises(ValueError):
        compute_acceptance_reward(rows, ids, 1)


def test_reject_float_ids_or_integer_logits() -> None:
    with pytest.raises(TypeError):
        compute_acceptance_reward(logits([0]), torch.tensor([1.0]), 1)
    with pytest.raises(TypeError):
        compute_acceptance_reward(logits([0]).long(), torch.tensor([1]), 1)
