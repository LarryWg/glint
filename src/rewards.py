import torch
from torch import Tensor


def compute_acceptance_reward(target_logits: Tensor, draft_token_ids: Tensor, prompt_len: int) -> float:
    if draft_token_ids.ndim == 2 and draft_token_ids.shape[0] == 1:
        draft_token_ids = draft_token_ids[0]
    if target_logits.ndim == 3 and target_logits.shape[0] == 1:
        target_logits = target_logits[0]
    if draft_token_ids.ndim != 1 or target_logits.ndim != 2:
        raise ValueError("Expected one token sequence and its [sequence, vocabulary] causal logits")
    if draft_token_ids.dtype not in (torch.int32, torch.int64) or not torch.is_floating_point(
        target_logits
    ):
        raise TypeError("Expected integer token IDs and floating-point logits")
    if draft_token_ids.device != target_logits.device:
        raise ValueError("Token IDs and logits must share a device")
    length = draft_token_ids.numel()
    if type(prompt_len) is not int or not 1 <= prompt_len <= length:
        raise ValueError("A non-empty prompt prefix is required")
    steps, vocab = target_logits.shape
    if steps not in {length - 1, length} or vocab == 0:
        raise ValueError("Supply causal logits for all predictions, with an optional final unused row")
    if torch.any((draft_token_ids < 0) | (draft_token_ids >= vocab)):
        raise ValueError("Token ID outside the target vocabulary")
    prediction_rows = target_logits[prompt_len - 1 : length - 1]
    if not torch.isfinite(prediction_rows).all():
        raise ValueError("Non-finite verifier prediction")
    matches = prediction_rows.argmax(dim=-1) == draft_token_ids[prompt_len:]
    return float(matches.long().cumprod(dim=0).sum().item())
