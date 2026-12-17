import torch
from torch import Tensor


def compute_acceptance_reward(
    target_logits: Tensor,
    draft_token_ids: Tensor,
    prompt_len: int,
    *,
    proposal_tokens: int | None = None,
    eos_token_id: int | None = None,
) -> float:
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
    if proposal_tokens is not None and (type(proposal_tokens) is not int or proposal_tokens < 1):
        raise ValueError("Proposal horizon must be a positive integer")
    end = min(length, prompt_len + proposal_tokens) if proposal_tokens is not None else length
    if eos_token_id is not None:
        if type(eos_token_id) is not int or not 0 <= eos_token_id < vocab:
            raise ValueError("Invalid EOS token ID")
        ends = (draft_token_ids[prompt_len:end] == eos_token_id).nonzero()
        if ends.numel():
            end = prompt_len + int(ends[0, 0].item()) + 1
    prediction_rows = target_logits[prompt_len - 1 : end - 1]
    if not torch.isfinite(prediction_rows).all():
        raise ValueError("Non-finite verifier prediction")
    matches = prediction_rows.argmax(dim=-1) == draft_token_ids[prompt_len:end]
    return float(matches.long().cumprod(dim=0).sum().item())


def batch_acceptance_rewards(
    logits: Tensor,
    ids: Tensor,
    mask: Tensor,
    prompt_lengths: list[int],
    *,
    proposal_tokens: int,
    eos_token_id: int,
) -> list[float]:
    if ids.ndim != 2 or mask.shape != ids.shape or logits.ndim != 3 or logits.shape[:2] != ids.shape:
        raise ValueError("Expected batched right-padded IDs, masks and full causal logits")
    if not prompt_lengths or len(prompt_lengths) != ids.shape[0]:
        raise ValueError("A prompt length is required for every row")
    if mask.device != ids.device or not ((mask == 0) | (mask == 1)).all():
        raise ValueError("Expected an explicit binary attention mask on the token device")
    lengths = mask.long().sum(dim=1)
    positions = torch.arange(ids.shape[1], device=ids.device)[None, :]
    if not torch.equal(mask.bool(), positions < lengths[:, None]):
        raise ValueError("Verifier must use contiguous right padding")
    return [
        compute_acceptance_reward(
            row[:length],
            sequence[:length],
            prompt,
            proposal_tokens=proposal_tokens,
            eos_token_id=eos_token_id,
        )
        for row, sequence, prompt, length in zip(logits, ids, prompt_lengths, lengths.tolist(), strict=True)
    ]
