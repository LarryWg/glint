from collections.abc import Callable
from pathlib import Path

import pytest
from transformers import GenerationConfig, Qwen2Config, Qwen2ForCausalLM, Qwen2TokenizerFast

from src.modal_grpo import controlled_rollout_config, draft_contexts, run_options


def test_hf_effective_grpo_sampling_overrides_checkpoint_defaults() -> None:
    fixture = Path(__file__).with_name("fixtures") / "tiny"
    init: Callable[[Qwen2Config], Qwen2ForCausalLM] = Qwen2ForCausalLM
    draft = init(Qwen2Config.from_pretrained(fixture, local_files_only=True))
    make_config: Callable[..., GenerationConfig] = GenerationConfig
    legacy = make_config(do_sample=True, top_p=0.8, repetition_penalty=1.05)
    draft.generation_config = legacy
    config = make_config(
        do_sample=True,
        temperature=0.8,
        top_p=1.0,
        top_k=0,
        repetition_penalty=1.0,
        max_new_tokens=7,
        eos_token_id=1,
        pad_token_id=0,
    )
    before, _ = draft._prepare_generation_config(config)
    assert (before.top_p, before.repetition_penalty) == (0.8, 1.05)
    with pytest.raises(RuntimeError, match="restore"), controlled_rollout_config(draft, config):
        after, _ = draft._prepare_generation_config(config)
        assert (after.top_p, after.repetition_penalty, after.top_k) == (1.0, 1.0, 0)
        assert (after.eos_token_id, after.pad_token_id, after.max_new_tokens) == (1, 0, 7)
        assert after.do_sample and after.temperature == 0.8
        raise RuntimeError("restore")
    assert draft.generation_config is legacy


def test_interior_prefix_requires_actual_tokens_and_verifier_roundtrip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = Path(__file__).with_name("fixtures") / "tiny"
    init: Callable[[Qwen2Config], Qwen2ForCausalLM] = Qwen2ForCausalLM
    draft = init(Qwen2Config.from_pretrained(fixture, local_files_only=True))
    tokenizer = Qwen2TokenizerFast.from_pretrained(fixture, local_files_only=True)
    prefix = tokenizer.encode("ab", add_special_tokens=False)
    completion = tokenizer.encode("cdefghijklmabcde", add_special_tokens=False)

    def mock_distill(
        unused_draft: Qwen2ForCausalLM,
        unused_tokenizer: Qwen2TokenizerFast,
        prompts: list[str],
        max_new_tokens: int,
    ) -> list[tuple[list[int], list[int]]]:
        assert prompts == ["ab"] and max_new_tokens == 24
        return [(prefix, [*completion, 1, 0])]

    monkeypatch.setattr("src.modal_grpo.distill", mock_distill)
    contexts = draft_contexts(draft, tokenizer, ["ab"], interior=True)
    assert tokenizer.encode(contexts[0], add_special_tokens=False) == prefix + completion
    completion[:] = [completion[0]]
    with pytest.raises(ValueError, match="terminated before"):
        draft_contexts(draft, tokenizer, ["ab"], interior=True)
    assert run_options("test-v2b", "smoke", "grpo", "frozen-sft-interior", 5, 7)[2] == "frozen-sft-interior"
