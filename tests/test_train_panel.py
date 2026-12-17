import json
from hashlib import sha256
from pathlib import Path

import pytest

from src import train_panel
from src.modal_grpo import resolve_sft_source
from src.modal_sft import validate_sft_options
from src.runtime import PANEL_SFT_ROOT, SFT_PATH


def _fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, family: str = "outside") -> tuple[Path, Path]:
    prompts = [
        {
            "id": f"glint-long-r1/group-{g}/{s:02d}",
            "family": f"group-{g}",
            "seed": s,
            "prompt": "Safe programming exercise.",
            "prompt_chars": 26,
            "prompt_bytes": 26,
        }
        for g in range(8)
        for s in range(8)
    ]
    for r in prompts:
        text = f"Safe programming exercise {r['id']}."
        r.update({"prompt": text, "prompt_chars": len(text), "prompt_bytes": len(text.encode())})
    train = tmp_path / "train.jsonl"
    manifest = tmp_path / "manifest.json"
    train.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in prompts))
    train_hash = sha256(train.read_bytes()).hexdigest()
    lengths = [int(str(r["prompt_chars"])) for r in prompts]
    manifest.write_text(json.dumps(
        {
            "protocol": "glint-long-train-r1",
            "provenance": "test fixture only",
            "seed_scheme": "ordered",
            "length_units": "characters",
            "splits": {
                "train": {
                    "count": 64, "families": {f"group-{g}": 8 for g in range(8)},
                    "min_chars": min(lengths), "max_chars": max(lengths), "sha256": train_hash,
                },
                "dev": {"count": 1, "families": {family: 1}, "min_chars": 1, "max_chars": 1, "sha256": "dev"},
            },
        },
        sort_keys=True,
    ))
    monkeypatch.setattr(train_panel, "TRAIN_SHA256", train_hash)
    monkeypatch.setattr(train_panel, "MANIFEST_SHA256", sha256(manifest.read_bytes()).hexdigest())
    return train, manifest


def test_only_frozen_named_panel_goes_to_two_training_stages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    train, manifest = _fixture(tmp_path, monkeypatch)
    payload = train_panel.load_panel(str(train), str(manifest))
    assert payload is not None
    assert len(train_panel.validate_payload(payload)) == 64
    validate_sft_options(64, "rollout-cold", payload, 512)
    assert resolve_sft_source(payload, "rollout-cold", 64) == PANEL_SFT_ROOT / "rollout-cold/sft-draft"
    with pytest.raises(ValueError, match="lowercase run ID"):
        resolve_sft_source(payload, "../malformed", 5)
    with pytest.raises(ValueError, match="at most 64"):
        validate_sft_options(65, "rollout-cold", payload, 512)
    with pytest.raises(ValueError, match="frozen training"):
        train_panel.validate_payload({"train": payload["train"] + b"\n", "manifest": payload["manifest"]})
    for path in (tmp_path / "dev.jsonl", tmp_path / "holdout.jsonl"):
        path.write_bytes(train.read_bytes())
        with pytest.raises(ValueError, match="named train"):
            train_panel.load_panel(str(path), str(manifest))


def test_family_overlap_fails_even_if_digests_are_expected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    train, manifest = _fixture(tmp_path, monkeypatch, "group-4")
    with pytest.raises(ValueError, match="family split"):
        train_panel.load_panel(str(train), str(manifest))


def test_legacy_defaults_and_no_partial_panel() -> None:
    assert train_panel.load_panel("", "") is None
    validate_sft_options(5, "", None, 192)
    assert resolve_sft_source(None, "", 5) == SFT_PATH
    with pytest.raises(ValueError, match="both train"):
        train_panel.load_panel("", "manifest.json")
    with pytest.raises(ValueError, match="require a verified panel"):
        validate_sft_options(5, "new-branch", None, 192)
    with pytest.raises(ValueError, match="requires the frozen"):
        resolve_sft_source(None, "new-branch", 5)
