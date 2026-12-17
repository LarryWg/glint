from __future__ import annotations

import hashlib
import re
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypedDict

from pydantic import PositiveInt

from src.contracts import StrictRecord

if TYPE_CHECKING:
    from transformers import Qwen2TokenizerFast

PROTOCOL = "glint-long-train-r1"
PANEL_DATASET = "glint-long-train-r1:train"
TRAIN_SHA256 = "098ad7f3c8c1664cd0df5780781d753bde6c2f420068ba2284961141025812a3"
MANIFEST_SHA256 = "19a4410655c9c352d2cb97b92d43fe48262d3e7847299694ca759f1e8bd75e01"
ARTIFACT_LIMIT = 262_144
PROMPT_COUNT = 64
NAME = re.compile(r"[a-z][a-z0-9-]{0,47}")
PROMPT_INSTRUCTION = "Write only Python code, without Markdown."


class PanelSplit(StrictRecord):
    count: PositiveInt
    families: dict[str, PositiveInt]
    min_chars: PositiveInt
    max_chars: PositiveInt
    sha256: str


class PanelManifest(StrictRecord):
    protocol: Literal["glint-long-train-r1"]
    provenance: str
    seed_scheme: str
    length_units: str
    splits: dict[str, PanelSplit]


class PanelPrompt(StrictRecord):
    id: str
    family: str
    seed: int
    prompt: str
    prompt_chars: PositiveInt
    prompt_bytes: PositiveInt


class PanelPayload(TypedDict):
    train: bytes
    manifest: bytes


class PanelSource(TypedDict):
    protocol: str
    split: Literal["train"]
    train_sha256: str
    manifest_sha256: str


def source_identity() -> PanelSource:
    return {
        "protocol": PROTOCOL,
        "split": "train",
        "train_sha256": TRAIN_SHA256,
        "manifest_sha256": MANIFEST_SHA256,
    }


def panel_run_id(name: str) -> str:
    if NAME.fullmatch(name) is None:
        raise ValueError("Panel checkpoint needs a fresh lowercase run ID")
    return name


def _bounded_file(path: Path, name: str) -> bytes:
    if path.name != name or path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected regular local panel file named {name}")
    with path.open("rb") as stream:
        value = stream.read(ARTIFACT_LIMIT + 1)
    if not 0 < len(value) <= ARTIFACT_LIMIT:
        raise ValueError("Invalid panel artifact size")
    return value


def validate_payload(payload: PanelPayload) -> list[PanelPrompt]:
    train, manifest_raw = payload["train"], payload["manifest"]
    if (
        len(train) > ARTIFACT_LIMIT or len(manifest_raw) > ARTIFACT_LIMIT
        or hashlib.sha256(train).hexdigest() != TRAIN_SHA256
        or hashlib.sha256(manifest_raw).hexdigest() != MANIFEST_SHA256
    ):
        raise ValueError("Panel bytes do not match the frozen training artifact and manifest")
    manifest = PanelManifest.model_validate_json(manifest_raw)
    if set(manifest.splits) != {"train", "dev"}:
        raise ValueError("Invalid panel split inventory")
    metadata = manifest.splits["train"]
    dev = manifest.splits["dev"]
    rows = [PanelPrompt.model_validate_json(line) for line in train.splitlines()]
    if (
        metadata.sha256 != TRAIN_SHA256
        or metadata.count != PROMPT_COUNT
        or len(rows) != metadata.count
        or set(metadata.families) & set(dev.families)
        or dict(Counter(row.family for row in rows)) != metadata.families
        or len({row.id for row in rows}) != len(rows)
        or len({row.prompt for row in rows}) != len(rows)
        or min(row.prompt_chars for row in rows) != metadata.min_chars
        or max(row.prompt_chars for row in rows) != metadata.max_chars
    ):
        raise ValueError("Panel rows or family split disagree with the manifest")
    for row in rows:
        if (
            row.id != f"glint-long-r1/{row.family}/{row.seed:02d}"
            or not 0 <= row.seed < 8
            or row.prompt_chars != len(row.prompt)
            or row.prompt_bytes != len(row.prompt.encode("utf-8"))
        ):
            raise ValueError(f"Invalid training prompt metadata: {row.id}")
    return rows


def load_panel(train: str, manifest: str) -> PanelPayload | None:
    if not train and not manifest:
        return None
    if not train or not manifest:
        raise ValueError("Panel input requires both train.jsonl and manifest.json")
    train_path, manifest_path = Path(train), Path(manifest)
    if train_path.parent.resolve() != manifest_path.parent.resolve():
        raise ValueError("Panel training data and manifest must be in the same directory")
    payload = PanelPayload(
        train=_bounded_file(train_path, "train.jsonl"),
        manifest=_bounded_file(manifest_path, "manifest.json"),
    )
    validate_payload(payload)
    return payload


def serialize_prompt(tokenizer: Qwen2TokenizerFast, task: str) -> str:
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": f"{PROMPT_INSTRUCTION}\n{task}"}],
        tokenize=False,
        add_generation_prompt=True,
    )
    if not isinstance(text, str):
        raise ValueError("Tokenizer did not return text")
    return text


def panel_prompts(tokenizer: Qwen2TokenizerFast, payload: PanelPayload) -> list[str]:
    return [
        serialize_prompt(tokenizer, row.prompt + "\nPlace examples and explanations in Python comments.")
        for row in validate_payload(payload)
    ]
