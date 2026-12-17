import argparse
import hashlib
import io
import json
import re
from pathlib import Path
from typing import Literal, TypedDict

SOURCE_REVISION = "0fe84c3912ea0c4d4a78037083943e8f0c4dd505"
SOURCE_SHA256 = "bb4c364f71921c4495a6ad15abe1a927350b720009f4933e2e71f8af0f6fd1f5"
SOURCE_URL = (
    "https://huggingface.co/datasets/livecodebench/code_generation_lite/"
    f"resolve/{SOURCE_REVISION}/test6.jsonl"
)
MAX_SOURCE_BYTES = 160_000_000
MAX_ROW_BYTES = 16_000_000
MAX_SOURCE_ROWS = 256
ROW_ID = re.compile(r"(?:leetcode|codeforces|atcoder):[A-Za-z0-9_./-]{1,128}")
INSTRUCTION = "Solve the following programming problem in Python. Return only the Python solution."


class Prompt(TypedDict):
    id: str
    prompt: str
    platform: str
    difficulty: str


class Manifest(TypedDict):
    source_url: str
    source_revision: str
    source_sha256: str
    grading_supported: Literal[False]
    prompts: list[Prompt]


def _strict_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for field, value in pairs:
        if field in result:
            raise ValueError("Duplicate JSON object key")
        result[field] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"Invalid JSON constant: {value}")


def _text(value: object, field: str, maximum: int, allow_empty: bool = False) -> str:
    if not isinstance(value, str) or len(value) > maximum:
        raise ValueError(f"Invalid {field}")
    if (not allow_empty and not value.strip()) or "\0" in value:
        raise ValueError(f"Invalid {field}")
    return value


def load_allowlist(path: Path) -> list[str]:
    with path.open("rb") as stream:
        blob = stream.read(65_537)
    if len(blob) > 65_536:
        raise ValueError("Allowlist exceeds 64 KiB")
    ids = blob.decode("ascii").splitlines()
    if not ids or len(ids) > MAX_SOURCE_ROWS or any(not ROW_ID.fullmatch(task_id) for task_id in ids):
        raise ValueError("Use one reviewed platform:question_id per line")
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate reviewed question IDs")
    return ids


def build_manifest(path: Path, allowlist: Path) -> Manifest:
    reviewed = load_allowlist(allowlist)
    with path.open("rb") as stream:
        source = stream.read(MAX_SOURCE_BYTES + 1)
    if len(source) > MAX_SOURCE_BYTES:
        raise ValueError("LiveCodeBench source exceeds byte limit")
    if hashlib.sha256(source).hexdigest() != SOURCE_SHA256:
        raise ValueError("LiveCodeBench test6.jsonl SHA256 does not match pinned source")

    wanted = set(reviewed)
    picked: dict[str, Prompt] = {}
    seen: set[str] = set()
    for number, line in enumerate(io.BytesIO(source), start=1):
        if number > MAX_SOURCE_ROWS or len(line) > MAX_ROW_BYTES:
            raise ValueError("LiveCodeBench source exceeds row count or row byte limit")
        row: object = json.loads(
            line.decode("utf-8"), object_pairs_hook=_strict_object, parse_constant=_reject_constant
        )
        if not isinstance(row, dict):
            raise ValueError("Expected a LiveCodeBench JSON object")
        platform = _text(row.get("platform"), "platform", 16)
        question_id = _text(row.get("question_id"), "question_id", 128)
        task_id = f"{platform}:{question_id}"
        if not ROW_ID.fullmatch(task_id) or task_id in seen:
            raise ValueError("Invalid or duplicate LiveCodeBench question ID")
        seen.add(task_id)
        if task_id not in wanted:
            continue
        difficulty = _text(row.get("difficulty"), "difficulty", 8)
        if difficulty not in {"medium", "hard"}:
            raise ValueError("Reviewed task is not medium or hard")
        body = _text(row.get("question_content"), "question_content", 65_536)
        starter = _text(row.get("starter_code"), "starter_code", 32_768, allow_empty=True)
        prompt = f"{INSTRUCTION}\n\n{body}"
        if starter.strip():
            prompt += f"\n\nStarter code:\n```python\n{starter}\n```"
        picked[task_id] = {"id": task_id, "prompt": prompt, "platform": platform, "difficulty": difficulty}
    missing = wanted.difference(picked)
    if missing:
        raise ValueError(f"{len(missing)} reviewed question IDs missing from LiveCodeBench source")
    return {
        "source_url": SOURCE_URL,
        "source_revision": SOURCE_REVISION,
        "source_sha256": SOURCE_SHA256,
        "grading_supported": False,
        "prompts": [picked[task_id] for task_id in reviewed],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Project reviewed LiveCodeBench test6 prompts from pinned local JSONL; grading unsupported."
    )
    parser.add_argument("source", type=Path, help="Exact official test6.jsonl, already downloaded")
    parser.add_argument("allowlist", type=Path, help="One manually reviewed platform:question_id per line")
    args = parser.parse_args()
    print(json.dumps(build_manifest(args.source, args.allowlist), ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
