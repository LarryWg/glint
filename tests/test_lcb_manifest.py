import hashlib
import json
from pathlib import Path

import pytest

from src import lcb_manifest as lcb


def _row(question_id: str, **updates: object) -> dict[str, object]:
    return {
        "question_id": question_id,
        "platform": "atcoder",
        "difficulty": "medium",
        "question_content": "Given integers, compute their maximum.",
        "starter_code": "",
        "public_test_cases": '["EXCLUDED_PUBLIC_PAYLOAD"]',
        "private_test_cases": "EXCLUDED_OPAQUE_PAYLOAD",
        "metadata": "EXCLUDED_METADATA",
        **updates,
    }


def _fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lines: list[str], ids: str = "atcoder:a\n"
) -> tuple[Path, Path]:
    raw = ("\n".join(lines) + "\n").encode()
    source = tmp_path / "test6.jsonl"
    source.write_bytes(raw)
    reviewed = tmp_path / "reviewed.txt"
    reviewed.write_text(ids, encoding="ascii")
    monkeypatch.setattr(lcb, "SOURCE_SHA256", hashlib.sha256(raw).hexdigest())
    return source, reviewed


def test_cli_projects_only_reviewed_public_prompts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    source, reviewed = _fixture(
        tmp_path,
        monkeypatch,
        [
            json.dumps(_row("a", starter_code="def solve():\n    pass")),
            json.dumps(_row("b", question_content="NOT_SELECTED")),
            json.dumps(_row("c", difficulty="hard")),
        ],
        "atcoder:c\natcoder:a\n",
    )
    monkeypatch.setattr("sys.argv", ["lcb_manifest", str(source), str(reviewed)])
    lcb.main()
    output = capsys.readouterr().out
    manifest = json.loads(output)
    assert not manifest["grading_supported"]
    assert manifest["source_revision"] == "0fe84c3912ea0c4d4a78037083943e8f0c4dd505"
    assert manifest["source_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert [prompt["id"] for prompt in manifest["prompts"]] == ["atcoder:c", "atcoder:a"]
    assert "def solve():" in manifest["prompts"][1]["prompt"]
    assert "NOT_SELECTED" not in output
    assert "EXCLUDED_" not in output


def test_bad_hash_rejected_before_parsing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source, reviewed = _fixture(tmp_path, monkeypatch, [json.dumps(_row("a"))])
    source.write_text("not JSON", encoding="ascii")
    with pytest.raises(ValueError, match="SHA256"):
        lcb.build_manifest(source, reviewed)


@pytest.mark.parametrize(
    ("line", "failure"),
    [
        ('{"platform":"atcoder","platform":"atcoder","question_id":"a"}', "Duplicate JSON"),
        ('{"platform":"atcoder","question_id":"a","other": NaN}', "Invalid JSON constant"),
        (json.dumps(_row("a", question_content=9)), "Invalid question_content"),
        (json.dumps(_row("a", difficulty="easy")), "not medium or hard"),
        (json.dumps(_row("a", starter_code="\0")), "Invalid starter_code"),
        (json.dumps(_row("b")), "missing"),
    ],
)
def test_fails_loudly_on_invalid_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, line: str, failure: str
) -> None:
    source, reviewed = _fixture(tmp_path, monkeypatch, [line])
    with pytest.raises(ValueError, match=failure):
        lcb.build_manifest(source, reviewed)


def test_duplicate_ids_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    line = json.dumps(_row("a"))
    source, reviewed = _fixture(tmp_path, monkeypatch, [line, line])
    with pytest.raises(ValueError, match="duplicate LiveCodeBench"):
        lcb.build_manifest(source, reviewed)
    reviewed.write_text("atcoder:a\natcoder:a\n", encoding="ascii")
    with pytest.raises(ValueError, match="Duplicate reviewed"):
        lcb.build_manifest(source, reviewed)


def test_size_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source, reviewed = _fixture(tmp_path, monkeypatch, [json.dumps(_row("a"))])
    monkeypatch.setattr(lcb, "MAX_SOURCE_BYTES", 32)
    with pytest.raises(ValueError, match="source exceeds byte limit"):
        lcb.build_manifest(source, reviewed)
