from pathlib import Path

import pytest
from PIL import Image, ImageStat
from pydantic import ValidationError

from src.contracts import BASE, GRPO, Report, Step, read_steps
from src.plot_results import crossover, quality_label, render, smooth

FIXTURE = Path(__file__).with_name("fixtures")
RESULTS = FIXTURE / "results.json"
METRICS = FIXTURE / "grpo_metrics.jsonl"


def test_matplotlib_renders_valid_deterministic_images(tmp_path: Path) -> None:
    out = tmp_path / "assets"
    render(RESULTS, METRICS, out)
    render(RESULTS, METRICS, tmp_path / "second")
    for name in ("money_chart.png", "reward_curve.png"):
        source = out / name
        assert source.read_bytes() == (tmp_path / "second" / name).read_bytes()
        with Image.open(source) as image:
            assert image.format == "PNG"
            assert image.size == (1600, 900)
            assert image.info["dpi"] == pytest.approx((300, 300), abs=0.01)
            assert image.getpixel((0, 0))[:3] == (13, 17, 23)
            assert min(ImageStat.Stat(image.convert("RGB")).var) > 25
            image.load()


def test_invalid_metrics_and_steps_fail_loudly(tmp_path: Path) -> None:
    malformed = tmp_path / "bad.jsonl"
    for text in (
        "",
        '{"step":1,"mean_accept_length":NaN,"reward_std":0}',
        '{"step":2,"mean_accept_length":0,"reward_std":1}',
    ):
        malformed.write_text(text)
        with pytest.raises(ValueError):
            read_steps(malformed)
    with pytest.raises(ValidationError):
        Report.model_validate_json(RESULTS.read_text().replace('"tok_per_sec": 57.4', '"tok_per_sec": NaN'))
    with pytest.raises(ValidationError):
        Report.model_validate_json(
            RESULTS.read_text().replace('"mean_accept_length": 1.54', '"mean_accept_length": null')
        )


def test_fixture_cannot_claim_measured_success() -> None:
    report = Report.model_validate_json(RESULTS.read_bytes())
    assert not report.meets_claim
    assert "not run" in quality_label(report)[0]
    with pytest.raises(ValidationError):
        Report.model_validate_json(RESULTS.read_text().replace('"synthetic"', '"modal"'))
    measured = Report.model_validate_json(
        RESULTS.read_text()
        .replace('"synthetic"', '"modal"')
        .replace("Fixture only", "A100-TEMP")
        .replace("fixture/", "HumanEval/")
    )
    assert measured.meets_claim
    assert "0.0%" in quality_label(measured)[0]
    assert "B8" in crossover(measured)
    measured.get(GRPO, 32).passed[0] = "HumanEval/3"
    assert not measured.meets_claim
    assert "0.0%" not in quality_label(measured)[0]


def test_no_improvement_is_not_a_win() -> None:
    report = Report.model_validate_json(
        RESULTS.read_text()
        .replace('"synthetic"', '"modal"')
        .replace("Fixture only", "A100-TEMP")
        .replace("fixture/", "HumanEval/")
    )
    row = report.get(GRPO, 8)
    index = report.measurements.index(row)
    report.measurements[index] = row.model_copy(update={"mean_accept_length": report.acceptance(BASE, 8)})
    assert not report.meets_claim


def test_band_pools_within_and_between_eight_sample_groups() -> None:
    inputs = [
        Step(step=1, mean_accept_length=1, reward_std=0),
        Step(step=2, mean_accept_length=3, reward_std=0),
    ]
    means, sd = smooth(inputs)
    assert means == [1.0, 2.0]
    assert sd == pytest.approx([0, (16 / 15) ** 0.5])


def test_repository_images_and_readme_are_in_sync() -> None:
    root = FIXTURE.parents[1]
    readme = (root / "README.md").read_text()
    assert readme.index("assets/money_chart.png") < readme.index("| Draft |")
    for name in ("money_chart.png", "reward_curve.png"):
        assert readme.count(f"](assets/{name})") == 1
        with Image.open(root / "assets" / name) as image:
            assert image.size == (1600, 900)
            assert min(ImageStat.Stat(image.convert("RGB")).var) > 25
