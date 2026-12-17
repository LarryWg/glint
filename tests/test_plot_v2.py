from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from PIL import Image

from src.contracts import BASE, BASELINE, GRPO, SFT
from src.plot_v2 import Matrix, Measurement, Summary, read_sweep, render
from src.serving import Batch, Observation
from src.study import DEPTHS, Capture, Study, primary, stats


def fixture_files(directory: Path, repeats: int = 5, batch: Batch = 1) -> tuple[Path, Path]:
    plan = Study(
        workload="long", repeats=repeats, batches=[batch], depths=list(DEPTHS), modes=["greedy"],
        max_new_tokens=512,
    )
    captures: list[Capture] = []
    for cell in plan.cells():
        conf = cell.config
        seconds = {BASELINE: 0.36, BASE: 0.29, SFT: 0.26, GRPO: 0.23}[conf]
        speculative = conf != BASELINE
        native = 2 if speculative else None
        value = Observation(
            text="fixture", tokens=9, ttft_ns=1_000_000, decode_ns=2_000_000, gaps=8,
            verifications=native, accepted=(5 if conf == GRPO else 4) if speculative else None,
            drafted=(cell.depth or 0) * 2 if speculative else None, output_ids=list(range(9)),
            stop_type="stop",
        )
        captures.append(Capture(
            cell=cell, seconds=seconds + .014 * cell.repeat + .003 * (cell.depth or 0), samples=[value] * batch
        ))
    matrix = Matrix(
        run="fixture-demo", study=plan, task_ids=["fixture-task"], prompts_sha256="a" * 64,
        input_tasks_sha256="b" * 64, hardware="A100 test fixture", sglang="0.5.9",
        manifests={SFT: "c" * 64, GRPO: "d" * 64}, captures=captures,
    )
    summary = Summary(
        primary=primary(plan, captures), measurements=[
            Measurement(cell=row.cell, stats=stats(row), greedy_exact_vs_target=True) for row in captures
        ],
        quality=[], quality_status="prompt-only-no-quality-grader",
        greedy_parity_scope="Exact returned token IDs and stop reasons; not external code correctness",
    )
    raw, report = directory / "matrix.json", directory / "summary.json"
    raw.write_text(matrix.model_dump_json())
    report.write_text(summary.model_dump_json())
    return raw, report


class SweepTests(TestCase):
    def test_fixture_renders_with_distinct_metrics_and_paired_intervals(self) -> None:
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            raw, report = fixture_files(tmp_path)
            view = read_sweep(raw, report, 1, "greedy", fixture=True)
            self.assertEqual([p.depth for p in view.points], [3, 5, 7, 10])
            self.assertEqual(view.points[0].native_draft_tokens_accepted_per_verify[GRPO], 2.5)
            self.assertEqual(view.points[0].native_draft_tokens_accepted_per_verify[BASE], 2.0)
            self.assertGreater(view.points[0].untuned_over_target.mean_ratio, 1)
            self.assertGreater(view.points[0].grpo_over_sft_control.mean_ratio, 1)
            self.assertIsNotNone(view.points[0].grpo_over_sft_control.interval_95)
            image, metrics = render(view, tmp_path / "fixture")
            self.assertTrue(image.name.startswith("fixture-"))
            with Image.open(image) as png:
                self.assertEqual(png.size, (1600, 900))
                for value in png.info["dpi"]:
                    self.assertAlmostEqual(value, 300, delta=0.02)
            self.assertEqual(json.loads(metrics.read_text())["source"], "synthetic-fixture")

    def test_incomplete_or_discrepant_summary_is_rejected(self) -> None:
        with TemporaryDirectory() as tmp:
            raw, report = fixture_files(Path(tmp), repeats=1)
            expected = read_sweep(raw, report, 1, "greedy", fixture=True)
            self.assertTrue(all(p.untuned_over_target.interval_95 is None for p in expected.points))
            body = json.loads(report.read_text())
            body["measurements"][0]["stats"]["tok_per_sec"] *= 1.5
            report.write_text(json.dumps(body))
            with self.assertRaisesRegex(ValueError, "do not match"):
                read_sweep(raw, report, 1, "greedy", fixture=True)
            body["measurements"].pop()
            report.write_text(json.dumps(body))
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                read_sweep(raw, report, 1, "greedy", fixture=True)

    def test_batch8_primary_in_matrix_summary_loads(self) -> None:
        with TemporaryDirectory() as tmp:
            raw, report = fixture_files(Path(tmp), batch=8)
            view = read_sweep(raw, report, 8, "greedy", fixture=True)
            self.assertEqual(view.batch, 8)
            self.assertIsNotNone(view.points[2].grpo_over_sft_control.interval_95)

    def test_fixture_cannot_be_published_as_capture(self) -> None:
        with TemporaryDirectory() as tmp:
            raw, report = fixture_files(Path(tmp), repeats=1)
            with self.assertRaisesRegex(ValueError, "provenance"):
                read_sweep(raw, report, 1, "greedy")
