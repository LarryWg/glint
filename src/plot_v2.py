from __future__ import annotations

import argparse
import json
import re
from hashlib import sha256
from math import nan
from pathlib import Path
from statistics import fmean
from typing import Literal

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from pydantic import Field

from src.contracts import BASE, BASELINE, CONFIGS, GRPO, SFT, Config, StrictRecord
from src.plot_results import AMBER, BG, BLUE, COLORS, DPI, HAIRLINE, HEIGHT, MUTED, TEXT, WIDTH, plot_area
from src.serving import Batch
from src.study import (
    DEPTHS,
    PRIMARY_MIN_REPEATS,
    Capture,
    Cell,
    Depth,
    Mode,
    Primary,
    Stats,
    Study,
    paired_interval,
    primary,
    same_greedy_tokens,
    stats,
)


class Matrix(StrictRecord):
    run: str
    study: Study
    task_ids: list[str]
    prompts_sha256: str
    input_tasks_sha256: str
    hardware: str
    sglang: str
    manifests: dict[str, str]
    captures: list[Capture]
    training_accounting: dict[str, object] = Field(default_factory=dict)


class Measurement(StrictRecord):
    cell: Cell
    stats: Stats
    greedy_exact_vs_target: bool | None


class Summary(StrictRecord):
    primary: Primary
    measurements: list[Measurement]
    quality: list[dict[str, object]]
    quality_status: Literal[
        "retrospective-sandboxed-humaneval", "not-graded-humaneval", "prompt-only-no-quality-grader"
    ]
    greedy_parity_scope: str
    training_accounting: dict[str, object] = Field(default_factory=dict)


class Paired(StrictRecord):
    mean_ratio: float
    interval_95: tuple[float, float] | None


class DepthPoint(StrictRecord):
    depth: Depth
    output_tok_per_sec: dict[Config, float]
    native_draft_tokens_accepted_per_verify: dict[Config, float | None]
    untuned_over_target: Paired
    grpo_over_sft_control: Paired


class Sweep(StrictRecord):
    source: Literal["captured", "synthetic-fixture"]
    run: str
    workload: str
    hardware: str
    sglang: str
    batch: Batch
    mode: Mode
    tasks: int
    repeats: int
    max_new_tokens: int
    control: str
    quality_status: str
    greedy_token_equality: bool | None
    matrix_sha256: str
    summary_sha256: str
    points: list[DepthPoint]


def paired(values: list[float]) -> Paired:
    return Paired(
        mean_ratio=fmean(values),
        interval_95=paired_interval(values) if len(values) >= PRIMARY_MIN_REPEATS else None,
    )


def accepted(values: list[Stats]) -> float | None:
    checks = sum(s.verifications for s in values)
    if not checks:
        return None
    return sum((s.native_accepted_per_verify or 0) * s.verifications for s in values) / checks


def read_sweep(
    matrix_path: Path, summary_path: Path, batch: Batch, mode: Mode, *, fixture: bool = False
) -> Sweep:
    evidence = matrix_path.read_bytes()
    report = summary_path.read_bytes()
    matrix = Matrix.model_validate_json(evidence)
    summary = Summary.model_validate_json(report)
    plan = matrix.study
    cells = plan.cells()
    if not re.fullmatch(r"[a-z][a-z0-9-]{0,47}", matrix.run):
        raise ValueError("Invalid run name")
    is_fixture = matrix.run.startswith("fixture-") or "fixture" in matrix.hardware.lower()
    if is_fixture != fixture:
        raise ValueError("Fixture provenance and --fixture must agree")
    hashes = [matrix.prompts_sha256, matrix.input_tasks_sha256, *matrix.manifests.values()]
    if (
        not matrix.task_ids or len(set(matrix.task_ids)) != len(matrix.task_ids)
        or set(matrix.manifests) != {SFT, GRPO}
        or any(not re.fullmatch(r"[0-9a-f]{64}", x) for x in hashes)
    ):
        raise ValueError("Missing or invalid task/checkpoint provenance")
    if not matrix.hardware or not matrix.sglang:
        raise ValueError("Missing hardware or backend")
    if (
        set(plan.depths) != set(DEPTHS) or batch not in plan.batches or mode not in plan.modes
        or cells != [c.cell for c in matrix.captures] or cells != [m.cell for m in summary.measurements]
    ):
        raise ValueError("Incomplete lookahead sweep, capture order, or requested lane")
    if matrix.training_accounting != summary.training_accounting:
        raise ValueError("Report and matrix disagree on training accounting")
    if plan.comparison == "compute-matched-sft":
        raise ValueError("Compute-matched evidence is not implemented by this benchmark")
    if plan.comparison == "update-matched-sft" and (
        matrix.training_accounting.get("control") != "update-matched-sft"
        or matrix.training_accounting.get("compute_matched") is not False
    ):
        raise ValueError("Missing update-matched control accounting")
    if bool(summary.quality) != (summary.quality_status == "retrospective-sandboxed-humaneval"):
        raise ValueError("Quality status disagrees with measurements")
    if (plan.workload == "humaneval") != (summary.quality_status != "prompt-only-no-quality-grader"):
        raise ValueError("Quality status disagrees with workload")
    baselines = {
        (c.cell.batch, c.cell.repeat): c for c in matrix.captures
        if c.cell.config == BASELINE and c.cell.mode == "greedy"
    }
    by_cell: dict[tuple[Config, Depth | None, int], Stats] = {}
    parities: list[bool] = []
    for capture, measurement in zip(matrix.captures, summary.measurements, strict=True):
        cell = capture.cell
        order = plan.order(len(matrix.task_ids), cell.batch, cell.repeat)
        if len(order) != len(capture.samples):
            raise ValueError("Incomplete request wave")
        if plan.workload == "stress" and any(
            s.stop_type != "length" or s.tokens != plan.max_new_tokens for s in capture.samples
        ):
            raise ValueError("Incomplete fixed-length stress capture")
        actual = stats(capture)
        parity = (
            same_greedy_tokens(capture, baselines[cell.batch, cell.repeat])
            if cell.mode == "greedy" else None
        )
        if actual != measurement.stats or parity is not measurement.greedy_exact_vs_target:
            raise ValueError("Summary metrics do not match raw captures")
        if cell.batch == batch and cell.mode == mode:
            by_cell[cell.config, cell.depth, cell.repeat] = actual
            if parity is not None:
                parities.append(parity)
    if primary(plan, matrix.captures) != summary.primary:
        raise ValueError("Primary statistic does not match raw captures")
    points: list[DepthPoint] = []
    for depth in DEPTHS:
        measurements = {
            config: [by_cell[config, None if config == BASELINE else depth, n] for n in range(plan.repeats)]
            for config in CONFIGS
        }
        untuned = [
            v.tok_per_sec / r.tok_per_sec
            for v, r in zip(measurements[BASE], measurements[BASELINE], strict=True)
        ]
        trained = [
            g.tok_per_sec / s.tok_per_sec
            for g, s in zip(measurements[GRPO], measurements[SFT], strict=True)
        ]
        points.append(DepthPoint(
            depth=depth,
            output_tok_per_sec={conf: fmean(s.tok_per_sec for s in vals) for conf, vals in measurements.items()},
            native_draft_tokens_accepted_per_verify={
                conf: accepted(vals) for conf, vals in measurements.items() if conf != BASELINE
            },
            untuned_over_target=paired(untuned),
            grpo_over_sft_control=paired(trained),
        ))
    return Sweep(
        source="synthetic-fixture" if fixture else "captured",
        run=matrix.run, workload=plan.workload, hardware=matrix.hardware,
        sglang=matrix.sglang, batch=batch, mode=mode, tasks=len(matrix.task_ids),
        repeats=plan.repeats, max_new_tokens=plan.max_new_tokens,
        control=plan.comparison, quality_status=summary.quality_status,
        greedy_token_equality=all(parities) if parities else None,
        matrix_sha256=sha256(evidence).hexdigest(), summary_sha256=sha256(report).hexdigest(),
        points=points,
    )


def ratio_text(ratio: float, *, lift: bool) -> str:
    return f"{(ratio - 1) * 100:+.1f}%" if lift else f"{ratio:.2f}x"


def ratio_row(fig: Figure, sweep: Sweep, y: float, *, lift: bool) -> None:
    label = "GRPO lift vs SFT control" if lift else "Untuned speedup vs 7B"
    fig.text(0.043, y, label, color=TEXT, fontsize=5.35, weight="semibold")
    for x, point in zip((0.435, 0.574, 0.719, 0.856), sweep.points, strict=True):
        value = point.grpo_over_sft_control if lift else point.untuned_over_target
        fig.text(x, y, ratio_text(value.mean_ratio, lift=lift), color=COLORS[GRPO if lift else BASE],
                 fontsize=6.1, ha="center", weight="bold")
        if value.interval_95 is not None:
            lo, hi = value.interval_95
            fig.text(x, y - 0.023, f"{ratio_text(lo, lift=lift)} to {ratio_text(hi, lift=lift)}", color=MUTED,
                     fontsize=3.75, ha="center")


def chart(sweep: Sweep) -> Figure:
    fig = Figure(figsize=(WIDTH / DPI, HEIGHT / DPI), dpi=DPI, facecolor=BG)
    FigureCanvasAgg(fig)
    fig.text(0.043, 0.931, "GLINT   /   SPECULATIVE DECODING   /   LOOKAHEAD", color=BLUE,
             fontsize=4.55, weight="bold")
    fixture = sweep.source == "synthetic-fixture"
    fixture_label = "SYNTHETIC FIXTURE   /   NOT A BENCHMARK"
    banner = fixture_label if fixture else f"{sweep.hardware}   /   SGLANG {sweep.sglang}"
    fig.text(0.956, 0.931, banner, color=AMBER if fixture else MUTED, fontsize=4.5, ha="right", weight="bold")
    fig.text(0.042, 0.833, "What changes with draft lookahead?", color=TEXT, fontsize=11.4, weight="bold")
    fig.text(0.043, 0.769,
             f"{sweep.workload}   ·   Batch {sweep.batch}   ·   {sweep.mode}   ·   "
             f"{sweep.tasks} {'task' if sweep.tasks == 1 else 'tasks'}   ·   "
             f"{sweep.repeats} paired repeats   ·   {sweep.max_new_tokens} token cap",
             color=MUTED, fontsize=5.4)
    legend: tuple[tuple[Config, str], ...] = (
        (BASELINE, "7B alone"), (BASE, "Untuned draft"), (SFT, "SFT control"), (GRPO, "SFT + GRPO"),
    )
    for x, (config, label) in zip((0.043, 0.216, 0.419, 0.607), legend, strict=True):
        fig.text(x, 0.725, f"●  {label}", color=COLORS[config], fontsize=5, weight="semibold")
    fig.text(0.051, 0.65, "Output throughput", color=TEXT, fontsize=6.9, weight="bold")
    fig.text(0.531, 0.65, "Native draft acceptance", color=TEXT, fontsize=6.9, weight="bold")
    fig.text(0.051, 0.615, "Output tokens / second", color=MUTED, fontsize=4.6)
    fig.text(0.531, 0.615, "Accepted draft guesses / verification", color=MUTED, fontsize=4.6)
    left = plot_area(fig, (0.088, 0.337, 0.363, 0.241))
    right = plot_area(fig, (0.572, 0.337, 0.351, 0.241))
    depths = [point.depth for point in sweep.points]
    left.axhline(sweep.points[0].output_tok_per_sec[BASELINE], color=COLORS[BASELINE], ls="--", lw=0.65)
    for config, marker in ((BASE, "o"), (SFT, "s"), (GRPO, "D")):
        left.plot(depths, [p.output_tok_per_sec[config] for p in sweep.points], color=COLORS[config],
                  marker=marker, lw=0.85, ms=2.9)
        right.plot(
            depths, [value if value is not None else nan for value in
                     (p.native_draft_tokens_accepted_per_verify[config] for p in sweep.points)],
            color=COLORS[config], marker=marker, lw=0.85, ms=3.1,
            markerfacecolor="none" if config == SFT else COLORS[config],
        )
    top_rate = max(max(point.output_tok_per_sec.values()) for point in sweep.points)
    top_accepted = max(
        (value for point in sweep.points for value in point.native_draft_tokens_accepted_per_verify.values()
         if value is not None), default=0.0,
    )
    left.set_ylim(0, top_rate * 1.17)
    right.set_ylim(0, max(top_accepted * 1.17, 0.25))
    if top_accepted == 0 and not any(
        value is not None for point in sweep.points for value in point.native_draft_tokens_accepted_per_verify.values()
    ):
        right.text(0.5, 0.52, "No verification steps", transform=right.transAxes, color=MUTED,
                   ha="center", va="center", fontsize=5)
    for axis in (left, right):
        axis.set_xticks(depths, [f"k={k}" for k in depths])
        axis.set_xlim(2.6, 10.4)
        axis.yaxis.set_major_locator(MaxNLocator(nbins=4))
    for y in (0.287, 0.117):
        fig.add_artist(mpl.lines.Line2D([0.043, 0.956], [y, y], color=HAIRLINE, lw=0.4,
                                        transform=fig.transFigure))
    for x, depth in zip((0.435, 0.574, 0.719, 0.856), depths, strict=True):
        fig.text(x, 0.252, f"k = {depth}", color=MUTED, fontsize=4.6, ha="center")
    ratio_row(fig, sweep, 0.201, lift=False)
    ratio_row(fig, sweep, 0.146, lift=True)
    interval = "95% paired bootstrap intervals" if sweep.repeats >= PRIMARY_MIN_REPEATS else "No CI (<5 repeats)"
    equality = {None: "Token parity n/a (sampled)", True: "Greedy token parity exact",
                False: "Greedy token parity failed"}[sweep.greedy_token_equality]
    quality = "HumanEval graded separately" if sweep.quality_status.startswith("retrospective") else "Quality ungraded"
    fig.text(0.043, 0.080, f"{interval}   ·   {sweep.control} (not compute matched)   ·   {equality}   ·   {quality}",
             color=MUTED, fontsize=4.0)
    fig.text(0.043, 0.047,
             "Ratios paired by repeat. Accepted guesses exclude the verifier token; missing points have no verification.",
             color=MUTED, fontsize=3.75)
    return fig


def render(sweep: Sweep, output: Path) -> tuple[Path, Path]:
    output.mkdir(parents=True, exist_ok=True)
    prefix = "fixture-lookahead" if sweep.source == "synthetic-fixture" else "lookahead"
    stem = f"{prefix}-b{sweep.batch}-{sweep.mode}"
    image = output / f"{stem}.png"
    metrics = output / f"{stem}.json"
    chart(sweep).savefig(image, dpi=DPI)
    metrics.write_text(json.dumps(sweep.model_dump(), indent=2, allow_nan=False) + "\n")
    return image, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Render a complete, verified Glint V2 depth sweep")
    parser.add_argument("--matrix", required=True, type=Path)
    parser.add_argument("--summary", required=True, type=Path)
    parser.add_argument("--batch", type=int, choices=(1, 8, 32), default=8)
    parser.add_argument("--mode", choices=("greedy", "sampled"), default="greedy")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--fixture", action="store_true", help="Watermark and scope fixture output")
    args = parser.parse_args()
    for path in render(read_sweep(args.matrix, args.summary, args.batch, args.mode, fixture=args.fixture), args.out):
        print(path)


if __name__ == "__main__":
    main()
