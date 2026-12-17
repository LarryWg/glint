from __future__ import annotations

import argparse
from math import sqrt
from pathlib import Path
from statistics import fmean

import matplotlib as mpl
import numpy as np
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

from src.contracts import BASE, BASELINE, BATCHES, CONFIGS, GRPO, SFT, Config, Report, Step, read_steps

BG, TEXT, MUTED, HAIRLINE = "#0D1117", "#F0F6FC", "#A8B3C2", "#293340"
GRAY, VIOLET, BLUE, GREEN, AMBER = "#8B949E", "#D2A8FF", "#58A6FF", "#3FB950", "#FFCA76"
COLORS: dict[Config, str] = {BASELINE: GRAY, BASE: VIOLET, SFT: BLUE, GRPO: GREEN}
LABELS: dict[Config, str] = {BASELINE: "7B alone", BASE: "Base draft", SFT: "SFT", GRPO: "SFT + GRPO"}
DPI = 300
WIDTH, HEIGHT = 1600, 900


def canvas(index: int, title: str, report: Report) -> Figure:
    fig = Figure(figsize=(WIDTH / DPI, HEIGHT / DPI), dpi=DPI, facecolor=BG)
    FigureCanvasAgg(fig)
    fig.text(
        0.046,
        0.925,
        f"GLINT     /     SPECULATIVE DECODING     /     0{index}",
        color=BLUE,
        fontsize=4.4,
        weight="bold",
    )
    if report.source == "synthetic":
        stamp, accent = "SYNTHETIC DATA    /    NOT A BENCHMARK", AMBER
    elif index == 2:
        stamp, accent = "MBPP VALIDATION    /    TRL GRPO", MUTED
    else:
        stamp, accent = f"{report.hardware}    /    SGLANG {report.sglang_version}", MUTED
    fig.text(0.954, 0.925, stamp, color=accent, fontsize=4.35, ha="right", weight="bold")
    fig.text(0.043, 0.815, title, color=TEXT, fontsize=10.4, weight="bold")
    subtitle = "Qwen2.5-Coder-Instruct     0.5B draft  →  7B target"
    if report.source == "modal":
        subtitle += f"     ·     {report.sft_steps} SFT + {report.grpo_steps} GRPO steps"
    fig.text(0.047, 0.754, subtitle, color=MUTED, fontsize=5.45)
    separator(fig, 0.705)
    return fig


def separator(fig: Figure, height: float) -> None:
    fig.add_artist(
        mpl.lines.Line2D(
            [0.046, 0.954], [height, height], transform=fig.transFigure, color=HAIRLINE, linewidth=0.34
        )
    )


def plot_area(fig: Figure, rect: tuple[float, float, float, float]) -> Axes:
    axis = fig.add_axes(rect, facecolor=BG)
    axis.set_axisbelow(True)
    axis.grid(axis="y", color=HAIRLINE, linewidth=0.24)
    axis.tick_params(axis="both", colors=MUTED, labelsize=4.8, pad=2.7, length=0)
    axis.spines[:].set_visible(False)
    return axis


def crossover(report: Report) -> str:
    ratios = [
        report.get(GRPO, batch).tok_per_sec / report.get(BASELINE, batch).tok_per_sec for batch in BATCHES
    ]
    for i in range(1, len(BATCHES)):
        if (ratios[i - 1] > 1) != (ratios[i] > 1):
            return f"1x crossover: B{BATCHES[i - 1]} → B{BATCHES[i]}  ·  hardware cause unprofiled"
    return "No 1x crossover observed at B1, B8 or B32"


def quality_label(report: Report) -> tuple[str, str]:
    if report.source == "synthetic":
        return "HumanEval not run", AMBER
    if report.same_pass_results:
        if not report.measurements[0].passed:
            return "HumanEval  ·  No passing tasks", AMBER
        return "HumanEval  ·  0.0% pass@1 loss vs 7B", GREEN
    return "HumanEval  ·  Paired outcomes differ", AMBER


def money_chart(report: Report) -> Figure:
    fig = canvas(1, "Does training the draft speed up decoding?", report)
    fig.text(0.047, 0.64, "Throughput", fontsize=6.6, color=TEXT, weight="bold")
    fig.text(
        0.187, 0.64, "tok/s  ·  concurrent requests  ·  speedup vs 7B alone", fontsize=4.9, color=MUTED
    )
    for x, config in zip((0.047, 0.177, 0.323, 0.402), CONFIGS, strict=True):
        fig.text(x, 0.586, f"■  {LABELS[config]}", fontsize=4.65, color=COLORS[config], weight="bold")
    fig.text(0.644, 0.64, "Mean acceptance  τ", fontsize=6.6, color=TEXT, weight="bold")
    fig.text(0.644, 0.586, "SGLang tokens / verify   ·   batch 1", fontsize=4.65, color=MUTED)
    axis = plot_area(fig, (0.090, 0.225, 0.495, 0.314))
    positions = np.arange(3)
    top = max(m.tok_per_sec for m in report.measurements)
    for index, config in enumerate(CONFIGS):
        values = [report.get(config, b).tok_per_sec for b in BATCHES]
        xs = positions + (index - 1.5) * 0.217
        axis.bar(xs, values, width=0.182, color=COLORS[config], zorder=2)
        for x, value, batch in zip(xs, values, BATCHES, strict=True):
            text = f"{value:.0f}" if value >= 100 else f"{value:.1f}"
            axis.text(x, value + top * 0.027, text, color=TEXT, va="bottom", ha="center", fontsize=4)
            if config == GRPO:
                gain = value / report.get(BASELINE, batch).tok_per_sec
                axis.text(
                    x,
                    value + top * 0.142,
                    f"{gain:.2f}x",
                    color=GREEN if gain >= 1 else AMBER,
                    fontsize=4.4,
                    weight="bold",
                    ha="center",
                    va="bottom",
                )
    axis.set_xlim(-0.53, 2.53)
    axis.set_ylim(0, top * 1.34)
    axis.set_xticks(positions, [f"Batch {b}" for b in BATCHES], fontsize=5.1)
    axis.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
    axis.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    axis = plot_area(fig, (0.673, 0.225, 0.273, 0.314))
    stages = (BASE, SFT, GRPO)
    rates = [report.acceptance(c, 1) for c in stages]
    precision = 3 if max(rates) - min(rates) < 0.1 else 2
    axis.plot(positions, rates, color=MUTED, linewidth=0.62)
    for i, (stage, value) in enumerate(zip(stages, rates, strict=True)):
        axis.scatter(i, value, s=13, color=COLORS[stage], zorder=4, edgecolors=BG, linewidths=0.5)
        axis.text(
            i,
            value + max(rates) * 0.092,
            f"{value:.{precision}f}",
            ha="center",
            color=COLORS[stage],
            fontsize=6.3,
            weight="bold",
        )
    axis.set_xticks(positions, ["Base", "SFT", "SFT + GRPO"], fontsize=4.85)
    axis.set_xlim(-0.28, 2.38)
    axis.set_ylim(0, max(rates) * 1.31)
    axis.yaxis.set_major_locator(MaxNLocator(nbins=4))
    separator(fig, 0.13)
    boundary = (
        "Memory vs. compute bound requires profiling" if report.source == "synthetic" else crossover(report)
    )
    fig.text(0.046, 0.058, boundary, fontsize=4.6, color=MUTED)
    verdict, color = quality_label(report)
    count = f"  ·  n={len(report.task_ids)}" if report.source == "modal" else ""
    fig.text(
        0.95,
        0.057,
        verdict + count,
        ha="right",
        color=color,
        fontsize=4.75,
        weight="bold",
        bbox={"boxstyle": "round,pad=0.44", "ec": color, "fc": BG, "lw": 0.24},
    )
    return fig


def smooth(steps: list[Step], window: int = 5) -> tuple[list[float], list[float]]:
    if window < 1 or not steps:
        raise ValueError("Expected observations and a positive window")
    means, deviations = [], []
    for i in range(len(steps)):
        group = steps[max(0, i + 1 - window) : i + 1]
        mean = fmean(step.mean_accept_length for step in group)
        sum_squares = sum(7 * s.reward_std**2 + 8 * (s.mean_accept_length - mean) ** 2 for s in group)
        means.append(mean)
        deviations.append(sqrt(sum_squares / (8 * len(group) - 1)))
    return means, deviations


def reward_chart(report: Report, steps: list[Step]) -> Figure:
    fig = canvas(2, "How far does the draft match?", report)
    fig.text(0.046, 0.638, "Accepted prefix length", fontsize=6.5, weight="bold", color=TEXT)
    fig.text(0.953, 0.641, "Raw steps", fontsize=4.65, color=GRAY, ha="right")
    fig.text(0.828, 0.641, "±1 pooled SD", fontsize=4.65, color=BLUE, ha="right")
    fig.text(0.68, 0.641, "5-step mean", fontsize=4.65, color=GREEN, weight="bold", ha="right")
    axis = plot_area(fig, (0.092, 0.22, 0.811, 0.365))
    xs = [step.step for step in steps]
    values, stdevs = smooth(steps)
    means, sigmas = np.asarray(values), np.asarray(stdevs)
    axis.fill_between(xs, means - sigmas, means + sigmas, color=BLUE, alpha=0.17, linewidth=0)
    axis.plot(xs, [s.mean_accept_length for s in steps], color=GRAY, linewidth=0.43, alpha=0.92)
    axis.plot(xs, means, color=GREEN, linewidth=1.0, zorder=4)
    axis.scatter(
        xs[-1], means[-1], color=GREEN, edgecolors=BG, linewidths=0.6, s=15, zorder=5, clip_on=False
    )
    axis.annotate(
        f"{means[-1]:.2f}",
        (xs[-1], means[-1]),
        xytext=(4, 0),
        textcoords="offset points",
        ha="left",
        va="center",
        color=GREEN,
        weight="bold",
        fontsize=5.9,
    )
    lo = min(float(np.min(means - sigmas)), 0)
    hi = max(float(np.max(means + sigmas)), max(step.mean_accept_length for step in steps), 1)
    axis.set_ylim(lo, hi * 1.1)
    axis.set_xlim(1, max(xs[-1], 2))
    if len(xs) == 1:
        axis.set_xticks([1])
    else:
        axis.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=8))
    axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
    axis.set_xlabel("GRPO optimizer step", color=MUTED, fontsize=4.55, labelpad=2.2)
    separator(fig, 0.107)
    fig.text(
        0.046,
        0.042,
        "Eight on-policy completions per prompt   ·   32-token cap",
        fontsize=4.65,
        color=MUTED,
    )
    fig.text(
        0.953, 0.042, "Reward excludes the verifier's own token", fontsize=4.65, ha="right", color=MUTED
    )
    return fig


def summary(report: Report) -> str:
    if report.source == "synthetic":
        status = "**Synthetic layout preview.** No Modal measurements or accuracy claims yet."
    else:
        status = (
            f"**{report.hardware}** · SGLang {report.sglang_version} · one {len(report.task_ids)}-task HumanEval slice · "
            f"{report.sft_steps} SFT and {report.grpo_steps} GRPO steps."
        )
    lines = [
        status,
        "",
        "| Draft | B1 tok/s | B8 tok/s | B32 tok/s | B1 τ | B1 TTFT | B1 ITL | B1 pass@1 |",
        "|:--|--:|--:|--:|--:|--:|--:|--:|",
    ]
    for config in CONFIGS:
        first = report.get(config, 1)
        rates = " | ".join(f"{report.get(config, b).tok_per_sec:,.1f}" for b in BATCHES)
        tau = "N/A" if first.mean_accept_length is None else f"{first.mean_accept_length:.3f}"
        accuracy = f"{first.pass_at_1:.2%}" if report.source == "modal" else "Not run"
        lines.append(
            f"| {LABELS[config]} | {rates} | {tau} | {first.ttft_ms:.1f} ms | {first.itl_ms:.2f} ms | {accuracy} |"
        )
    if report.source == "modal":
        speedups = [report.get(GRPO, b).tok_per_sec / report.get(BASELINE, b).tok_per_sec for b in BATCHES]
        lines.extend(
            [
                "",
                f"**SFT + GRPO vs. 7B alone:** {speedups[0]:.2f}x, {speedups[1]:.2f}x and {speedups[2]:.2f}x throughput at B1, B8 and B32.",
            ]
        )
        if report.same_pass_results and report.measurements[0].passed:
            lines[-1] += (
                f" All 12 cells passed the same {len(report.measurements[0].passed)}/{len(report.task_ids)} tasks (0.0 percentage-point change in pass@1)."
            )
        else:
            lines[-1] += " " + quality_label(report)[0] + "."
        if all(report.acceptance(GRPO, b) > report.acceptance(BASE, b) for b in BATCHES):
            lines.extend(["", "The final draft beat the untrained draft on τ at each concurrency."])
            if not any(report.acceptance(GRPO, b) > report.acceptance(SFT, b) for b in BATCHES):
                lines[-1] += (
                    " It did not beat SFT alone on τ at any concurrency, so this run does not show an incremental GRPO benefit."
                )
    return "\n".join(lines)


def update_readme(path: Path, report: Report) -> None:
    text = path.read_text()
    top, marker, rest = text.partition("![Throughput and acceptance](assets/money_chart.png)")
    _, heading, bottom = rest.partition("## Reproduce")
    if not marker or not heading or "assets/reward_curve.png" not in bottom:
        raise ValueError("README chart references or reproduction heading missing")
    path.write_text(f"{top}{marker}\n\n{summary(report)}\n\n{heading}{bottom}")


def render(results: Path, metrics: Path, assets: Path, readme: Path | None = None) -> None:
    report = Report.model_validate_json(results.read_bytes())
    steps = read_steps(metrics)
    if report.grpo_steps != len(steps):
        raise ValueError("Mismatched training log and benchmark step counts")
    assets.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context({"font.family": "DejaVu Sans", "savefig.bbox": None}):
        for fig, filename in [
            (money_chart(report), "money_chart.png"),
            (reward_chart(report, steps), "reward_curve.png"),
        ]:
            fig.savefig(assets / filename, dpi=DPI, facecolor=BG, metadata={"Software": "Glint"})
            fig.clear()
    if readme is not None:
        update_readme(readme, report)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path("runs/bench/results.json"))
    parser.add_argument("--metrics", type=Path, default=Path("runs/bench/grpo_metrics.jsonl"))
    parser.add_argument("--assets", type=Path, default=Path("assets"))
    parser.add_argument("--readme", type=Path)
    args = parser.parse_args()
    render(args.results, args.metrics, args.assets, args.readme)


if __name__ == "__main__":
    main()
