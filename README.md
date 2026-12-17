# Glint

Glint trains a Qwen2.5-Coder 0.5B draft to predict a frozen 7B target, then checks whether more accepted draft tokens make SGLang faster.

**Latest finding:** fixing the GRPO sampling configuration restored a training signal, but the updated draft did not improve prefix acceptance over continued SFT in the development replay. The serving smoke also found greedy token mismatches. **V2 does not establish a speedup or an incremental GRPO gain.**

| Draft checkpoint | Frozen-oracle accepted guesses at k=7 |
| :--- | ---: |
| Stock 0.5B | 6.125 |
| Initial SFT | 5.875 |
| Continued SFT | 5.875 |
| Sampling-fixed GRPO | 5.875 |

This proxy uses 16 frozen contexts from two authored development tasks. It counts consecutive matching guesses before the first mismatch; it is not native SGLang acceptance or throughput. See the [V2 study](STUDY.md) and [development records](results/v2-dev/observations.json).

## Reproduce locally

Requires Python 3.12.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install -e '.[dev]'
ruff check .
mypy --strict src/ tests/
pytest tests/ -v
python -c 'from src.modal_sft import main; main(max_steps=5)'
python -c 'from src.modal_grpo import main; main(run_id="check")'
python -c 'from src.modal_bench_v2 import main; main()'
python -c 'from src.modal_oracle_replay import main; main()'
```

These checks launch no GPU jobs. [STUDY.md](STUDY.md) documents explicit Modal execution and the criteria for a valid performance claim.

## Earlier measurement

An earlier A100 HumanEval smoke tested 16 tasks. Each of its 12 cells passed the same 15/16. GRPO did not beat SFT on acceptance length, and this small paired slice did not establish full-suite quality equivalence. The original [results](results/results.json) and [metrics](results/grpo_metrics.jsonl) remain available.

![Throughput and acceptance](assets/money_chart.png)

**NVIDIA A100 80GB PCIe** · SGLang 0.5.9 · one 16-task HumanEval slice · 5 SFT and 5 GRPO steps.

| Draft | B1 tok/s | B8 tok/s | B32 tok/s | B1 τ | B1 TTFT | B1 ITL | B1 pass@1 |
|:--|--:|--:|--:|--:|--:|--:|--:|
| 7B alone | 88.7 | 358.9 | 849.3 | N/A | 25.5 ms | 10.90 ms | 93.75% |
| Base draft | 167.5 | 505.6 | 932.2 | 3.588 | 30.2 ms | 5.34 ms | 93.75% |
| SFT | 170.4 | 481.0 | 917.4 | 3.649 | 29.8 ms | 5.24 ms | 93.75% |
| SFT + GRPO | 170.0 | 547.6 | 1,052.0 | 3.649 | 30.2 ms | 5.25 ms | 93.75% |

**SFT + GRPO vs. 7B alone:** 1.92x, 1.53x and 1.24x throughput at B1, B8 and B32. All 12 cells passed the same 15/16 tasks (0.0 percentage-point change in pass@1).

The final draft beat the untrained draft on τ at each concurrency. It did not beat SFT alone on τ at any concurrency, so this run does not show an incremental GRPO benefit.

## Reproduce the historical chart

```bash
python -m src.plot_results --results results/results.json --metrics results/grpo_metrics.jsonl
```

![Earlier five-step GRPO reward, not a V2 result](assets/reward_curve.png)
