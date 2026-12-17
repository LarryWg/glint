# Glint · grpo-specdecode

Can a 0.5B draft learn to predict more of a 7B coder’s next tokens? Glint distills Qwen2.5-Coder, refines its accepted prefix with GRPO, then measures whether those extra matches actually speed up SGLang.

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

## Reproduce

**Recreate the measured figures without a GPU.** After installing the dependencies below, render the [12 measured cells](results/results.json) and [five recorded GRPO steps](results/grpo_metrics.jsonl) with `python -m src.plot_results --results results/results.json --metrics results/grpo_metrics.jsonl`. These are a single smoke run, not estimates of the full-suite effect.

To repeat training and inference, use Python 3.12, a Modal workspace with GPU access, and a fresh dedicated volume. Running Modal consumes credits and can incur charges; verify your workspace limits before running. No model API, paid evaluation service, or Hugging Face token is required for these public models.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install -e '.[dev]'
modal token new
export GLINT_VOLUME=glint-specdecode-v1
```

Use one command per stage from the repository root. The five-step run checks wiring and produces real checkpoints, not a guarantee of an improved draft.

```bash
modal run src/modal_sft.py --max-steps 5
modal run src/modal_grpo.py --max-steps 5
modal run --detach src/modal_bench.py --prompts 16
python -m src.plot_results --readme README.md
```

For the full experiment use a different fresh volume, omit both `--max-steps` arguments (120 SFT steps, 43 GRPO steps), and pass `--prompts 164 --output-dir runs/full`. Render that run with `python -m src.plot_results --results runs/full/results.json --metrics runs/full/grpo_metrics.jsonl --readme README.md`. Training refuses to overwrite a previous checkpoint. The benchmark writes `/weights/results.json` and saves raw measurements, the JSON report and matching training log under the output directory. Use a unique directory for each run.

### Resume without repeating inference

Once the detached GPU function starts, it records each completed cell and the final validated matrix under `/weights/inference-16/` (or the requested count). If the local client disconnects after launch, wait for the GPU function to finish, then use `modal run src/modal_bench.py --prompts 16 --resume`. This grades the saved matrix without launching a GPU. It refuses a partial capture, changed prompt digest, mismatched training log, or a duplicate generation. A failed server run leaves completed cells for diagnosis; do not treat a partial run as a benchmark.

## Training

1. The frozen [7B target](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct) generates greedy continuations for [sanitized MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp) train prompts. Fit the [0.5B draft](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct) only on completion tokens, not on the prompt or reference code. Save to `/weights/sft-draft`.
2. [TRL GRPO](https://huggingface.co/docs/trl/v0.24.0/en/grpo_trainer) samples eight fresh completions of up to 32 tokens per held-out MBPP validation prompt. The verifier sees the exact sampled IDs; its causal logit row `i - 1` predicts token `i`. Count matches from the first completion token to the first mismatch, excluding the prompt and any verifier bonus token. No [HumanEval](https://huggingface.co/datasets/openai/openai_humaneval) tasks are used for either stage. Save to `/weights/grpo-draft` and `/weights/grpo_metrics.jsonl`.

![Training reward and standard deviation](assets/reward_curve.png)

The green line is a trailing five-step mean. In the bundled smoke run the raw mean fell from 12.375 to 5.5 across five different prompts. That does not establish a learning trend. The band pools within-step sample variance and between-step variation across groups of eight completions. Training reward is a prefix count, not the same quantity as SGLang’s per-verification output length.

## What is measured

- **Hardware and decoding:** one Modal A100-80GB, four sequential SGLang 0.5.9 server launches, BF16 greedy target, with and without a standalone draft (three speculative steps, top-k one). Identical request order, 256-token output cap, warmups excluded, no prefix cache or overlap scheduler. Timed requests stream over loopback. Each input batch is a concurrent wave of requests, drained before the next. B1/B8/B32 do not assert a constant internal GPU occupancy.
- **Paired workload:** each configuration and batch size sees the same task list, cycled to a multiple of 32 so that B32 never silently runs as B16. A 16-task smoke run uses 32 timed requests per cell; only the first completion per unique task counts for pass@1. The JSON also reports text divergences on repeated requests. These figures are a single-wave smoke measurement at B32, not a distribution over repeated runs. The table reports B1 latency and acceptance. Inspect all 12 cells in the JSON before drawing conclusions.
- **Metrics:** output tokens divided by timed batch-wall seconds; mean request-to-first-token-metadata event time (TTFT); pooled inter-token latency (ITL) from first through last delivered chunk, divided by subsequent tokens. Multi-token speculative bursts share their elapsed interval. Serving τ is the native completion-token count (including prefill and tokens through the stopping point) divided by total verifier iterations, [checked against native per-request counters](https://github.com/sgl-project/sglang/blob/v0.5.9/python/sglang/srt/managers/tokenizer_manager.py). Baseline τ is undefined, never imputed. One-token requests that stop at prefill have no verification; their count is recorded and they only contribute to throughput, TTFT and correctness. A missing or null speculative counter on a verified stream is an error. A speedup crossing 1× is not by itself a hardware bottleneck measurement.
- **Pass@1:** prefix completion with the original HumanEval tests. Each distinct task and candidate pair runs in a fresh [network-blocked Modal Sandbox](https://modal.com/docs/guide/sandbox-networking) with no mounted weights or secrets and a four-second program timeout. The sandbox supervisor runs the official assertions against a separate unprivileged child over a bounded literal-value channel. Child stdout, stderr and exit status cannot declare a pass. Identical programs reuse their verdict; generated code never executes on the host or training worker. A sandbox infrastructure failure aborts the report.
- **Evidence gate:** the benchmark retains measured results and exits nonzero unless the GRPO draft improves τ over the base draft at each batch size and all configurations share exactly the same passing tasks. A 16-task slice does not establish full-suite equivalence or statistical significance.

## Local checks

```bash
ruff check .
mypy --strict src/ tests/
pytest tests/ -v
python -m src.plot_results --results tests/fixtures/results.json --metrics tests/fixtures/grpo_metrics.jsonl --assets runs/preview
```

The last command produces labeled synthetic previews for layout testing only. Each PNG is 1600 × 900 pixels at 300 DPI. The local tests do not launch a Modal job.
