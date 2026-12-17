# Glint V2 study

## Development evidence

The first five-update GRPO smoke used seven draft guesses per rollout. All five
groups tied, all gradient norms were zero, and the checkpoint hash was unchanged.
With the sampling configuration enforced, three of five groups had nonzero
reward variance and the checkpoint changed. This shows a training signal, not
improved acceptance.

The SGLang serving smoke used two authored tasks, one repeat, concurrency 1,
and a 512-token cap. Continued SFT matched target-only on both tasks; stock
and the original no-update GRPO arm did not. Comparing throughput across arms
doing different generation work would be misleading.

The frozen replay used the same two authored tasks and eight offsets per task.
It ran 64 independent greedy draft calls, reusing each stream for depths 3,
5, 7, and 10. Scores were identical between sampling-fixed GRPO and continued
SFT at every depth; stock won this small comparison. This is a proxy for
draft acceptance, not native verifier acceptance or a speedup estimate.

## Experimental boundaries

- Stage 1 is teacher-sequence distillation from greedy 7B completions, not
  on-policy logit distillation. Stage 2 uses exact accepted-prefix rewards and
  logs groups without reward variance.
- The default source is sanitized MBPP (train for SFT, validation for the
  continuation). The [authored training panel](experiments/glint-long-train-r1/train.jsonl)
  uses fixed family membership and exact hashes. No development or sealed
  evaluation examples are included in or loaded by the trainers.
- Continuation comparisons bind the source weights, prompt/context order,
  seed, horizon and updates. This is not compute matching. The
  [separate wall-time comparison](WALL_BUDGET.md) measures training time,
  not FLOPs.
- SGLang v0.5.9 top-k one uses verification width equal to draft guesses plus
  one. Native accepted guesses per verification and emitted tokens per
  verification are different metrics.
- Greedy speed claims require equal output token IDs and finish reasons.
  A length cap is not a realized output length. Sampled serving is a
  separate diagnostic; identical same-seed text is not its correctness gate.
- The HumanEval grader isolates generated code in a network-disabled
  sandbox. The LiveCodeBench loader imports prompts only, does not grade,
  and ships no holdout or hidden tests.

## Optional GPU smoke

These commands explicitly execute on Modal and can incur charges. Verify
credits and limits and use a fresh dedicated volume. Do not run concurrent
training against the same output. This is a wiring test, not the primary study.

```bash
export GLINT_VOLUME=your-dedicated-volume
modal run src/modal_sft.py --max-steps 5 --execute
modal run src/modal_grpo.py --run-id example-sft --max-steps 5 --proposal-tokens 7 --mode continued-sft --execute
modal run src/modal_grpo.py --run-id example-grpo --max-steps 5 --proposal-tokens 7 --mode grpo --execute
modal run src/modal_bench_v2.py --name example-k7 --workload long --prompt-count 2 --batches 1 --depths 7 --modes greedy --max-new-tokens 512 --repeats 1 --sft-dir example-sft --grpo-dir example-grpo --max-seconds 600 --execute
```

For the authored split, supply `--panel-train` and `--panel-manifest` paths
from `experiments/glint-long-train-r1/` to both stages. Add a fresh
`--run-id` to Stage 1 and pass that ID as Stage 2's `--sft-source`.
The panel Stage 1 completion caps are 192, 512, and 1,024. Compare prompt-only
and frozen-prefix contexts as separate experiments. The exact A100 command
`modal run src/modal_oracle_replay.py --execute` requires the historical
checkpoints by hash on the volume. The repository contains the target-only
token projection from authored development tasks, not the weights.

## Confirmatory work not yet completed

Use a frozen longer holdout, greedy concurrency 8, and seven draft guesses
for the primary comparison. Match a defensible training budget, require
exact output token IDs and finish reasons, and test for at least 10% higher
throughput than continued SFT with a paired interval above zero. Resample
independent blocks, not concurrent requests within one run. Sweep depths
3/5/7/10, concurrency, and sampling separately as secondary lanes. There is
no published V2 serving sweep; the renderer refuses incomplete matrices.
