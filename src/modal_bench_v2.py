from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Awaitable, Callable
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from typing import Literal, cast

import aiohttp
import modal
from pydantic import Field

from src.contracts import BASELINE, GRPO, SFT, Config, StrictRecord
from src.evaluation import Problem, check_in_sandbox, problems
from src.lcb_manifest import SOURCE_REVISION, SOURCE_SHA256, Manifest, build_manifest
from src.long_prompts import authored
from src.modal_bench import image
from src.runtime import GRPO_PATH, SFT_PATH, SGLANG, VOLUME, WEIGHTS
from src.serving import Batch, Observation, generate, server
from src.study import Capture, Cell, Depth, Mode, Study, Workload, primary, same_greedy_tokens, stats
from src.train_panel import source_identity
from src.training import Stage, checkpoint, verified_tokenizer, verify_hardware

app = modal.App("glint-v2-bench")
volume = modal.Volume.from_name(VOLUME)
CONTEXT = 4096


def run_name(name: str) -> str:
    if not re.fullmatch(r"[a-z][a-z0-9-]{0,47}", name):
        raise ValueError("Choose a versioned run name containing letters, numbers and hyphens")
    return name


class MatrixV2(StrictRecord):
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

    def validate_matrix(self) -> None:
        if not self.task_ids or len(self.task_ids) != len(set(self.task_ids)):
            raise ValueError("Missing or duplicate tasks")
        if self.sglang != SGLANG or "A100" not in self.hardware:
            raise ValueError("Unexpected hardware or backend")
        if [item.cell for item in self.captures] != self.study.cells():
            raise ValueError("Incomplete or reordered measurement matrix")
        for item in self.captures:
            order = self.study.order(len(self.task_ids), item.cell.batch, item.cell.repeat)
            if len(order) != len(item.samples):
                raise ValueError("Mismatched request order or wave padding")
            if self.study.workload == "stress" and any(
                s.stop_type != "length" or s.tokens != self.study.max_new_tokens for s in item.samples
            ):
                raise ValueError("Fixed-length stress did not reach the declared length")
            stats(item)


def training_accounting(paths: dict[Config, Path]) -> dict[str, object]:
    runs: dict[str, dict[str, object]] = {}
    keys = (
        "profile", "context", "proposal_tokens", "steps", "learning_rate", "seed",
        "ordered_base_prompts_sha256", "ordered_contexts_sha256",
        "target_revision", "draft_revision", "sft_source_steps", "sft_source_weights_sha256",
    )
    for config, mode in ((SFT, "continued-sft"), (GRPO, "grpo")):
        path = paths[config]
        report: dict[str, object] = json.loads((path.parent / "run.json").read_bytes())
        if (
            report.get("protocol") != "glint-training-v2" or report.get("mode") != mode
            or report.get("run_id") != path.parent.name
            or report.get("checkpoint_directory") != f"grpo-runs/{path.parent.name}/{path.name}"
        ):
            raise ValueError("Training mode or named checkpoint metadata mismatch")
        with (path / "model.safetensors").open("rb") as weights:
            from hashlib import file_digest

            if file_digest(weights, "sha256").hexdigest() != report.get("checkpoint_weights_sha256"):
                raise ValueError("Training checkpoint weight digest mismatch")
        seconds = report.get("training_wall_seconds")
        tokens = report.get("training_completion_tokens")
        if (
            type(seconds) not in (float, int) or not isinstance(seconds, (float, int))
            or not 0 < seconds < float("inf") or type(tokens) is not int or tokens <= 0
            or not isinstance(report.get("training_wall_scope"), str)
            or not isinstance(report.get("training_completion_token_kind"), str)
        ):
            raise ValueError("Missing or invalid wall seconds or token accounting")
        runs[config] = report
    sft_input = runs[SFT].get("training_input")
    grpo_input = runs[GRPO].get("training_input")
    if sft_input is None and grpo_input is None:
        data_keys = ("mbpp_split", "mbpp_revision")
    elif sft_input == source_identity() and grpo_input == source_identity():
        data_keys = ("training_input", "sft_source_run")
    else:
        raise ValueError("Training runs use different or invalid data provenance")
    if any(
        runs[SFT].get(key) is None or runs[SFT][key] != runs[GRPO].get(key)
        for key in (*keys, *data_keys, "training_wall_scope")
    ):
        raise ValueError("Training runs do not share ordered context and update budget")
    return {
        "control": "update-matched-sft",
        "compute_matched": False,
        "scope": "Training wall time and separately defined completion-token counts; neither proves equal FLOPs",
        "runs": runs,
    }


def digest(value: object) -> str:
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


async def capture(
    session: aiohttp.ClientSession, study: Study, cell: Cell, prompts: list[str]
) -> Capture:
    from time import perf_counter

    warmup = await asyncio.gather(*(
        generate(session, f"def warmup_{i}(n):\n    return", cell.config, warmup=True)
        for i in range(cell.batch)
    ))
    if any(x.tokens != 8 for x in warmup):
        raise ValueError("Invalid warmup")
    samples: list[Observation] = []
    order = study.order(len(prompts), cell.batch, cell.repeat)
    begin = perf_counter()
    for i in range(0, len(order), cell.batch):
        async with asyncio.TaskGroup() as group:
            jobs = [
                group.create_task(
                    generate(session, prompts[j], cell.config, policy=study.policy(cell.mode))
                )
                for j in order[i : i + cell.batch]
            ]
        samples.extend(job.result() for job in jobs)
    return Capture(cell=cell, seconds=perf_counter() - begin, samples=samples)


def benchmark_paths(sft_dir: str, grpo_dir: str) -> dict[Config, Path]:
    sft = WEIGHTS / "grpo-runs" / run_name(sft_dir) / "sft-draft" if sft_dir else SFT_PATH
    grpo = WEIGHTS / "grpo-runs" / run_name(grpo_dir) / "grpo-draft" if grpo_dir else GRPO_PATH
    return {SFT: sft, GRPO: grpo}


@app.function(
    image=image, volumes={str(WEIGHTS): volume}, gpu="A100-80GB", cpu=(2, 4),
    memory=(16384, 49152), max_containers=1, retries=0, timeout=7200,
    single_use_containers=True,
)
async def benchmark(
    name: str, protocol: str, prompt_count: int, sft_dir: str = "", grpo_dir: str = "",
    manifest: Manifest | None = None,
) -> None:
    study = Study.model_validate_json(protocol)
    name = run_name(name)
    out = WEIGHTS / f"study-v2-{name}"
    if out.exists():
        raise FileExistsError("Refusing to overwrite a study capture")
    hardware = verify_hardware()
    paths = benchmark_paths(sft_dir, grpo_dir)
    manifests: dict[str, str] = {}
    for (config, path), stage in zip(paths.items(), ("sft", "grpo"), strict=True):
        checkpoint(path, cast(Stage, stage))
        verified_tokenizer(path)
        manifests[config] = sha256((path / "glint.json").read_bytes()).hexdigest()
    ledger = training_accounting(paths) if study.comparison == "update-matched-sft" else {}
    if study.comparison == "compute-matched-sft":
        raise ValueError("Compute matching is not verified by this implementation; run exploratory original-SFT comparison")
    if version("sglang") != SGLANG:
        raise ValueError("SGLang version changed")
    tokenizer = verified_tokenizer()
    if study.workload == "humaneval":
        tasks = problems(prompt_count)
        task_ids = [t.task_id for t in tasks]
        texts = [t.input_text(tokenizer) for t in tasks]
        input_tasks_hash = digest([t.model_dump() for t in tasks])
    else:
        if study.workload == "livecodebench":
            if (
                manifest is None or manifest["source_revision"] != SOURCE_REVISION
                or manifest["source_sha256"] != SOURCE_SHA256
                or manifest["grading_supported"] is not False
                or len(manifest["prompts"]) != prompt_count
            ):
                raise ValueError("Expected projected prompts from pinned LiveCodeBench source")
            selected = [(row["id"], row["prompt"]) for row in manifest["prompts"]]
            input_tasks_hash = digest(manifest)
        else:
            rows = authored()
            if not 1 <= prompt_count <= len(rows):
                raise ValueError("Invalid count for authored long development prompts")
            selected = rows[:prompt_count]
            input_tasks_hash = digest(selected)
        task_ids = [task_id for task_id, _ in selected]
        texts = []
        for _, prompt in selected:
            rendered = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False,
            )
            if not isinstance(rendered, str):
                raise ValueError("Expected rendered prompt string")
            texts.append(rendered)
    if len(set(texts)) != len(texts) or any(
        len(tokenizer.encode(prompt, add_special_tokens=False)) + study.max_new_tokens + 12 > CONTEXT
        for prompt in texts
    ):
        raise ValueError("Duplicate prompt or insufficient context reserve")
    out.mkdir()
    commit: Callable[[], Awaitable[None]] = volume.commit.aio
    captures: list[Capture] = []
    for group in study.groups():
        first = group[0]
        draft = paths.get(first.config)
        async with server(
            first.config, guesses=first.depth, context=CONTEXT, seed=first.seed,
            draft_path=str(draft) if draft is not None else None,
        ) as session:
            for cell in group:
                value = await capture(session, study, cell, texts)
                stats(value)
                (out / f"{len(captures):04}.json").write_text(value.model_dump_json() + "\n")
                captures.append(value)
        await commit()
    matrix = MatrixV2(
        run=name, study=study, task_ids=task_ids,
        prompts_sha256=digest(texts), input_tasks_sha256=input_tasks_hash,
        hardware=hardware, sglang=version("sglang"), manifests=manifests, captures=captures, training_accounting=ledger,
    )
    matrix.validate_matrix()
    (out / "matrix.json").write_text(matrix.model_dump_json() + "\n")
    await commit()


async def quality(matrix: MatrixV2, tasks: list[Problem], limit: int) -> list[dict[str, object]]:
    if [t.task_id for t in tasks] != matrix.task_ids or digest([t.model_dump() for t in tasks]) != matrix.input_tasks_sha256:
        raise ValueError("Pinned HumanEval grading data differs from captured study")
    gate = asyncio.Semaphore(4)
    by_index: list[list[str]] = []
    for item in matrix.captures:
        order = matrix.study.order(len(tasks), item.cell.batch, item.cell.repeat)
        by_index.append([tasks[i].program(s.text) for i, s in zip(order, item.samples, strict=True)][:len(tasks)])
    unique = dict.fromkeys(variant for row in by_index for variant in row)
    if not 1 <= limit <= 20_000 or len(unique) > limit:
        raise ValueError(f"Need {len(unique)} isolated evaluations; explicit limit is {limit}, no jobs launched")

    async def grade(source: str) -> bool:
        async with gate:
            return await check_in_sandbox(app, source)

    verdicts = dict(zip(unique, await asyncio.gather(*(grade(src) for src in unique)), strict=True))
    return [
        {
            "cell": item.cell.model_dump(),
            "pass_at_1": sum(verdicts[src] for src in row) / len(tasks),
            "passed_ids": [
                tasks[i].task_id for i, src in zip(
                    matrix.study.order(len(tasks), item.cell.batch, item.cell.repeat), row, strict=False
                ) if verdicts[src]
            ],
        }
        for item, row in zip(matrix.captures, by_index, strict=True)
    ]


def csv_ints(raw: str) -> list[int]:
    return [int(value) for value in raw.split(",")]


@app.local_entrypoint()
def main(
    name: str = "dry-run", workload: str = "long", prompt_count: int = 8, repeats: int = 1,
    batches: str = "8", depths: str = "7", modes: str = "greedy", max_new_tokens: int = 1024,
    sft_dir: str = "", grpo_dir: str = "", compute_matched: bool = False,
    execute: bool = False, resume: bool = False, max_seconds: int = 0, grade_limit: int = 0,
    output_dir: str = "runs/v2", lcb_source: str = "", lcb_allowlist: str = "",
) -> None:
    run_name(name)
    if compute_matched:
        raise ValueError("Measured compute matching is not verified yet")
    plan = Study(
        workload=cast(Workload, workload), repeats=repeats,
        batches=cast(list[Batch], csv_ints(batches)), depths=cast(list[Depth], csv_ints(depths)),
        modes=cast(list[Mode], modes.split(",")), max_new_tokens=cast(Literal[256, 512, 1024], max_new_tokens),
        comparison="update-matched-sft" if sft_dir else "original-sft",
    )
    projected: Manifest | None = None
    if workload == "livecodebench":
        if not lcb_source or not lcb_allowlist:
            raise ValueError("LiveCodeBench needs exact local JSONL and reviewed allowlist")
        projected = build_manifest(Path(lcb_source), Path(lcb_allowlist))
        if prompt_count != len(projected["prompts"]):
            raise ValueError("Prompt count must equal the reviewed allowlist length")
    elif lcb_source or lcb_allowlist:
        raise ValueError("LiveCodeBench inputs supplied for a different workload")
    elif not 1 <= prompt_count <= (164 if workload == "humaneval" else len(authored())):
        raise ValueError("Prompt count exceeds declared workload")
    if sft_dir and not grpo_dir:
        raise ValueError("Named SFT control requires the paired named trained GRPO run")
    if grade_limit and workload != "humaneval":
        raise ValueError("Only pinned HumanEval has an integrated isolated checker")
    cells = plan.cells()
    print(json.dumps({
        "name": name, "protocol": plan.model_dump(), "server_starts": len(plan.groups()),
        "quality_grading_supported": workload == "humaneval",
        "source_revision": projected["source_revision"] if projected is not None else None,
        "source_manifest_sha256": digest(projected) if projected is not None else None,
        "measured_requests": sum(len(plan.order(prompt_count, c.batch, c.repeat)) for c in cells),
        "warmup_requests": sum(c.batch for c in cells), "timeout_seconds": max_seconds,
        "max_gpu_only_usd": round(max_seconds * .000747, 4),
        "grading_limit": grade_limit,
    }, indent=2))
    if not execute and not resume:
        return
    if execute and resume:
        raise ValueError("Choose execute or resume, never both")
    if execute:
        if not 60 <= max_seconds <= 7200:
            raise ValueError("Choose an explicit elapsed GPU timeout between 60 and 7200 seconds")
        benchmark.with_options(timeout=max_seconds).remote(
            name, plan.model_dump_json(), prompt_count, sft_dir, grpo_dir, projected
        )
    raw = b"".join(volume.read_file(f"/study-v2-{name}/matrix.json"))
    matrix = MatrixV2.model_validate_json(raw)
    matrix.validate_matrix()
    if matrix.study != plan or matrix.run != name or len(matrix.task_ids) != prompt_count:
        raise ValueError("Capture does not match requested study")
    if projected is not None and matrix.input_tasks_sha256 != digest(projected):
        raise ValueError("Capture does not match the pinned LiveCodeBench prompt manifest")
    destination = Path(output_dir) / name
    destination.mkdir(exist_ok=False, parents=True)
    (destination / "matrix.json").write_bytes(raw)
    scores = asyncio.run(quality(matrix, problems(prompt_count), grade_limit)) if grade_limit else []
    baselines = {
        (row.cell.batch, row.cell.repeat): row for row in matrix.captures
        if row.cell.config == BASELINE and row.cell.mode == "greedy"
    }
    report = {
        "primary": primary(plan, matrix.captures).model_dump(),
        "measurements": [
            {
                "cell": item.cell.model_dump(),
                "stats": stats(item).model_dump(),
                "greedy_exact_vs_target": same_greedy_tokens(
                    item, baselines[item.cell.batch, item.cell.repeat]
                ) if item.cell.mode == "greedy" else None,
            }
            for item in matrix.captures
        ],
        "quality": scores,
        "quality_status": (
            "retrospective-sandboxed-humaneval" if scores else "not-graded-humaneval"
            if workload == "humaneval" else "prompt-only-no-quality-grader"
        ),
        "greedy_parity_scope": "Exact returned token IDs and stop reasons; not external code correctness",
        "training_accounting": matrix.training_accounting,
    }
    (destination / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
