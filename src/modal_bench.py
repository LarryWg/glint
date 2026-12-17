from __future__ import annotations

import asyncio
import io
from collections.abc import Awaitable, Callable
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import modal
from pydantic import PositiveInt

from src.contracts import BATCHES, CONFIGS, Report, StrictRecord, read_steps
from src.evaluation import Problem, grade, problems
from src.runtime import CACHE, COMMON, GRPO_PATH, SFT_PATH, SGLANG, STEPS_PATH, VOLUME, WEIGHTS
from src.serving import Trial, measure, requests_for, server
from src.training import checkpoint, verified_tokenizer, verify_hardware

app = modal.App("glint-bench")
volume = modal.Volume.from_name(VOLUME)
image = (
    modal.Image.from_registry("nvidia/cuda:12.9.1-devel-ubuntu22.04", add_python="3.12")
    .apt_install("libgl1", "libglib2.0-0", "libgomp1", "libnuma1", "build-essential")
    .uv_pip_install(*COMMON, f"sglang=={SGLANG}", "torchvision==0.24.1")
    .env({**CACHE, "SGLANG_ENABLE_SPEC_V2": "0"})
    .add_local_python_source("src")
)


class Matrix(StrictRecord):
    task_ids: list[str]
    task_digest: str
    log_digest: str
    request_order: list[str]
    trials: list[Trial]
    hardware: str
    sft_steps: PositiveInt
    grpo_steps: PositiveInt
    sglang_version: str


def digest_tasks(tasks: list[Problem]) -> str:
    return sha256("\n".join(t.model_dump_json() for t in tasks).encode()).hexdigest()


def validate_matrix(matrix: Matrix, tasks: list[Problem], metrics: Path) -> None:
    order = [task.task_id for task in tasks]
    if matrix.task_ids != order or matrix.task_digest != digest_tasks(tasks):
        raise ValueError("Task slice does not match pinned HumanEval inputs")
    if matrix.request_order != requests_for(order):
        raise ValueError("Recorded request order does not match the task slice")
    if matrix.sglang_version != SGLANG or "A100" not in matrix.hardware:
        raise ValueError("Invalid engine version or hardware")
    cells = [(trial.config, trial.batch_size) for trial in matrix.trials]
    if cells != [(c, b) for c in CONFIGS for b in BATCHES]:
        raise ValueError("Missing, duplicate or reordered captures")
    if any(len(trial.samples) != len(matrix.request_order) for trial in matrix.trials):
        raise ValueError("Missing request samples")
    if (
        matrix.log_digest != sha256(metrics.read_bytes()).hexdigest()
        or len(read_steps(metrics)) != matrix.grpo_steps
    ):
        raise ValueError("GRPO training log changed")


@app.function(
    image=image,
    volumes={str(WEIGHTS): volume},
    gpu="A100-80GB",
    cpu=(2, 4),
    memory=(16384, 49152),
    max_containers=1,
    retries=0,
    timeout=7200,
    single_use_containers=True,
)
async def benchmark(prompts: int) -> None:
    commit: Callable[[], Awaitable[None]] = volume.commit.aio
    run_dir = WEIGHTS / f"inference-{prompts}"
    if run_dir.exists():
        raise FileExistsError(
            "Capture exists. Use --resume for a complete capture, never regenerate silently."
        )
    hardware = verify_hardware()
    sft = checkpoint(SFT_PATH, "sft")
    grpo = checkpoint(GRPO_PATH, "grpo")
    if len(read_steps(STEPS_PATH)) != grpo.steps or version("sglang") != SGLANG:
        raise ValueError("Inconsistent GRPO step count or SGLang version")
    tasks = problems(prompts)
    tokenizer = verified_tokenizer()
    verified_tokenizer(SFT_PATH)
    verified_tokenizer(GRPO_PATH)
    texts = [task.input_text(tokenizer) for task in tasks]
    if len(set(texts)) != len(texts):
        raise ValueError("Duplicate rendered prompts")
    if any(len(tokenizer.encode(t, add_special_tokens=False)) > 2048 - 256 for t in texts):
        raise ValueError("HumanEval prompt exceeds context budget")
    run_dir.mkdir()
    trials = []
    order = [task.task_id for task in tasks]
    for config in CONFIGS:
        async with server(config) as session:
            for batch in (1, 8, 32):
                print(f"Measuring {config} at batch {batch}")
                capture = await measure(session, config, batch, texts)
                (run_dir / f"{config}-{batch}.json").write_text(capture.model_dump_json())
                await commit()
                trials.append(capture)
                print(f"Saved {config} B{batch}: {len(capture.samples)} requests, {capture.seconds:.3f}s")
    matrix = Matrix(
        task_ids=order,
        task_digest=digest_tasks(tasks),
        log_digest=sha256(STEPS_PATH.read_bytes()).hexdigest(),
        request_order=requests_for(order),
        trials=trials,
        hardware=hardware,
        sft_steps=sft.steps,
        grpo_steps=grpo.steps,
        sglang_version=version("sglang"),
    )
    validate_matrix(matrix, tasks, STEPS_PATH)
    (run_dir / "measurements.json").write_text(matrix.model_dump_json() + "\n")
    await commit()


@app.local_entrypoint()
def main(prompts: int = 16, output_dir: str = "runs/bench", resume: bool = False) -> None:
    if not 1 <= prompts <= 164:
        raise ValueError("Expected 1 through 164 HumanEval prompts")
    output = Path(output_dir)
    output.mkdir(exist_ok=True, parents=True)
    if (output / "results.json").exists():
        raise FileExistsError("Use a fresh output directory for this run")
    if not resume:
        if f"inference-{prompts}" in {Path(entry.path).name for entry in volume.listdir("/")}:
            raise FileExistsError("Existing inference data. Use --resume to grade it without a GPU.")
        benchmark.with_options(timeout=2400 if prompts <= 16 else 7200).remote(prompts)
    raw = b"".join(volume.read_file(f"/inference-{prompts}/measurements.json"))
    (output / "measurements.json").write_bytes(raw)
    matrix = Matrix.model_validate_json(raw)
    metrics = output / "grpo_metrics.jsonl"
    metrics.write_bytes(b"".join(volume.read_file("/grpo_metrics.jsonl")))
    tasks = problems(prompts)
    validate_matrix(matrix, tasks, metrics)
    measurements = asyncio.run(grade(app, tasks, matrix.trials))
    report = Report(
        source="modal",
        hardware=matrix.hardware,
        sglang_version=matrix.sglang_version,
        task_ids=matrix.task_ids,
        measurements=measurements,
        sft_steps=matrix.sft_steps,
        grpo_steps=matrix.grpo_steps,
    )
    data = (report.model_dump_json(indent=2) + "\n").encode()
    (output / "results.json").write_bytes(data)
    with volume.batch_upload(force=True) as upload:
        upload.put_file(io.BytesIO(data), "/results.json")
    if b"".join(volume.read_file("/results.json")) != data:
        raise RuntimeError("Persisted results do not match the local results")
    print(data.decode(), end="")
    if not report.meets_claim:
        raise SystemExit("Evidence does not support strictly better acceptance and unchanged paired pass@1")
