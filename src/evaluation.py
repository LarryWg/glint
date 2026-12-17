from __future__ import annotations

import ast
import asyncio
import json
from statistics import fmean
from typing import TYPE_CHECKING

import modal
from pydantic import Field

from src.contracts import BASELINE, EVAL_REVISION, Measurement, StrictRecord
from src.serving import Trial

if TYPE_CHECKING:
    from transformers import Qwen2TokenizerFast


class Problem(StrictRecord):
    task_id: str
    prompt: str
    test: str
    entry_point: str = Field(pattern=r"^[A-Za-z_][A-Za-z_0-9]*$")

    def input_text(self, tokenizer: Qwen2TokenizerFast) -> str:
        chat = tokenizer.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": "Continue this Python function. Return only code, no Markdown.\n"
                    + self.prompt,
                }
            ],
            add_generation_prompt=True,
            tokenize=False,
        )
        if not isinstance(chat, str):
            raise ValueError("Expected chat text")
        return chat + self.prompt

    def assertion_source(self) -> str:
        if not self.task_id.startswith("HumanEval/"):
            return self.test
        tree = ast.parse(self.prompt)
        target = tree.body[-1]
        if not isinstance(target, ast.FunctionDef) or target.name != self.entry_point:
            raise ValueError(f"Unexpected HumanEval entry point for {self.task_id}")
        prefix = "".join(self.prompt.splitlines(keepends=True)[: target.lineno - 1])
        return prefix + self.test

    def program(self, completion: str) -> str:
        return json.dumps(
            {
                "candidate": self.prompt + completion,
                "test": self.assertion_source(),
                "entry": self.entry_point,
            },
            sort_keys=True,
        )


def problems(count: int) -> list[Problem]:
    from datasets import load_dataset

    if not 1 <= count <= 164:
        raise ValueError("Expected 1 through 164 HumanEval tasks")
    data = load_dataset("openai/openai_humaneval", split="test", revision=EVAL_REVISION)
    selected = [Problem.model_validate({k: row[k] for k in Problem.model_fields}) for row in data][:count]
    if len({p.task_id for p in selected}) != count:
        raise ValueError("Incomplete or duplicate HumanEval tasks")
    return selected


RUNNER = r"""
import ast
import json
import os
import random
import signal
import subprocess
import sys

worker = '''
import ast
import json
import os
import sys
result = os.fdopen(int(sys.argv[1]), "w", buffering=1)
task = json.loads(sys.stdin.readline())
scope = {"__name__": "__candidate__"}
exec(compile(task["candidate"], "<candidate>", "exec"), scope)
function = scope[task["entry"]]
for request in sys.stdin:
    args, kwargs = ast.literal_eval(request)
    print(repr(function(*args, **kwargs)), file=result)
'''

def time_limit(signum, frame):
    raise TimeoutError

if os.geteuid() != 0:
    raise RuntimeError("An isolated root supervisor is required to drop worker privileges")
task = json.loads(sys.stdin.read())
checks = {}
exec(compile(task["test"], "<humaneval>", "exec"), checks)
reader, writer = os.pipe()
proc = subprocess.Popen(
    [sys.executable, "-I", "-S", "-u", "-c", worker, str(writer)],
    stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    user=65534, group=65534, extra_groups=[], pass_fds=(writer,), env={},
    cwd="/tmp", text=True, start_new_session=True
)
os.close(writer)
answers = os.fdopen(reader, "r")
calls = 0

def candidate(*args, **kwargs):
    global calls
    proc.stdin.write(repr((args, kwargs)) + "\n")
    proc.stdin.flush()
    answer = answers.readline(65537)
    if not answer.endswith("\n") or len(answer) > 65536:
        raise ValueError("invalid response")
    calls += 1
    return ast.literal_eval(answer)

signal.signal(signal.SIGALRM, time_limit)
signal.alarm(4)
passed = False
try:
    proc.stdin.write(json.dumps({"candidate":task["candidate"], "entry":task["entry"]}) + "\n")
    proc.stdin.flush()
    random.seed(42)
    checks[task["entry"]] = candidate
    checks["check"](candidate)
    passed = calls > 0
except (AssertionError, BrokenPipeError, SyntaxError, ValueError, TypeError, TimeoutError, ArithmeticError, IndexError, KeyError, UnicodeError, RecursionError):
    passed = False
finally:
    signal.alarm(0)
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait()
    answers.close()
print("passed" if passed else "failed")
"""


async def check_in_sandbox(app: modal.App, source: str) -> bool:
    sandbox = await modal.Sandbox.create.aio(
        "python",
        "-I",
        "-S",
        "-c",
        RUNNER,
        app=app,
        image=modal.Image.debian_slim(python_version="3.12"),
        block_network=True,
        include_oidc_identity_token=False,
        timeout=20,
        cpu=(0.25, 1),
        memory=(256, 512),
    )
    try:
        sandbox.stdin.write(source.encode())
        sandbox.stdin.write_eof()
        await sandbox.stdin.drain.aio()
        await sandbox.wait.aio()
        verdict = (await sandbox.stdout.read.aio()).strip()
        if sandbox.returncode != 0 or verdict not in ("passed", "failed"):
            raise RuntimeError("HumanEval sandbox failed; not counting this as a model error")
        return verdict == "passed"
    finally:
        if sandbox.returncode is None:
            await sandbox.terminate.aio()


def summarize(trial: Trial, tasks: list[Problem], verdicts: dict[str, bool]) -> Measurement:
    passed = [
        task.task_id
        for task, sample in zip(tasks, trial.samples[: len(tasks)], strict=True)
        if verdicts[task.program(sample.text)]
    ]
    tokens = sum(s.tokens for s in trial.samples)
    gaps = sum(s.gaps for s in trial.samples)
    if not gaps:
        raise ValueError("No measurable inter-token gaps")
    checks = sum(s.verifications for s in trial.samples if s.verifications is not None)
    prefill_only = 0
    if trial.config != BASELINE:
        if not checks or any(s.verifications is None and s.tokens != 1 for s in trial.samples):
            raise ValueError("Missing speculative verification counters")
        prefill_only = sum(s.verifications is None for s in trial.samples)
    elif checks:
        raise ValueError("Unexpected baseline speculative metrics")
    return Measurement(
        config=trial.config,
        batch_size=trial.batch_size,
        tok_per_sec=tokens / trial.seconds,
        mean_accept_length=(tokens - prefill_only) / checks if checks else None,
        prefill_only=prefill_only,
        repeat_changes=sum(
            sample.text != trial.samples[index % len(tasks)].text
            for index, sample in enumerate(trial.samples)
            if index >= len(tasks)
        ),
        ttft_ms=fmean(s.ttft_ns for s in trial.samples) / 1e6,
        itl_ms=sum(s.decode_ns for s in trial.samples) / gaps / 1e6,
        pass_at_1=len(passed) / len(tasks),
        passed=passed,
        request_count=len(trial.samples),
        output_tokens=tokens,
        seconds=trial.seconds,
    )


async def grade(app: modal.App, tasks: list[Problem], trials: list[Trial]) -> list[Measurement]:
    sources = dict.fromkeys(
        task.program(sample.text)
        for trial in trials
        for task, sample in zip(tasks, trial.samples[: len(tasks)], strict=True)
    )
    gate = asyncio.Semaphore(4)

    async def evaluate(source: str) -> bool:
        async with gate:
            return await check_in_sandbox(app, source)

    outcomes = await asyncio.gather(*(evaluate(source) for source in sources))
    verdicts = dict(zip(sources, outcomes, strict=True))
    return [summarize(trial, tasks, verdicts) for trial in trials]
