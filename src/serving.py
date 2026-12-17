from __future__ import annotations

import asyncio
import math
import os
import signal
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from time import monotonic, perf_counter_ns
from typing import Literal

import aiohttp
from pydantic import BaseModel, ConfigDict, NonNegativeInt, PositiveFloat, PositiveInt

from src.contracts import (
    BASE,
    BASELINE,
    DRAFT_MODEL,
    DRAFT_REVISION,
    GRPO,
    SEED,
    SFT,
    TARGET_MODEL,
    TARGET_REVISION,
    Config,
    StrictRecord,
)
from src.runtime import GRPO_PATH, SFT_PATH

HOST = "http://127.0.0.1:30117"
Batch = Literal[1, 8, 32]


class Meta(BaseModel):
    model_config = ConfigDict(strict=True, allow_inf_nan=False)
    completion_tokens: NonNegativeInt
    finish_reason: dict[str, object] | None
    spec_accept_length: PositiveFloat | None = None
    spec_verify_ct: PositiveInt | None = None


class Event(BaseModel):
    model_config = ConfigDict(strict=True)
    text: str
    meta_info: Meta


class Observation(StrictRecord):
    text: str
    tokens: PositiveInt
    ttft_ns: PositiveInt
    decode_ns: NonNegativeInt
    gaps: NonNegativeInt
    verifications: PositiveInt | None


class Trial(StrictRecord):
    config: Config
    batch_size: Batch
    seconds: PositiveFloat
    samples: list[Observation]


class StreamTrace:
    def __init__(self, start_ns: int, speculative: bool) -> None:
        self.start_ns = start_ns
        self.speculative = speculative
        self.first_ns: int | None = None
        self.last_ns = 0
        self.first_count = 0
        self.count = 0
        self.finished: Event | None = None

    def observe(self, event: Event, now_ns: int) -> None:
        meta = event.meta_info
        if (
            self.finished
            or now_ns < max(self.start_ns, self.last_ns)
            or meta.completion_tokens < self.count
        ):
            raise ValueError("Invalid SGLang stream ordering")
        if meta.completion_tokens > self.count:
            self.count = meta.completion_tokens
            self.last_ns = now_ns
            if self.first_ns is None:
                self.first_ns = now_ns
                self.first_count = self.count
        if meta.finish_reason is not None:
            if meta.finish_reason.get("matched") == "NaN happened":
                raise ValueError("SGLang reported a non-finite or invalid token")
            if meta.finish_reason.get("type") not in ("stop", "length"):
                raise RuntimeError(f"SGLang generation failed: {meta.finish_reason}")
            self.finished = event

    def result(self) -> Observation:
        if self.first_ns is None or self.finished is None:
            raise ValueError("No completed SGLang token stream")
        meta = self.finished.meta_info
        no_verification = self.count == 1 and not (
            {"spec_accept_length", "spec_verify_ct"} & meta.model_fields_set
        )
        if self.speculative and not no_verification:
            if meta.spec_accept_length is None or meta.spec_verify_ct is None:
                raise ValueError("Missing SGLang spec_accept_length or spec_verify_ct")
            if not math.isclose(meta.spec_accept_length, self.count / meta.spec_verify_ct, rel_tol=1e-6):
                raise ValueError("SGLang speculative counters disagree")
        elif meta.spec_accept_length is not None or meta.spec_verify_ct is not None:
            raise ValueError("Unexpected speculative metrics for baseline")
        return Observation(
            text=self.finished.text,
            tokens=self.count,
            ttft_ns=self.first_ns - self.start_ns,
            decode_ns=self.last_ns - self.first_ns,
            gaps=self.count - self.first_count,
            verifications=meta.spec_verify_ct,
        )


def server_args(config: Config) -> list[str]:
    args = [
        sys.executable,
        "-m",
        "sglang.launch_server",
        "--model-path",
        TARGET_MODEL,
        "--revision",
        TARGET_REVISION,
        "--host",
        "127.0.0.1",
        "--port",
        "30117",
        "--dtype",
        "bfloat16",
        "--context-length",
        "2048",
        "--mem-fraction-static",
        "0.78",
        "--random-seed",
        str(SEED),
        "--max-running-requests",
        "32",
        "--cuda-graph-max-bs",
        "32",
        "--disable-overlap-schedule",
        "--disable-radix-cache",
        "--attention-backend",
        "triton",
        "--sampling-backend",
        "pytorch",
        "--stream-interval",
        "1",
    ]
    if config != BASELINE:
        draft = {BASE: DRAFT_MODEL, SFT: str(SFT_PATH), GRPO: str(GRPO_PATH)}[config]
        args.extend(
            [
                "--speculative-algorithm",
                "STANDALONE",
                "--speculative-draft-model-path",
                draft,
                "--speculative-num-steps",
                "3",
                "--speculative-eagle-topk",
                "1",
                "--speculative-num-draft-tokens",
                "4",
            ]
        )
        if config == BASE:
            args.extend(["--speculative-draft-model-revision", DRAFT_REVISION])
    return args


async def await_health(session: aiohttp.ClientSession, process: asyncio.subprocess.Process) -> None:
    deadline = monotonic() + 420
    while monotonic() < deadline:
        if process.returncode is not None:
            raise RuntimeError(f"SGLang exited during startup: {process.returncode}")
        try:
            async with session.get(f"{HOST}/health", timeout=aiohttp.ClientTimeout(total=3)) as reply:
                if reply.status == 200:
                    return
                if reply.status != 503:
                    reply.raise_for_status()
        except (aiohttp.ClientConnectorError, TimeoutError):
            pass
        await asyncio.sleep(1)
    raise TimeoutError("SGLang readiness timeout")


@asynccontextmanager
async def server(config: Config) -> AsyncIterator[aiohttp.ClientSession]:
    process = await asyncio.create_subprocess_exec(*server_args(config), start_new_session=True)
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=240)) as session:
            await await_health(session, process)
            yield session
    finally:
        if process.returncode is None:
            if process.pid <= 1:
                raise RuntimeError("Invalid SGLang process group")
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGTERM)
            try:
                await asyncio.wait_for(process.wait(), 25)
            except TimeoutError:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                await process.wait()


async def generate(
    session: aiohttp.ClientSession, prompt: str, config: Config, *, warmup: bool = False
) -> Observation:
    payload = {
        "text": prompt,
        "stream": True,
        "sampling_params": {
            "temperature": 0.0,
            "max_new_tokens": 8 if warmup else 256,
            "ignore_eos": warmup,
            "stop": [] if warmup else ["\nclass ", "\ndef ", "\nif __name__", "\n```"],
        },
    }
    trace = StreamTrace(perf_counter_ns(), config != BASELINE)
    async with session.post(f"{HOST}/generate", json=payload) as reply:
        reply.raise_for_status()
        async for line in reply.content:
            now_ns = perf_counter_ns()
            if not line.strip():
                continue
            if line.strip() == b"data: [DONE]":
                result = trace.result()
                if result.tokens > (8 if warmup else 256):
                    raise ValueError("Completion exceeded its token limit")
                return result
            if not line.startswith(b"data: "):
                raise ValueError("Unrecognized SGLang SSE payload")
            trace.observe(Event.model_validate_json(line[6:]), now_ns)
    raise ValueError("Truncated SGLang SSE stream")


def requests_for(prompts: list[str]) -> list[str]:
    if not prompts:
        raise ValueError("Empty prompt set")
    count = 32 * ((len(prompts) + 31) // 32)
    return [prompts[i % len(prompts)] for i in range(count)]


async def wave(
    session: aiohttp.ClientSession, config: Config, texts: list[str], *, warmup: bool = False
) -> list[Observation]:
    async with asyncio.TaskGroup() as group:
        jobs = [group.create_task(generate(session, text, config, warmup=warmup)) for text in texts]
    return [job.result() for job in jobs]


async def measure(
    session: aiohttp.ClientSession, config: Config, batch_size: Batch, prompts: list[str]
) -> Trial:
    prepared = await wave(
        session, config, [f"def warmup_{i}(n):\n    return" for i in range(batch_size)], warmup=True
    )
    if any(s.tokens != 8 or (config != BASELINE and s.verifications is None) for s in prepared):
        raise ValueError("SGLang did not complete warmup as configured")
    inputs = requests_for(prompts)
    observations: list[Observation] = []
    start = perf_counter_ns()
    for i in range(0, len(inputs), batch_size):
        observations.extend(await wave(session, config, inputs[i : i + batch_size]))
    return Trial(
        config=config,
        batch_size=batch_size,
        seconds=(perf_counter_ns() - start) / 1e9,
        samples=observations,
    )
