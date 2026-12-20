"""Run one benchmark repetition from a saved workload and arrival schedule."""

import argparse
import asyncio
import json
import os
import signal
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import httpx
from benchmarks.adapters.pagedcore import PagedCoreAdapter
from benchmarks.adapters.vllm import VLLMAdapter
from benchmarks.analysis import analyze_run
from benchmarks.client import run_requests
from benchmarks.evidence import RunProvenance, capture_run
from benchmarks.schedules.generate import load_replay


async def run(config: dict, output: Path) -> None:
    repository = Path(__file__).resolve().parent.parent
    workload = Path(config["workload"])
    schedule = Path(config["schedule"])
    requests, _, _ = load_replay(schedule, workload, start_at=0)
    backend = config["backend"]
    if backend not in ("pagedcore", "vllm"):
        raise ValueError("Unknown backend")
    command = config["server_command"]
    if (
        not isinstance(command, list)
        or not command
        or not all(isinstance(x, str) and x for x in command)
    ):
        raise ValueError("server_command must be a nonempty argument list")
    timeout = float(config["request_timeout_seconds"])
    startup_timeout = float(config["startup_timeout_seconds"])
    if not 0 < startup_timeout < float("inf"):
        raise ValueError("startup_timeout_seconds must be finite and positive")
    output.mkdir(parents=True, exist_ok=False)
    (output / "config.json").write_text(
        json.dumps(config, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    provenance = RunProvenance(
        backend,
        config["run_order"],
        {"server": tuple(command), "client": tuple(sys.argv)},
        config["environment"],
    )
    async with capture_run(
        output / "raw.jsonl",
        repository=repository,
        workload=workload,
        schedule=schedule,
        gpu_uuid=config["gpu_uuid"],
        provenance=provenance,
        timeout_seconds=timeout,
    ) as capture:
        process = subprocess.Popen(
            command,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=os.name == "posix",
        )
        try:
            loop = asyncio.get_running_loop()
            deadline = loop.time() + startup_timeout
            async with httpx.AsyncClient(trust_env=False, timeout=2) as client:
                try:
                    async with asyncio.timeout_at(deadline):
                        while True:
                            if process.poll() is not None:
                                raise RuntimeError("Server exited before readiness")
                            try:
                                response = await client.get(config["readiness_url"])
                            except httpx.HTTPError:
                                pass
                            else:
                                if response.status_code == 200:
                                    if process.poll() is not None:
                                        raise RuntimeError("Server exited before readiness")
                                    break
                            await asyncio.sleep(0.5)
                except TimeoutError:
                    raise TimeoutError("Server readiness deadline exceeded") from None
            capture.begin_warmup(engine_settings=config["engine_settings"])
            adapter = PagedCoreAdapter() if backend == "pagedcore" else VLLMAdapter()
            for index in range(20):
                request = replace(requests[index % len(requests)], scheduled_at=loop.time())
                result = (
                    await run_requests(
                        config["base_url"], adapter, [request], timeout_seconds=timeout
                    )
                )[0]
                if result.outcome != "completed":
                    raise RuntimeError(f"Warmup failed: {result.reason}")
            await capture.measure(config["base_url"])
        finally:
            try:
                if os.name == "posix":
                    os.killpg(process.pid, signal.SIGTERM)
                else:
                    process.terminate()
            except ProcessLookupError:
                pass
            try:
                await asyncio.to_thread(process.wait, 10)
            except subprocess.TimeoutExpired:
                if os.name == "posix":
                    os.killpg(process.pid, signal.SIGKILL)
                else:
                    process.kill()
                await asyncio.to_thread(process.wait)
    summary = analyze_run(output / "raw.jsonl")
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    rows = []

    def flatten(prefix: str, value: object) -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                flatten(f"{prefix}.{key}" if prefix else key, child)
        else:
            rows.append(f"| {prefix} | {json.dumps(value, ensure_ascii=False)} |")

    flatten("", summary)
    (output / "summary.md").write_text(
        "# Benchmark summary\n\nSampled VRAM may miss short peaks. Times are in seconds.\n\n"
        "| Metric | Value |\n| --- | --- |\n" + "\n".join(rows) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    asyncio.run(run(json.loads(args.config.read_text(encoding="utf-8")), args.output))


if __name__ == "__main__":
    main()
