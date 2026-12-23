"""Run the frozen paired service preflight in the isolated PagedCore environment."""

import argparse
import asyncio
import contextlib
import json
import os
import re
import signal
import subprocess
import time
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import httpx
import pynvml  # type: ignore[import-untyped]
from benchmarks.adapters.pagedcore import PagedCoreAdapter
from benchmarks.adapters.vllm import VLLMAdapter
from benchmarks.client import ScheduledRequest, run_requests
from scripts.check_comparison import verify
from scripts.smoke_deployment import check_service
from transformers import AutoTokenizer

from pagedcore.config import MODEL_ID, MODEL_REVISION
from pagedcore.service import _tokenize_prompt

ROOT = Path(__file__).resolve().parents[1]
WORKLOADS = {
    "short": (128, 32, "e0f36a62c1efff3d8d5a3647f2301a6ba37391bbfd9772152a9a8adc523f5268"),
    "long": (512, 128, "64a1e24a1b32e9e4fad0886c175c8dc8a4a3ee7d4e742047581f833e5ba309ce"),
}
SAMPLE_INTERVAL = 0.05
MAX_SAMPLE_GAP = 0.25


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def server_command(backend, environment):
    if backend == "pagedcore":
        return [
            str(environment / "bin/pagedcore"),
            "serve",
            "--host",
            "127.0.0.1",
            "--port",
            "8000",
            "--kv-pool-mib",
            "8192",
            "--workspace-margin-mib",
            "1536",
            "--max-active-sequences",
            "32",
            "--max-pending-requests",
            "64",
        ]
    return [
        str(environment / "bin/vllm"),
        "serve",
        MODEL_ID,
        "--host",
        "127.0.0.1",
        "--port",
        "8001",
        "--tokenizer",
        MODEL_ID,
        "--revision",
        MODEL_REVISION,
        "--tokenizer-revision",
        MODEL_REVISION,
        "--tensor-parallel-size",
        "1",
        "--dtype",
        "half",
        "--max-model-len",
        "2048",
        "--block-size",
        "16",
        "--gpu-memory-utilization",
        "0.84",
        "--no-enable-prefix-caching",
        "--generation-config",
        "vllm",
        "--no-enable-log-requests",
    ]


def memory_verdict(samples, total, baseline):
    valid = [row["used_bytes"] for row in samples if row["used_bytes"] is not None]
    gaps = [row["gap_seconds"] for row in samples if row["gap_seconds"] is not None]
    complete = bool(samples) and len(valid) == len(samples)
    timely = bool(gaps) and max(gaps) <= MAX_SAMPLE_GAP
    peak = max(valid, default=None)
    return {
        "passed": complete and timely and peak * 10 <= total * 9,
        "samples": len(samples),
        "missing_reads": len(samples) - len(valid),
        "maximum_gap_seconds": max(gaps, default=None),
        "maximum_allowed_gap_seconds": MAX_SAMPLE_GAP,
        "absolute_peak_bytes": peak,
        "baseline_subtracted_peak_bytes": None if peak is None else peak - baseline,
        "device_total_bytes": total,
        "idle_baseline_bytes": baseline,
        "accounting": "NVML legacy device memory, including driver-reserved memory",
        "within_ceiling": peak is not None and peak * 10 <= total * 9,
        "limitation": "50 ms samples can miss shorter peaks",
    }


class MemoryCapture:
    def __init__(self, handle, output):
        self.handle, self.output = handle, output
        self.phase = "idle"
        self.rows = []
        self.stopped = asyncio.Event()
        self.started = asyncio.Event()

    def sample(self, scheduled_at):
        at = time.monotonic()
        try:
            used = int(pynvml.nvmlDeviceGetMemoryInfo(self.handle).used)
        except pynvml.NVMLError:
            used = None
        row = {
            "phase": self.phase,
            "scheduled_at": scheduled_at,
            "sampled_at": at,
            "gap_seconds": None if not self.rows else at - self.rows[-1]["sampled_at"],
            "used_bytes": used,
        }
        self.rows.append(row)
        with self.output.open("a", encoding="utf-8") as file:
            file.write(json.dumps(row) + "\n")

    async def run(self):
        try:
            while not self.stopped.is_set():
                start = time.monotonic()
                await asyncio.to_thread(self.sample, start)
                self.started.set()
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(
                        self.stopped.wait(), max(0, SAMPLE_INTERVAL - (time.monotonic() - start))
                    )
        finally:
            await asyncio.to_thread(self.sample, time.monotonic())


async def wait_idle(handle, baseline, timeout=30, *, output=None):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        observation = {
            "sampled_at": time.monotonic(),
            "runner_pid": os.getpid(),
            "baseline_bytes": baseline,
        }
        try:
            info = pynvml.nvmlDeviceGetMemoryInfo(handle, version=pynvml.nvmlMemory_v2)
            used = int(info.used)
            processes = pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
            observation.update(
                used_bytes=used,
                driver_reserved_bytes=int(info.reserved),
                compute_processes=[
                    {"pid": int(p.pid), "used_bytes": p.usedGpuMemory} for p in processes
                ],
                idle=used <= baseline and not processes,
            )
        except Exception as error:
            observation.update(idle=False, error_type=type(error).__name__)
            raise
        finally:
            if output is not None:
                with output.open("a", encoding="utf-8") as file:
                    file.write(json.dumps(observation, allow_nan=False) + "\n")
        if observation["idle"]:
            return used
        await asyncio.sleep(0.5)
    raise RuntimeError("GPU did not return to the idle baseline")


async def wait_ready(http, path, process, timeout=900):
    async with asyncio.timeout(timeout):
        while True:
            if process.poll() is not None:
                raise RuntimeError("Server exited before readiness")
            try:
                response = await http.get(path, timeout=2)
                if response.status_code == 200 and process.poll() is None:
                    return
            except httpx.RequestError:
                pass
            await asyncio.sleep(0.5)


def stop_server(process):
    # Kill only the group created for this launch, including orphaned engine children.
    forced = False
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGTERM)
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        process.poll()
        try:
            os.killpg(process.pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.1)
    else:
        forced = True
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
    process.wait(timeout=10)
    return {"returncode": process.returncode, "forced": forced}


def validate_settings(backend, settings):
    if backend == "pagedcore":
        config = settings["settings"]
        expected = {
            "kv_pool_mib": 8192,
            "workspace_margin_mib": 1536,
            "max_active_sequences": 32,
            "max_pending_requests": 64,
            "context_limit": 2048,
            "block_tokens": 16,
            "max_new_tokens": 256,
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
        }
        if any(config.get(k) != v for k, v in expected.items()):
            raise RuntimeError("PagedCore settings differ from the frozen protocol")
        if settings["kv_cache"]["total_blocks"] != 23831:
            raise RuntimeError("PagedCore KV allocation differs from the frozen protocol")
        return {"dtype": "float16", "blocks": 23831, "allocated_bytes": 23831 * 352 * 1024}
    model, cache = settings["model_config"], settings["cache_config"]
    if (
        model["dtype"] not in ("float16", "torch.float16")
        or model["max_model_len"] != 2048
        or model["model"] != MODEL_ID
        or model["tokenizer"] != MODEL_ID
        or model["revision"] != MODEL_REVISION
        or model["tokenizer_revision"] != MODEL_REVISION
        or model["generation_config"] != "vllm"
        or model["quantization"] is not None
        or cache["block_size"] != 16
        or cache["gpu_memory_utilization"] != 0.84
        or cache["enable_prefix_caching"] is not False
        or cache["cache_dtype"] not in ("auto", "float16", "half")
        or settings["parallel_config"]["tensor_parallel_size"] != 1
    ):
        raise RuntimeError("vLLM settings differ from the frozen protocol")
    blocks = cache["num_gpu_blocks"]
    if type(blocks) is not int or blocks <= 0:
        raise RuntimeError("vLLM did not report its allocated GPU block count")
    return {"dtype": "float16", "blocks": blocks, "allocated_bytes": blocks * 352 * 1024}


def load_workloads():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    workloads = {}
    for name, (prompt_count, output_count, digest) in WORKLOADS.items():
        path = ROOT / f"benchmarks/workloads/{name}.jsonl"
        data = path.read_bytes()
        if sha256(data).hexdigest() != digest:
            raise RuntimeError("Frozen workload hash mismatch")
        rows = [json.loads(line) for line in data.splitlines()]
        if len(rows) != 100:
            raise RuntimeError("Frozen workload must have 100 rows")
        ids = []
        for row in rows:
            tokens = _tokenize_prompt(tokenizer, row["prompt"])
            if (
                len(tokens) != row["prompt_tokens"]
                or row["prompt_tokens"] != prompt_count
                or row["max_new_tokens"] != output_count
                or row["ignore_eos"] is not True
                or tokens[0] != tokenizer.bos_token_id
                or tokenizer.eos_token_id in tokens
            ):
                raise RuntimeError("Frozen workload token policy mismatch")
            ids.append(tokens)
        workloads[name] = (rows, ids)
    return workloads


async def exercise(backend, http, base, process, workloads, output, capture, result):
    if backend == "pagedcore":
        await asyncio.to_thread(check_service, 8000, lambda: process.poll() is None)
        capture.phase = "streaming"
    else:
        capture.phase = "prompt_eos"
        await asyncio.to_thread(verify, 8001)
        result["fixture_prompt_eos"] = "passed"
        result["workload_prompt_ids"] = {}
        for name, (rows, ids) in workloads.items():
            result["workload_prompt_ids"][name] = 0
            for row, expected in zip(rows, ids, strict=True):
                response = await http.post(
                    "/v1/completions",
                    json={
                        "model": MODEL_ID,
                        "prompt": row["prompt"],
                        "max_tokens": 1,
                        "temperature": 0,
                        "add_special_tokens": True,
                        "ignore_eos": True,
                        "stream": False,
                        "return_token_ids": True,
                    },
                )
                response.raise_for_status()
                reply = response.json()
                if (
                    tuple(reply["choices"][0]["prompt_token_ids"]) != expected
                    or reply["usage"]["prompt_tokens"] != len(expected)
                    or reply["usage"]["completion_tokens"] != 1
                ):
                    raise RuntimeError("Live workload prompt ID or token count mismatch")
                result["workload_prompt_ids"][name] += 1
    adapter = PagedCoreAdapter() if backend == "pagedcore" else VLLMAdapter()
    capture.phase = "warmup"
    for index, row in enumerate(workloads["short"][0][:20]):
        await stream_case(base, adapter, row, index, "warmup", output)
    capture.phase = "streaming"
    for index, (name, (rows, _)) in enumerate(workloads.items(), 20):
        await stream_case(base, adapter, rows[0], index, name, output)


async def stream_case(base, adapter, row, index, phase, output):
    request = ScheduledRequest(
        index,
        asyncio.get_running_loop().time(),
        row["prompt"],
        row["prompt_tokens"],
        row["max_new_tokens"],
    )
    [result] = await run_requests(base, adapter, [request], timeout_seconds=600)
    with output.open("a", encoding="utf-8") as file:
        file.write(json.dumps({"phase": phase, **asdict(result)}) + "\n")
    if result.outcome != "completed" or result.observed_output_tokens != row["max_new_tokens"]:
        raise RuntimeError("Streamed request failed; see content-free request evidence")
    print(f"{adapter.__class__.__name__}: {phase} {index} completed", flush=True)


async def paired(output, pc, vl, gpu, baseline):
    report = {
        "status": "failed",
        "purpose": "official paired compatibility preflight",
        "protocol": "kaggle-wheel-084-v1",
        "gpu_uuid": gpu,
        "workload_hashes": {name: values[2] for name, values in WORKLOADS.items()},
        "sample_interval_seconds": SAMPLE_INTERVAL,
        "runs": {},
        "pagedcore_tokenizer_counts": {},
    }
    pynvml.nvmlInit()
    try:
        handle = pynvml.nvmlDeviceGetHandleByUUID(gpu)
        total = int(pynvml.nvmlDeviceGetMemoryInfo(handle).total)
        report["stage"] = "workload_tokenization"
        workloads = load_workloads()
        report["pagedcore_tokenizer_counts"] = {
            name: len(rows) for name, (rows, _) in workloads.items()
        }
        for backend, environment in (("pagedcore", pc), ("vllm", vl)):
            result = report["runs"][backend] = {"status": "failed"}
            report["stage"] = f"{backend}_idle_before"
            save(output / "report.json", report)
            await wait_idle(handle, baseline, output=output / f"{backend}-idle-before.jsonl")
            # The ceiling uses legacy NVML accounting, which includes driver reservations.
            ceiling_baseline = int(pynvml.nvmlDeviceGetMemoryInfo(handle).used)
            capture = MemoryCapture(handle, output / f"{backend}-memory.jsonl")
            sampler = asyncio.create_task(capture.run())
            process = None
            command = server_command(backend, environment)
            result["command"] = command
            env = dict(os.environ)
            if backend == "vllm":
                env["VLLM_SERVER_DEV_MODE"] = "1"
            result["development_mode"] = backend == "vllm"
            try:
                await asyncio.wait_for(capture.started.wait(), 5)
                if sampler.done():
                    await sampler
                capture.phase = "startup"
                report["stage"] = f"{backend}_startup"
                with (output / f"{backend}.log").open("w", encoding="utf-8") as log:
                    process = subprocess.Popen(
                        command,
                        env=env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                    port, ready = (8000, "/readyz") if backend == "pagedcore" else (8001, "/health")
                    base = f"http://127.0.0.1:{port}"
                    async with httpx.AsyncClient(
                        base_url=base, trust_env=False, timeout=60
                    ) as http:
                        await wait_ready(http, ready, process)
                        if backend == "pagedcore":
                            settings = json.loads(
                                await asyncio.to_thread(
                                    subprocess.check_output,
                                    [str(pc / "bin/pagedcore"), "env"],
                                    text=True,
                                    env=env,
                                )
                            )
                            response = await http.get("/metrics")
                            response.raise_for_status()
                            settings["kv_cache"] = response.json()["kv_cache"]
                        else:
                            response = await http.get(
                                "/server_info", params={"config_format": "json"}
                            )
                            response.raise_for_status()
                            settings = response.json()["vllm_config"]
                        save(output / f"{backend}-settings.json", settings)
                        result["kv"] = validate_settings(backend, settings)
                        if backend == "vllm":
                            text = (output / "vllm.log").read_text(encoding="utf-8")
                            matches = re.findall(r"Using (\w+) attention backend", text)
                            if not matches:
                                raise RuntimeError(
                                    "Selected vLLM attention backend was not recorded"
                                )
                            result["attention_backend"] = matches[-1]
                        else:
                            result["attention_backend"] = "pagedcore_blockwise_pytorch"
                        report["stage"] = f"{backend}_probes"
                        await exercise(
                            backend,
                            http,
                            base,
                            process,
                            workloads,
                            output / f"{backend}-requests.jsonl",
                            capture,
                            result,
                        )
                        if backend == "pagedcore":
                            deadline = time.monotonic() + 10
                            while True:
                                response = await http.get("/metrics")
                                response.raise_for_status()
                                metrics = response.json()
                                save(output / "pagedcore-final-metrics.json", metrics)
                                kv = metrics["kv_cache"]
                                if not (
                                    any(
                                        kv[k]
                                        for k in (
                                            "occupied_blocks",
                                            "reserved_blocks",
                                            "live_cached_token_slots",
                                        )
                                    )
                                    or metrics["active_sequences"]
                                    or metrics["pending_requests"]
                                ):
                                    break
                                if time.monotonic() >= deadline:
                                    raise RuntimeError("PagedCore retained ownership after drain")
                                await asyncio.sleep(0.05)
            finally:
                capture.phase = "shutdown"
                try:
                    if process is not None:
                        result["shutdown"] = await asyncio.to_thread(stop_server, process)
                    report["stage"] = f"{backend}_idle_after"
                    result["idle_after_bytes"] = await wait_idle(
                        handle, baseline, output=output / f"{backend}-idle-after.jsonl"
                    )
                finally:
                    capture.stopped.set()
                    await sampler
                    result["memory"] = memory_verdict(capture.rows, total, ceiling_baseline)
                    save(output / "report.json", report)
            if result.get("shutdown", {}).get("forced") or not result["memory"]["passed"]:
                raise RuntimeError("Shutdown or memory acceptance failed")
            result["status"] = "passed"
            save(output / "report.json", report)
        report.update(status="passed", stage="complete")
    except BaseException as error:
        # Exception messages from HTTP/tokenizers can contain request data.
        report["error_type"] = type(error).__name__
        raise
    finally:
        save(output / "report.json", report)
        pynvml.nvmlShutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pagedcore-env", type=Path, required=True)
    parser.add_argument("--vllm-env", type=Path, required=True)
    parser.add_argument("--gpu-uuid", required=True)
    parser.add_argument("--baseline-bytes", type=int, required=True)
    args = parser.parse_args()
    try:
        asyncio.run(
            paired(
                args.output, args.pagedcore_env, args.vllm_env, args.gpu_uuid, args.baseline_bytes
            )
        )
    except Exception:
        print("Preflight failed. Inspect report.json and retained evidence.", flush=True)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
