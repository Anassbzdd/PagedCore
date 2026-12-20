"""Measure paged CUDA workspace and verify stream-ordered page reuse on T4."""

from __future__ import annotations

import argparse
import json
import os
import traceback
from collections.abc import Callable
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any

import torch
from scripts.measure_dense_workspace import _sample
from torch import Tensor

from pagedcore.config import PagedCoreConfig
from pagedcore.decoder import decode_paged, prefill, prefill_paged
from pagedcore.determinism import seed_everything
from pagedcore.engine_types import CapacityCounts, KVReservation, RequestId
from pagedcore.kv_cache import KVAllocator, allocate_kv_pool
from pagedcore.oracle import reference_math
from pagedcore.weights import TinyLlamaWeights, load_weights


class UnsafeBoundary(RuntimeError):
    """Injected uncertainty at the boundary before releasing a live page."""


def _prompt(length: int, offset: int = 0) -> Tensor:
    return (torch.arange(length, device="cuda:0")[None] + offset) % 31


def _project_prompt(inputs: Tensor, weights: TinyLlamaWeights) -> tuple[Tensor, Tensor]:
    _, cache = prefill(inputs, weights)
    key, value = (
        torch.stack([layer[kind][0].transpose(0, 1) for layer in cache.layers]) for kind in (0, 1)
    )
    return key, value


def _shared_prompt_first_tokens(logits: Tensor, batch_size: int) -> Tensor:
    """Build decode inputs for rows that share the same prompt and selected token."""
    selected = logits[:, -1].argmax(dim=-1, keepdim=True)
    return selected.expand(batch_size, -1).contiguous()


def _empty(allocator: KVAllocator) -> bool:
    count = allocator.capacity().total_blocks
    return allocator.capacity() == CapacityCounts(count, count, 0, 0, 0, 0)


def _measure(
    record: dict[str, Any],
    margin_bytes: int,
    operation: Callable[[], Tensor],
) -> None:
    before = _sample("before")
    record["before"] = before
    torch.cuda.reset_peak_memory_stats(0)
    logits = operation()
    after = _sample("after_forward")
    record["after_forward"] = after
    record["logits_shape"] = list(logits.shape)
    record["last_logits_finite"] = bool(logits[:, -1].isfinite().all())
    del logits
    cleanup = _sample("after_dropping_logits")
    record["after_dropping_logits"] = cleanup
    allocated = after["peak_allocated_bytes"] - before["allocated_bytes"]
    reserved = after["peak_reserved_bytes"] - before["reserved_bytes"]
    record["peak_allocated_increment_bytes"] = allocated
    record["peak_reserved_increment_bytes"] = reserved
    record["retained_allocated_increment_bytes"] = (
        cleanup["allocated_bytes"] - before["allocated_bytes"]
    )
    record["passed"] = (
        max(allocated, reserved) <= margin_bytes
        and min(snapshot["device_free_bytes"] for snapshot in (before, after, cleanup)) > 0
        and record["last_logits_finite"]
    )
    print(record["case"], "allocated bytes", allocated, "reserved bytes", reserved, flush=True)


def _workspace(weights: TinyLlamaWeights, report: dict[str, Any]) -> bool:
    config = PagedCoreConfig()
    report["config"] = asdict(config)
    margin = config.workspace_margin_mib * 2**20
    torch.cuda.empty_cache()
    report["weights_loaded"] = _sample("weights_loaded")
    pool = allocate_kv_pool(config)
    allocator = KVAllocator(pool)
    pointer = pool.untyped_storage().data_ptr()
    report["pool_bytes"] = pool.untyped_storage().nbytes()
    pool_ready = _sample("pool_ready")
    report["pool_ready"] = pool_ready
    maximum_prompt = _prompt(config.context_limit - 1)
    tokens = torch.full((config.max_active_sequences, 1), 3, device="cuda:0", dtype=torch.long)
    # One real projection provides valid long KV histories for all requests in the load test.
    host_seed = tuple(t.cpu() for t in _project_prompt(maximum_prompt, weights))
    torch.cuda.empty_cache()
    requests = tuple(RequestId(str(index)) for index in range(config.max_active_sequences))
    newcomer = requests[-1]
    blocks = config.context_limit // config.block_tokens
    runs: list[dict[str, Any]] = report["runs"]
    for length in (config.context_limit - config.block_tokens, config.context_limit - 1):
        key, value = (tensor[:, :length].to("cuda:0") for tensor in host_seed)
        for request in requests:
            allocator.create(KVReservation(request, blocks))
            allocator.append(request, key, value)
        del key, value
        before = allocator.capacity()
        record = {"case": "maximum_active_decode", "history_length": length}
        record["capacity_before"] = asdict(before)
        runs.append(record)
        _measure(record, margin, lambda: decode_paged(tokens, weights, allocator, requests))
        after = allocator.capacity()
        record["capacity_after"] = asdict(after)
        expected_added = len(requests) if length % config.block_tokens == 0 else 0
        record["passed"] &= (
            before.active_slots == after.active_slots == config.max_active_sequences
            and before.live_cached_token_slots == len(requests) * length
            and after.live_cached_token_slots == len(requests) * (length + 1)
            and after.owned_blocks - before.owned_blocks == expected_added
            and record["logits_shape"] == [len(requests), 1, 32000]
        )
        if length == config.context_limit - 1:
            allocator.release_all(newcomer)
            for repetition in range(2):
                held = allocator.capacity()
                allocator.create(KVReservation(newcomer, blocks))
                record = {
                    "case": "long_prefill_with_resident_kv",
                    "repetition": repetition + 1,
                    "prompt_tokens": maximum_prompt.shape[1],
                    "resident_capacity": asdict(held),
                }
                runs.append(record)
                _measure(
                    record,
                    margin,
                    lambda: prefill_paged(maximum_prompt, weights, allocator, newcomer),
                )
                record["passed"] &= (
                    held.active_slots == len(requests) - 1
                    and held.live_cached_token_slots == (len(requests) - 1) * config.context_limit
                    and allocator.cached_length(newcomer) == maximum_prompt.shape[1]
                    and record["logits_shape"] == [1, maximum_prompt.shape[1], 32000]
                )
                allocator.release_all(newcomer)
                record["passed"] &= allocator.capacity() == held
                if repetition:
                    record["passed"] &= record["retained_allocated_increment_bytes"] == 0
            for request in requests[:-1]:
                allocator.release_all(request)
        else:
            for request in requests:
                allocator.release_all(request)
        if not _empty(allocator):
            raise RuntimeError("Allocator resources remained after the workload")
    report["final_capacity"] = asdict(allocator.capacity())
    report["stable_pool"] = pointer == pool.untyped_storage().data_ptr()
    report["final_memory"] = _sample("after_releasing_all_requests")
    initial = report["weights_loaded"]["allocator_stats"]
    final = report["final_memory"]["allocator_stats"]
    counters = {name: final[name] - initial[name] for name in ("num_alloc_retries", "num_ooms")}
    report["allocator_counter_deltas"] = counters
    growth = (
        max(row["after_forward"]["peak_reserved_bytes"] for row in runs)
        - pool_ready["reserved_bytes"]
    )
    report["largest_reserved_increment_from_pool_bytes"] = growth
    return (
        all(row["passed"] for row in runs)
        and report["stable_pool"]
        and growth <= margin
        and not any(counters.values())
    )


def _decode_to_output_limit(
    token_ids: Tensor,
    weights: TinyLlamaWeights,
    allocator: KVAllocator,
    requests: tuple[RequestId, ...],
    record: dict[str, Any],
) -> Tensor:
    steps = record["decode_steps"]
    record["decode_steps_dispatched"] = 0
    started = perf_counter()
    print(f"Starting decode loop with {steps} steps.", flush=True)
    logits: Tensor | None = None
    for step in range(1, steps + 1):
        logits = decode_paged(token_ids, weights, allocator, requests)
        token_ids = logits[:, -1].argmax(dim=-1, keepdim=True)
        record["decode_steps_dispatched"] = step
        if step <= 3 or step % 5 == 0 or step == steps:
            print(
                f"Decode steps dispatched {step}/{steps} after {perf_counter() - started:.1f}s",
                flush=True,
            )
    if logits is None:
        raise RuntimeError("maximum-output decode had no decode steps")
    return logits


def _maximum_output(weights: TinyLlamaWeights, report: dict[str, Any]) -> bool:
    """Measure the longest request at the full active limit, including its decode tail."""
    config = PagedCoreConfig()
    prompt_tokens = config.context_limit - config.max_new_tokens
    cached_tokens = prompt_tokens + config.max_new_tokens - 1
    blocks_per_request = (cached_tokens + config.block_tokens - 1) // config.block_tokens
    request_count = config.max_active_sequences
    margin = config.workspace_margin_mib * 2**20
    report["config"] = asdict(config)
    report["request_case"] = {
        "prompt_tokens": prompt_tokens,
        "max_new_tokens": config.max_new_tokens,
        "max_active_sequences": request_count,
        "cached_tokens_at_output_limit": cached_tokens,
        "blocks_per_request": blocks_per_request,
        "ignore_eos": True,
    }
    torch.cuda.empty_cache()
    weights_loaded = _sample("weights_loaded")
    pool = allocate_kv_pool(config)
    allocator = KVAllocator(pool)
    pointer = pool.untyped_storage().data_ptr()
    report["pool_bytes"] = pool.untyped_storage().nbytes()
    pool_ready = _sample("pool_ready")
    prompt = _prompt(prompt_tokens)
    seed_key, seed_value = _project_prompt(prompt, weights)
    host_seed = (seed_key.cpu(), seed_value.cpu())
    del seed_key, seed_value
    torch.cuda.empty_cache()

    requests = tuple(RequestId(f"max-output-{index}") for index in range(request_count))
    for request in requests[:-1]:
        allocator.create(KVReservation(request, blocks_per_request))
        key, value = (tensor.to("cuda:0") for tensor in host_seed)
        allocator.append(request, key, value)
        del key, value

    newcomer = requests[-1]
    allocator.create(KVReservation(newcomer, blocks_per_request))
    before_prefill = allocator.capacity()
    report["capacity_before_maximum_prefill"] = asdict(before_prefill)
    prefill_record: dict[str, Any] = {
        "case": "maximum_output_prefill_with_resident_histories",
        "prompt_tokens": prompt_tokens,
        "resident_sequences": request_count - 1,
        "capacity_before": asdict(before_prefill),
    }
    report["runs"].append(prefill_record)
    first_tokens: Tensor | None = None

    def prefill_newcomer() -> Tensor:
        nonlocal first_tokens
        logits = prefill_paged(prompt, weights, allocator, newcomer)
        # All 32 synthetic requests use identical prompt IDs, so they select the same seed token.
        first_tokens = _shared_prompt_first_tokens(logits, request_count)
        return logits

    _measure(prefill_record, margin, prefill_newcomer)
    after_prefill = allocator.capacity()
    prefill_record["capacity_after"] = asdict(after_prefill)
    prefill_record["passed"] &= (
        before_prefill.active_slots == request_count
        and before_prefill.reserved_blocks == request_count * blocks_per_request
        and after_prefill.live_cached_token_slots == request_count * prompt_tokens
        and all(allocator.cached_length(request) == prompt_tokens for request in requests)
        and prefill_record["logits_shape"] == [1, prompt_tokens, 32000]
    )
    if first_tokens is None:
        raise RuntimeError("maximum-output prefill did not select its first output token")
    decode_input_tokens = first_tokens

    decode_before = allocator.capacity()
    decode_record: dict[str, Any] = {
        "case": "maximum_output_decode_at_active_limit",
        "decode_steps": config.max_new_tokens - 1,
        "output_tokens_including_prefill_selection": config.max_new_tokens,
        "capacity_before": asdict(decode_before),
    }
    report["runs"].append(decode_record)

    _measure(
        decode_record,
        margin,
        lambda: _decode_to_output_limit(
            decode_input_tokens, weights, allocator, requests, decode_record
        ),
    )
    after_decode = allocator.capacity()
    decode_record["capacity_after"] = asdict(after_decode)
    decode_record["passed"] &= (
        after_decode.active_slots == request_count
        and after_decode.live_cached_token_slots == request_count * cached_tokens
        and after_decode.owned_blocks == request_count * blocks_per_request
        and all(allocator.cached_length(request) == cached_tokens for request in requests)
        and decode_record["logits_shape"] == [request_count, 1, 32000]
    )

    for request in requests:
        allocator.release_all(request)
    report["final_capacity"] = asdict(allocator.capacity())
    report["stable_pool"] = pointer == pool.untyped_storage().data_ptr()
    report["final_memory"] = _sample("after_releasing_all_requests")
    initial = weights_loaded["allocator_stats"]
    final = report["final_memory"]["allocator_stats"]
    counters = {name: final[name] - initial[name] for name in ("num_alloc_retries", "num_ooms")}
    report["allocator_counter_deltas"] = counters
    growth = (
        max(row["after_forward"]["peak_reserved_bytes"] for row in report["runs"])
        - pool_ready["reserved_bytes"]
    )
    report["largest_reserved_increment_from_pool_bytes"] = growth
    free_blocks = report["final_capacity"]["free_blocks"]
    report["passed"] = (
        all(row["passed"] for row in report["runs"])
        and report["final_capacity"] == asdict(CapacityCounts(free_blocks, free_blocks, 0, 0, 0, 0))
        and report["stable_pool"]
        and growth <= margin
        and not any(counters.values())
    )
    return report["passed"]


def _reuse(weights: TinyLlamaWeights, report: dict[str, Any], *, inject_fault: bool) -> bool:
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    foreign_stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        pool = torch.empty((22, 2, 1, 16, 4, 64), device="cuda:0", dtype=torch.float16)
        allocator = KVAllocator(pool)
        request_a, request_b = RequestId("old"), RequestId("new")
        prompt_a, prompt_b = _prompt(15), _prompt(15, offset=11)
        token_a, token_b = prompt_a[:, :1], prompt_b[:, :1]
        key_b, value_b = _project_prompt(prompt_b, weights)

        def baseline(request: RequestId, prompt: Tensor, token: Tensor) -> tuple[Tensor, Tensor]:
            allocator.create(KVReservation(request, 1))
            prefill_paged(prompt, weights, allocator, request)
            expected_logits = decode_paged(token, weights, allocator, (request,))
            expected_page = pool.clone()
            allocator.release_all(request)
            return expected_logits, expected_page

        expected_a, page_a = baseline(request_a, prompt_a, token_a)
        expected_b, page_b = baseline(request_b, prompt_b, token_b)
        observed_old_page = torch.empty_like(pool)
        observed_new_page = torch.empty_like(pool)
        old_read_done = torch.cuda.Event()
        old_read_done.record(stream)
        stream.synchronize()
        if torch.equal(page_a, page_b):
            raise RuntimeError("Reuse control requires distinct old and new page contents")

        allocator.create(KVReservation(request_a, 1))
        prefill_paged(prompt_a, weights, allocator, request_a)
        old_logits = decode_paged(token_a, weights, allocator, (request_a,))
        old_block = allocator.block_table(request_a)[0]
        before = allocator.capacity()
        # Keep an observable read queued behind the old decode while the host recycles the page.
        torch.cuda._sleep(250_000_000)
        observed_old_page.copy_(pool)
        old_read_done.record(stream)
        report["old_read_pending_at_release_boundary"] = not old_read_done.query()
        report["old_owner_released"] = False
        report["new_owner_admitted"] = False
        if inject_fault:
            report["capacity_at_injected_boundary"] = asdict(before)
            raise UnsafeBoundary("Injected unsafe CUDA state before releasing the old owner")

        with torch.cuda.stream(foreign_stream):
            try:
                allocator.release_all(request_a)
            except RuntimeError as error:
                if "owning CUDA stream" not in str(error):
                    raise
            else:
                raise RuntimeError("Page release succeeded on a foreign stream")
        report["foreign_release_rejected"] = allocator.capacity() == before
        allocator.release_all(request_a)
        report["old_owner_released"] = True
        allocator.create(KVReservation(request_b, 1))
        report["new_owner_admitted"] = True
        allocator.append(request_b, key_b, value_b)
        report["old_read_pending_after_new_prefill_write_queued"] = not old_read_done.query()
        new_block = allocator.block_table(request_b)[0]
        new_logits = decode_paged(token_b, weights, allocator, (request_b,))
        observed_new_page.copy_(pool)
        allocator.release_all(request_b)
        stream.synchronize()
        report["same_physical_block"] = old_block == new_block
        report["old_read_exact"] = torch.equal(observed_old_page, page_a)
        report["new_read_exact"] = torch.equal(observed_new_page, page_b)
        report["both_decode_logits_exact"] = torch.equal(old_logits, expected_a) and torch.equal(
            new_logits, expected_b
        )
        report["cleanup_passed"] = _empty(allocator)
        return all(value for value in report.values() if isinstance(value, bool))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("workspace", "maximum-output", "reuse", "unsafe-boundary"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (
        not torch.cuda.is_available()
        or torch.cuda.device_count() != 1
        or "t4" not in torch.cuda.get_device_name(0).casefold()
        or torch.__version__ != "2.7.1+cu126"
    ):
        raise SystemExit("One visible T4 and Torch 2.7.1+cu126 are required")
    if (
        torch.cuda.memory.get_allocator_backend() != "native"
        or os.environ.get("PYTORCH_NO_CUDA_MEMORY_CACHING") == "1"
    ):
        raise SystemExit("The native CUDA caching allocator is required")
    seed_everything(0)
    report: dict[str, Any] = {
        "case": args.case,
        "captured_at_utc": datetime.now(UTC).isoformat(),
        "seed": 0,
        "status": "failed",
        "torch": torch.__version__,
        "allocator_config": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
        "runs": [],
    }
    exit_code = 1
    try:
        with reference_math() as settings, torch.inference_mode():
            report["math_settings"] = settings
            weights = load_weights()
            if args.case == "workspace":
                passed = _workspace(weights, report)
            elif args.case == "maximum-output":
                passed = _maximum_output(weights, report)
            else:
                passed = _reuse(weights, report, inject_fault=args.case == "unsafe-boundary")
            if passed and args.case != "unsafe-boundary":
                report["status"] = "passed"
                exit_code = 0
    except UnsafeBoundary as error:
        report["error"] = str(error)
        report["status"] = "injected_unsafe_boundary"
        exit_code = 42
    except Exception:
        report["error"] = traceback.format_exc()
    finally:
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(args.case, report["status"])
    raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
