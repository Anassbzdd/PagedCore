"""Compare free-running paged and contiguous generation on the pinned T4."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from itertools import zip_longest
from pathlib import Path

import torch
from torch import Tensor

from pagedcore.accuracy import ACCURACY_POLICY, LOGIT_TOLERANCE, compare_logits
from pagedcore.config import MODEL_ID, MODEL_REVISION
from pagedcore.decoder import decode, decode_paged, prefill, prefill_paged
from pagedcore.determinism import seed_everything
from pagedcore.engine_types import CapacityCounts, KVReservation, RequestId
from pagedcore.kv_cache import KVAllocator
from pagedcore.oracle import reference_math
from pagedcore.weights import TinyLlamaWeights, load_weights

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Case:
    name: str
    input_ids: list[int]
    limit: int
    stop_on_eos: bool = False
    minimum_emitted: int = 0


@dataclass
class Outcome:
    selected: list[int] = field(default_factory=list)
    emitted: list[int] = field(default_factory=list)
    finish: str = ""


def reference(case: Case, weights: TinyLlamaWeights) -> tuple[Outcome, list[Tensor]]:
    inputs = torch.tensor([case.input_ids], device=weights.embedding.device)
    logits, cache = prefill(inputs, weights)
    outcome = Outcome()
    scores = []
    for step in range(case.limit):
        scores.append(logits[:, -1:, :].cpu())
        token = logits[:, -1:, :].argmax(-1)
        selected = int(token.item())
        outcome.selected.append(selected)
        if case.stop_on_eos and selected == 2:
            outcome.finish = "eos"
            return outcome, scores
        outcome.emitted.append(selected)
        if step + 1 < case.limit:
            logits, cache = decode(token, cache, weights, fp32_attention=True)
    outcome.finish = "length"
    return outcome, scores


def compare_batch(
    cases: tuple[Case, ...],
    weights: TinyLlamaWeights,
    allocator: KVAllocator,
) -> tuple[list[dict], list[int], set[int]]:
    references = {case.name: reference(case, weights) for case in cases}
    device = weights.embedding.device
    outcomes = {case.name: Outcome() for case in cases}
    comparisons: dict[str, list[dict]] = {case.name: [] for case in cases}
    owned: set[RequestId] = set()
    pages: set[int] = set()
    batch_sizes = []
    try:
        last_scores = {}
        for case in cases:
            request = RequestId(case.name)
            credits = (len(case.input_ids) + case.limit - 1 + 15) // 16
            allocator.create(KVReservation(request, credits))
            owned.add(request)
            inputs = torch.tensor([case.input_ids], device=device)
            logits = prefill_paged(inputs, weights, allocator, request)
            last_scores[request] = logits[:, -1:, :]
        active = cases
        while active:
            continuing = []
            for case in active:
                request = RequestId(case.name)
                outcome = outcomes[case.name]
                expected, scores = references[case.name]
                logits = last_scores[request]
                step = len(outcome.selected)
                if allocator.cached_length(request) != len(case.input_ids) + step:
                    raise RuntimeError(
                        f"Unexpected cache length for {case.name} at step {step + 1}"
                    )
                pages.update(allocator.block_table(request))
                if not bool(logits.isfinite().all()):
                    raise ValueError(f"Non-finite paged scores for {case.name} at step {step + 1}")
                # At the first differing choice, both scores still use the same prefix.
                if step < len(scores) and outcome.selected == expected.selected[:step]:
                    comparison = compare_logits(
                        logits.cpu(), scores[step], tolerance=LOGIT_TOLERANCE
                    )
                    comparisons[case.name].append({"position": step + 1, **comparison})
                selected = int(logits.argmax(-1).item())
                outcome.selected.append(selected)
                if case.stop_on_eos and selected == 2:
                    outcome.finish = "eos"
                else:
                    outcome.emitted.append(selected)
                    if len(outcome.emitted) == case.limit:
                        outcome.finish = "length"
                if outcome.finish:
                    allocator.release_all(request)
                    owned.remove(request)
                else:
                    continuing.append(case)
            active = tuple(continuing)
            if active:
                batch_sizes.append(len(active))
                ids = torch.tensor(
                    [[outcomes[case.name].emitted[-1]] for case in active], device=device
                )
                order = tuple(RequestId(case.name) for case in active)
                logits = decode_paged(ids, weights, allocator, order)
                last_scores = {request: logits[row : row + 1] for row, request in enumerate(order)}
    finally:
        for request in owned:
            allocator.release_all(request)

    rows = []
    for case in cases:
        expected, _ = references[case.name]
        actual = outcomes[case.name]
        first_difference = next(
            (
                step
                for step, (left, right) in enumerate(
                    zip_longest(actual.selected, expected.selected), start=1
                )
                if left != right
            ),
            None,
        )
        metrics = comparisons[case.name]
        expected_finish = "eos" if case.stop_on_eos else "length"
        rows.append(
            {
                "case": case.name,
                "prompt_tokens": len(case.input_ids),
                "input_ids": case.input_ids,
                "max_new_tokens": case.limit,
                "expected_finish": expected_finish,
                "reference": asdict(expected),
                "paged": asdict(actual),
                "first_divergence_position": first_difference,
                "common_history_scores": metrics,
                "passed": actual == expected
                and actual.finish == expected_finish
                and len(actual.emitted) >= case.minimum_emitted
                and len(metrics) == len(expected.selected)
                and all(row["max_tolerance_ratio"] <= 1 for row in metrics),
            }
        )
    return rows, batch_sizes, pages


def run_cases(weights: TinyLlamaWeights) -> dict:
    fixtures = json.loads((ROOT / "tests/fixtures/reference_prompts.json").read_text())
    prompts = {row["name"]: row["input_ids"] for row in fixtures["prompts"]}
    batches = (
        (Case("single", prompts["boundary_15"], 4),),
        (
            Case("mixed_short", prompts["boundary_16"], 3),
            Case("mixed_long", prompts["boundary_17"], 16),
        ),
        (
            Case("eos_at_limit", prompts["eos_enabled"], 1, stop_on_eos=True),
            Case(
                "eos_after_decode",
                prompts["eos_enabled"][:-1],
                16,
                stop_on_eos=True,
                minimum_emitted=1,
            ),
        ),
        (Case("maximum_output", prompts["maximum_output"], 256),),
    )
    block_count = 32
    pool = torch.full(
        (22, 2, block_count, 16, 4, 64),
        torch.nan,
        device=weights.embedding.device,
        dtype=torch.float16,
    )
    allocator = KVAllocator(pool)
    empty = CapacityCounts(block_count, block_count, 0, 0, 0, 0)
    previous_pages: set[int] = set()
    waves = []
    for cases in batches:
        print("Running", ", ".join(case.name for case in cases), flush=True)
        rows, batch_sizes, pages = compare_batch(cases, weights, allocator)
        capacity = allocator.capacity()
        waves.append(
            {
                "requests": rows,
                "decode_batch_sizes": batch_sizes,
                "physical_pages": sorted(pages),
                "reused_pages": sorted(pages & previous_pages),
                "capacity_after": asdict(capacity),
                "cleanup_passed": capacity == empty,
            }
        )
        if capacity != empty:
            break
        previous_pages.update(pages)
    complete = len(waves) == len(batches)
    passed = (
        complete
        and 2 in waves[1]["decode_batch_sizes"]
        and 1 in waves[1]["decode_batch_sizes"]
        and all(wave["reused_pages"] for wave in waves[1:])
        and all(wave["cleanup_passed"] for wave in waves)
        and all(row["passed"] for wave in waves for row in wave["requests"])
    )
    return {"status": "passed" if passed else "failed", "waves": waves}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (
        not torch.cuda.is_available()
        or torch.cuda.device_count() != 1
        or "T4" not in torch.cuda.get_device_name(0)
        or torch.__version__ != "2.7.1+cu126"
    ):
        raise SystemExit("One visible T4 and Torch 2.7.1+cu126 are required")
    seed_everything(0)
    with reference_math() as math_settings, torch.inference_mode():
        result = run_cases(load_weights())
        torch.cuda.synchronize()
    report = {
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "policy": ACCURACY_POLICY,
        "logit_atol": LOGIT_TOLERANCE,
        "logit_rtol": LOGIT_TOLERANCE,
        "seed": 0,
        "math_settings": math_settings,
        **result,
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for wave in result["waves"]:
        for row in wave["requests"]:
            print(
                row["case"], "PASS" if row["passed"] else "FAIL", row["first_divergence_position"]
            )
    if result["status"] != "passed":
        raise SystemExit("Generation comparison did not pass; inspect the saved report")


if __name__ == "__main__":
    main()
