import json
from hashlib import sha256
from math import log1p
from pathlib import Path
from random import Random

import pytest
from benchmarks.adapters.pagedcore import PagedCoreAdapter
from benchmarks.adapters.vllm import VLLMAdapter
from benchmarks.schedules.generate import generate_schedule, load_requests

pytestmark = pytest.mark.benchmark


@pytest.fixture
def workload(tmp_path: Path) -> Path:
    path = tmp_path / "workload.jsonl"
    rows = [
        {"prompt": prompt, "prompt_tokens": 4, "max_new_tokens": 2, "ignore_eos": True}
        for prompt in ("  first\n", "second", "third")
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def test_saved_offsets_are_reproducible_exponential_arrivals(
    workload: Path, tmp_path: Path
) -> None:
    first, copy, second = (tmp_path / f"{name}.json" for name in ("first", "copy", "second"))
    generate_schedule(workload, first, rate=4, seed=123, repetition=1)
    generate_schedule(workload, copy, rate=4, seed=123, repetition=1)
    generate_schedule(workload, second, rate=4, seed=456, repetition=2)

    assert first.read_bytes() == copy.read_bytes()
    schedule = json.loads(first.read_bytes())
    rng = Random(123)
    offsets = schedule["arrival_offsets_seconds"]
    gaps = [offset - prior for prior, offset in zip([0, *offsets[:-1]], offsets, strict=True)]
    assert gaps == pytest.approx([-log1p(-rng.random()) / 4 for _ in range(3)])
    assert (
        schedule["workload_sha256"]
        == sha256(workload.read_text(encoding="utf-8").encode("utf-8")).hexdigest()
    )
    assert schedule["rate_requests_per_second"] == 4
    assert schedule["seed"] == 123
    assert schedule["repetition"] == 1
    assert json.loads(second.read_bytes())["arrival_offsets_seconds"] != offsets
    assert "first" not in first.read_text(encoding="utf-8")
    with pytest.raises(FileExistsError):
        generate_schedule(workload, first, rate=5, seed=456, repetition=1)
    assert first.read_bytes() == copy.read_bytes()


def test_both_backends_replay_identical_offsets_and_raw_prompts(
    workload: Path, tmp_path: Path
) -> None:
    schedule = tmp_path / "repetition.json"
    generate_schedule(workload, schedule, rate=4, seed=123, repetition=1)
    paged = load_requests(schedule, workload, start_at=100)
    vllm = load_requests(schedule, workload, start_at=500)
    paged_adapter, vllm_adapter = PagedCoreAdapter(), VLLMAdapter()

    assert [request.request_id for request in paged] == [0, 1, 2]
    for left, right in zip(paged, vllm, strict=True):
        assert left.request_id == right.request_id
        assert left.scheduled_at - 100 == pytest.approx(right.scheduled_at - 500)
        assert paged_adapter.payload(left)["prompt"] == vllm_adapter.payload(right)["prompt"]
    assert paged[0].prompt == "  first\n"

    workload.write_text(workload.read_text(encoding="utf-8") + "{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        load_requests(schedule, workload, start_at=100)


@pytest.mark.parametrize("offsets", [[0.1, 0.2], [0.2, 0.1, 0.3], [0.1, 0.2, float("inf")]])
def test_replay_rejects_invalid_offsets(
    workload: Path, tmp_path: Path, offsets: list[float]
) -> None:
    schedule = tmp_path / "repetition.json"
    generate_schedule(workload, schedule, rate=4, seed=123, repetition=1)
    data = json.loads(schedule.read_bytes())
    data["arrival_offsets_seconds"] = offsets
    schedule.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match=r"offset|arrivals"):
        load_requests(schedule, workload, start_at=100)
