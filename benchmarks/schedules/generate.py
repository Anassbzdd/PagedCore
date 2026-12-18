"""Save one backend-independent Poisson arrival schedule for a workload."""

import argparse
import json
from hashlib import sha256
from math import isfinite
from pathlib import Path
from random import Random

from benchmarks.client import ScheduledRequest


def _read_workload(path: Path) -> tuple[str, list[str]]:
    # Match the frozen workload hashes on both LF and CRLF checkouts.
    text = path.read_text(encoding="utf-8")
    rows = text.removesuffix("\n").split("\n")
    if any(not row.strip() for row in rows):
        raise ValueError("Expected a nonempty workload with one request per line")
    return sha256(text.encode("utf-8")).hexdigest(), rows


def generate_schedule(
    workload: Path, output: Path, *, rate: float, seed: int, repetition: int
) -> None:
    if not isfinite(rate) or rate <= 0:
        raise ValueError("Offered request rate must be finite and positive")
    if repetition < 1:
        raise ValueError("Repetition must be positive")

    workload_hash, rows = _read_workload(workload)
    rng = Random(seed)
    offsets: list[float] = []
    elapsed = 0.0
    for _ in rows:
        arrival = elapsed + rng.expovariate(rate)
        if not isfinite(arrival) or arrival <= elapsed:
            raise ValueError("Rate cannot be represented as strictly increasing arrival times")
        offsets.append(arrival)
        elapsed = arrival

    schedule = {
        "workload_sha256": workload_hash,
        "repetition": repetition,
        "seed": seed,
        "rate_requests_per_second": rate,
        "arrival_offsets_seconds": offsets,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="\n") as file:
        json.dump(schedule, file, indent=2, allow_nan=False)
        file.write("\n")


def load_requests(schedule: Path, workload: Path, *, start_at: float) -> list[ScheduledRequest]:
    """Replay saved offsets against an event-loop clock origin supplied by the caller."""
    requests, _, _ = load_replay(schedule, workload, start_at=start_at)
    return requests


def load_replay(
    schedule: Path, workload: Path, *, start_at: float
) -> tuple[list[ScheduledRequest], str, str]:
    """Return the replay and hashes of the inputs actually parsed."""
    workload_hash, rows = _read_workload(workload)
    schedule_bytes = schedule.read_bytes()
    data = json.loads(schedule_bytes.decode("utf-8"))
    if not isinstance(data, dict) or data.get("workload_sha256") != workload_hash:
        raise ValueError("Schedule does not match the workload SHA-256")
    offsets = data.get("arrival_offsets_seconds")
    if not isinstance(offsets, list) or len(offsets) != len(rows):
        raise ValueError("Expected one schedule offset per workload row")
    if not isfinite(start_at):
        raise ValueError("Schedule start time must be finite")

    requests: list[ScheduledRequest] = []
    previous = start_at
    for index, (offset, row) in enumerate(zip(offsets, rows, strict=True)):
        if type(offset) not in (int, float) or offset <= 0:
            raise ValueError("Arrival offset must be finite and positive")
        scheduled_at = start_at + offset
        if not isfinite(scheduled_at) or scheduled_at <= previous:
            raise ValueError("Schedule must produce strictly increasing finite arrivals")
        previous = scheduled_at
        payload = json.loads(row)
        if (
            not isinstance(payload, dict)
            or not isinstance(payload.get("prompt"), str)
            or type(payload.get("prompt_tokens")) is not int
            or type(payload.get("max_new_tokens")) is not int
            or payload.get("ignore_eos") is not True
        ):
            raise ValueError(f"Invalid fixed-length workload request at row {index + 1}")
        requests.append(
            ScheduledRequest(
                index,
                scheduled_at,
                payload["prompt"],
                payload["prompt_tokens"],
                payload["max_new_tokens"],
            )
        )
    return requests, workload_hash, sha256(schedule_bytes).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--rate", required=True, type=float, help="Offered requests per second")
    parser.add_argument("--seed", required=True, type=int, help="Arrival seed for this repetition")
    parser.add_argument("--repetition", required=True, type=int, help="One-based repetition number")
    args = parser.parse_args()
    try:
        generate_schedule(
            args.workload, args.output, rate=args.rate, seed=args.seed, repetition=args.repetition
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
