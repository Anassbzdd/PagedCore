# PagedCore developer guide

## Follow a generation request

1. [The HTTP service](../src/pagedcore/service.py) bounds request body reads
   and tokenization, validates context and capacity, then submits a request to
   the pending queue. It handles SSE and signals disconnects.
2. [Request and queue state](../src/pagedcore/requests.py) holds pending and
   active records, admission credits, a bounded token mailbox and a separate
   terminal signal. The worker takes the head of the FIFO queue only when it
   has both an active slot and enough credits for maximum KV demand.
3. [The model worker](../src/pagedcore/worker.py) cleans up first, admits and
   prefills at most one request, then decodes one step for the active batch.
   [The decoder](../src/pagedcore/decoder.py) owns the model forward path.
4. [The KV allocator](../src/pagedcore/kv_cache.py) assigns physical blocks
   from the preallocated pool. The sequence's block table preserves logical
   token order even when the physical pages are scattered. Paged attention
   reads through that table without gathering the full KV history.

See the [design](DESIGN.md#scheduler-iteration) and
[ownership contract](DESIGN.md#ownership-and-release-once-contract).

## Preserve ownership and delivery guarantees

- Only the model worker mutates the allocator and scheduler. A physical block
  is either free or has one owner. Release each acquired block, reserved
  credit and active slot once on terminal paths where cleanup is safe. An
  unsafe device failure can require worker escalation instead of reuse.
- Keep the queues bounded. A full output mailbox cancels that request as
  `slow_consumer`, so the worker can keep generating for other clients. The
  separate terminal path lets a successful stream drain accepted tokens
  before `done` and lets failure or cancellation close even when the mailbox
  is full.
- Keep generation and delivery outcomes distinct. A client can disconnect
  after generation has finished. The HTTP layer signals cancellation and the
  worker owns resource cleanup.
- Keep prompt and generated content out of instrumentation. Preserve
  numerical tolerances and use the independent references when changing
  decoder behavior. See the [numerical policy](NUMERICAL_POLICY.md).

## Add a regression test

For a disconnect that leaks an active slot, reproduce it at the HTTP boundary
in [the service lifespan suite](../tests/service/test_lifespan.py). Follow
`test_disconnect_closes_stream_and_releases_worker_ownership`: run a fake model,
control when generation can proceed, deliver the ASGI disconnect, and let the
worker reach cleanup. Assert the terminal outcome and inspect pending and
active counts, blocks and reservations. Also check the stream completes its
cleanup. Confirm the test fails with the faulty behavior and passes with the
fix. For a worker-only ownership bug, use the
[worker tests](../tests/unit/test_worker.py) to check the affected state
transition directly.

Run the focused test after installing the CPU and development extras.

```bash
uv run --no-sync python -m pytest tests/service/test_lifespan.py -k disconnect_closes_stream_and_releases_worker_ownership -ra
```

## Contributor workflow

1. Read the [specification](SPEC.md), [design](DESIGN.md), and relevant
   [validation plan](VALIDATION_PLAN.md) section. Identify the behavior the
   change needs to preserve and the evidence the gate requires.
2. Run the focused regression first, then the [routine CPU checks](../CONTRIBUTING.md#cpu-checks):
   lock consistency, Ruff, strict mypy and non-GPU pytest. Run distribution
   checks when changing packaging and service checks when changing HTTP or
   lifecycle behavior.
3. Use an actual T4 for GPU correctness, memory safety and performance claims.
   Retain the source revision, lock identity, actual commands, environment
   and raw reports. Follow the [T4 procedures](OPERATOR.md#t4-validation) and
   [evidence policy](../results/README.md#retaining-a-new-run).
4. Update the relevant tests and docs with the behavior change. In the change
   summary, state what ran, what hardware it ran on, and which evidence
   remains open. For measurement changes, preserve the
   [benchmark record requirements](OPERATOR.md#planned-benchmark-records).
