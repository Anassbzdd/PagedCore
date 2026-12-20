Purpose: Record the architecture, memory rules, and technical decisions that implementation must preserve.

# PagedCore Technical Design

This is the required target architecture. Owned weights, dense math components,
single-sequence contiguous prefill/decode, prompt writes into paged storage, the
KV pool, its reservation-aware allocator, single-query paged attention and
batched one-token paged decode exist. The frozen paging suite passes on T4 under
the v3 policy. The finite end-to-end generation behavior check is complete.
The batched workspace and CUDA page-reuse checks passed on T4. Request records
and bounded queues pass their CPU tests. The ordered worker loop handles
request failures and stops when ownership is uncertain. The HTTP service
remains planned.
[STATUS.md](STATUS.md) distinguishes delivered code from evidence and planned work.

## Core design decision

The KV-cache allocator and the attention code must both use the same block table. It is not enough to track free blocks separately while Hugging Face attention still reads from a normal contiguous KV cache. In real paged inference, attention must read the KV data through the block-table mapping created by the allocator.

PagedCore loads the pinned TinyLlama weights and tokenizer, then implements the Llama decoder forward path needed for this one model: RMSNorm, Q/K/V projections, RoPE, grouped-query attention, output projection, SwiGLU MLP, final norm, and LM head. The prefill and decode paths share these weights. Correctness uses independent mathematics, component checks and paging invariants. HF comparisons are optional diagnostics; the checkpoint/tokenizer still come from the Hub.

PagedAttention’s defining mapping is from a sequence’s logical KV blocks to noncontiguous physical KV blocks read by attention.

### Weight loading

[`load_weights`](../src/pagedcore/weights.py) downloads only `config.json` and
`model.safetensors` at the pinned Hub revision. It validates decoder-relevant
configuration, the exact 201 tensor names, projection shapes and BF16 storage
dtypes before transferring tensors. The checkpoint stores BF16; runtime weights
are converted to FP16 and rejected if conversion produces non-finite values.
Embedding and LM-head weights remain untied, as required by the pinned config.
Frozen weight records retain the checkpoint's `[output, input]` projection layout
and share the loaded tensors without another model copy or an HF model instance.
They do not implement a forward pass, cache, or tokenizer.

### Dense components

[`dense.py`](../src/pagedcore/dense.py) consumes the existing weight records without
copying weights or importing Transformers. It provides RMSNorm, separate Q/K/V
projections, absolute-position RoPE, eight-to-one grouped-query head mapping,
dense attention, output projection, SwiGLU, and final normalization/LM logits.
Q/K/V use `[batch, heads, tokens, 64]`; each KV head serves eight consecutive query
heads. RoPE rotates Q/K using the pinned half-pair convention before K is cached.
RMSNorm reductions and RoPE trigonometry use FP32; dense eager attention uses an
FP32 softmax rounded to FP16 before multiplying V, preserving the existing prefill operation
order. Callers supply valid absolute positions and a boolean causal mask with at
least one allowed key per query, and run under inference mode.

Dense attention expands KV heads over contiguous tensors for prompt prefill and
the correctness baseline. It is replaceable by block-table attention; the paged
decode path must not use this full-history expansion. These stateless components do not own a
cache or implement prefill/decode orchestration or generation. Synthetic CPU
component tests are not pinned-checkpoint or T4 parity evidence.

### Contiguous prefill and decode

[`decoder.py`](../src/pagedcore/decoder.py) composes the owned components and
residual connections under inference mode. `prefill` accepts already-tokenized
int64 `[1, prompt_tokens]` IDs and returns FP16 logits for every prompt position
plus a per-layer `ContiguousCache`. The last position selects the first output
token. `decode` accepts `[1, 1]` containing the previously emitted token and
returns its logits and the extended cache. The cached length supplies the absolute
RoPE position and causal mask; the total cannot exceed 2,048 positions.

Each cache layer holds rotated K and unrotated V as `[1, 4, tokens, 64]`. Decode
concatenates into new tensors, leaving the previous cache unchanged even if a
later layer fails. Cache tensors are read-only by contract and must be used with
the weights that produced them. The decoder keeps no per-request state; callers
own cache lifetime. Token selection, stopping, tokenization and batching remain
outside these forward functions.

This simple full-history cache is a dense correctness baseline. Its storage and
dense attention must be replaced together for paged decode; neither concatenation
nor full-history KV-head expansion is permitted in that path. The prefill/decode
boundary takes IDs and returns logits/cache without any Transformers cache API.
Synthetic CPU orchestration tests do not close the T4 parity or workspace gate.

### Prefill into paged storage

`decoder.prefill_paged` accepts the same prompt IDs and owned weights, plus an
allocator and the ID of an already admitted request with an empty cache. It uses
the existing prompt forward at absolute positions `0..prompt_tokens-1`, then
transposes and stacks each layer's rotated K and unrotated V into
`[22, prompt_tokens, 4, 64]` tensors for one allocator `append`. The allocator
maps logical positions to physical pages and publishes the prompt length only
after issuing all writes. The function returns all prompt logits; temporary
contiguous K/V remain local to the call. The first selected output token is not
cached by prefill.

Unknown, released or populated request caches are rejected. Forward failures
publish no KV; synchronous copy failures preserve the allocator's existing
accounting guarantees, with unpublished slots overwritten before reuse. Admission
and cleanup remain the caller's responsibility on success and failure. Synthetic
[CPU tests](../tests/unit/test_decoder.py) compare all layers against dense
prefill at lengths 1/15/16/17/49 using shuffled, reused pages while another request
retains KV. This is prompt-write coverage, not T4 parity, block-table decode or
integrated workspace evidence.

### Blockwise decode attention

The November 14 experimental external-kernel path is explicit:
`decode_paged(..., attention_backend=FlashInferAttention(device="cuda:0"))`.
The default below remains unchanged pending T4 acceptance. The adapter hands
FlashInfer borrowed NHD K/V pools plus int32 logical page metadata; it performs
no full-history gather. `paged_layer_view` exposes only a written staged layer's
tentative block table/length, while committed tables/lengths remain unchanged
until final logits succeed. RoPE stays in PagedCore (`pos_encoding_mode="NONE"`
in the kernel). Backend errors propagate through the existing append rollback.
The backend is bound to its construction worker/stream and never falls back.
Kernel math, JIT/toolchain compatibility and workspace at maximum active load
remain unvalidated. See [candidate details](validation/2026-11-14-flashinfer-backend.md).

[`attention.paged_attention`](../src/pagedcore/attention.py) accepts a rotated FP16
`[1, 32, 1, 64]` query, an allocator, a request ID and a layer index. The caller
must have written the current token's layer, so all exposed slots are causally visible.
It reads valid pages through `iter_layer_blocks` in logical order, including only valid
slots in the final page. Eight consecutive query heads share each KV head without
expanding the full history. Reads use the allocator's owning thread and stream;
attention does not mutate cache storage or accounting.

The default uses two page traversals with autocast disabled. The first computes
FP32 scaled QK scores into a bounded `[4, 8, 2048]` buffer. A single stable FP32
softmax covers only its valid token prefix. The second rereads V pages and adds
FP32 products of globally normalized probabilities and each page into a FP32
output accumulator. Only the completed output is converted to FP16, retaining
`[1, 32, 1, 64]` layout. Scores and probabilities each require at most 256 KiB;
K/V conversions remain page-sized, with no full-history K/V copy. Synthetic
[CPU tests](../tests/unit/test_attention.py) cover boundary lengths through 2,048,
head mapping, large scores, autocast and read-only ownership. During batched
decode, the primitive reads a completed staged layer through `iter_layer_blocks`;
other layers' unpublished slots cannot be read. The staged iterator and
normalize-before-values path passed the
[November 16 T4 paging suite](validation/2026-11-16-v3-complete-t4-review.md).
The [November 22 workspace review](validation/2026-11-22-paged-workspace-t4-review.md)
validates batched workspace and same-stream reuse for the tested configuration.

Integrated decode uses the FP32 normalize-before-values path above. Scores, scaling,
normalization and weighted values remain FP32 until the final attention output
is rounded to FP16. This uses one uniform arithmetic policy at every length,
with no reference-kernel classification or length-specific reduction rules.
This November 13 adaptation follows the two-pass structure of vLLM's CUDA
paged-attention kernel while retaining FP32 probabilities and softmax without
a denominator epsilon. [Implementation study](validation/2026-11-13-vllm-implementation.md)
records the source links, deliberate differences and validation limits.
The independent contiguous validation path uses full FP32 matrix products and
softmax, rather than the paged primitive or its pagewise products. Weights,
cache and surrounding model operations remain FP16. Dense prefill retains its existing arithmetic. Historical HF comparisons can
be rerun as optional diagnostics.

The [numerical policy](NUMERICAL_POLICY.md) separates mathematics, paging, model
implementation, quality, distribution fidelity and serving evidence. Paged logits and all-layer K/V must meet the existing tolerances
against the independent FP32 reference, with exact greedy choices on the frozen
suite. The November 16 run passed under the frozen v3 limits. HF reports are
optional. Independent model coverage gaps and quality evaluation remain release
work. The opt-in `eager_rounding=True` path supports historical kernel-order replays.

The [decode test guard](../tests/conftest.py) follows KV storage aliases and
copies during `decode_paged`, rejecting temporary K/V storage larger than one
16-token page. It permits pool views and one-page conversions and stops ancestry
tracking at attention reductions. CPU shortcut injections and all required
integrated T4 comparisons exercise this rule. See [STATUS.md](STATUS.md).

### Batched one-token paged decode

`decoder.decode_paged` consumes int64 `[batch, 1]` last-emitted token IDs and an
ordered tuple of distinct admitted request IDs. Each cache must already contain
the request's prompt and use the supplied weights. It returns FP16
`[batch, 1, vocabulary]` logits in the same request order. Token selection,
stopping, active-batch construction and cleanup remain the caller's responsibility.

Each row's committed cache length supplies its absolute RoPE position. Within
each layer, norms, Q/K/V, RoPE, attention, output projection, MLP and residuals
execute with single-request shapes; the final norm/LM head do too. The retained
T4 dense-attention control still drifted for mixed batches, including with
independent-row `bmm` projections. Preserving the entire single-request arithmetic
shape removes that source of batch-dependent kernel selection without changing
the reference. This is a correctness-first batch interface and shared transaction,
not simultaneous batched GEMM execution; its throughput cost remains unmeasured.
Attention traverses each request's pages separately with FP32 global softmax and
the existing eight-query-heads-per-KV-head mapping. Each layer writes the current
rotated K and unrotated V before reading
history, including that token. Valid per-request lengths exclude unused slots;
one-token decode needs no padded batch-wide causal mask or full-history gather.

`KVAllocator.append_decode` stages one extra token for every batch member.
`write_decode_layer` writes FP16 `[4, 64]` K/V in layer order, and
`iter_layer_blocks` exposes only completed layers' valid page views. New pages
are selected from the existing free list, with other allocator mutations blocked
until the staged operation exits. Public lengths, tables and accounting retain
the previous committed state until every layer and final logits succeed. A
synchronous exception discards staged metadata; dirty unpublished slots are
overwritten on retry. Async CUDA/context failures still require fail-closed
handling. The operation never releases admission credits or caller-owned requests.

[Synthetic CPU tests](../tests/unit/test_decoder.py) compare single/mixed-length
batches against independent dense decode calls, check every layer's K/V and
unchanged history, reorder requests, cross page boundaries, reject invalid
inputs/capacity and exercise attention/copy/logit failure with retry. These tests
do not establish pinned-checkpoint T4 parity or safe batched workspace capacity.

### Dense greedy generation

`decoder.generate` owns a single sequence's selection and stopping loop above
`prefill`/`decode`. It accepts token IDs, validates the 1-256 output limit and
`prompt_tokens + max_new_tokens <= 2048`, and returns selected IDs, emitted IDs
and a `FinishReason`. The pinned EOS ID is 2. A stopping EOS is selected but not
emitted, including at the output limit; ignored EOS is emitted and counts toward
that limit. The first selection uses the last prefill logits. Further forwards
consume only the previously emitted token; the final selection requires no decode.
The cache stays local to the call. This is a dense correctness runner; active-batch
construction, streaming and paged request lifetime remain worker work.

## Components

```
HTTP / SSE
   │
   ├── validation and tokenization
   │
   └── bounded pending queue
             │
      single model worker
             │
       admission scheduler ─── KV credit ledger + active-slot limit
             │
       prefill / batched decode
             │
      block-table attention ─── GPU KV block pool + free list
             │
       bounded per-request token queues and measurements
```

FastAPI handles HTTP connections, streaming, and request validation. A separate thread runs the GPU model and owns scheduler/KV mutations. Body reading and validation hold one of four preprocessing slots; acquire without waiting and reject overflow before accumulating a body. Enforce body size during reads. Tokenization runs outside the event loop in a bounded executor, with at most one submitted job per occupied preprocessing slot. Cancellation cannot release a slot while its tokenizer job is still running. Pending insertion is nonblocking; a cancelled preprocessing job cannot later enqueue a request.

Start the server with `pagedcore serve`. It passes the same validated configuration it prints to the app factory and runs Uvicorn with one server process and lifespan enabled. The model thread loads the pinned tokenizer and owned weights, allocates the KV pool after weight loading, and constructs the allocator on the thread that will use it. The app publishes the initialized runtime in one assignment. Readiness then follows the same locked flag that controls worker admission.

When a new request arrives, the HTTP handler tries to add it to the pending FIFO queue, whose default bound is 64 requests. This operation is atomic, so the server can safely reject the request if the queue is already full.

Each request has:

- a cancellation flag,
- one thread-safe bounded token mailbox that holds up to 32 events by default,
- a separate terminal signal for `done`, `error`, or cancellation.

The worker publishes into the mailbox with nonblocking `put_nowait`. Detect fullness there, before scheduling callbacks, and cancel that request as `slow_consumer`. Event-loop callbacks contain notifications, not token payloads. Coalesce wakeups so each request has at most one queued notification; guard the notification flag/mailbox handoff against lost wakeups. Cancellation is a thread-safe signal, and HTTP handlers never mutate allocator or scheduler state.

Use `loop.call_soon_threadsafe(...)` only to notify the loop and resolve its terminal future. Scheduling one payload callback per token would bypass the mailbox bound while the loop is stalled. A closed event loop is a publication failure: signal cancellation and retain worker-owned cleanup. Test stalled-loop behavior, closed-loop publication, and notification races.

The scheduling API supplies thread safety, not a bounded payload queue: [Python event-loop reference](https://docs.python.org/3.11/library/asyncio-eventloop.html#asyncio.loop.call_soon_threadsafe).

The terminal signal is separate from the token queue. Therefore, even if the token queue becomes full because the client is slow, the server can still mark the request as completed, failed, or cancelled.

Resolve one generation terminal outcome exactly once. Successful completion drains accepted tokens before `done` and the final text flush. Cancellation/failure can discard remaining tokens and never emits `done`. A separate stream supervisor watches disconnect/terminal cancellation while transport writes are pending; it cancels a stalled send rather than waiting for the generator to resume. Each send has the configured ten-second deadline. A delivery failure after generation completed does not rewrite the generation outcome or release resources twice; record it separately as a transport failure.

The event loop owns a generation handler/stream count capped at preprocessing plus
pending plus active capacity. The HTTP handler takes a slot before reading the body,
releases it on pre-stream failure, or hands it to the response until send, disconnect,
and terminal tasks are joined and the event generator closes. Worker cleanup can
release KV and admit another request while a completed stream still holds its HTTP slot.
Each stream has at most one write in flight and retains at most the requested number of
output token IDs for incremental rendering.

## KV layout and invariants

Use one preallocated FP16 GPU tensor conceptually shaped:

```
[num_layers, 2, num_blocks, block_tokens, num_kv_heads, head_dim]
```

The `2` axis represents K and V. A sequence stores ordered physical block IDs in its block table and its count of cached token positions. In the formulas below, `block_tokens=16` and `context_limit=2048` are the fixed MVP values from the specification.

Invariants:

1. A free block belongs to no sequence. An allocated block belongs to exactly one sequence in the MVP.
2. Logical token position `p` maps to `block_table[p // block_tokens]` and slot `p % block_tokens`.
3. Allocate a new physical block before writing position `p` when `p % block_tokens == 0`.
4. Attention reads only valid slots, including the partially filled final block.
5. Release acquired blocks, credits and slots exactly once at safe boundaries on EOS, length, cancellation and recoverable failure. Unsafe CUDA/ownership failures require fail-closed process termination as described below.
6. No request reads another request’s blocks.
7. One worker mutates allocator and scheduler state; HTTP handlers never mutate it directly.
8. The active sequence count never exceeds the configured `max_active_sequences`; the MVP default and benchmark value are 32.

At every quiescent worker boundary, assert:

```text
free_blocks + owned_blocks = total_blocks
owned_blocks <= reserved_blocks <= total_blocks
reserved_blocks = sum(active_request.maximum_block_credits)
owned_blocks = sum(active_request.assigned_blocks)
active_slots = number_of_admitted_requests_not_yet_cleaned_up
```

Reserved credits include already-owned blocks. Unassigned reserved capacity is `reserved_blocks - owned_blocks`; it overlaps the physical free list and must not be counted as a third disjoint block category. Pending requests own none of these resources. Verify per-request ownership, not just aggregate sums.

`CapacityCounts` validates nonnegative integer counts and the first two equations
when a consistent snapshot is constructed. It does not inspect free lists, block
tables, request reservations, configured active limits, or valid cached positions.
The allocator now checks concrete free-list, table and ownership invariants.
Worker assertions for active limits and pending exclusion remain planned,
including zero ownership for pending requests.
Here, active requests include admitted terminal requests awaiting cleanup.

The metrics name `occupied_blocks` means the same count as ledger `owned_blocks`; it is not an additional resource category.

Releasing a block requires all previously launched accesses to it to be ordered before any reuse. Keep model work on one worker-owned CUDA stream; order reuse on that stream and use completion events where host-side publication or shutdown requires completion. Never return pages for unsynchronized use by another stream. CUDA-context failure makes continued serving unsafe: mark readiness false and terminate rather than issuing speculative recovery operations on the broken context.

The physical pool is allocated at startup. “Allocate on demand” means assigning a free physical block to a sequence when needed, not asking CUDA for a new tensor per token. Track both pool occupancy and live token-slot utilization; they answer different questions.

[`KVAllocator`](../src/pagedcore/kv_cache.py) wraps that pool on its creating
worker thread and CUDA stream. `create` registers an admitted request without
assigning blocks: it takes a `KVReservation` and grants its maximum credits only
when they fit alongside existing reservations. Pending requests stay outside the
allocator. `capacity` derives a `CapacityCounts` snapshot from the free list and
per-request records, checking physical ownership and the accounting equations.
Credits include owned blocks and remain held until `release_all`; an admitted
terminal request still counts toward capacity while awaiting cleanup.
`append` takes rotated K and unrotated V, each
`[22, tokens, 4, 64]`, assigns free blocks as needed and publishes the new valid
length after issuing both writes. It rejects growth beyond the request's credits
before writing. `block_table` returns an immutable tuple;
`cached_length` tracks valid positions. `read_block` returns borrowed K/V views
`[22, valid_slots, 4, 64]` for one logical block, including a partial final block.
Treat these views as read-only and discard them before changing that request's
cache. `release_all` returns its physical blocks and removes its credits, cached
length and active slot without freeing the pool; an unknown or already released
request raises `KeyError`. Worker cleanup releases the reservation before
removing the terminal request from the active set.

Reservations larger than the entire pool or the 128 blocks addressable by the
2,048-token context raise `ValueError`; temporarily insufficient unreserved
capacity raises `RuntimeError`. Neither rejection acquires resources. Physical
ownership is recorded independently of block tables so even swapped tables are
detected. Reads and mutations validate tables, free-list coverage and ownership
before accessing storage or releasing blocks. Integrity failures raise
`RuntimeError`, including when Python assertions are disabled.

Append publishes new ownership, table entries and valid length only after all K/V
copies have been issued. A synchronous copy exception leaves the previous valid
history and accounting unchanged; unpublished slots may contain partial writes
and must be overwritten before use. Cleanup releases only the request's existing
ownership. This does not promise recovery from an asynchronous CUDA/context
failure; the fail-closed rule above still applies. Direct release stays strict;
the future worker must remember successful cleanup rather than swallowing an
unknown-request error to implement duplicate-cleanup no-ops.

## Admission without preemption

Preemption is outside the MVP, so an active request must be able to finish even if every other request reaches its output limit. Admission requires an available active slot and capacity credits for:

```
required_blocks = ceil((prompt_tokens + max_new_tokens - 1) / block_tokens)
```

The subtraction reflects generation order: prefill caches the prompt and produces the first token; subsequent decode steps cache previously emitted tokens. The request also must satisfy `prompt_tokens + max_new_tokens <= context_limit`.

Credits are a promise of future blocks, not blocks physically assigned in advance. Admit a waiting request only when its required credits fit alongside all active reservations. Physical blocks are still assigned as tokens enter the cache. The pending queue is strict FIFO: only its head is considered, and a head request that cannot fit blocks later requests rather than being bypassed. Completion and cancellation return the active slot and credits before the next admission pass.

This policy is conservative because a request may reserve more KV capacity than it actually uses. That can reduce how many requests run at the same time.
Report reserved KV credits separately from blocks that are actually allocated and tokens that are currently stored.
Preemption may improve this later, but do not add it to the MVP unless it is explicitly designed and implemented.

When the server starts, load the model first and check how much GPU memory is still free. Create the KV-cache pool using the configured `kv_pool_mib` (initial default: `8192` MiB), while keeping the `workspace_margin_mib` default of `1536` MiB free for temporary model work. These are configuration defaults, not proof that the final margin is safe.
Measure dense prefill workspace before adding the pool, paged/batched workspace when decode is implemented, and the final end-to-end maximum-context/32-active workload. Increase the margin or reduce capacity if unsafe, documenting changes before freezing benchmarks. If `max_active_sequences` changes, repeat relevant memory tests.
The retained dense baseline peaks 1,128.05 MiB above its run baseline, including
dense KV, inputs and logits. This exceeds the former 1,024 MiB margin without isolating
workspace demand. The provisional margin is now 1,536 MiB. The October 22
reservation probe used the previous 1,024 MiB setting; the
[October 25 archive review](validation/2026-10-26-p42-t4-review.md) now records
nine successful pressure runs with the revised margin at `f72f39c`. The unused
pool-sized reservation probes combined dense memory pressure separately from
the actual small-pool storage/allocator tests. It does not
replace integrated pool/prefill, paged/batched or service measurements. Keep the
8,192 MiB pool, 1,536 MiB margin and 32-active capacity provisional until the
[combined memory gates](VALIDATION_PLAN.md#combined-memory-validation-before-capacity-freeze)
pass on T4; repeat affected measurements after changing any of these values.
If the initial free-memory check falls short, release unused PyTorch cached
memory and measure again. This can recover capacity after a clean lifespan
restart. If the request still exceeds device free memory, stop startup and
show a clear error. Check the workspace margin again after pool allocation.

The initial pool has 23,831 whole blocks. Thirty-two maximum-context reservations use at most 4,096 blocks (1,408 MiB), so the default active-slot limit binds before KV credits. The two fixed workloads reserve about 110 and 440 MiB at 32 active requests. These are derived upper bounds, not GPU measurements. Keep defaults provisional until measured; use separately labeled smaller-pool/mixed-length experiments to exercise credit pressure and FIFO blocking.

## Scheduler iteration

The GPU worker repeats these steps:

1. **Clean up requests.** Remove cancelled requests that are still waiting. For active requests that finished, failed, or were cancelled, free their KV blocks, reserved capacity, and active slot.
2. **Admit one new request.** Check the first request in the FIFO queue. If there is a free active slot and enough KV capacity, admit it and run its prefill. Otherwise, leave it waiting. Only one new request can be prefilled per loop iteration.
3. **Run decoding.** If prefill produced a normal token, send it to the client. Then put all unfinished active requests into one decode batch and run one model decode step.
4. **Send decode tokens.** Each active request can produce at most one new token from that decode step. If a request finishes, mark it for cleanup at the start of the next loop iteration.

If there is no active or pending work, the worker waits without polling. Serial prefill can delay the decode step, and strict FIFO can cause head-of-line blocking; both are measured MVP limitations.

## Forward-pass sequence

**Prefill:** Consume prompt IDs already validated by preprocessing and run the whole prompt with causal attention. Store each layer's K and V in the request's paged cache. Use final logits to choose the first output token. Temporary contiguous tensors are allowed here; the worker does not retokenize or apply a chat template.

**First token:** Choose the highest-probability token from the prefill logits. If it is EOS and `ignore_eos=false`, stop immediately and emit nothing. Otherwise, send the token to the client. If only one output token was requested, stop without adding that token to the KV cache.

**Decode:** For every active request, take its most recently emitted token and current position. Run those tokens together as one batch through the model. Compute their new K/V values and append them to the correct physical KV blocks.

During attention, read the request’s valid physical KV blocks in logical block-table order. Integrated decode normalizes bounded FP32 scores before a second traversal for values, and processes K/V at most one block at a time. Do not rebuild the entire KV history into one large contiguous tensor.

After the decode step, emit one new token for each active request. Finished or cancelled requests are then removed.

For this model, eight query heads share each KV head. Apply RoPE using the token’s absolute position before storing K in the cache. Keep scores, softmax and weighted-value accumulation in FP32, then convert the final attention output back to FP16.

Before optimizing performance, pass independent model and paging checks under the
[numerical policy](NUMERICAL_POLICY.md). Model quality against vLLM is separate
planned evaluation, not numerical reproduction of its implementation.

The November 16 integrated drift budget is `atol=rtol=2e-2` for logits and
`1e-2` for accumulated K/V differences against the contiguous reference.
Independent attention stays `2e-3`, and storage preservation stays exact.
This changes validation limits only; decoder arithmetic and pool layout stay the same.

This implementation will use many small PyTorch operations, which may create significant overhead and limit performance. Measure and report this limitation.

## Request lifecycle

### Shared records

[`engine_types.py`](../src/pagedcore/engine_types.py) defines immutable records
without importing Torch, Transformers, or the HTTP layer. `RequestId` and `BlockId`
are distinct static types; `MonotonicTimestamp` is integer nanoseconds from the
server process's monotonic clock. These ID/timestamp wrappers do not perform
runtime validation.

`RequestState` names the lifecycle stages below. `GenerationTerminal` is a union
of completed, cancelled, and failed records: only completion carries `eos` or
`length`; cancellation carries its stable trigger; failure carries an `EngineError`.
The separate `TransportTerminal` records normal closure, disconnect, or delivery
failure. It does not change a resolved generation outcome or imply GPU cleanup.
Transport may terminate before generation when cancellation awaits a safe worker
boundary. Only the worker will resolve generation and release ownership.

`TokenEvent` is a transient mailbox record with a zero-based index, token ID, and
successful publication timestamp. It is not an SSE payload. The HTTP adapter will
add incremental text deltas and the final completion flush; terminal records remain
outside the bounded token mailbox. `EngineError` uses the stable codes in
[CONSTANTS.md](CONSTANTS.md#stable-error-codes) and content-free public messages.

`RequestTiming` defines the six server timestamps described under Measurements;
unobserved events are `None`. `RequestCounts` separates prompt tokens (including
special tokens), requested output limit, successfully published output tokens,
and live cached positions. These measurement records retain no text, token IDs,
or per-token history. `CapacityCounts` separates physical ownership, reserved
credits, active slots, and live slots. `KVReservation` records maximum block
credits and rejects nonpositive or noninteger values, including booleans;
`BlockTable` records physical IDs in logical order. `CapacityCounts` rejects
negative or noninteger counts, including booleans, and broken aggregate block
equations. `validate_request_transition` checks state changes without mutating
state.

[`requests.py`](../src/pagedcore/requests.py) implements the runtime record
for already-validated input. Pending insertion checks its bound and changes the
request to pending under the queue lock. The active registry is worker-owned
and holds each slot until explicit removal after cleanup. Its admission step
checks the FIFO head against both the slot limit and unreserved KV credits.
Temporary pressure leaves the head queued with no resources. If cancellation
arrives before the request changes to admitted, the worker returns any credits
granted during the attempt and leaves the request for pending cleanup. A head
that cannot fit in an idle pool is failed with `kv_capacity_exceeded`.
[`worker.py`](../src/pagedcore/worker.py) composes that admission step into one
worker-owned iteration: pending and terminal active cleanup precedes one FIFO
admission and prefill, followed by one batched decode step. It selects EOS
before publication, and a one-token request finishes after prefill without
decoding. The production model adapter calls the owned paged forwards. The
worker loop repeats while pending or active entries need processing, including
terminal active entries awaiting cleanup. It blocks without a timeout when the
pending queue and active registry are empty. Successful enqueue and the first
external cancellation of a queued or admitted request set a shared thread
event. The worker checks for queued work or shutdown and clears the event
under the same lock used for enqueue and shutdown, so either can wake it
immediately before the wait. CPU fake-model tests cover the iteration order,
idle handoff, cooperative stop and injected failures. T4 execution of this
composition remains open.

The request lock orders cancellation, publication and terminal resolution.
The first cancellation signal prevents further publication and wins over a
racing normal completion. The consumer reads accepted tokens in order until
the mailbox is empty and generation is terminal. It can also await the
terminal future independently. Cancellation or failure discards buffered
tokens. The event loop owns the token-ready event and terminal future; the
worker only schedules a coalesced notification. The HTTP adapter will handle
transport closure and streaming.

```
received → validated → pending → admitted → prefilling → decoding → completed
                                              └────────────────→ completed
```

Only the following state changes are legal:

| Current state | Allowed next states |
|---|---|
| received | validated, cancelled, failed |
| validated | pending, cancelled, failed |
| pending | admitted, cancelled, failed |
| admitted | prefilling, cancelled, failed |
| prefilling | decoding, completed, cancelled, failed |
| decoding | completed, cancelled, failed |
| completed, cancelled, failed | none |

Prefill can complete on immediate EOS or a one-token output limit. Cancellation
and failure are allowed before admission and between admission and prefill;
pre-pending rejection remains an HTTP error, not a streamed generation outcome.
Skipped stages, backwards changes, and self-transitions raise `ValueError`.
Another decode step keeps the existing state without a transition. A terminal
generation outcome is resolved once and never rewritten by delivery failure.

### Ownership and release-once contract

Before admission, requests own no KV blocks, credits, or active slots. Admission
grants maximum credits and one active slot before prefill assigns physical blocks.
Moving to completed, cancelled, or failed does not itself release ownership:
an admitted terminal request retains its remaining resources until worker cleanup.

For EOS, length, disconnect, slow consumer, shutdown, or recoverable failure,
worker cleanup returns each acquired block, reservation, and active slot once.
Partial acquisition failure returns only resources actually acquired. Repeated
cleanup signals after successful release are no-ops, not further counter decrements
or free-list insertions. The allocator must detect a direct double-free or foreign
release; request cleanup idempotence must not hide corrupted ownership. Transport
closure neither performs GPU cleanup nor resets its release status. These are
allocator/worker implementation and regression-test requirements for P4/P6;
shared records and validators do not provide cleanup evidence.

Check cancellation before prefill, between iterations, and before publication. On shutdown, the worker lets launched GPU work finish before releasing its resources at a safe boundary. `WorkerIteration.request_stop()` closes admission and clears readiness, then signals queued and active requests and wakes an idle worker. The worker waits for its CUDA stream when applicable, drains requests, and exits after ownership reaches zero. The lifespan requests stop and runs `WorkerIteration.stop(timeout=10)` off the event loop. If the join cannot prove safe shutdown, the lifespan reports failure and retains the runtime. The supervisor or operator terminates the process and the OS and driver reclaim its resources. External termination is tracked separately from graceful cleanup.

Python threads cannot be forcibly stopped by a timed join: [Python thread reference](https://docs.python.org/3.11/library/threading.html#thread-objects). The external termination path preserves the one-process/one-model-worker MVP; it adds no second serving worker.

If a request’s token queue is full, mark that request as `slow_consumer` and cancel it. On the next worker loop, free its KV blocks, reserved capacity, and active slot, then close the request. Do not wait for space in the queue, because the client may not be reading anymore. The HTTP stream should watch both the token queue and the terminal signal so it can stop cleanly after cancellation. Benchmark clients should always read streamed tokens quickly.

If the pending queue is full, reject the request before starting the stream. If the worker fails, fail affected requests and release safely recoverable resources. Mark the server not ready if ownership or CUDA state is uncertain; terminate when safe in-process cleanup is impossible. Never continue serving with uncertain ownership.

The worker fails a recoverable prefill request or decode batch and releases its
ownership at the next cleanup boundary. A mailbox failure affects only its own
request. A failed terminal notification gets one retry. The stored outcome
remains available to consumers that can observe it even if the loop cannot
schedule a wakeup.

An allocator ownership fault, a failed cleanup, or an exception escaping a
CUDA model call closes admission and clears worker readiness. The worker marks
outstanding requests failed where possible and raises `WorkerTerminationRequired`
without attempting further KV cleanup. The supervisor owns process termination.

## Measurements

Request lifecycle logs are JSON lines on stderr from `pagedcore.lifecycle`,
configured at service startup with `log_level`. Each INFO record contains a
server-generated request ID, event, previous and current state, `duration_ns`,
prompt/requested-output/published-output token counts, and a stable reason code
(or `null`). Duration is elapsed server monotonic time since HTTP preprocessing
started; it includes preprocessing and is not the metrics arrival-to-terminal
latency. Generation transitions and transport termination are separate events;
repeated terminal calls do not emit duplicates. Pre-stream rejections have their
own IDs and unknown input counts are `null`. Records select only these scalar
fields, excluding text, token IDs, headers, exception messages and cache paths.
The service keeps no log history or per-token records, and a failed logging sink
cannot interrupt request state changes or cleanup.

Use monotonic timestamps and distinguish generation from delivery:

- `arrival`: validated request accepted into pending state.
- `admission`: capacity credits and an active slot granted.
- `first_token`, `last_token`, and per-token times: successful publication into the bounded mailbox, including empty text deltas.
- `generation_terminal`: worker decides EOS, length, cancellation, or failure.
- `transport_terminal`: stream finishes or its delivery fails.

Internal `TTFT = first_token - arrival`, including pending wait and prefill. Internal ITL pools consecutive token-publication gaps. `TPOT = (last_token - first_token) / (output_tokens - 1)` for at least two emitted tokens. Generation latency is `generation_terminal - arrival`; stream latency is `transport_terminal - arrival`. EOS decisions and terminal transport overhead must not be silently included in TPOT. Track transport status separately from the generation finish reason.

Arrival, admission, token publications and generation termination follow the worker's
event order. Transport termination is checked separately: it cannot precede arrival,
but a disconnect may close transport before the worker records generation termination.
An unfinished worker outcome remains `None`; it is not replaced by the transport time.

For zero-token EOS, TTFT/ITL/TPOT are missing. ITL and TPOT are undefined below two emitted tokens. Export counts, times, statuses, and stable reasons; never retain prompt/generated text or token IDs in metrics or benchmark records. Keep aggregate server metrics and bounded diagnostic retention. The benchmark client owns full public-run timing records; do not retain an unbounded server-side request history.

The worker snapshot combines live pending depth and aggregate counters with KV
ownership from the last completed iteration. A terminal request can still hold
KV until the next cleanup. After an unsafe fault the snapshot retains the last
completed iteration's ownership. The timing collector keeps only the first and
latest publication times on the request and adds each consecutive gap to a
fixed histogram. Each latency summary reports its sample count and estimated
p50, p95, and p99. The estimates use the upper bound of the bucket containing
the requested rank, capped at the largest observed value.

KV metrics use these exact definitions:

- `block_occupancy = occupied_blocks / total_blocks`.
- `reservation_ratio = reserved_blocks / total_blocks`.
- `slot_fill = live_cached_token_slots / (occupied_blocks × block_tokens)`, defined as zero when no blocks are occupied.
- `effective_pool_fill = live_cached_token_slots / (total_blocks × block_tokens)`.

The benchmark table's `KV utilization` column means peak `block_occupancy`. Report the other three values separately for PagedCore and use `N/A` for another system when an equivalent measurement is unavailable.

Define timestamp types with core interfaces and add instrumentation while implementing the worker and service. Internal token-publication times and client-observed output times are different measurements. Client comparisons follow the [validation protocol](VALIDATION_PLAN.md#client-timing-and-accounting); never subtract timestamps from different clock domains.

## Decisions and known limits

| Decision                           | Reason                                                                       | Limit                                                  |
| ---------------------------------- | ---------------------------------------------------------------------------- | ------------------------------------------------------ |
| One pinned Llama checkpoint        | Makes model parity testable                                                  | No architecture portability claim                      |
| FP16 on one T4                     | Matches the project’s hardware budget                                        | No cross-GPU claim                                     |
| PyTorch blockwise decode attention | Makes block-table use inspectable                                           | Kernel-launch overhead is expected                     |
| Serial prefill                     | Keeps the MVP bounded                                                        | Long prompts can raise active-request ITL              |
| Conservative KV credits            | Guarantees progress without preemption                                       | Lower possible concurrency                             |
| 32 active-sequence limit           | Bounds decode workspace and batch size                                       | Can queue work even when KV blocks remain              |
| Strict FIFO admission              | Simple and deterministic                                                     | A large head request can block smaller requests        |
| Single worker                      | Clear GPU ownership                                                          | One process and one GPU only                           |
| Bounded token queues               | Prevents slow clients from consuming unbounded memory or stalling the worker | Slow clients can receive partial output before closure |
| Local API                          | Enough to study serving behavior                                             | No public-service security claim                       |
