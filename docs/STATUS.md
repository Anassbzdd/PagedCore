# Implementation and evidence status

December 23, 2026. The [Kaggle protocol](validation/2026-12-23-p10-1-kaggle-protocol-review.md)
pins vLLM 0.21.0 at `0.84` with the absolute 90% memory ceiling.
The [initial T4 attempt](validation/2026-12-23-p10-1-kaggle-idle-failure.md)
verified fresh installs, all 186 vLLM pins and 200 local workload counts,
then stopped before either server launched. The [idle diagnostic](validation/2026-12-23-p10-1-idle-accounting.md)
identified 448 MiB of driver reservations in legacy NVML used memory.
The updated runner uses NVML v2 used memory for idle checks and retains
legacy accounting for the ceiling. The [paired notebook](../notebooks/comparison_preflight_kaggle.ipynb)
is prepared for another T4 run. P10.1 remains open pending a paired pass.
The [subsequent attempt](validation/2026-12-23-p10-1-kaggle-disk-space.md)
stopped during PagedCore installation because the filesystem was full.
The notebook now records free disk space, clears its private UV cache between
installs and removes its own temporary environments before packaging evidence.
Local validation is CPU-only.

December 22, 2026. The [P8.8 Linux runtime review](validation/2026-12-22-p8-8-linux-runtime-review.md)
passed for the local pinned-model MVP. Dependency updates and safer reference
loading address relevant exposure. Remaining advisories and the CUDA audit
limitation are recorded in the review. Ruff, strict mypy and 1,021 CPU tests
passed. No image scan or T4 validation was performed for this review.

December 22, 2026. [P8.7 passed on one T4](validation/2026-12-22-p8-7-t4-soak.md)
on `abe0e61`. All 60 waves completed with stable CUDA memory and zero live
KV ownership at drain. A 12-cycle follow-up showed host RSS plateaus and
reclaimable allocator memory. The diagnostic range flag remained false.

December 21, 2026. [P8.6 maximum-output workspace passed on one Tesla T4](validation/2026-12-21-p8-6-maximum-output-t4.md)
on the recorded source snapshot based on `c42b3dc`. All 255 decode steps
completed at 32 active sequences. The largest reserved increase was 938 MiB
against the 1,536 MiB margin. Allocator retries and OOMs stayed at zero,
and cleanup returned every KV block and active slot. P8.7 T4 soak and restart
validation subsequently passed on December 22.

December 20, 2026: The [benchmark readiness audit](validation/2026-12-20-benchmark-readiness.md)
of the working tree based on `c42b3dc` found that official measurement entry
remains blocked. Pool startup now retries its free-memory check after clearing
unused PyTorch cached memory when needed. CPU tests cover recovery and continued
rejection when headroom is insufficient. The maximum-output recorder now
reports dispatch progress. The repetition runner now enforces its startup
deadline during readiness requests and has CPU loopback coverage.
A CPU HTTP test now exercises the owned prefill, cached decode, EOS, and
KV cleanup with synthetic weights. The final non-GPU run passed 1,052 tests,
including the benchmark suite.
The [Linux/CUDA dependency scan](../results/validation/2026-12-20-linux-cuda-dependency-scan.json)
ran against the frozen lock. Applicability review and remediation remain open.

December 19, 2026: The benchmark repetition command is implemented with saved
configuration, raw JSONL and JSON/Markdown summaries. Its orchestration has CPU
test coverage with mocked GPU and server components. The archived T4 pilot
used the notebook's orchestration, so the benchmark command still needs a
live run. The official comparison remains open.

December 19, 2026: The [paired diagnostic T4 pilot](../results/validation/pagedcore-p10-8-20261219T140752398687Z.zip)
passed on clean source `24d73af`. Both backends completed all eight requests
with 32 output tokens each against identical input and schedule hashes. Both
saved summaries reproduced exactly from JSONL, and direct calculations from
the raw records matched throughput, p95 TTFT and peak memory. On the same T4,
PagedCore peaked at 11,097 MiB and the vLLM 0.21.0 wheel at `0.84` peaked at
13,701 MiB, both below the 13,824 MiB ceiling. This closes P10.8 for the
diagnostic pilot. The official comparison remains open.

December 18, 2026: The exploratory Kaggle T4 pilot at `24d73af` retained
`pagedcore-p10-8-20261218T204816914900Z.zip`. PagedCore completed all 20
sequential warmups (23.0–24.2 seconds per request). The 4 requests/s trial
recorded 28 pending-queue rejections, 72 timeouts, and zero completions across
100 attempts. vLLM exited during FlashInfer linking because the compiler
could not find `-lcuda`. The [Kaggle notebook](../notebooks/benchmark_harness_kaggle.ipynb)
now checks the linker before starting either server and uses eight short
requests at 0.04 requests/s for the harness retry. The paired live comparison
was completed by the December 19 diagnostic retry above.

December 18, 2026: [Benchmark harness validation](VALIDATION_PLAN.md#harness-validation)
passed 29 CPU tests on the working tree based on `24d73af`. A manual HTTP
loopback comparison exercised both adapters with scripted streams and mocked
NVML. Each summary matched the raw counts of one completion, one rejection,
one incomplete stream and one partial output token. Hand calculations matched
the recorded latency, throughput and sampled VRAM formulas. Ruff and strict mypy
passed. The routine CPU suite passed 1,016 tests and failed the service
rendering-failure test, which passed on isolated retry. The paired T4 pilot still
needs live prompt ID and output count checks, NVML capture and comparison of the
raw evidence with the summaries.

December 18, 2026: [Benchmark statistical safeguards](VALIDATION_PLAN.md#client-timing-and-accounting)
report metric-specific observation counts, withhold p99 below 1,000 observations,
and bootstrap throughput from whole repetitions. All 22 benchmark tests and
1,017 routine tests passed on CPU in the working tree based on `c5dfb4f`.
Ruff and strict mypy also passed. The
[analysis tests](../tests/benchmarks/test_analysis.py) check the 999/1,000
observation boundary, seeded intervals, and insufficient or missing repetition
data. The next benchmark gate is harness validation, including a paired T4 pilot.

December 17, 2026: [Benchmark analysis](VALIDATION_PLAN.md#client-timing-and-accounting)
summarizes one complete repetition from raw evidence, including observed-output
latencies, deadline-aware throughput, all request outcomes, and sampled VRAM.
All 20 benchmark tests and 1,017 routine CPU tests passed in the working tree
based on `c5dfb4f`.

December 17, 2026: The [benchmark evidence recorder](VALIDATION_PLAN.md#raw-run-evidence)
writes per-attempt timing, counts and outcomes, run provenance, and absolute
50 ms NVML samples with phase labels and gaps. All 18 benchmark tests and
1,017 routine CPU tests passed in the working tree based on `c5dfb4f`.
The benchmark tests use mocked NVML. Live sampling and the paired T4 pilot
remain unverified.

December 17, 2026: The [offered-load schedule tool](../benchmarks/schedules/generate.py)
generates seeded Poisson arrival offsets and replays the same saved offsets
against the same workload on both backends. All 16 benchmark-client and
schedule tests passed on CPU in the working tree based on `576b677`. A CLI
smoke generated 100 arrivals for the frozen short workload and matched its
documented hash. The routine CPU suite passed 1,016 tests and failed one
service rendering-failure test, which passed on isolated retry. The paired
live T4 pilot and official offered-rate grid
remain open.

December 17, 2026: The [external benchmark client](../benchmarks/client.py)
uses one scheduler, SSE parser, clock, deadline policy and result schema for
PagedCore and vLLM. Eleven [CPU tests](../tests/benchmarks/test_client.py) on the
working tree based on `4b38f1a` passed with simulated HTTP streams. They cover
raw prompt mapping, overlapping dispatch, output chunk timing, token counts,
failures and partial output at the deadline. The offline routine CPU rerun
passed all 1,017 tests. The paired live T4 pilot remains open.

December 16, 2026: The [frozen benchmark workloads](VALIDATION_PLAN.md#benchmark-protocol)
have 100 raw prompts each at exactly 128 and 512 TinyLlama tokens including BOS.
The pinned tokenizer verified all 200 prompts on CPU in the working tree based
on `a409dde`. Both workloads request fixed output lengths (32 and 128) with
`ignore_eos=true`. The paired T4 pilot still needs to verify live prompt IDs
and observed output counts for these workloads.

December 16, 2026: The [Kaggle T4 comparison preflight](../results/validation/2026-12-16-p10-1-kaggle-t4.zip)
at `a409ddec06b43bf9d4afb8247f5ff359780eaad3` passed the PagedCore deployment
smoke and the live prompt ID and forced EOS checks for six public fixtures
against the vLLM 0.21.0 wheel. The retry used a numeric CUDA device selector
and a local CUDA driver library link for FlashInfer. The archive retains
startup logs, resolved engine settings, dependencies, and GPU memory samples.
Both servers returned to 0 MiB after shutdown. PagedCore used 23,831 FP16 KV
blocks and peaked at 10,643 MiB. vLLM used 30,659 FP16 KV blocks and peaked at
14,133 MiB, exceeding the preflight's 13,824 MiB sampled ceiling by 309 MiB
with `--gpu-memory-utilization 0.90`. The
[0.87 retry](../results/validation/2026-12-16-p10-1-kaggle-t4-087.zip)
passed the same six prompt ID and EOS checks on the same T4. It used
29,357 FP16 KV blocks (10,581,671,936 bytes), peaked at 13,693 MiB
across 865 samples, and returned to 0 MiB after shutdown. The then-current plan pinned 0.90. The December 23 owner-approved revision
adopts the wheel at 0.84 with a complete dependency lock; a fresh paired T4
preflight remains required. The 0.87 result stays exploratory.

December 16, 2026: P9.5 is complete for direct install. A clean Kaggle Linux
checkout at `29d9ff8f4563911619cc2ba8f2a5b2b53a700eb2` passed with one
CUDA-visible Tesla T4 and PyTorch `2.7.1+cu126`. The cold-cache run loaded
the pinned model, passed readiness, health and metrics checks, streamed one
token followed by `done`, and completed graceful shutdown. See the
[smoke report](../results/validation/2026-12-16-p95-direct-t4/deployment-smoke.json)
and [service log](../results/validation/2026-12-16-p95-direct-t4/direct.log).
Docker remains optional and was untested on Kaggle because the daemon was
unavailable. The release candidate still needs its own direct-install smoke.

December 15, 2026: The [CUDA image](../Dockerfile) and
[Docker run instructions](../README.md#run-in-docker-on-a-t4) are in place on
the working tree based on `11523aa`. Docker 28.5.2 on WSL2 passed the build
checks. A control image using the CPU extra (image ID `fb013d0583d9`) passed
CLI help, the localhost default, service import, non-root writes to a fresh
cache volume and Docker health transitions against synthetic `/readyz`
responses (503 and 200). The Windows non-GPU suite passed
1,017 tests (68 deselected), along with Ruff, strict mypy and the lockfile check.
The local CUDA build was stopped at the 15-minute timeout during wheel
downloads. The optional image still lacks a T4 smoke.

December 15, 2026: Clean wheel and source distribution checks were added to
CPU CI. On Windows with Python 3.11.15, both artifacts built from the working
tree based on `ac6ac0908a67f812cccd4fd79193583d10b8c5fc`, installed with CPU
dependencies in separate temporary environments, and passed import, configuration,
CLI help and environment checks outside the checkout. Linux CI and Linux/T4
installation and service behavior remain unverified for this change.
The routine non-GPU suite passed 1,017 tests on Windows (68 deselected);
Ruff and strict mypy passed.

December 15, 2026: P8.8 remains open. A Windows-hosted `pip-audit` 2.10.1
scan of the frozen CUDA export reported 67 advisory entries across certifi,
filelock and transformers, including duplicate entries. The raw output is
[retained](../results/validation/2026-12-15-p88-pip-audit.json). Windows
environment markers excluded Linux-only packages, so this is not a complete
Linux/CUDA audit. Findings require applicability review and remediation. No
container definition or Docker runtime was available for image review or
non-root GPU verification. Source HEAD was `ac6ac0908a67f812cccd4fd79193583d10b8c5fc`
with pre-existing changes in the validation plan and service lifespan test;
the lock SHA-256 was `46700b60b0a8d492fc673aec8a0e12c27ae43124dd8e194f8c754dbd6ca7ea48`.

Phase 5 is complete for its tested scope. P5.6 retains the
reported score differences.

## Current evidence

| Capability | Evidence |
|---|---|
| Owned TinyLlama weights, tokenizer and dense decoder | CPU loader, component and cache checks. Historical dense T4 results apply to the recorded revisions. |
| Reservation-aware KV allocator | [Phase 4 T4 review](validation/2026-10-27-phase4-review.md) at clean commit `986392e`, plus storage, ownership and cleanup checks in the November 16 run. |
| Paged prefill and one-token batched decode | [November 16 T4 review](validation/2026-11-16-v3-complete-t4-review.md). 830 CPU tests and ten required GPU tests passed. |
| Page traversal and numerical comparison | All 45 logit and KV comparisons and all 45 greedy choices passed on common reference-token histories. The suite checked shuffled pages, poisoned unrelated pages, rollback/retry, stable storage and exact cached history. |
| Request records and bounded queues | November 23 [CPU tests](../tests/unit/test_requests.py) pass for the [runtime records](../src/pagedcore/requests.py), covering queue limits, cancellation, stalled/closed loops and terminal ordering. |
| Credit-based admission | November 29 [CPU tests](../tests/unit/test_requests.py) on the working tree based on `07d698b` verify exact reservations before prefill, FIFO blocking under either limit, idle-pool rejection and cancellation rollback in the [admission step](../src/pagedcore/requests.py). |
| Ordered worker iteration | November 30 CPU-only [worker tests](../tests/unit/test_worker.py) on the working tree based on `7bad9fc` cover cleanup before admission, one prefill per iteration, batched decode, cancellation, EOS and output length. The non-GPU suite passed 863 tests; Ruff and strict mypy passed. This does not establish T4 behavior or full lifecycle fault safety. |
| Worker thread boundary | December 1 CPU-only [request and worker tests](../tests/unit/test_requests.py) reject foreign-thread iteration and pending consumption; bounded event-loop notifications rearm after delivery. The non-GPU suite passed 865 tests with one skipped. |
| Idle worker waiting | December 4 CPU-only [worker tests](../tests/unit/test_worker.py) on the working tree based on `637803e` cover a racing enqueue, cancellation signals and cleanup before returning to idle. The routine CPU suite passed 868 tests; Ruff and strict mypy passed. T4 execution remains open. |
| Fake-model scheduling | December 4 CPU-only [worker tests](../tests/unit/test_worker.py) on the working tree based on `d3ffb99` verify FIFO under credit pressure, recovery after cleanup, the 32-slot default, one prefill per iteration, arrivals during decode, per-iteration progress and cancellation through resource release. The focused suite passed 39 tests and the routine non-GPU suite passed 874. Ruff and strict mypy passed. |
| Worker failure handling | December 5 [CPU fault tests](../tests/unit/test_worker.py) on the working tree based on `0bbd02f` cover prefill, decode, publication and cleanup. They check release exactly once after recovery and readiness loss without further KV cleanup after unsafe faults. The focused suite passed 148 tests and the routine non-GPU suite passed 886. Ruff and strict mypy passed. The CUDA fault was simulated. The Windows test run used an in-process asyncio wakeup because the default loop could not open its loopback socket. |
| Worker instrumentation | December 5 [CPU evidence](../results/validation/2026-12-05-p6.9-cpu.json) on the working tree based on `df0fc38` verifies lifecycle timestamps, latency summaries, outcome counts, and ownership through cleanup. The focused suite passed 171 tests and the routine non-GPU suite passed 891. Ruff and strict mypy passed. Worker timing has no T4 validation. |
| Cooperative worker stop | December 6 [CPU worker and request tests](../tests/unit/test_worker.py) cover idle wakeup, stop during prefill/decode, reservation rollback, and zero ownership after join. All 61 passed on the P7.1 working tree after restoring queue methods dropped in `e79d88f`. |
| App lifespan and shutdown | December 13 [CPU lifespan tests](../tests/service/test_lifespan.py) verify shutdown with pending/active work, an in-flight tokenizer job, and a blocked SSE token send. Cooperative exit leaves zero worker ownership, drains tokenizer jobs, and detaches the runtime. The separate spawned-process test records failed graceful waiting and external termination as distinct outcomes; it confirms live ownership was not released before the parent kills the child. All 77 service tests and 1,015 routine non-GPU tests passed; Ruff, formatting, and strict mypy passed. This is CPU evidence; T4 service startup and shutdown remain open. |
| Bounded preprocessing | December 7 [CPU service tests](../tests/service/test_preprocessing.py) verify streamed body limits, strict fields, context and KV checks, pending rejection, and slot retention until cancelled tokenization exits. The P7.2 non-GPU suite passed 941 tests. |
| Pre-stream HTTP errors | December 7 [CPU HTTP tests](../tests/service/test_preprocessing.py) verify all seven rejection codes, their HTTP statuses and JSON envelopes. The P7.3 non-GPU suite passed 949 tests. |
| SSE framing and completion | December 7 [CPU HTTP tests](../tests/service/test_lifespan.py) cover indexed token frames, empty deltas, byte fallback, the final text flush, zero-token EOS, and failure or cancellation without a successful `done` event. The routine non-GPU suite passed 954 tests. |
| Disconnect and transport supervision | December 8 [CPU ASGI tests](../tests/service/test_lifespan.py) exercise blocked writes, disconnects, mailbox overflow, worker failure, and deadlines before and after generation completes. They verify successful token draining, separate transport outcomes, and exactly one worker release. The non-GPU suite passed 961 tests. |
| Operational endpoints | December 12 [CPU ASGI tests](../tests/service/test_lifespan.py) on the working tree based on `7c364fe` cover process liveness, admission-based readiness, aggregate counters, and KV gauges during generation and after cleanup. All 50 service tests and 962 routine CPU tests passed. |
| Service integration | December 12 [CPU service tests](../tests/service/) on the working tree based on `7c364fe` passed all 56 cases. They verify HTTP ingress and SSE contracts, the 32-active and 64-pending defaults under concurrent generation, disconnects during pending/prefill/decode, healthy-client progress during a blocked send, readiness loss after an unsafe worker failure, and separate cooperative and stuck-worker shutdown paths. The Uvicorn loopback test verifies incremental SSE and TCP disconnect handling with a fake model. The routine CPU suite passed 968 tests. T4 service validation remains open. |
| Server CLI | December 12 [CPU CLI tests](../tests/unit/test_cli.py) verify the localhost default, flag precedence, safe startup JSON, validation, and nonzero exit on lifespan and socket bind failures. The [CPU report](../results/validation/2026-12-12-p7.8-cpu.json) records source attribution, test results and the installed-wheel help smoke. T4 service startup remains open. |
| Structured lifecycle logs | December 13 [CPU logging tests](../tests/unit/test_lifecycle_logging.py) and [service tests](../tests/service/) on the working tree based on `c54c6f7` verify JSON transitions, monotonic durations, counts, stable completion/cancellation/failure reasons, all pre-stream rejections, matching SSE IDs, separate delivery outcomes, privacy and logging-sink failure isolation. All 986 routine non-GPU tests, Ruff, strict mypy and distribution builds passed. T4 service behavior remains unvalidated. |
| Measurement validation | December 13 controlled-clock [worker tests](../tests/unit/test_worker.py) and [service fixtures](../tests/service/test_lifespan.py) on the working tree based on `95b5274` passed all 15 new cases. They verify exact pending/admission/publication/terminal timestamps, clock-origin-independent durations, early disconnects during pending/prefill/decode, zero-token EOS, empty text deltas, and separate generation/delivery outcomes without duplicate accounting. All 1,001 routine non-GPU tests, Ruff, formatting, strict mypy and diff checks passed. Runtime behavior is unchanged; T4 service timing remains unvalidated. |

The [raw ZIP](../results/validation/2026-11-16/pagedcore-accuracy-wt4lkx62.zip)
contains the source snapshot, test reports and raw tensors from one visible
Tesla T4 with Torch `2.7.1+cu126`. The review verified 124 source hashes and
110 evidence hashes. The corrected suite exercised actual 37/73/111/145-token
prefixes over three cached steps. The [v3 tolerance decision](validation/2026-11-16-integrated-tolerance.md)
sets integrated logit tolerances at 0.02 and accumulated KV tolerances at 0.01,
with independent attention at 0.002 and exact greedy and storage checks.

The November 20 cleanup checked the notebook builder on CPU and clarified
the reproduction instructions. The November 16 run remains the accepted T4
paging-suite evidence. See [retaining a new run](../results/README.md#retaining-a-new-run)
for the exact replay notebook and the command to package changed source.

## Next implementation gate

- **P8.5** is complete with December 13 CPU evidence. [Lifespan tests](../tests/service/test_lifespan.py) cover pending/active cleanup, shutdown waiting for preprocessing, cancellation of a blocked token send, and process escalation. Normal exit is checked for zero worker ownership and drained tokenizer jobs. The stuck subprocess records its graceful wait and external termination separately and verifies it remains alive with live resources after graceful waiting fails; the parent then terminates it. Forced termination is not counted as successful graceful cleanup. All 77 service tests, 1,015 routine non-GPU tests, Ruff, formatting, and strict mypy passed. T4 shutdown remains unvalidated.
- **P8.6 passed** on December 21 for the recorded [maximum-output T4 workload](validation/2026-12-21-p8-6-maximum-output-t4.md). The [December 13 review](validation/2026-12-13-p8-6-initial-t4-review.md) retains the separate passing 32-way workspace control.

- **P5.6** compares full paged and contiguous-reference generation for single
  and multiple requests, reused pages, end-of-sequence stopping and the output
  limit. The [generation runner](../scripts/check_paged_generation.py) and
  [Kaggle procedure](../results/README.md#end-to-end-generation-on-t4) are prepared
  as of November 20. In the [November 22 T4 run](validation/2026-11-22-paged-generation-t4-review.md),
  all six token sequences and stop reasons matched and all four waves released
  their cache resources. The single-request and 256-token cases exceeded the
  v3 logit bound at eight positions. The owner accepted the behavior check and
  retained the notebook's failed score result as a numerical follow-up.
- **P5.7** passed in the [November 22 T4 review](validation/2026-11-22-paged-workspace-t4-review.md).
  Peak PyTorch reserved growth over the pool baseline was 1,184 MiB inside the
  1,536 MiB margin. All four memory workloads and both reuse checks passed.
- **P6.8** has CPU failure-injection coverage. Real T4 device-failure validation
  remains open.
- **P8.1** is complete with CPU evidence for content-free JSON lifecycle logs.
- **P8.2** has CPU controlled-clock coverage for existing monotonic timestamps
  and independent generation/delivery outcomes. Runtime behavior is unchanged.
- **P8.3** has December 13 CPU evidence on the working tree based on `040e02a`.
  [Synthetic timing tests](../tests/unit/test_measurements.py) check TTFT, pooled model-token
  ITL, per-request TPOT, generation and stream latency, and terminal overhead.
  [Synthetic service snapshots](../tests/service/test_lifespan.py) verify all four KV
  ratios and empty latency summaries through `/metrics`. The throughput reference fixture
  includes scheduled arrival, dispatch lag, rejection, and timeout drain, with only
  completed requests contributing to the rates. All 1,009 routine non-GPU tests, Ruff,
  formatting, strict mypy, and diff checks passed. Live throughput and the benchmark
  analyzer remain Phase 10 work.
- **P8.4** has December 13 CPU evidence on the working tree based on `0709cb0`.
  [Service stress tests](../tests/service/test_lifespan.py) verify fixed metric
  cardinality and collection of finished requests across 96 mixed outcomes. They
  also hold completed streams open after worker cleanup, test rejection at the HTTP
  cap before body reads, and verify slot reuse after disconnect. [Ingress tests](../tests/service/test_preprocessing.py)
  fill the four body or tokenizer slots, and the [mailbox test](../tests/unit/test_requests.py)
  fills the default 32-event mailbox while the event loop is stalled. Tokenizer
  exceptions on ingress and delivery use content-free errors. All 129 focused
  tests and 1,013 routine non-GPU tests passed, along with Ruff, formatting,
  strict mypy, and diff checks. T4 service and long-run memory evidence remain open.
  Independent model coverage, held-out quality, benchmarks and release remain open.
  [Validation plan](VALIDATION_PLAN.md#build-order)
  · [Acceptance traceability](TRACEABILITY.md) · [Numerical policy](NUMERICAL_POLICY.md)

- **P8.7 passed** in the [December 22 T4 review](validation/2026-12-22-p8-7-t4-soak.md).
  The full soak verified queue pressure, cancellation, recovery and cleanup.
  The follow-up showed stable intervals, a subsequent RSS decrease and
  substantial memory released by glibc trimming. The diagnostic 8 MiB range
  check failed, so acceptance relies on the observed trend and trim evidence.

## Saved T4 observations

- The [first v3 run](validation/2026-11-16-v3-accuracy-t4-review.md) exposed
  truncated long prompts. Its 37 retained comparisons passed, and the corrected
  run completed all 45.
- FlashInfer remains an [optional experiment](validation/2026-11-14-flashinfer-backend.md).
  Its [T4 run](validation/2026-11-14-flashinfer-toolchain-t4-review.md) stopped
  at native linking under NVCC 13.0. The compiler-only replay still needs T4
  execution.
- The [16-token trace](validation/2026-11-13-sixteen-token-trace-t4-review.md),
  [scalar control](validation/2026-11-14-scalar-control-t4-review.md) and
  [checkpoint trajectory](validation/2026-11-14-checkpoint-trajectory-t4-review.md)
  document the v2 rounding investigations. Their original failures retain
  their original conclusions.
- Earlier validation and diagnostic results are indexed in
  [results/README.md](../results/README.md) and the
  [historical status snapshot](validation/2026-11-11-status-before-scope-revision.md).
