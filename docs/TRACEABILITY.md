# MVP acceptance traceability

This table maps [MVP acceptance criteria](SPEC.md#acceptance-criteria) to their
implementation owners, current support and remaining evidence. The frozen paging criterion AC-04 now has complete T4 evidence; broader final acceptance remains open because independent model quality and service gates remain unfinished.
The next implementation gate is [P8.3](STATUS.md#next-implementation-gate).
Task IDs are defined in the public [phase map](VALIDATION_PLAN.md#build-order).
A `pending` path names intended evidence, not a file that already exists.

| ID | Acceptance criterion | Owners | Current evidence and remaining checks | Final evidence |
|---|---|---|---|---|
| AC-01 | Independent FP64/component correctness; blocking FP32 paging accuracy; held-out cached-decode quality versus same-checkpoint vLLM | P3.4–P3.6 (historical), P5.3, P5.6; additional AC-01 evaluation | [Dense T4 comparisons](validation/2026-10-27-phase4-review.md) establish the historical foundation; revised paging acceptance follows [NUMERICAL_POLICY.md](NUMERICAL_POLICY.md) with historical v2 failures retained. The [complete November 16 v3 run](validation/2026-11-16-v3-complete-t4-review.md) passes all 45 integrated comparisons at actual requested lengths, closing P5.3/P5.4. The [November 22 generation review](validation/2026-11-22-paged-generation-t4-review.md) closes P5.6 for exact generation behavior and retains eight score failures. Independent model coverage gaps and the quality/fidelity evaluator remain planned; pilot-justified margins/counts must freeze before held-out evaluation | `results/validation/decoder-accuracy.json` (pending) |
| AC-02 | KV allocation/reuse/isolation/cleanup; bounded queues/active requests; cancellation and slow-consumer safety | P4.5–P4.6, P6.4, P6.7–P6.8, P7.5, P7.7, P8.7 | [Allocator unit tests](../tests/unit/test_kv_cache.py), [property model](../tests/unit/test_kv_cache_properties.py) and [T4 storage tests](../tests/gpu/test_kv_pool_cuda.py) pass. [CPU worker tests](../tests/unit/test_worker.py) cover scheduling, cancellation, slow-consumer cleanup, release after recoverable faults and readiness loss after unsafe faults. Real T4 device-failure and transport checks remain pending | `results/validation/resource-lifecycle.json` (pending) |
| AC-03 | A second request joins while the first is decoding | P6.3, P6.7 | [CPU worker test](../tests/unit/test_worker.py) verifies arrivals during fake decode join the next batch and each eligible request advances | `results/validation/continuous-batching.json` (pending) |
| AC-04 | Poisoned fragmented KV matches the independent owned reference; traces prove block-table reads without full-history gather | P5.4–P5.5 | [Complete v3 T4 review](validation/2026-11-16-v3-complete-t4-review.md): all 45 frozen numerical/greedy comparisons, poisoned fragmentation and guarded traversal pass; wider generation/workspace remain separate | [Retained structured audit](../results/validation/2026-11-16/v3-accuracy-complete-t4-review.json) |
| AC-05 | CPU/GPU suites execute with counts and no implied GPU certification from CI | P2.5, P9.1–P9.2 | [CPU workflow](../.github/workflows/ci.yml), [current CPU report](../results/validation/2026-10-27/cpu-review.json) and [reviewed T4 run](validation/2026-10-27-phase4-review.md) exist; final integrated release matrix and current hosted CI remain pending | `results/validation/test-matrix.json` (pending) |
| AC-06 | Clean Linux/CUDA direct-install and Docker paths start the service | P9.3–P9.5 | `tests/integration/test_clean_install.py`, `scripts/smoke_docker.sh` and service startup (pending) | `results/validation/deployment-smoke.json` (pending) |
| AC-07 | One command produces reproducible workloads, raw records, percentile/count summaries and explicit insufficient-sample p99 | P10.3–P10.9 | Internal timing arithmetic exists; external benchmark analysis and command tests remain pending | `results/benchmark/manifest.json` (pending) |
| AC-08 | Public report includes measurements, configuration, limits and an investigated performance gap | P11.5–P11.7 | Release-doc checks and comparative measurements (pending) | `docs/REPORT.md` (pending) |

AC-01–AC-05 are correctness/validation prerequisites. Official measurement entry
also requires direct service smoke, memory/soak evidence and a validated harness.
AC-07/AC-08 close the technical demonstration; full AC-06 distribution/Docker
evidence closes artifact delivery. Follow the
[completion milestones](VALIDATION_PLAN.md#completion-milestones).

## Supporting evidence requirements

| Contract | Owners | Evidence content |
|---|---|---|
| Environment attribution | P1.5–P1.6, P9.2 | Actual setup/commands, source/lock hashes, selected GPU identity, CUDA repeatability and test counts; retained for the allocator revision |
| Bounded worker-to-loop delivery and terminal order | P6.1, P6.4–P6.5, P6.7–P6.8, P7.4–P7.7 | [CPU request tests](../tests/unit/test_requests.py) cover stalled/closed loops, notification rearming, cancellation and draining buffered tokens after successful generation. [CPU worker tests](../tests/unit/test_worker.py) verify a full mailbox cancels and releases its request while another request completes. [CPU ASGI tests](../tests/service/test_lifespan.py) verify SSE framing, interruption of blocked sends, deadline handling, independent generation and delivery outcomes, and worker cleanup |
| Ingress bounds and raw-prompt contract | P2.3–P2.4, P7.2–P7.3, P7.7 | [CPU service tests](../tests/service/test_preprocessing.py) cover body/tokenizer bounds, strict fields, raw prompt handling, and HTTP status and JSON envelopes for all pre-stream rejection cases |
| Safe CUDA reuse and shutdown | P5.7, P6.4, P6.10, P7.1, P8.5–P8.7 | [T4 reuse review](validation/2026-11-22-paged-workspace-t4-review.md) verifies ordering and the isolated abort control. [CPU lifespan tests](../tests/service/test_lifespan.py) verify cooperative shutdown and external process termination. T4 service fault handling and shutdown remain pending |
| Concurrent HTTP lifecycle | P7.7 | [CPU ASGI tests](../tests/service/test_lifespan.py) cover the default active and pending limits, disconnects in pending/prefill/decode, and healthy-client progress during a blocked send. The Uvicorn loopback test covers incremental SSE and TCP disconnect cleanup. T4 service validation remains pending |
| Operational endpoints | P7.6, P7.7 | [CPU ASGI tests](../tests/service/test_lifespan.py) cover liveness, readiness loss after an unsafe worker failure, bounded aggregate JSON, and live and released worker capacity |
| Server CLI | P7.8 | [CPU CLI tests](../tests/unit/test_cli.py) cover resolved settings, validation, and nonzero exit on lifespan and bind failures. T4 startup remains pending |
| Structured lifecycle logs | P8.1 | [CPU logging tests](../tests/unit/test_lifecycle_logging.py) and [service tests](../tests/service/) cover JSON state transitions, elapsed time and counts, stable reasons, pre-stream rejections, SSE ID correlation, separate transport outcomes, privacy and sink failure isolation. T4 service evidence remains pending |
| Measurements and memory | P2.1, P3.7, P5.7, P6.9, P7.5, P8.2–P8.6 | [CPU worker tests](../tests/unit/test_worker.py) verify live worker timing, bounded aggregates, ownership snapshots and transport termination before worker cancellation in pending/prefill/decode. [CPU service fixtures](../tests/service/test_lifespan.py) verify exact monotonic timestamps, pending acceptance distinct from HTTP receipt, clock-origin-independent durations, zero-token EOS, empty text deltas, and delivery failure without rewriting generation outcomes or aggregates. Metric-definition and service memory validation remain pending. [T4 workspace review](validation/2026-11-22-paged-workspace-t4-review.md) verifies paged/batched workspace for the tested defaults; T4 service timing remains unvalidated |
| Comparable benchmarks and mechanism coverage | P10.1–P10.9, P11.1–P11.7 | Dispatch lag, granularity, terminal/deadline accounting, sampled memory and labeled mechanism experiments (pending) |

HF comparisons are optional diagnostics, not hidden acceptance requirements.
Quality, full-distribution KL and top-1 reporting follow [the policy](NUMERICAL_POLICY.md).
The current notebook implements paging evidence only; the quality harness is planned.
