# December 20 benchmark readiness audit

**Official measurement entry is blocked.** This audit reviewed the working tree
based on `c42b3dc` and replayed retained evidence. Local testing used Windows and
PyTorch `2.7.1+cpu`. The dependency scan ran in Ubuntu WSL2. All T4 results
below come from archived runs or the operator's existing console output.

December 21 follow-up. [P8.6 passed on T4](2026-12-21-p8-6-maximum-output-t4.md). The table preserves
the December 20 audit findings. Official measurement entry remains blocked by
the other open gates.

| Gate | Evidence and verdict |
| --- | --- |
| P3 and AC-01 independent model correctness and quality | The [numerical policy](../NUMERICAL_POLICY.md) records component and scalar decoder evidence. Broader independent checkpoint coverage and the held-out vLLM quality study remain open. |
| P4–P5 allocator and paged attention | The [November 16 review](2026-11-16-v3-complete-t4-review.md) records 45 passing integrated comparisons and the gather guard. The [November 22 generation review](2026-11-22-paged-generation-t4-review.md) records six matching token sequences and stop reasons, with eight diagnostic logit bound violations. The [workspace and reuse review](2026-11-22-paged-workspace-t4-review.md) applies to the recorded pool and load. |
| P6–P8 request lifecycle and service | [CPU worker tests](../../tests/unit/test_worker.py) and [HTTP tests](../../tests/service/) cover FIFO, bounded ingress and queues, disconnect, failure, and ownership cleanup. The direct smoke provides limited real service evidence. The full T4 lifecycle and fault gates remain open. |
| P8.6 maximum output | The [first T4 run](2026-12-13-p8-6-initial-t4-review.md) passed the 32-way workspace control at 1,184 MiB reserved growth against the 1,536 MiB margin. The December 20 retry on `2352b8a` passed maximum-output prefill at 866 MiB reserved growth and lacks final decode and cleanup data. The operator's separate console excerpt ends at 95 of 255 steps dispatched after 5,287.8 seconds, with no matching final report. Required evidence is all decode steps, synchronized peak and device memory, allocator retry/OOM deltas, and zero final ownership on the same run. |
| P8.7 soak and restart | The retained [status](../STATUS.md#next-implementation-gate) describes a previous first cycle with 20 waves followed by a restart rejected for insufficient free memory. The pool now releases unused PyTorch cache and rechecks device free memory when startup would otherwise fail. CPU mocks exercise recovery and rejection. Three complete T4 cycles with comparable memory and cleanup records are still due. |
| P8.8 dependencies | The [frozen Linux/CUDA package scan](../../results/validation/2026-12-20-linux-cuda-dependency-scan.json) reported 68 advisory entries across certifi, filelock, setuptools, and Transformers, including overlapping advisory records. The scanner skipped the CUDA PyTorch wheel. A separate upstream PyTorch 2.7.1 lookup returned 11 entries. Applicability to the serving path, remediation, and coverage for the exact CUDA wheel remain open. |
| P9.5 deployment | The [December 16 direct install](../../results/validation/2026-12-16-p95-direct-t4/deployment-smoke.json) passed on T4 at `29d9ff8` with its recorded lock. Startup behavior and the full lock have since changed. The comparison checkout needs its own direct install and smoke evidence. |
| P10.1 vLLM preflight | The [vLLM 0.21.0 wheel probe](../../results/validation/2026-12-16-p10-1-kaggle-t4-087.zip) verified prompt IDs and EOS behavior. At `0.90`, vLLM sampled 14,133 MiB against a 13,824 MiB ceiling. At `0.87` it sampled 13,693 MiB. The exact digest-pinned image and final settings still need preflight. |
| P10.8 harness pilot | The [December 19 pilot](../../results/validation/pagedcore-p10-8-20261219T140752398687Z.zip) ran on clean `24d73af` with both servers taking turns on one T4. Both completed 8/8 requests with 32 output tokens each. Workload and schedule hashes matched, and both retained summaries replayed exactly from raw JSONL. Sampled peaks were 11,097 MiB for PagedCore and 13,701 MiB for the vLLM wheel at `0.84`, under the 13,824 MiB ceiling for this diagnostic load. |
| P10.9 runner and P11 official matrix | CPU loopback verifies one repetition from a saved schedule through server launch, warmup, replay, shutdown, and summaries with mocked NVML. The archived pilot used notebook orchestration. The command still needs a paired T4 run, and the official matrix remains pending. |

## Local verification

Ingress validates and tokenizes before enqueueing. The worker alone reserves KV
blocks, prefills, and advances the active batch. The stream consumes a bounded
token mailbox and a separate terminal result. The tests inspect cleanup at the
worker boundary and use the gather guard to check block-table reads in paged
decode.

The audit adds regressions for retrying pool admission after clearing unused
cache, retaining interrupted decode dispatch counts, and bounding the benchmark
readiness deadline even when an HTTP probe is in progress. A new CPU service
test loads synthetic weights into the owned decoder, streams two known tokens,
stops at EOS, and checks the KV writes and zero ownership after cleanup. The
rendering failure test now waits for generation to complete so it reliably
checks the separate delivery failure path. The notebook was formatted locally
and its embedded pilot script was checked for exact equality.

```powershell
uv lock --check
uv sync --check --frozen --extra cpu --extra dev
uv run --no-sync python -m ruff check .
uv run --no-sync python -m ruff format --check .
uv run --no-sync python -m mypy --strict src/pagedcore
uv run --no-sync python -m pytest -m 'not gpu and not benchmark' -q -ra
uv run --no-sync python -m pytest -m 'benchmark and not gpu' -q -ra
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
uv run --no-sync python -m pytest -m 'not gpu' -q -ra -o junit_family=xunit1 --junitxml=results/local/audit-2026-12-20/non-gpu.xml
uv run --no-sync python -m build --no-isolation --outdir results/local/audit-2026-12-20/dist
uv run --no-sync python scripts/check_distributions.py results/local/audit-2026-12-20/dist
git diff --check
```

The final CPU run passed 1,052 tests with 68 deselected. It included the 32
benchmark tests and the new owned-decoder HTTP test. The wheel and source
distribution passed clean CPU install and CLI checks. The local environment
matched the CPU lock, and Ruff, formatting, strict mypy, local README links,
and diff checks passed.

The [retained pilot](../../results/validation/pagedcore-p10-8-20261219T140752398687Z.zip)
covers one short workload at 0.04 requests per second. Its sample size and
configuration support a harness check. The official report requires the frozen
repetitions and all request outcomes.
