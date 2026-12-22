# Results policy and evidence index

Commit only reviewed, reproducible validation and benchmark evidence here.
Generated local runs belong under `results/local/`, which is ignored by Git.
The retained paired serving run is a diagnostic pilot. The official comparison
is pending. See the [benchmark readiness audit](../docs/validation/2026-12-20-benchmark-readiness.md).

## Current evidence

| Scope | Retained evidence | Boundary |
|---|---|---|
| December 22 service soak and restart | [Review](../docs/validation/2026-12-22-p8-7-t4-soak.md), [soak ZIP](validation/2026-12-22/pagedcore-p8-7-6mjp8vkj.zip), [host memory ZIP](validation/2026-12-22/pagedcore-p8-7-host-memory-t4hzeer5.zip) | One T4 passed all 60 waves. The host probe showed plateaus and reclaimable memory with a failed diagnostic range flag. |
| December 21 maximum-output workspace | [Review](../docs/validation/2026-12-21-p8-6-maximum-output-t4.md), [raw Kaggle ZIP](validation/2026-12-21/pagedcore-maximum-output-tgpvy9ec.zip) | P8.6 passed at 32 active sequences on one T4. The run completed all 255 decode steps, stayed within the 1,536 MiB margin, and released all KV ownership. |
| December 19 paired benchmark pilot | [Raw JSONL, settings, and summaries](validation/pagedcore-p10-8-20261219T140752398687Z.zip) | Clean `24d73af`, one shared T4, eight short requests per backend at 0.04 requests/s. Both summaries replay exactly. The vLLM wheel used `0.84` and the notebook orchestrated the run. |
| December 16 comparison preflight | [Paired probe and both memory settings](validation/2026-12-16-p10-1-kaggle-t4-087.zip) | The vLLM wheel passed the prompt and EOS probe at both settings. Its `0.90` attempt exceeded the 13,824 MiB device ceiling, while the `0.87` attempt stayed below it. The digest-pinned image still needs preflight. |
| November 22 workspace and CUDA page reuse | [Review](../docs/validation/2026-11-22-paged-workspace-t4-review.md), [raw ZIP](validation/2026-11-22/pagedcore-workspace-qt3ndsf_.zip) | P5.7 passed on T4 with the configured 32 slots, 8,192 MiB pool and 1,536 MiB margin. Service memory and worker fault handling remain separate |
| November 22 free-running generation | [Review](../docs/validation/2026-11-22-paged-generation-t4-review.md), [raw ZIP](validation/2026-11-22/pagedcore-generation-dqszdegg.zip) | All six token sequences and stop reasons match on T4. P5.6 generation behavior accepted. Eight score comparisons exceed the v3 bound, and the original notebook verdict remains failed |
| Complete November 16 v3 paging accuracy | [Review](../docs/validation/2026-11-16-v3-complete-t4-review.md), [audit](validation/2026-11-16/v3-accuracy-complete-t4-review.json), [raw ZIP](validation/2026-11-16/pagedcore-accuracy-wt4lkx62.zip) | 830 CPU / ten T4 GPU passes, zero failures/errors/skips. All 45 numerical/greedy comparisons pass at actual requested lengths. P5.3/P5.4 complete under v3. Workspace/ordering, quality and release remain open |
| November 16 v3 paging accuracy | [Review](../docs/validation/2026-11-16-v3-accuracy-t4-review.md), [audit](validation/2026-11-16/v3-accuracy-t4-review.json), [raw ZIP](validation/2026-11-16/pagedcore-accuracy-036a7n6u.zip) | 829 CPU / nine GPU passes. Single/mixed/fragmented pass; long-layout fixture truncates to 49 tokens and stops. All 37 retained logit/KV pairs pass numerical limits; incomplete historical run superseded by the complete v3 result above |
| Normalize-before-values T4 accuracy | [Review](../docs/validation/2026-11-13-normalize-first-accuracy-t4-review.md), [audit](validation/2026-11-13/normalize-first-accuracy-t4-review.json), [raw ZIP](validation/2026-11-13/pagedcore-accuracy-p6ts13rg.zip) | 767 CPU / six GPU passes; two-token logits exact, but all four integrated cases still fail at longer histories; only six of 45 rows, P5.3 remains open |
| Common-input attention replay | [Review](../docs/validation/2026-11-13-common-input-t4-review.md), [audit](validation/2026-11-13/common-input-t4-review.json), [raw ZIP](validation/2026-11-13/pagedcore-common-input-twucs6i0.zip) | 44 cases, exact native replay; both archived attention paths meet attention tolerance. Two-token history only; does not validate newer normalize-first changes or close P5.3 |
| November 12 independent accuracy T4 run | [November 13 review](../docs/validation/2026-11-13-accuracy-t4-review.md), [structured audit](validation/2026-11-13/accuracy-t4-review.json), [raw ZIP](validation/2026-11-13/pagedcore-accuracy-zh7r_l2j.zip) | 764 CPU / six GPU passes; four integrated failures. Raw logits exactly reproduce earlier failed rows; K/V fields unfinished, P5.3 stays open |
| November 11 scope revision | [Review](../docs/validation/2026-11-11-validation-scope-revision.md) and [CPU report](validation/2026-11-11/cpu-review.json) | CPU/tooling only; P5.3 still fails, no new T4 claim |
| November 10 integrated failure and replay | [Layer trace](../docs/validation/2026-11-10-layer-trace-t4-review.md) and [layer-5 review](../docs/validation/2026-11-10-layer5-replay.md) with raw archives in `results/zip/` | Integrated logit/KV failures unresolved; replay explains one normalization-sensitive call only |
| Historical paged decode numerical investigation | [November 1 CPU review](../docs/validation/2026-11-01-p53-numerical-repair.md) and [CPU archive](validation/2026-11-01/p53-cpu-repair.zip) | Operation-level pinned CPU replay and guarded regressions; no new T4 acceptance or performance evidence |
| Standalone paged attention completion | [October 31 review](../docs/validation/2026-10-31-p52-t4-review.md), [structured audit](validation/2026-10-31/p52-t4-review.json) and both linked T4 archives | Clean `3401406`: each run passes 617 CPU / 15 GPU cases, zero failures/errors/skips; both explicit CUDA attention tests pass. Later staged-layer/batched decode changes are outside this evidence |
| Paged prefill | [October 30 review](../docs/validation/2026-10-30-p52-t4-review.md) and [T4 archive](validation/2026-10-30/t4-20261030T172045Z.zip) | Clean `922588b`: 609 CPU / 13 GPU passes, zero skips; pinned paged prefill passed on T4; this older run predates the explicit CUDA attention tests |
| Phase 4 allocator completion | [October 27 review](../docs/validation/2026-10-27-phase4-review.md) and [T4 archive](validation/2026-10-27/t4-20261027T200933Z.zip) | Clean `986392e`: 554 CPU / 12 GPU passes, zero skips; current allocator runtime, small-pool T4 accounting/failure/reuse checks, dense parity and workspace probes |
| Historical October 27 CPU checks | [CPU report](validation/2026-10-27/cpu-review.json) and [JUnit](validation/2026-10-27/cpu-tests.xml) | Includes newer independent allocator property tests and collector guard regressions; no local GPU execution |
| Historical optional HF tolerance envelope | [October 20 review](validation/2026-10-20-t4/review.json) and [archive](validation/2026-10-20-t4/pagedcore-p36-t4.zip) | Original Phase 3 tolerance gate; later archives repeat these checks |
| Dense maximum-path workspace | [October 21 review](validation/2026-10-21-t4/review.json) and [archive](validation/2026-10-21-t4/pagedcore-p37-t4.zip) | Original no-pool baseline; no paged/batched/service capacity claim |

The dated CPU reports and earlier T4 archives remain as historical evidence.
In particular, the [October 26 review](../docs/validation/2026-10-26-p42-t4-review.md)
applies to `f72f39c`; its then-open allocator/collector follow-ups are resolved by
the current evidence above. Older reports describe their recorded source and
date, not the current implementation. Keep original reports and failed-run
records intact so claims can be audited.

## Retaining a new run

To reproduce the November 16 run, use the
[corrected v3 accuracy notebook](../notebooks/paged_decode_v3_fixture_fix.ipynb).
It embeds the exact reviewed source. To validate a change, run this command from
the repository root with the development extras installed:

```bash
uv run --no-sync python -m scripts.build_numerical_notebook --accuracy
```

Upload the generated `results/local/paged_decode_accuracy.ipynb` to a fresh
Kaggle session, enable Internet and T4, select Run All, and download the ZIP
even on failure. Use the same Kaggle steps for the November 16 replay.
The ZIP retains exact source, setup and commands, target identity, raw logits,
per-page K/V and reports.
Required policy `fp32-paged-v3-fp16-drift` uses ten GPU cases (RNG, owned paged
prefill, two FP64 attention, two KV allocator/storage and four integrated cases).
HF parity, token agreement and fidelity collection are optional only. Model quality
and full-distribution evaluation remain planned; see [the policy](../docs/NUMERICAL_POLICY.md).

`bash scripts/validate_t4.sh` remains the broader clean-checkout collector including
dense workspace. Old evidence is never relabeled under the new contract.
Review actual executed/skipped counts
and source identity before copying a bundle from `results/local/` into
`results/validation/`. Extend the required suite when new GPU surfaces exist.

Logs, metrics and benchmark records must never contain prompt text, generated
text or token IDs. Public correctness-reference artifacts may retain token IDs,
tensors and decoded text from the checked-in public fixtures, as required by the
[oracle contract](../docs/VALIDATION_PLAN.md#oracle-harness). Never publish private
request content or credentials. Retain actual commands, source/lock identity,
device/configuration details, test counts and limitations with each artifact.

## End-to-end generation on T4

Build the standalone generation notebook from the repository root with the
development extras installed.

```bash
uv run --no-sync python -m scripts.build_numerical_notebook --generation
```

Upload `results/local/paged_generation_t4.ipynb` to a fresh Kaggle session.
Enable Internet, select a T4 accelerator, and choose **Run All**. Download
the `pagedcore-generation-*.zip` from Kaggle Output even if a check fails.
The report records both free-running token sequences, stop reasons, first
divergences, logit errors for common histories, physical page reuse and cleanup.
The notebook verdict applies its original combined token and score checks.
See the [P5.6 generation criterion](../docs/NUMERICAL_POLICY.md#end-to-end-generation-acceptance)
for the owner-approved behavior gate.

## Paged workspace and CUDA reuse on T4

Build the standalone notebook with the development extras installed.

```bash
uv run --no-sync python -m scripts.build_numerical_notebook --workspace
```

Upload `results/local/paged_workspace_t4.ipynb` to a fresh Kaggle session,
enable Internet and a T4, then choose **Run All** and download the
`pagedcore-workspace-*.zip` even if a check fails.

- `workspace.json` measures the real pool with 32 active decodes at cache
  lengths 2,032 and 2,047. It repeats a 2,047-token paged prefill while 31
  histories remain resident. One real weight projection seeds the histories
  for these memory workloads. PyTorch reports allocator peaks, and
  device-free memory samples are taken at synchronized boundaries.
- `maximum-output.json` exercises 32 active requests with a 1,792-token prompt
  and 256-token output. It measures the last prefill while 31 histories are
  resident, then all 255 decode steps through 2,047 cached tokens. The report
  includes reservation and ownership checks, allocator retries/OOMs, stable
  pool storage, and peak memory against the configured 1,536 MiB workspace
  margin. This covers the maximum output request separately from the larger
  2,047-token prefill control in `workspace.json`.
- `reuse.json` checks that an old read is still pending after a new write
  has been queued for the same physical page. It also checks old and new
  page data against separate baselines and rejects a foreign-stream release.
- `unsafe-boundary.json` records a deliberate fault before release, in a
  separate process. The collector expects exit 42 and evidence that the old
  owner still holds the page and no new owner was admitted. This checks the
  validation driver's abort path. Serving worker failure handling has a
  separate lifecycle gate.

The summary requires all four checks. Review the memory peaks, allocator
counters, ordering observations and GPU/source identity before updating P5.7.

## Cleanup boundary

November 11 archive/content inspection is retained in the
[cleanup inventory](validation/2026-11-11/cleanup-inventory.json). Archives with
unique/uncertain contents remain, including the only raw copies of completed gates
and unresolved failures. Diagnostic scripts remain when referenced by these reports
or needed for forensic reproduction. `.venv` and active install metadata stay.
