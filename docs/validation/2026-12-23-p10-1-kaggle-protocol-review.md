# P10.1 Kaggle protocol revision review

December 23, 2026. Review of retained T4 artifacts and the current protocol,
on the working tree based on `3019977`. No new GPU execution was performed.
The owner requested Kaggle and a protocol review before proceeding.

**Adopted December 23, 2026:** the owner authorized the hash-pinned vLLM 0.21.0
wheel at `--gpu-memory-utilization 0.84`, preserving the absolute 90% device-memory
ceiling. The [active protocol](../VALIDATION_PLAN.md#comparison-preflight) now
uses this Kaggle configuration. The [complete dependency lock](../../benchmarks/environments/README.md)
and [standalone paired preflight notebook](../../notebooks/comparison_preflight_kaggle.ipynb)
are prepared. P10.1 remains incomplete until a fresh paired T4 result is reviewed.
The recommendation and historical evidence below explain the adopted change;
protocol adoption itself supplies no new GPU evidence.

## Evidence reviewed

All values below come from retained artifacts, rather than reruns. Each T4
reported 15,360 MiB, making the absolute sampled ceiling 13,824 MiB.

| Configuration | Retained check | Sampled peak MiB | Headroom MiB | Result |
| --- | --- | ---: | ---: | --- |
| Wheel, `0.90` | Six fixture prompt-ID/EOS checks | 14,133 | -309 | Memory failure |
| Wheel, `0.87` | Six fixture prompt-ID/EOS checks | 13,693 | 131 | Smoke passed |
| Wheel, `0.84` | 20 warmups and eight short streamed requests | 13,701.1875 | 122.8125 | Diagnostic harness pilot passed |

Sources:

- [December 16 original archive](../../results/validation/2026-12-16-p10-1-kaggle-t4.zip):
  `report.json`, including earlier unsuccessful startup attempts.
- [December 16 retry archive](../../results/validation/2026-12-16-p10-1-kaggle-t4-087.zip):
  final `report.json`, resolved settings and memory samples. The successful
  retry used 29,357 FP16 KV blocks, or 10,581,671,936 bytes. Both servers
  returned to 0 MiB after shutdown. Its PagedCore source was `a409ddec`.
- [December 19 paired archive](../../results/validation/pagedcore-p10-8-20261219T140752398687Z.zip):
  `vllm.jsonl`, `vllm-summary.json`, `vllm-resolved-settings.json`,
  `vllm-versions.json`, `vllm-packages.txt`, `prompt-preflight.json` and
  `paired-pilot.json`. Source `24d73af78bc3de73e1d1cf30e5c463b0cbd829cc`
  was clean. Both backends completed eight requests with 32 output tokens
  each and returned to 0 MiB after shutdown. Twenty short workload prompt-ID
  checks and the public fixture EOS probe passed. vLLM used 28,056 KV blocks,
  or 10,112,729,088 bytes.

The December 16 and December 19 sessions used different GPU UUIDs and different
traffic. These peaks do not isolate the effect of changing utilization. The
`0.84` choice is supported by an exercised streaming path, not a throughput
advantage or a demonstrated worst-case memory bound. Neither archive proves
the long workload or the final offered-load matrix fits.

## Adopted changes to the frozen protocol

1. Replace the required Docker image with the exact wheel below in a separate
   Python 3.12 environment. Keep PagedCore in its Python 3.11 CUDA-lock environment.
   The wheel hash pins vLLM alone; it does not pin its dependencies.
2. Freeze `0.84` as the vLLM executor memory setting. Preserve the **absolute
   90% sampled device-memory ceiling**, including startup and generation, for
   each backend. Keep PagedCore's 8,192 MiB pool and 1,536 MiB workspace margin.
   Report actual KV bytes; equal ceilings do not imply equal KV allocation.
3. Preserve the model/tokenizer revision, FP16 weights/KV, 2,048-token context,
   block size 16, tensor parallel size one, disabled prefix caching, raw prompts,
   greedy fixed-length requests, workload hashes and shared arrival schedules.
   Keep vLLM's normal scheduler, chunked-prefill, attention and graph settings;
   record their resolved values and selected backend.
4. Retain the image digest as historical provenance. Wheel evidence cannot
   validate that image. Label earlier pilots exploratory and the `0.90` memory
   result failed under its original contract.

Frozen candidate wheel:

```text
https://files.pythonhosted.org/packages/73/6d/9b78990c9fabc70c7731de6af246a420156dc019f66b48da7c86f509c132/vllm-0.21.0-1-cp38-abi3-manylinux_2_24_x86_64.whl#sha256=f4a75b1391f44c67dc1ca268f5ffed9f6b7fdbc657c93db64e6892c5d1bc320b
```

The December 19 environment recorded Python 3.12.3, PyTorch `2.11.0+cu129`,
CUDA runtime 12.9, Transformers 4.57.6, FlashInfer Python/cubin `0.6.8.post1`,
Triton 3.6.0 and driver 580.178.04. These supply candidate compatibility evidence and
the seed for the complete 186-package hash lock now retained in
`benchmarks/environments/vllm-cu129.txt`. It resolved with uv 0.11.27 for
Python 3.12.3, Linux x86-64/glibc 2.39 and the CUDA 12.9 PyTorch index.
Resolution and an install dry run passed locally; fresh Linux/T4 installation
and execution remain unverified. The notebook recreates it with required
hashes, checks dependencies and compares the installed inventory exactly.
If recreation fails, retain the failure rather than resolving newer packages.

The utilization flag sizes the model executor; its value is not evidence of
an absolute device-memory bound. The pinned [vLLM CLI reference](https://docs.vllm.ai/en/v0.21.0/cli/serve/#--gpu-memory-utilization)
documents this distinction. The separate NVML acceptance check remains necessary.

## Fresh Kaggle preflight acceptance

Run the following before official measurements, retaining failures as well as
successes. Passing P10.1 does not close model quality, correctness refresh,
P10.9 live-run validation or the P11 measurement gates.

- Use a clean, identified source commit or an exact retained source snapshot
  with its base commit and per-file hashes. Hash both environment locks, public
  fixtures, workloads and notebook/runner source. Clear inherited serving,
  allocator and backend overrides; record the explicit allowlisted environment.
- Select one T4 by numeric CUDA index and verify its UUID inside both runtimes.
  Run one backend at a time on that same device. Establish an idle baseline
  without a live GPU tensor in the notebook kernel. Retain OS, driver, total
  device memory and both runtime/package inventories.
- Retain and test the Kaggle driver-library link used by FlashInfer. Link to
  the real driver library; record paths and linker probe results. Do not infer
  successful linking from a symlink alone.
- Pass the PagedCore health/readiness/SSE smoke and verify its resolved pool,
  FP16 KV and request limits. Stop it and confirm GPU memory returns to the
  baseline before starting vLLM. Probe-created CUDA contexts must also exit.
- Pass `scripts/check_comparison.py` for all six public fixtures. Verify all
  200 frozen workload prompt IDs against the IDs actually used by vLLM and the
  PagedCore tokenizer path. Keep IDs in process only; save counts and hashes.
- Exercise streamed 128/32 and 512/128 prompt/output cases through both benchmark
  adapters with `ignore_eos=true`. Verify exact output counts and successful
  terminal framing. Retain unsuccessful outcomes. The short-only eight-request
  pilot does not satisfy this long-workload check.
- Capture complete effective engine settings, actual commands and startup logs
  without request text or token IDs. Retain resolved FP16 KV, allocated block
  counts/bytes, scheduler limits, graph configuration and selected attention
  backend. Restrict the development settings endpoint to localhost and record
  whether development mode is enabled for preflight and later measurements.
  Keep request logging disabled and avoid DEBUG logs.
- Sample absolute NVML memory every 50 ms from idle through startup, probes,
  streamed requests and shutdown. Retain timestamps, phases, missing reads and
  gaps. Missing samples require review; they cannot silently count as a pass.
  Require observed usage at or below `0.90 * device_total_bytes` and return to
  baseline after each backend exits. Sampling can miss brief peaks; report this
  limitation and continue enforcing the ceiling in every measured repetition.
- Save a content-free machine-readable pass/fail report and an evidence archive
  with file hashes, including partial evidence on failure. Review the retained
  output before checking P10.1 complete.

If a fresh run fails the ceiling, stop. Review and version another protocol
change before official runs; do not automatically lower utilization between
cells or drop unsuccessful cases. Freeze the accepted configuration before
selecting rates and inspecting official comparative results.

## Review validation

This was a documentation and archived-evidence review. Python's `zipfile` and
`json` readers inspected the report, settings, version and raw run metadata in
the three linked archives. The pinned vLLM CLI documentation was checked for
memory-setting and request-logging semantics. No serving code changed, no CPU
test pass is claimed, and no new T4 preflight result exists.

## Preparation validation after adoption

The owner then authorized adopting `0.84`, locking dependencies and preparing
the notebook. This implementation adds tooling; it does not supply a T4 pass.
The initial notebook embedded source snapshot
`df3cbc6c0ef2dd1d455c6d3279c534e5c04041d5667327e37c4d52abb6324b99`
with 72 checksummed source/input files based on `3019977` and explicitly records
that the preparation tree is modified. All embedded bytes matched the prepared
files after normalizing line endings.

Local checks passed:

- uv 0.11.27 compiled all 186 pinned vLLM packages with hashes for the target
  Linux/Python/CUDA combination; a required-hash, binary-only installation dry
  run accepted the result. The hash-pinned uv installer also installed and ran
  on WSL Linux. The full vLLM environment was not installed here.
- `uv run --no-sync python -m ruff check .` and
  `uv run --no-sync python -m ruff format --check .` passed, including the
  generated notebook.
- `uv run --no-sync python -m mypy --strict src/pagedcore` passed.
- `uv run --no-sync python -m pytest -m "not gpu" -q` passed all **1,063 tests**,
  including benchmarks; 68 GPU tests were deselected. The ten focused preflight
  tests cover missing/late/over-ceiling memory samples, hidden environment
  overrides, lock completeness, cleanup on startup/probe failure, retained
  unsuccessful streams, source integrity and evidence export on bootstrap failure.
- The retained vLLM resolved settings passed the new validator; changing the
  utilization to `0.87` was rejected. This is a CPU parser check only.
- All 169 local links in the touched public documentation resolved, and
  `git diff --check` passed.

Fresh Kaggle environment installation, paired real-model execution, actual
memory headroom and shutdown on the selected T4 remain unverified. Download
and review the final ZIP before updating the P10.1 checkbox. The notebook
exports partial evidence on failure and never silently retunes utilization.
