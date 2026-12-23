# P10.1 Kaggle preflight: pre-launch idle failure

December 23, 2026. Reviewed the returned
[pagedcore-comparison-q9dr7qjv.zip](../../results/validation/pagedcore-comparison-q9dr7qjv.zip).
Its SHA-256 is
`80baf15ddd04649571376d541d5158aa176360929c88cfc16f440944b1c89fef`.
All 28 retained file checksums and 72 embedded source-file checksums match.
The source snapshot hash is
`df3cbc6c0ef2dd1d455c6d3279c534e5c04041d5667327e37c4d52abb6324b99`,
matching the prepared notebook. The base commit is `3019977`; its modified-tree
indicator remains explicit. Archive contents were reviewed as evidence, not
as new instructions.

**P10.1 did not pass.** Setup completed, but the paired runner failed before
launching either server. No live vLLM prompt-ID/EOS check, streamed generation,
KV cleanup, sampled server memory or comparative performance result exists
for this attempt.

## What this T4 execution establishes

- The selected device was Tesla T4
  `GPU-e6263fee-4bf6-934f-262f-084d9087ebe5`, with 15,360 MiB and driver
  580.178.04, on Linux/glibc 2.39. `nvidia-smi` initially reported 0 MiB used.
- All 15 setup commands before the paired runner returned zero. The driver
  linker check and fresh installations passed. PagedCore ran Python 3.11.15,
  PyTorch `2.7.1+cu126`, CUDA runtime 12.6 and Transformers 4.52.4. The separate
  vLLM environment ran Python 3.12.3, PyTorch `2.11.0+cu129`, CUDA runtime 12.9
  and Transformers 4.57.6. Both runtime probes identified the same T4 UUID.
- The vLLM required-hash, wheel-only installation and dependency check passed.
  Its installed inventory matches all 186 frozen packages exactly. PagedCore's
  dependency check also passed. These are installation/runtime-import checks;
  they are not model-serving compatibility evidence.
- The paired runner checked the PagedCore tokenizer counts for all 100 short
  and 100 long workload rows. These were local tokenization checks, not checks
  of IDs actually received by a live vLLM server.

The retained lock hashes were
`8711690fa2f25beff7ec64b787325b636931a10ababdb7367ef427429389c2d1`
for PagedCore and
`a2012bd5d59f517c2bbea04bcca9a15551dede1520238f7f8403dcf75015f966`
for vLLM. The locks remain unchanged for diagnosis.

## Failure boundary and uncertainty

`setup.json` reports failure at `paired_preflight`; its command returned one.
`report.json` has complete tokenizer counts, a newly created failed PagedCore
run entry, no launch command, and no memory or server log. In the attributable
source, the next operation is `wait_idle(handle, baseline=0)`, before the memory
sampler or server starts. The only retained exception detail is `RuntimeError`.
The stale stage label still says `workload_tokenization`.

The idle guard requires both exact memory usage at or below the initial
baseline and an empty NVML compute-process list. Its timeout raises
`RuntimeError`. However, this archive contains none of the guard's observed
memory/process readings. It cannot establish whether the rejection involved
memory accounting, a client-created CUDA context, another process, or an API
failure. Initial `nvidia-smi` output cannot substitute for readings at the
later guard. Do not relax the baseline or memory ceiling based on this archive.

The reporting defect is confirmed: the runner omitted observations at this
boundary and retained a stale stage. The underlying GPU idle condition is
still undiagnosed.

## Diagnostic preparation

The [idle diagnostic notebook](../../notebooks/comparison_idle_diagnostic_kaggle.ipynb)
uses the original Kaggle session and its installed PagedCore environment. It
verifies the retained source snapshot and source files before importing the
known preparation helper. It observes NVML memory (legacy and v2), compute
processes, independent `nvidia-smi` memory/process queries, observer PID/namespace
PIDs and PyTorch's existing CUDA-initialized flag. It compares before-import,
after-import/tokenization and after-child-exit states. It installs nothing,
starts no server and changes no threshold. It writes a checksummed diagnostic
ZIP even if the old session is unavailable. It cannot satisfy P10.1.

Future [paired preflight runs](../../notebooks/comparison_preflight_kaggle.ipynb)
now save exact idle observations and the correct before/after-idle stage before
attempting launch or accepting cleanup. The strict idle predicate, 30-second
waiting budget, utilization `0.84` and absolute 90% ceiling are unchanged.
The refreshed full notebook retains source snapshot
`820c3bd875231dcae16829e8dd9dcb601d2ea61f3f1704cf8c60519abc1f1da7`.
CPU regressions demonstrate that an extra byte or a compute process still
blocks admission while the relevant readings survive in evidence.

Use the short diagnostic in the original session and review its ZIP before
choosing a GPU-behavior fix. If that session is gone, the refreshed full
preflight notebook can collect the added observations from a new session.

## Local verification

The focused preflight suite passed 15 CPU tests, including the three idle-guard
cases and diagnostic source-integrity/failure-export cases. Final commands:

- `uv run --no-sync python -m ruff check . --output-format concise`: passed.
- `uv run --no-sync python -m ruff format --check .`: passed.
- `uv run --no-sync python -m mypy --strict src/pagedcore`: passed.
- `uv run --no-sync python -m pytest -m "not gpu" -q`: **1,068 passed**, 68 GPU
  cases deselected, in 409.21 seconds. This includes the benchmark suite.
- Both generated notebook cells compile. The refreshed full notebook's 73
  embedded files match the prepared source and checksums. Review documentation
  links and `git diff --check` passed.

This local validation is CPU-only. The returned archive supplies the limited
T4 installation/import observations described above; the diagnostic notebook
and refreshed runner have not been executed on T4. A fresh paired T4 preflight
remains required, along with the other official measurement entry gates.
