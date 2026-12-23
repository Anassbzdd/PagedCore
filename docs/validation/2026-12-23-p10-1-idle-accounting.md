# P10.1 Kaggle idle accounting diagnostic

December 23, 2026. Reviewed the returned
[pagedcore-idle-diagnostic-npevf186.zip](../../results/validation/pagedcore-idle-diagnostic-npevf186.zip).
SHA-256 is `bfef79c4bc52255b9c5b7d49cd94ad077f732422a35e70e180e36ee67375fa50`.
All ten evidence checksums matched. All three probe commands returned zero.
The diagnostic identifies the original retained source snapshot
`df3cbc6c0ef2dd1d455c6d3279c534e5c04041d5667327e37c4d52abb6324b99`.
The archive was treated as evidence.

## Finding

On T4 `GPU-e6263fee-4bf6-934f-262f-084d9087ebe5`, every sampled observation
showed 470,089,728 bytes (448 MiB) of legacy NVML used memory. NVML v2
reported zero used bytes and 448 MiB reserved. Independent `nvidia-smi`
reported 0 of 15,360 MiB used. Both process queries were empty. The
observations remained stable before imports, after PyTorch, Transformers,
PagedCore service and preflight imports, after workload tokenization and after
the child exited. PyTorch's CUDA-initialized flag was false after imports.

The original runner compared legacy used bytes with the initial
`nvidia-smi` baseline. Those readings disagree even on this idle device,
which reproduces the rejection condition. The original attempt did not
retain its guard readings, so its exact observations cannot be recovered.
The diagnostic supplies a consistent explanation without establishing
model-serving compatibility.

## Correction and limits

The idle guard now compares NVML v2 used bytes against the initial
`nvidia-smi` baseline and still requires no compute processes. It retains
reserved bytes and fails closed on query errors. The absolute 90% ceiling
continues to use legacy NVML readings, including driver reservations. Its
baseline-subtracted value is informational only. The vLLM utilization remains
`0.84` and dependency locks are unchanged.

CPU regression tests cover the reserved-memory case, real used memory,
compute processes, unavailable v2 and conservative ceiling accounting.
The [paired notebook](../../notebooks/comparison_preflight_kaggle.ipynb)
must run on a fresh Kaggle T4 session to establish live server behavior.
P10.1 remains open until the paired result is reviewed. The diagnostic
started no server and supplies no performance or serving pass.

## Local verification

- Ruff check and format check passed.
- Strict mypy passed for `src/pagedcore`.
- `uv run --no-sync python -m pytest -m "not gpu" -q` passed
  1,070 tests, with 68 GPU cases deselected.
- The regenerated notebook compiled and its 73 embedded source files matched
  the local tree. Snapshot SHA-256 is
  `486c3f3027b748d3b22bdc302586ceada245e2e864884e3adfbed152e3c1c314`.
- `git diff --check` passed.

The corrected runner has received CPU validation only. The diagnostic
archive contains T4 observations from the original environment.
