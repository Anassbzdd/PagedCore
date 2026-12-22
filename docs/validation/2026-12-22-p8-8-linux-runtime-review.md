# P8.8 Linux runtime dependency review

December 22, 2026. Review of the [December 20 frozen Linux/CUDA scan](../../results/validation/2026-12-20-linux-cuda-dependency-scan.json), the current lock, and the model loading paths. This review does not establish container image or GPU driver security.

## Findings

| Dependency | Assessment and action |
| --- | --- |
| certifi | The bundled certificate advisory affects HTTPS trust. Updated the lock from 2026.7.22 to 2026.11.20. |
| filelock | Updated 4.0.6 to 4.7.0. Hub cache locking is relevant to model downloads. Several reported issues require shared writable paths or Windows; use a private, service-owned cache. |
| setuptools | The reported legacy wheel path escape is Windows-specific. The Linux runtime installs the project with uv. Updated the lock from 84.0.0 to 84.2.1. |
| transformers | The pinned 4.52.4 has advisories covering other model converters, tokenizers, training and custom generation. The service uses the pinned Llama tokenizer and owned decoder. [PYSEC-2026-2289](https://osv.dev/vulnerability/PYSEC-2026-2289) concerns malicious configurations passed to AutoModelForCausalLM, which optional diagnostics use. Only load the pinned trusted snapshot. The reported fix requires a major upgrade. Review and validate that upgrade before accepting arbitrary model inputs. |
| torch | The CUDA wheel was not audited by PyPI. The upstream 2.7.1 check is a proxy. [GHSA-63cw-57p8-fm3p](https://github.com/pytorch/pytorch/security/advisories/GHSA-63cw-57p8-fm3p) affects weights-only loading before 2.10.0. Serving reads safetensors. The optional oracle loads local reference files with torch.load, which must be trusted. Do not accept reference files from external users. A Torch upgrade requires a separate numerical and T4 validation run. |

The service is local and unauthenticated. The container binds to all interfaces inside its namespace; publish its port to loopback only. A pinned image digest does not establish that OS packages are free of vulnerabilities. Image scanning remains optional and has not been performed in this review.

The pinned Hub revision and safetensors weight loading are documented in the [specification](../SPEC.md) and [design](../DESIGN.md). A cold cache needs network access to Hugging Face. Use a private cache and set `HF_HUB_OFFLINE=1` after populating it when offline operation is required. See the [README](../../README.md) for setup and privacy details.

## Updated scan

The [pip-audit report](../../results/validation/2026-12-22-linux-cuda-pip-audit.json) covers the frozen CUDA runtime requirements selected with Linux x86-64 and Python 3.11 markers. Lock SHA-256 is `8711690fa2f25beff7ec64b787325b636931a10ababdb7367ef427429389c2d1`. The Windows host ran pip-audit 2.10.1 against the exported versions without installing CUDA wheels. The scan reported 25 entries in Transformers, including duplicate advisory IDs, and skipped the CUDA Torch wheel. See the earlier upstream Torch proxy scan for additional findings.

On Windows, `uv lock --check`, Ruff and strict mypy passed. After syncing the CPU and dev extras, `python -m pytest -m "not gpu and not slow and not benchmark" -q` passed 1,020 tests with 100 deselected. The initial standalone pytest invocation failed during collection because the repository root was missing from the import path.

## Remediation and scope

The optional oracle now saves and reads tensors using safetensors with JSON
metadata. It rejects legacy pickle-based reference files. Regenerate old
references with the oracle when needed. This removes the oracle's use of
`torch.load`.

The optional Hugging Face model checks verify the pinned config SHA-256 before
loading it, require safetensors, and disable remote code. The serving tokenizer
also disables remote code. The pinned config hash was checked against the
specified Hub revision.

The remaining Transformers findings cover model converters, other tokenizers,
training, custom generation and loading arbitrary model configurations. The
local service uses the pinned Llama tokenizer and owned decoder. It exposes no
model-loading endpoint. The optional diagnostics load the pinned configuration.
The PyTorch unpickling advisory requires a malicious pickle checkpoint, which
these runtime paths no longer load. Other upstream Torch findings cover
operations or formats outside the serving path. The upstream audit remains a
proxy for the CUDA wheel.

For the local MVP, the remaining advisories are recorded as residual risk.
Keep the model cache private and the API on loopback. Revisit this assessment
when changing the model, exposing the service publicly, or accepting external
artifacts. No image scan is implied.

## Gate decision

P8.8 passes for the local pinned TinyLlama MVP under the conditions above.
This is an applicability review with documented residual risk. It does not
certify the dependencies for arbitrary models or public hosting. The final
Ruff and strict mypy checks passed, and 1,021 CPU tests passed with 100
deselected. Focused oracle, verification and service lifecycle tests passed.
The new oracle file format requires regenerating old reference artifacts.
