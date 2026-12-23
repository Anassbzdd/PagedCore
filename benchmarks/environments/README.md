# Frozen comparison environments

The official Kaggle candidate is vLLM 0.21.0 at utilization `0.84`, with an
independent absolute sampled memory ceiling of 90% of the selected T4. See
[the protocol](../../docs/VALIDATION_PLAN.md#comparison-preflight).

- PagedCore: repository `uv.lock`, Python 3.11.15, PyTorch `2.7.1+cu126`.
- vLLM: [vllm-cu129.in](vllm-cu129.in) preserves all 186 packages from the
  December 19 diagnostic pilot. [vllm-cu129.txt](vllm-cu129.txt) resolves their
  dependency closure with distribution hashes for Python 3.12.3, Linux x86-64,
  glibc 2.39 and CUDA 12.9. This environment is separate from PagedCore.
- Bootstrap: [uv-bootstrap.txt](uv-bootstrap.txt) pins uv 0.11.27 and its hashes.
  The notebook installs it in a private directory rather than changing Kaggle's
  Python environment. System drivers and compilers are recorded separately.

The vLLM inventory came from `vllm-packages.txt` inside
[the retained pilot](../../results/validation/pagedcore-p10-8-20261219T140752398687Z.zip).
The direct wheel URL now includes the SHA-256 from the retained preflight.
All other package versions remain exact. Resolution and an installation dry run passed locally. The
[returned T4 attempt](../../docs/validation/2026-12-23-p10-1-kaggle-idle-failure.md)
then verified fresh installation, dependency checks and exact vLLM inventory.
Its idle guard failed before server launch, so model-serving compatibility
remains unverified.

Regenerate deliberately with uv 0.11.27:

```bash
uv pip compile benchmarks/environments/vllm-cu129.in \
  --python-version 3.12.3 --python-platform x86_64-manylinux_2_39 \
  --torch-backend cu129 --generate-hashes --only-binary :all: \
  --no-annotate --emit-index-url \
  --output-file benchmarks/environments/vllm-cu129.txt
```

The official notebook never runs the resolver. It installs into a fresh venv:

```bash
uv venv --python 3.12.3 "$VLLM_ENV"
uv pip sync --python "$VLLM_ENV/bin/python" --require-hashes \
  --only-binary :all: --torch-backend cu129 benchmarks/environments/vllm-cu129.txt
uv pip check --python "$VLLM_ENV/bin/python"
```

The explicit PyTorch index selector is required with both compile and sync.
The notebook checks the installed package inventory exactly, saves both locks'
hashes, and refuses dependency drift. A failed install remains a failed
preflight; do not remove hashes, allow source builds or resolve newer packages
to make a run continue.

Build [the standalone notebook](../../notebooks/comparison_preflight_kaggle.ipynb)
from the current tree with:

```bash
uv run --no-sync python -m scripts.build_comparison_notebook
```

Enable Internet and T4 in a fresh Kaggle session, import the notebook, and run
its code cell once. Return the final ZIP on success or failure. It contains
the exact source snapshot (including both environment locks), source identity,
setup and paired pass/fail reports, complete settings, command/package inventories,
server logs, per-request outcomes and phase-labeled memory samples, plus checksums.
The embedded source identity reports modifications relative to the base commit;
the snapshot SHA-256 identifies the actual tested source.

The preflight checks compatibility, all 200 workload prompt-ID mappings and
finite streamed cases. A pass does not establish model quality, the final load
matrix, release-candidate correctness, or a performance comparison. P10.1 stays
open until the returned T4 evidence has been inspected.
