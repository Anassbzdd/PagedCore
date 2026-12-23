# PagedCore

PagedCore is a small LLM inference engine for learning how paged KV caching,
continuous batching, and streaming fit together. Its decoder stores the
attention state of earlier tokens in a shared GPU memory pool. As requests
arrive and finish, one worker assigns and reuses blocks from that pool and
batches the next generation step across active requests.

The v0.1.0 target is one NVIDIA T4, one model worker, a pinned TinyLlama 1.1B
checkpoint, FP16 model weights and KV cache, greedy generation, and a
2,048-token context. The FastAPI service streams over HTTP to local clients.
A clean Linux/T4 installation passed a one-token service smoke. See the
[validation results](#validation-results) and [current status](docs/STATUS.md).

## Quick start

Use x86-64 Linux (glibc 2.28 or newer), a CUDA 12.6-compatible NVIDIA driver,
Git, `uv`, and `curl`. The repository pins Python 3.11.15 and the package
versions. The first install and model download need network access.

```bash
git clone https://github.com/Anassbzdd/PagedCore.git
cd PagedCore
nvidia-smi -L
uv sync --frozen --extra cuda --no-default-groups --no-editable
CUDA_VISIBLE_DEVICES=0 uv run --no-sync pagedcore serve
```

Replace `0` with the T4 index from `nvidia-smi -L` if needed. The server binds
to `localhost:8000` and prints its resolved settings before startup. It loads
the weights and tokenizer from the pinned Hugging Face Hub revision and uses
the local Hugging Face cache. Press Ctrl+C in the server terminal to stop it.

### API example

In a second terminal, wait for `/readyz` to return HTTP 200 before generating.

```bash
curl --fail http://localhost:8000/readyz
curl --fail-with-body --no-buffer http://localhost:8000/v1/generate \
  --header 'Content-Type: application/json' \
  --data '{"prompt":"Hello","max_new_tokens":1,"ignore_eos":true}'
```

This smoke request ignores end-of-sequence (EOS) so a successful response
contains one `token` event followed by `done` with `finish_reason: "length"`.
The default is `ignore_eos: false`. To reconstruct text, concatenate
`text_delta` from each token event and the final done event. A delta can be empty
while the tokenizer buffers text. Send a raw prompt string, and keep the
tokenized prompt plus requested output within 2,048 tokens. Each request can
ask for 1–256 output tokens. See the [HTTP and SSE contract](docs/SPEC.md#http-contract).

`GET /healthz` checks whether the HTTP process responds, `GET /readyz` checks
whether the worker can accept requests, and `GET /metrics` returns aggregate
JSON counters, latency summaries, and cache usage.

### Run in Docker on a T4

Use an x86-64 Linux host with a CUDA 12.6-compatible NVIDIA driver, Docker
Engine 28 or later, and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
configured for Docker. Use `nvidia-smi -L` to find the T4 index and replace
`0` below if needed. The image gets its CUDA libraries from the locked PyTorch
wheels and the toolkit exposes the selected GPU and host driver.

```bash
docker build --platform linux/amd64 -t pagedcore:local .
docker volume create pagedcore-hf
docker run --rm --name pagedcore --stop-timeout 20 \
  --gpus device=0 \
  --publish 127.0.0.1:8000:8000 \
  --mount type=volume,source=pagedcore-hf,target=/var/cache/huggingface \
  pagedcore:local
```

The container binds to all interfaces inside its network namespace so Docker
can forward the port. The publish address keeps it on host loopback. Direct
`pagedcore serve` still defaults to localhost. To use a different host port,
change the middle port in the publish mapping and keep container port `8000`
for the readiness probe.

The volume persists the Hugging Face cache across container runs. A cold cache
needs Hub access. A populated cache can be used with `--env HF_HUB_OFFLINE=1`.
If you bind-mount a host directory at `/var/cache/huggingface` instead, give
container UID/GID `10001:10001` write access to it.

Docker probes `/readyz`. On startup, downloading or loading the checkpoint can
delay a healthy status. Use `docker logs pagedcore` to check startup progress,
`curl --fail http://127.0.0.1:8000/readyz` to confirm readiness, and
`docker stop pagedcore` to stop the server.

Docker is optional and still needs a T4 smoke. To run the combined direct-install
and container smoke, use a clean Linux/T4 checkout with a working Docker daemon.

```bash
uv run --no-project --python 3.11.15 python scripts/smoke_deployment.py
```

The runner installs the locked CUDA environment in a temporary directory,
builds the Docker image, and uses a fresh
model cache for each path. It checks readiness, health, metrics, one streamed
token and clean shutdown. The JSON report and service logs go under
`results/local/deployment-*/`.

## Architecture

```mermaid
flowchart LR
    Client -->|POST prompt| API[FastAPI validation and tokenization]
    API --> Queue[Bounded FIFO queue]
    Queue --> Worker[Single model worker]
    Worker <-->|Block tables| Pool[(GPU KV block pool)]
    Worker --> Mailbox[Per-request token mailbox]
    Worker -->|Terminal outcome| Stream[SSE response]
    Mailbox --> Stream
    Stream -->|Token and completion events| Client
```

The worker cleans up finished and cancelled requests, then takes the first
queued request if an active slot and enough cache capacity are available.
It processes the whole prompt once (**prefill**) and then generates one step for
the active batch (**decode**). Each request's block table maps its logical
token blocks to physical blocks in the pool. For example, the first 32 cached
tokens can occupy physical blocks 7 and 2 in that order. Decode reads those
blocks through the table without gathering the whole history into one tensor.
Only the worker changes cache ownership. See the [technical design](docs/DESIGN.md#scheduler-iteration).

## Configuration

```bash
uv run --no-sync pagedcore serve --help
uv run --no-sync pagedcore env
```

Server flags override matching `PAGEDCORE_*` environment variables. The
`--port` flag defaults to `8000`. Set environment variables in the process
environment. PagedCore does not load a `.env` file.

| Setting | Server flag | Default |
| --- | --- | --- |
| Bind address | `--host` | `localhost` |
| KV pool size | `--kv-pool-mib` | 8,192 MiB |
| Free GPU memory required in addition to the pool at allocation | `--workspace-margin-mib` | 1,536 MiB |
| Pending requests | `--max-pending-requests` | 64 |
| Active sequences | `--max-active-sequences` | 32 |
| Concurrent preprocessing requests | `--max-preprocessing-requests` | 4 |
| Per-request token queue size | `--token-queue-size` | 32 |
| Stream write and cooperative shutdown timeouts | `--stream-write-timeout-seconds`, `--shutdown-timeout-seconds` | 10 s each |

The checkpoint, context and output limits, block size, and request body limit
are fixed. See the [full settings and defaults](docs/CONSTANTS.md#configuration-loading).

## Testing

For CPU development, use a separate checkout or switch environments. The
`cpu` and `cuda` extras are mutually exclusive.

```bash
uv sync --frozen --extra cpu --extra dev
uv lock --check
uv run --no-sync python -m ruff format --check .
uv run --no-sync python -m ruff check .
uv run --no-sync python -m mypy --strict src/pagedcore
uv run --no-sync python -m pytest -m "not gpu and not benchmark" -ra
uv run --no-sync python -m pytest -m "benchmark and not gpu" -ra
```

CPU tests exercise allocator, scheduler and HTTP behavior with CPU fixtures.
The benchmark suite also starts a loopback HTTP subprocess and checks raw
records and summaries with simulated GPU memory samples.
From a clean Linux checkout with a T4 at GPU index `0`, run
`bash scripts/validate_t4.sh` to collect CPU and GPU test reports, source and
device details, and reference checks. For focused paged
attention and decode accuracy, replay the [reviewed notebook](notebooks/paged_decode_v3_fixture_fix.ipynb)
or build a fresh notebook from your revision. See the
[T4 replay and evidence instructions](results/README.md#retaining-a-new-run)
and [contributor checks](CONTRIBUTING.md#selecting-test-suites).

## Benchmark reproduction

The runner captures one repetition from a saved [run configuration and
arrival schedule](docs/VALIDATION_PLAN.md#one-command-repetition).

```bash
uv run --no-sync python -m benchmarks.run --config results/local/run.json --output results/local/run-1
```

The [protocol](docs/VALIDATION_PLAN.md#benchmark-protocol) pairs PagedCore and
vLLM on the same idle T4 using the pinned TinyLlama weights and tokenizer, FP16,
greedy decoding, and identical prompts and arrival schedules. The runner
writes raw request outcomes, sampled device memory, and JSON and Markdown
summaries.

The [official paired Kaggle preflight notebook](notebooks/comparison_preflight_kaggle.ipynb)
bundles exact source and [frozen environments](benchmarks/environments/README.md).
Enable Internet and a T4 in a fresh session, run the code cell, and retain its
final ZIP. The candidate vLLM wheel uses `0.84`; both backends must remain below
the same absolute 90% sampled memory ceiling. A fresh paired result is pending.

**Official benchmark pending.** The [readiness audit](docs/validation/2026-12-20-benchmark-readiness.md)
tracks the open service, memory, and comparison checks.

## Validation results

| Evidence | What the recorded run establishes |
| --- | --- |
| [December 21 maximum-output workspace on T4](docs/validation/2026-12-21-p8-6-maximum-output-t4.md) | P8.6 passed. At 32 active sequences, all 255 decode steps completed within the reserved-memory margin, with zero allocator retries or OOMs and complete KV cleanup. |
| [December 20 CPU audit](docs/validation/2026-12-20-benchmark-readiness.md#local-verification) | 1,052 non-GPU tests passed, including a request through FastAPI, owned paged prefill and decode with synthetic weights, SSE, and KV cleanup. The suite also covers the startup memory retry and the benchmark runner through a scripted HTTP subprocess. |
| [December 19 diagnostic T4 benchmark](results/validation/pagedcore-p10-8-20261219T140752398687Z.zip) | PagedCore and the vLLM 0.21.0 wheel at `0.84` each completed 8/8 short requests with 32 output tokens per request. Sampled device peaks were 11,097 and 13,701 MiB respectively. Both summaries reproduce from the raw records. This pilot validates harness behavior at one low offered rate. |
| [December 16 direct install on T4](results/validation/2026-12-16-p95-direct-t4/deployment-smoke.json) and [service log](results/validation/2026-12-16-p95-direct-t4/direct.log) | At `29d9ff8`, a clean Linux install with a cold model cache passed readiness, health, metrics, one streamed token and graceful shutdown using one visible T4. |
| [November 16 paging accuracy on T4](docs/validation/2026-11-16-v3-complete-t4-review.md) | Ten GPU tests passed. All 45 cached-decode comparisons met the recorded v3 bounds, with matching greedy choices on shared token histories. |
| [November 22 generation on T4](docs/validation/2026-11-22-paged-generation-t4-review.md) | All six token sequences and stop reasons matched the contiguous reference. Eight logit comparisons exceeded the notebook's bound. |
| [November 22 workspace and page reuse on T4](docs/validation/2026-11-22-paged-workspace-t4-review.md) | The workspace and reuse workloads passed for the tested pool, active limit, and memory margin. |

See the [evidence index](results/README.md) for raw artifacts and replay
instructions and the [numerical policy](docs/NUMERICAL_POLICY.md) for the
independent attention and contiguous decode checks.

## Privacy

Prompt text enters through the request body. Generated text and token IDs are
returned to the client in the stream. PagedCore keeps prompt and generated text
and token IDs out of lifecycle logs, metrics, and benchmark records. Lifecycle
logs include request IDs, counts, timings, and outcome codes. A cold model cache
contacts Hugging Face to download assets. After populating the cache, set
`HF_HUB_OFFLINE=1` to prevent Hub requests. The HTTP server is intended for use
on loopback and has no authentication or tenant isolation.

## Troubleshooting

| Symptom | First check |
| --- | --- |
| Startup fails or `/readyz` returns 503 | Check the server output and run `uv run --no-sync pagedcore env`. Confirm the CUDA environment is installed, the selected T4 is visible, and model initialization has completed. |
| Checkpoint files are missing | Allow Hub access on the first run. With `HF_HOME` or offline mode, check that the service user can access the populated cache for the pinned revision. |
| Startup reports insufficient GPU memory | Check `nvidia-smi` for other GPU processes. Startup needs room for the model, KV pool, and workspace margin. |
| Generation returns HTTP 413 or 422 | Inspect the error code. Shorten the prompt or requested output for a context or KV-capacity error. For a body-size error, keep the JSON request within 256 KiB. |
| Generation returns HTTP 429 or the stream ends early | Check the error code and `/metrics` for capacity pressure. A stalled client can be cancelled as `slow_consumer`. Read the stream continuously and check lifecycle logs for the outcome. |

See the [stable error codes](docs/CONSTANTS.md#stable-error-codes).

## Limitations

- The runtime serves one pinned model on one T4, with greedy generation and a
  local HTTP API. Sampling, quantization, multi-GPU serving, and vLLM API
  compatibility are outside the MVP.
- Strict arrival order means a large request at the front can hold up smaller
  requests. Processing a whole prompt before the next decode step can delay
  tokens for requests already streaming.
- Long-running T4 service soak and restart behavior and the CUDA container
  smoke still have open validation work. Held-out model quality,
  comparative performance, and release acceptance are pending. See the
  [current evidence and open work](docs/STATUS.md).

## Project documents

- [Operator guide](docs/OPERATOR.md)
- [Developer guide](docs/DEVELOPER.md)

- [Implementation and evidence status](docs/STATUS.md)
- [MVP specification](docs/SPEC.md)
- [Technical design](docs/DESIGN.md)
- [Validation plan](docs/VALIDATION_PLAN.md)
- [Numerical acceptance policy](docs/NUMERICAL_POLICY.md)
- [Resolved implementation constants](docs/CONSTANTS.md)
- [MVP acceptance traceability](docs/TRACEABILITY.md)

## Repository layout

```text
src/pagedcore/       importable runtime package
tests/                CPU, HTTP service, and T4 correctness checks
scripts/              developer and validation utilities
results/              retained validation evidence
```

Commit only reviewed, reproducible evidence under `results/`. Generated local benchmark output belongs under `results/local/` and is ignored by Git; see [results/README.md](results/README.md) for the policy.

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md) before proposing a change. Contributions must preserve the documented MVP boundaries and include evidence appropriate to the current implementation gate.

## License

PagedCore is available under the [MIT License](LICENSE).
