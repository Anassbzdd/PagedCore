# PagedCore operator guide

Start with the [Linux/T4 quick start](../README.md#quick-start). Run the
service on loopback. It has no authentication or tenant isolation.

## Start, inspect, and stop

- Use `nvidia-smi -L` to select the T4. Set `CUDA_VISIBLE_DEVICES` to its
  index for both the server and any environment diagnostics. Run
  `uv run --no-sync pagedcore env` to inspect the CUDA runtime, checkpoint
  revision and environment-derived settings. The server's startup JSON
  shows settings after applying its CLI flags.
- Check `GET /healthz` for HTTP liveness and `GET /readyz` for model
  readiness. Readiness requires a loaded tokenizer, model and KV pool and a
  worker that is accepting requests. HTTP 503 during startup can last while
  the checkpoint downloads or loads. If the process exits, inspect its output.
- Use `GET /metrics` to inspect request outcomes, pending depth, active
  sequences and KV blocks. Active and KV gauges reflect the last completed
  worker iteration. Match a stream's `request_id` to lifecycle logs to
  distinguish generation completion from delivery failure.
- Stop the foreground server with Ctrl+C. Check for application shutdown
  completion in the server output. The worker stops cooperatively. A
  shutdown timeout can require process termination, which does not establish
  graceful cleanup. See the [shutdown contract](SPEC.md#operational-endpoints)
  and [T4 evidence](#t4-validation).

Prompts and generated text travel through the API. Logs, metrics and
benchmark records exclude request text, generated text and token IDs. For
offline startup, populate the Hugging Face cache before setting
`HF_HUB_OFFLINE=1`. See the [README privacy notes](../README.md#privacy).

## Configuration reference

Use `uv run --no-sync pagedcore serve --help` for flags. Flags override
matching process environment variables. The TCP port is set with `--port`
and defaults to 8000.

| Setting | Operational effect |
| --- | --- |
| KV pool and workspace margin | Startup checks available GPU memory after loading the model. The pool is allocated once. The margin is free headroom required at allocation. |
| Active and pending limits | Active slots bound concurrent sequences. Pending slots bound the FIFO waiting queue. Admission also requires credits for the request's maximum cache demand. |
| Preprocessing and stream limits | Preprocessing slots cap concurrent body reading and tokenization. The in-flight handler and stream cap is the sum of preprocessing, pending and active limits. |
| Token queue and timeouts | The token queue caps buffered output per request. The write timeout bounds a stalled send. The shutdown timeout bounds cooperative worker waiting. |
| Host and log level | Keep the host on loopback. Use the log level to control lifecycle log visibility. |

The pinned model, context, output bounds, page size and body size are fixed.
See the [complete defaults and environment variables](CONSTANTS.md#configuration-loading).

## Diagnose request and stream failures

| HTTP status or stream outcome | Codes and first checks |
| --- | --- |
| 400 | `invalid_request`. Check JSON, content type and the allowed fields. |
| 413 | `request_body_too_large` or `context_limit_exceeded`. Check the body size or shorten the tokenized prompt plus requested output. |
| 422 | `kv_capacity_exceeded`. This request cannot fit even in an idle pool. Reduce its maximum token demand. |
| 429 | `pending_queue_full`, `preprocessing_capacity_exceeded` or `stream_capacity_exceeded`. Use the code to identify the exhausted limit and reduce concurrency at the client. |
| 503 | `model_unavailable`. Check readiness and server logs. A tokenizer failure can also return this code. |
| Stream ends early | `slow_consumer` means the mailbox filled or a send timed out. Read continuously. `worker_failure` can come from the model or output rendering. Check logs and readiness. `server_shutdown` indicates shutdown. `client_disconnected` is an internal cancellation reason. |

Before streaming, errors are JSON with an `error.code`. Once SSE starts, a
failure may produce an `error` event if the connection still allows delivery.
Treat an early close without `done` as incomplete. See the
[HTTP contract](SPEC.md#http-contract).

## T4 validation

Use a clean Linux checkout and a T4 at GPU index 0 for
`bash scripts/validate_t4.sh`. It collects source and environment details,
CPU and GPU reports, and reference evidence. For individual paging, generation
or workspace checks, follow the [focused replay procedures](../results/README.md).
Service soak and fault validation has a
[dedicated T4 procedure](VALIDATION_PLAN.md#t4-service-soak-and-fault-run).

The [retained direct-install smoke](../results/validation/2026-12-16-p95-direct-t4/deployment-smoke.json)
records one streamed token and graceful shutdown at revision `29d9ff8`.
The [December 21 T4 review](validation/2026-12-21-p8-6-maximum-output-t4.md) records the passing
maximum-output workspace workload. The long-running service soak and the CUDA
container smoke remain open. Check [current evidence](STATUS.md) before
carrying a performance or memory claim across revisions or configurations.

## Planned benchmark records

The Phase 10 runner and exact serialized schema are pending. The
[frozen protocol requirements](VALIDATION_PLAN.md#benchmark-protocol) define
what each run must retain.

| Record | Required information |
| --- | --- |
| Run metadata | Source and lock identities, device and software versions, actual commands, resolved settings, workload and schedule hashes, seeds, run order and deadline policy. |
| Each attempted request | Scheduled arrival, actual dispatch, first and last observed output, gaps between observed output events, terminal or deadline time, verified token counts, and outcome or failure reason. Preserve partial counts. |
| GPU memory samples | Absolute device-used memory, sample timestamps and gaps, phase labels, idle baseline and device total. The target sampling interval is 50 ms. |
| Summary | Attempted, completed, rejected and failed counts, explicit timeout and cancellation counts, latency percentiles with observation counts, throughput with interval and drain details, and sampled memory peaks. Report p99 as null with `insufficient_sample` below 1,000 relevant observations. |

Use the same external client's monotonic clock for both backends. Client time
to first token is measured to the first nonempty output delta. Keep these
observations distinct from internal model-token timing. See the
[timing and accounting rules](VALIDATION_PLAN.md#client-timing-and-accounting).
