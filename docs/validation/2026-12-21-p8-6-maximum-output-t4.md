# P8.6 maximum-output workspace on Kaggle T4

December 21, 2026. **P8.6 passed.** The [raw Kaggle ZIP](../../results/validation/2026-12-21/pagedcore-maximum-output-tgpvy9ec.zip)
records one visible Tesla T4, PyTorch `2.7.1+cu126`, CUDA 12.6, and the pinned
TinyLlama checkpoint. The bundled source snapshot is based on
`c42b3dcb91f6fe4962590e1bf868f5ed694c2ed3`. The archive includes the command,
target and dependency records, the complete log, and the structured report.

The workload used the 8,192 MiB configured KV pool and 32 active slots. It
prefilled a 1,792-token prompt with 31 resident histories, then completed
255 batched decode steps, reaching 256 output tokens including the first
token selected at prefill. The last dispatch was logged at 13,334.4 seconds.
The synchronized report records both phases as passing, and the command
exited with code 0.

| Check | Result |
| --- | --- |
| Largest reserved increase from the post-pool baseline | 938 MiB of the 1,536 MiB workspace margin |
| Prefill peak allocated / reserved increase | 847.53 MiB / 866 MiB |
| Decode peak allocated / reserved increase | 6.09 MiB / 0 MiB |
| Lowest synchronized device free memory sampled | 3,366.81 MiB |
| Allocator retry / OOM deltas | 0 / 0 |
| KV pool and cleanup | Stable pool storage. All 23,831 blocks free, with zero owned blocks, reserved credits, active slots, and live cached token slots |

The separate 32-way workspace control, including the longer 2,047-token
prefill, passed in the [December 13 T4 run](2026-12-13-p8-6-initial-t4-review.md).
The December 21 evidence covers the recorded maximum-output workspace workload.
P8.7 still requires the full T4 service soak, fault, and restart evidence.

All 11 archived evidence checksums and the embedded source snapshot hash
matched. Every file listed in the post-run source manifest matched its
counterpart in the source snapshot.

Archive SHA-256: `49d38406c9f33286713b76e473c7abedb19ddb4f20b832b0b3ea13d63a03e6a2`.
