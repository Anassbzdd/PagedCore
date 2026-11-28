# Batched workspace and CUDA page reuse on T4

November 22, 2026. **P5.7 passed for the tested configuration.** The real
8,192 MiB configured KV pool, 1,536 MiB workspace margin and 32 active slots
passed all four memory workloads on one Tesla T4.

| Workload | Peak increase in live PyTorch allocations | Peak increase in PyTorch reserved memory |
|---|---:|---:|
| Decode 32 requests at 2,032 cached tokens | 4.04 MiB | 2 MiB |
| Decode 32 requests at 2,047 cached tokens | 4.04 MiB | 0 MiB |
| First 2,047-token prefill with 31 resident requests | 1,096.00 MiB | 1,106 MiB |
| Second 2,047-token prefill with 31 resident requests | 1,096.00 MiB | 0 MiB |

The table uses each workload's own starting sample. Relative to the
post-pool baseline, peak PyTorch reserved memory grew by **1,184 MiB**,
leaving **352 MiB** within the configured margin. The absolute PyTorch
reserved peak was 11,634 MiB. The lowest device-free sample across the
workload boundaries was 3,120.81 MiB. Device-free samples can miss short peaks
and PyTorch peaks cover its own allocator. There were zero allocation retries
and zero OOMs. The page-boundary decode acquired 32 new pages, and the
2,047-token decode advanced all 32 histories to 2,048 slots. Both prefill
repetitions kept 31 histories resident. Pool storage stayed stable, and all
23,831 physical blocks were free with zero credits or active slots at cleanup.

The reuse probe confirmed that the old read was still pending after the new
write was queued for the same physical page. The old and new page contents
and both decode logits matched their separate baselines exactly. Release from
another stream was rejected. The isolated injected fault exited with the
expected code 42 while the old request still owned the page. It stopped before
release and before admitting a replacement. Serving worker fault handling,
shutdown and service memory under load remain separate gates.

The [returned ZIP](../../results/validation/2026-11-22/pagedcore-workspace-qt3ndsf_.zip)
has SHA-256 `e538c260be11cd87e199d78e2a893c56de61967e5fc0edd41a8ff4db1c451478`.
The review verified all 21 evidence hashes and 128 source hashes, unchanged
source-after hashes and a source snapshot matching the checkout before this
review. The snapshot records base `d9217b301a18b8f12fe097604df67b69f222f6da`.
The run used one visible Tesla T4 and Torch `2.7.1+cu126`. Setup, owned
checkpoint smoke, Ruff lint and formatting, and strict runtime mypy passed.
The review recalculated the memory increments, capacity arithmetic and allocator
counter deltas from the saved samples and checked both ordering reports.

This closes Phase 5 with the documented P5.6 score differences retained.
Phase 6 starts with request records and bounded queues. Repeat the affected
memory validation if the pool, margin or active limit changes.
