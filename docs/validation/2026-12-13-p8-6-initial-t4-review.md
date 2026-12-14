# P8.6 initial maximum-output T4 run

December 13, 2026. **P8.6 remains open.** The captured run used one visible
Tesla T4, Torch `2.7.1+cu126`, CUDA 12.6 and Python 3.11.15. The evidence ZIP is
[retained here](../../results/validation/2026-12-13/pagedcore-workspace-khyui58u.zip)
with SHA-256
`cc5ac3c6d90088387dcbb806b9fa7ec9d27746d4567fb6f94e93e2e59d6b15a7f`.
Its checksums validate, and its embedded source snapshot matches the notebook
run hash `75afacf0e6ac632412b190786e36512f4de62e1bb2b263a20fada509fe8dd827`
at base revision `46ee6b28a9acdaa2d2b5c77760090bf2aa4341e0`.

The existing workspace, reuse and injected unsafe-boundary checks passed. The
workspace case recorded 32-request decode at cached lengths 2,032 and 2,047,
and 2,047-token prefill with 31 resident histories. Its largest reserved-memory
increase over the pool baseline was 1,184 MiB, within the configured 1,536 MiB
margin, with 3,120.81 MiB as the lowest synchronized device-free sample. It
recorded zero allocator retries and OOMs and zero ownership after cleanup.

The new request case correctly reserved for 32 requests with a 1,792-token
prompt, 256-token output and 2,047 cached positions at the output limit. Its
final prefill, while 31 histories were resident, passed: peak allocated and
reserved increases were 847.53 MiB and 866 MiB, with 3,366.81 MiB free at the
lowest synchronized sample. Decode did not execute. The harness supplied the
single prefill-selected token as shape `[1, 1]` to the 32-row decoder, which
requires `[32, 1]`; the resulting `ValueError` is a harness shape failure, not
an OOM or an unsafe-memory observation. The decode allocator counters and
post-cleanup ownership were therefore not measured for this case.

The harness now expands that selected token across the identical-prompt batch
and has a CPU regression test for `[32, 1]` `int64` input shape. Rerun the
updated notebook to measure the complete 255-step decode and cleanup. Do not
change the KV pool or workspace margin based on this incomplete run.
