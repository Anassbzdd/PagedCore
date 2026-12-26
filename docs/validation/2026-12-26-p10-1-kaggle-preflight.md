# Official paired Kaggle preflight

Reviewed December 26, 2026. **P10.1 passed** on one Tesla T4 selected
from the Kaggle host, with driver 580.178.04. Both runtimes reported the
same GPU UUID. The [evidence archive](../../results/validation/pagedcore-comparison-wt4yun8i.zip)
contains 43 verified archive checksums and 73 verified source-file hashes.
The tested source snapshot is
`e28269e9826c9325a7485fd005ceeccd381697ed737cdb07294c37993ff1998a`.

Fresh frozen installs passed. vLLM 0.21.0 used utilization `0.84` and
FLASHINFER. All six prompt/EOS fixture checks and the 200 workload
prompt-ID checks passed. Both backends completed 20 warmups and the
32- and 128-output-token streaming probes with the expected output counts.
PagedCore drained with zero occupied or reserved blocks, live cached token
slots, pending requests and active sequences. Both servers shut down without
a forced kill and the selected GPU returned to zero NVML v2 used bytes
with no compute processes.

| Backend | Absolute sampled peak | Samples | Maximum gap |
|---|---:|---:|---:|
| PagedCore | 11,149.19 MiB (72.59%) | 12,398 | 162.56 ms |
| vLLM | 13,697.19 MiB (89.17%) | 6,005 | 105.38 ms |

There were zero missing reads. The 13,824 MiB ceiling includes driver
reservations. vLLM had 126.81 MiB of sampled headroom. The 50 ms sampling
can miss shorter peaks. Each measured run must enforce the same ceiling.
The offered-load benchmark and live T4 validation of the reproduction
command remain open. The [separate P10.9 attempt](2026-12-26-p10-9-startup-sampling-gap.md)
stopped during its own preflight before the benchmark command started.
