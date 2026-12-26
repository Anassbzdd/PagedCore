# Runner validation attempt stopped during paired preflight

Reviewed December 26, 2026. The [returned archive](../../results/validation/pagedcore-runner-validation-c3nri_sc.zip)
verified against all 37 archive checksums and 73 source-file hashes.
The notebook reported snapshot
`6ced84b3d5ab5383e435ae7f75355ee77f3230fa2b55e15e0ecfd82127f29326`.

Both environments installed. PagedCore completed 20 warmups and both
streaming probes, then returned the selected Tesla T4 to its idle baseline.
The memory trace contains one 10.870-second gap during PagedCore startup.
The next-largest gap was 0.174 seconds. The permitted gap is 0.250 seconds.
Peak observed usage was 11,149.19 MiB against a 13,824 MiB ceiling.
The archive does not establish what delayed sampling or the actual peak
inside the gap.

The preflight rejected the incomplete memory coverage before vLLM launched.
The benchmark reproduction command did not execute. P10.9 remains open.
The earlier P10.1 pass applies to its separately retained run.
