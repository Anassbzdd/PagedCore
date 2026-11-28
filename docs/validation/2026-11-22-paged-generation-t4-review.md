# Free-running paged generation on T4

November 22, 2026. **All six requests matched the contiguous FP32-attention
reference's selected tokens, emitted tokens and stop reasons.** The original
notebook verdict was failed under its combined behavior and score checks.
Two requests exceeded the v3 logit limit even though both decoders chose the
same tokens at those positions.

| Case | Emitted tokens | Stop | First score failure (1-based) | Max error / allowed error |
|---|---:|---|---:|---:|
| Single, 15-token prompt | 4 | Length | 3 | 1.681906 |
| Mixed short | 3 | Length | None | 0.792357 |
| Mixed long | 16 | Length | None | 0.607889 |
| EOS at the output limit | 0 | EOS | None | 0 |
| EOS after decode | 1 | EOS | None | 0.463671 |
| Maximum output, 49-token prompt | 256 | Length | 23 | 1.528459 |

Under the [owner-approved generation criterion](../NUMERICAL_POLICY.md#end-to-end-generation-acceptance),
this evidence closes P5.6 for the tested behavior. Eight of 282 score comparisons
exceeded the bound. The raw ZIP and its failed verdict remain the record of the
original run.

A ratio above 1 exceeds the bound. The single-request failures occur at output
positions 3 and 4. The maximum-output failures occur at positions 23–28. Since
the token histories matched, each of the 282 score rows compares identical
histories. All four waves returned every block, reservation and active slot.
The mixed decode batch shrank from two requests to one, and the three later
waves reused physical pages observed in earlier waves.

The [returned archive](../../results/validation/2026-11-22/pagedcore-generation-dqszdegg.zip)
has SHA-256 `bd8905237844a086cb7e2608a94cbcbe9217009ce7e014acadcbc8ccfbe011a4`.
All 16 evidence hashes and 126 bundled source hashes verified. The bundled
source matched the working checkout before this review. It records base
`d9217b301a18b8f12fe097604df67b69f222f6da` plus the embedded source snapshot,
one visible Tesla T4, Torch `2.7.1+cu126` and a passing pinned checkpoint/tokenizer
smoke. Setup, lint, format and typing succeeded. The generation command exited
1 after saving the complete report.

The review checked the reported scores for finite values and independently
compared the saved token lists, stopping reasons and score-row coverage. The
archive retains score summaries. Diagnosis of the failing logits and their
cause needs raw tensors. The first failing attention histories are 17 tokens
for the single request and 71 tokens for the maximum-output request. The
November 16 finite-suite result still applies to its recorded fixtures, which
used a different 15-token prefix and three cached steps.
