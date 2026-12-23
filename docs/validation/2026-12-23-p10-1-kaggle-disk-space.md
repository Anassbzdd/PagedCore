# P10.1 Kaggle installation storage failure

December 23, 2026. The returned
[pagedcore-comparison-07k93p9p.zip](../../results/validation/pagedcore-comparison-07k93p9p.zip)
has SHA-256 `5334b23a1e2b71dc8bcd28823fad37cfbd0bbd233e3599b02baefd9bc84fc924`.
All 16 evidence checksums and 73 embedded source checksums matched. The
snapshot is `486c3f3027b748d3b22bdc302586ceada245e2e864884e3adfbed152e3c1c314`.

## Finding

The GPU inventory and driver link checks succeeded. The PagedCore install
failed while extracting Transformers 4.52.4 into the UV cache with
`No space left on device (os error 28)`. No vLLM installation, idle guard or
server launch occurred. The archive does not record available disk space or
identify which files consumed it. Earlier runs may contribute, but the
archive cannot establish that.

## Storage handling

The notebook records free space before installations and the paired run,
rejects critically low free space, uses hardlinks from the private UV cache,
and cleans that cache after each successful install. Its finalizer removes
only known temporary environments and caches inside the newly created run
directory, preserving source and evidence. The cleanup also runs after
installation failure. Start a fresh Kaggle session to avoid storage left by
older notebook runs. The free-space check is a minimum guard and does not
guarantee the full installation will fit.

The dependency locks, GPU memory ceiling and idle accounting remain unchanged.
P10.1 remains open until the paired T4 result passes and is reviewed.
