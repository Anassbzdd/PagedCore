# P8.6 retry stopped before GPU inventory

December 14, 2026. **No P8.6 hardware result was produced by this attempt.**
The archive uses the corrected source snapshot with SHA-256
`e48ae81864a6d160e083cb23109a42924b7be2a8b8dc107bf0451a325c6bdd13`, and its
evidence-file checksums validate. Dependency setup and resolution completed,
but the notebook stopped when the GPU inventory subprocess could not find
`nvidia-smi` (`FileNotFoundError`). There is no `target.json`, workspace report,
or maximum-output report in the archive, so it does not establish a T4 run.

The [raw attempt](../../results/validation/2026-12-14/pagedcore-workspace-rkpgrj3c.zip)
has SHA-256
`34bfac4f07db794d48495cda9f6d1486bc456989593982e526e90523f24229dd`.
Select the Kaggle GPU T4 accelerator and restart the notebook session before
rerunning. First verify `nvidia-smi` works and shows the accelerator; then use
**Run All** to collect target identity, memory reports and cleanup evidence.
