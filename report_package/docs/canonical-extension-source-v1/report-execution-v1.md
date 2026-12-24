# Supplementary evaluation and development-paper execution

Recorded 2026-09-07, following the separately declared supplementary-control plan.
Primary executed solvers, data/model/training/post/evaluation/analysis/study files
remain frozen. The paper is a development artifact, not fresh confirmation.

## Durable queues

All directories below are under
`/scratch/zituoc/phycoflow-scaleup.lG3n7e` on `x3108c0s17b0n0`, allocation 18037781.
The existing durable-job mechanism records exact commands, host, PID start ticks,
logs and exit receipts. Do not infer liveness from a PID alone or restart a queue
on another host without checking the original allocation and host first.

- `canonical_extension_supplement_queue_v1`: PID 3945790, start ticks 353488763,
  log `c3941cb061e34611a34676bd3aaf2215.log`.
- `canonical_extension_report_queue_v1`: PID 3954071, start ticks 353548149,
  log `b485982748c44a0d99f4bcb6ecad6736.log`.

The supplementary queue processes ready case/source cohorts, preserving a
source-142 validation-only filter lock before supplementary test evaluation.
Settings are in `supplement_settings.json`. The smoothing control is not a
coherence specialist. The KS Fourier/cubic control uses the same explicitly CPU
evaluation identity as its already completed validation measurement.

The report queue pins hashes of `development_report.py`, `supplement_report.py`
and `data_report.py` at launch and refuses changed implementations. It requires
complete primary and supplementary cohorts; authenticates evaluations, fixed
example archives and selection bindings; retains missing/inactive source arms;
and will not overwrite a prior report. Exact commands live in each queue's
`launch.json` and attempt JSON, rather than an untracked shell history.

## Planned report outputs

Under `docs/canonical-extension-development-results`:

- `ks/source142-v1/manuscript.pdf`: conditional single-source development evidence.
- `brusselator/source142-v1/manuscript.pdf`: conditional single-source development evidence.
- `five-source-v1/manuscript.pdf`: combined complete five-source development evidence.

These paths are scheduled outputs, not evidence that files already exist. Report
receipts authenticate each completed PDF and analysis JSON. Figures include source
learning curves, matched physical-error/MSE contrasts, native physical metrics,
smoothing controls, common-band tables and prospectively fixed reconstruction
examples. All physical means, tail-power fractions and reference residual floors
remain available in the machine-readable companion analysis.

The source-142 stronger KS interpolant caveat is mandatory, not optional editorial
context. No failed native endpoint can be replaced by a favorable common-band
metric. No fresh-confirmation, PDE non-inferiority, universal ABC-necessity or
unknown-PDE reliability claim is enabled by this development report.

## Verification and limits

The complete 114-test focused suite passed. Additional engineering-report renders
verified fail-before-output behavior for missing cohorts and altered supplementary
checksums. The supplementary table and fixed-example pages were visually inspected
on the tiny engineering fixture; production PDFs still need visual inspection
after actual cohorts finish. Existing Kolmogorov locked analysis binding was
reverified unchanged.

These queues do not survive allocation termination as running processes. Source
and child checkpoints remain resumable; completed evaluations are authenticated
caches. A stopped/failed job must be inspected explicitly before resume. No new
Slurm allocation has been requested by this execution step.
