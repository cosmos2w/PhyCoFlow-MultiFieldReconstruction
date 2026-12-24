# KS residual source validation report

Status: **completed production pilot; Base passes the recorded development screen**.
The [two-page report](source142-v1/manuscript.pdf) covers all 32 validation ICs,
two draws, and all 15 native-grid diagnostics after 8,000 Native and 1,500 Base
updates. Base MSE is 7.45294e-9 versus interpolation's 1.24203e-6 (ratio 0.006001),
and derivative-composite error is 2.38319e-6 versus 1.10600e-4 (ratio 0.021548).
Both satisfy the existing 1.05 screen. Mean-field error is worse than
interpolation (4.72834e-11 versus 2.97583e-17); PDE residual remains above the
numerical reference floor. These trade-offs are retained.

The [independent review](source142-v1/review-receipt.json) authenticated 32 report
files, recomputed 192 rows, 45 means and all 30 contrasts/paired-bootstrap
intervals, and records visual inspection of both pages. This is one source's
selected validation result. It supports proceeding to prospective matched
post-training development; it does not establish coherence benefit, independent
source replication, or confirmation. The preparation history below is retained.

The [pilot protocol](../ks-residual-source-v1/protocol.md) is unchanged.
Native must complete 8,000 updates and Base 1,500 updates before the report
loads outcomes. Both phase receipts, all three full-validation evaluations
(Interpolation, Native, Base), and authenticated selected checkpoints are required.

The [input lock](protocol-v1/lock.json) binds 14 existing data/code/configuration
inputs, the 32 validation IC identities, 192 training calibration ICs, sensor
protocol, residual units, eight-step sampler, and the existing 1.05 development
ratio. Its SHA-256 is
`5fddac946328ddf2e639eafd3fa13b82831a3817533155a52599d7bf22cb0b64`.
The lock was prepared without reading pilot validation outcomes. Metadata and
source archives are copied under `protocol-v1/inputs`; the dataset and future
checkpoints are authenticated at their existing paths, not durably archived here.

After the continuation produces both completed validation receipts, run from
the workspace root:

```bash
.venv/bin/python docs/ks-residual-source-results/report.py \
  --lock docs/ks-residual-source-results/protocol-v1/lock.json \
  --lock-sha256 5fddac946328ddf2e639eafd3fa13b82831a3817533155a52599d7bf22cb0b64 \
  --output docs/ks-residual-source-results/source142-v1
```

The command reads artifacts only. It refuses changed inputs, partial phases,
incorrect phase budgets/parents, inconsistent receipts, changed checkpoints,
missing/duplicate IC-draw rows, nonfinite metrics or mismatched evaluation
identities. It preserves any existing report directory and never starts training.
The production smoke invocation stopped at the missing Native completion record
and created no result directory; see [preparation evidence](preparation-receipt.json).

The report includes all 15 native-grid metrics, all paired differences, the
recorded mean-based screen, selected versus spent updates, no-ops and limited
phase timing. Base passes only when both MSE and derivative-composite means are
at most 1.05 times interpolation. Bootstrap intervals use 10,000 paired IC
resamples after averaging draws, seed 20260907. They are descriptive and
conditional on the selected source; they neither account for source replication
or checkpoint selection nor add a new confirmation threshold. A zero control
mean yields an undefined ratio, while the screen uses the direct inequality.
The metric artifacts do not separately measure sensor error or inference latency.

[Engineering PDF](engineering-v1/manuscript.pdf) contains **synthetic fixture
values only**. Both pages passed visual inspection. Sixteen focused behavior
checks and lint passed. Tests cover intact and corrupted artifact collections,
coverage and identity failures, arithmetic checks, a physics failure despite
acceptable MSE, zero controls and rejection of unfinished phases. Final
production rendering has now passed its separate artifact and visual review.

```bash
.venv/bin/python -m pytest docs/ks-residual-source-results/test_analyze.py -q
```

No new GPU worker or allocation was launched for this preparation. The live
continuation's pinned runner and source modules were not edited.
