# Differentiable filtered-source preparation

## Completed filtered-source integration

The [source integration](../../code/PhyCoFlow-MultiFieldReconstruction-main/cases/canonical_filtered/experiment.py)
now binds the filter definition and its implementation hashes into the source
configuration. Both endpoint post-training and evaluation use the same
`FilteredExperiment.reconstruct` path. The completed Data alignment is imported
as a zero-update initialization with its original checkpoint, completion,
protocol, spent-update and selected-step provenance retained.

Nine CPU checks pass: four source-integration checks and the five endpoint
checks. They cover exact weights and output, rejected incomplete/relabelled
provenance, a changed-filter identity, interrupted versus uninterrupted
post-training, and native physics evaluation. Lint passes. These include small
engineering training runs, not production source optimization.

The actual source-142 import also completed on CPU. The
[receipt](source-import-v1/receipt.json) authenticates its files, unchanged
alignment weights, and exact forward equivalence on training sample `70091:5`
with batch/noise seeds 900000/900001. Maximum output difference and sensor error
are both zero. No new source update was performed; the origin retains 5,500
spent alignment updates and selected step 3,250. Preparation took 27.92 seconds.
The source is at
`/scratch/zituoc/phycoflow-scaleup.lG3n7e/brusselator_filtered_source_v1/seed142`.

This creates a usable, authenticated source definition. It does not turn the
post-hoc filtered-source proposal into a passed prospective competitiveness
screen. Independent-source validation, matched post-training and fresh
confirmation remain required. Future entrypoints must load `FilteredExperiment`
and the saved configuration so the defined endpoint is applied. The raw source
and failed Align32 trial remain unchanged. See [integration review](source-import-review-v1.json).

## Completed production-source gradient audit

The CPU audit completed all six records with exit code zero in 1,093.81 seconds,
with zero optimizer updates and unchanged source weights. The
[two-page report](audit-paper-v1/manuscript.pdf) and
[complete numerical archive](audit-results-v1/summary.json) are now verified.
All 244 inputs authenticate; the collector replayed the training row/frame/ID
selection and paired noise and checked all 42 available combination summaries
using separate matrix arithmetic. Both PDF pages were visually inspected.
The three batches cover 11 distinct training ICs; the paired variants are not
independent repeats.

A/B/C/PDE gradients are active in both variants. Raw versus filtered RMS norms
are 8.7125 versus 8.7106 for A, 16.5586 versus 16.8426 for B, 665.6721 versus
671.1029 for C, and 67,767.6952 versus 1,277.4970 for PDE. The filtered A/B
cosines range from −0.2991 to +0.0243 across batches. Filtered ABC cancellation
ratios range from 0.5535 to 0.6981; its MSE cosines are +0.4158 to +0.4935,
while its PDE cosine changes sign. These local diagnostics preserve active
objectives and batch-dependent conflicts. They do not establish useful training,
source competitiveness or combination benefit.

Authenticated integration is now complete above; the next dependency is a
separately specified source-replication protocol. The old raw Align32 verdict
remains unchanged. Further GPU allocation and new confirmation margins are not
authorized by this audit. See [production review](audit-review-v1.json).

Reproduce collection and presentation into fresh output directories:

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python docs/brusselator-filtered-source-preparation-v1/collect_audit.py --source /scratch/zituoc/phycoflow-scaleup.lG3n7e/brusselator_filtered_gradient_audit_v1 --audit-sha256 e63e2898d09ad23fa2d3dc4593b19f71aaf9ff7da3ce09437eee96eebfa0c89f --output /tmp/br-filtered-audit-replay
```

The presentation command takes that collection directory and its `receipt.json`
SHA-256. The retained production collection receipt is
`4c916e81354a9d484f9b848daf232ab241384aa57329444eca43662a7d9152f4`.
See `present_audit.py --help`. No model rerun is needed for report replay.

## Historical preparation and launch

The [fixed training-only gradient audit](audit-protocol-v1.md) is now running on
CPU, with three paired raw/filtered batches, no optimizer updates and a one-hour
cap. All 244 pinned inputs authenticated before launch. The
[launch receipt](audit-launch-v1.json) records the live PID, process start ticks,
tool session, exact command and hashes. Its paired real-objective engineering
check passes alongside the five endpoint checks. Check the live handle before
any intervention; no automatic retry is permitted. Completion and numerical
interpretation remain pending.

The [summary arithmetic](summarize.py) is prepared for both variants and all
seven family combinations on every batch. It requires all six paired rows,
checks complete objective coverage and valid gradient geometry, preserves
inactive families and exact cancellation, and leaves numerically unavailable
directions explicit. Eight engineering tests pass, including agreement of all
42 synthetic combination records with explicit gradient-vector sums. Lint passes.
This preparation has not summarized partial production gradients. The complete
audit still needs authenticated collection, numerical summary and presentation.
See [summary preparation evidence](summary-preparation-v1.json).

The completed sampler trial's
[source-design review](../brusselator-sampler-results/source-design-review-v1.md)
motivates investigating a separately defined eight-step, grid-32 filtered source.
The new [endpoint operator](../../code/PhyCoFlow-MultiFieldReconstruction-main/cases/canonical_filtered/endpoint.py)
now implements the archived filter with gradients attached. This is engineering
preparation: no checkpoint is promoted, no optimizer run is launched, and no
new source-competitiveness result is claimed.

For a normalized two-field prediction, the operator applies the existing
periodic Fourier downsample/upsample helper, then restores exact observations.
It accepts only Brusselator and a valid even grid no larger than the native
grid; the default is 32. The source proposal uses eight sampler steps, but this
function consumes an endpoint and does not set or verify the sampler itself.
The original evaluation-only `smooth_reconstruct` and all sealed sources remain
unchanged. Source import, sampler identity, checkpoint selection and protocol
receipts require a separate integration before training.

Five new behavioral tests and four existing supplementary-control regressions
pass on CPU with two threads. Lint passes. The tests establish:

- Exact forward equivalence to the archived smoothing control and exact sensors.
- Agreement of autograd with a directional finite difference; loss on restored
  sensor values has zero derivative with respect to the predicted endpoint.
- Rejection of unsupported case, grid and endpoint shape.
- A finite, nonzero endpoint-loss gradient through a two-step engineering DDIM
  sampler into the denoiser, with dense targets and physics excluded from
  conditioning. This uses the small engineering model, not production weights.
- At 256×256 and grid 32, preservation of an analytic low Fourier mode and its
  derivative, removal of a high mode and its derivative, and exact agreement
  with the archived forward operator.

The derivative check uses a central difference with step 1e-5 and 1e-8
absolute/relative agreement tolerance. The analytic native-grid check uses
double precision, 1e-13 forward tolerance and 1e-12 derivative tolerance.
These are implementation-check tolerances, not performance or confirmation
margins. The reference resampler deliberately discards ambiguous Nyquist
boundaries; the new operator inherits that precise definition.

Run from `code/PhyCoFlow-MultiFieldReconstruction-main`:

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 /home/zituoc/PhyCoFlow/.venv/bin/python -m pytest tests/test_canonical_filtered_endpoint.py tests/test_canonical_extension_supplement.py -q
/home/zituoc/PhyCoFlow/.venv/bin/python -m ruff check cases/canonical_filtered/endpoint.py tests/test_canonical_filtered_endpoint.py
```

The initial invocation from the workspace root could not import the case
namespace; the command above uses the code project's working directory.
The first implementation also allowed an upsampling grid, which the failing
contract test exposed and the explicit validation now rejects. Both issues are
resolved in the final nine-test run. No production process was changed.

Next required work is a fixed training-only gradient activity/compatibility
audit on the proposed production source and a separately recorded source import
and replication protocol. The filtering changes every objective's effective
gradient; activity or relative calibration cannot be inherited from raw Base.
Source replication, equal-opportunity post-training comparisons, measured costs
and separately locked fresh confirmation remain required by CURRENT_GOAL.
Any further GPU allocation remains outside the two already approved jobs.

See the [preparation receipt](receipt.json) for final code hashes and check scope.
