# KS residual matched post-training preparation

The [prospective protocol](protocol.md) and [sealed design](design-v1/release.json)
define equal strategy-level PDE/coherence search opportunities on the completed
residual Base, with a Data control for every learning rate. The design release
SHA-256 is `93a5ea5c4c0d49d3d5569273e47d9dd99936c5edbd00f7277c604e36f9381946`.
It binds 34 inputs and all seven possible availability patterns. This is a design
release, not an executable production release or an allocation authorization.

Three active families yield 21 coherence candidates, 21 PDE candidates and seven
Data controls (14,700 updates total). Two active families yield 9/9 plus three
Data controls; one yields 3/3 plus one Data control. Unavailable families and all
affected combinations remain explicitly recorded. No unavailable candidate is
counted as a distinct trained strategy. PDE learning-rate choices are genuinely
distinct, and its physical equation is unchanged.

The pure plan/selection API is
`cases/canonical_matched/plan.py`. Its selector accepts already-authenticated
validation means; it is not an artifact authenticator. It rejects changed plans,
incomplete candidate sets and nonfinite/negative metrics, uses the same Data
anchor and 5% development MSE guard for all strategies, retains failed strategies,
and exposes single/pair/full-combination choices separately.

Fifteen focused behavior checks passed: fourteen plan/selection cases and one
real residual-source integration test. The latter verifies unchanged frozen Base
bytes, correct residual retention units and parameter-exact optimizer resumption.
Lint passed. These checks do not establish production GPU behavior or a completed
search. Reproduce with the workspace virtual environment from the scientific
code directory:

```bash
/home/zituoc/PhyCoFlow/.venv/bin/python -m pytest tests/test_canonical_matched_plan.py tests/test_residual_post_integration.py -q
```

## Completed activity audit

`audit.py` completed successfully at 2026-09-08 07:35:03 UTC after 2,584.43
recorded wall seconds, using CPU only and two PyTorch threads. All eight fixed
training batches completed with zero optimizer updates and the source unchanged.
C has zero gradient in seven batches and nonzero gradient (0.00174143) in batch 4.
Data/PDE/A/B_SF are active in every batch. The fixed RMS rule classifies all
families as active; the supported design is `inactive_none` (49 candidates).
The completed exec session 85712 is closed; do not restart this audit.

The audit uses the unchanged `CanonicalPost.calibration` API and preserves its
source checkpoint. The raw calibration and source/protocol archives are retained
in `activity-v1`. The [independent review](activity-review-v1/review.json) passed
provenance, training membership, RMS arithmetic and calibration-scale checks.
No scale was clipped. A/B_SF/C scales relative to Data are 2.52197, 29.1596 and
0.000531656; the PDE scale is 1.59056e-7. Sparse C activity remains explicit.
CPU results are not substituted for production GPU calibration. No GPU worker,
scheduler submission or held-out evaluation was launched.

`review_activity.py` now checks the complete audit's provenance, exact training
membership, RMS arithmetic, scaling, inactive classifications and zero-gradient
batch counts. Its earlier probe correctly rejected the unfinished audit; the
completed review now exists in `activity-review-v1`. Its review SHA-256 is
`2a2a927463d41821b1222256f926b98d870197bd89df3c4d6f6745a3abf1b289`.
A GPU activity gate is still required before optimization. This is local gradient
activity, not a new gradient-conflict audit, reconstruction benefit or confirmation.

## Execution and collection checks

`cases/canonical_matched/execution.py` now provides `MatchedSearch.prepare`,
`train_candidate` and `evaluate_candidate`. It uses the unchanged residual
experiment and canonical post-training APIs. Every learning rate has a separately
authenticated calibration, and no optimizer can run before the complete activity
gate agrees with the planned availability pattern. Gate/calibration/source
changes are rejected. Each rate's calibration is currently computed separately;
its repeated cost must be counted. `calibration_timing.json` records preparation
time in that invocation, including cache verification where applicable.

`cases/canonical_matched/collection.py` checks all declared completion budgets
before reading evaluation outcomes, authenticates source/post protocols and
checkpoint hashes, reconciles exact validation histories and first-minimum MSE
selection, preserves no-ops and costs, and verifies every IC/draw and all 15 native
metrics. It rechecks inputs after collection. The caller must authenticate its
collection lock and execution readiness; this library does not authorize a job.

Twenty-one additional checks passed (two real small-model execution tests and
19 artifact-collection cases), with lint passing. They cover the calibration gate,
one real optimizer update, source preservation, refusal to evaluate an unfinished
child, changed artifacts, malformed cohorts/metrics, invalid selection histories,
and retention of valid no-ops. They do not claim a production search or complete
GPU execution. The original 15 checks remain bound by the unchanged design release.

The [collection design](collection-design-v1/release.json) seals seven possible
contracts, choosing none from partial activity. Its release SHA-256 is
`e577961788a228524848c2df459a1ed6db8f793a60515f0b5ff2e8b38bcf4570`.
All seven read-only probes against the actual source correctly stopped at missing
matched-child completion records. No new model or held-out outcome was evaluated.
The source pilot's authenticated Base/interpolation validation records remain the
frozen controls; these collection contracts cover search candidates.

```bash
/home/zituoc/PhyCoFlow/.venv/bin/python -m pytest tests/test_canonical_matched_execution.py tests/test_canonical_matched_collection.py -q
```

The [bounded execution release](execution-v1/README.md) now binds 193 inputs and
the full 49-candidate design. Ten driver checks, input authentication, shell
syntax, scheduler test-only and workspace-allocation rejection passed. The job
requests one H100, 12 CPUs, 125 GiB and at most eight hours, with no automatic
resubmission. Explicit approval was requested for this separate KS allocation;
it has not been submitted.

The [report pipeline](../ks-residual-matched-post-results/README.md) is now sealed.
Eleven analysis/collection checks and lint passed, and all three full-candidate
synthetic pages were visually reviewed. Its real production probe correctly
rejects the missing completed allocation before opening candidate outcomes.
Remaining work includes actual matched searches, production report verification,
independent source replication and separately locked fresh confirmation.
The existing Brusselator job request is separate.
