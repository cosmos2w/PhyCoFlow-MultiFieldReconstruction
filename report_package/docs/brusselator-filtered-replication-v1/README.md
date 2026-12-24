# Independent filtered-source replication preparation

The [bounded execution package](execution-v1/README.md) is now ready for a
resource decision. Its collector and independent verifier are implemented;
38 focused checks pass, and a production-sized synthetic report reconciles
4,608 rows, 1,650 means and 385 contrasts/intervals. All 326 released inputs
authenticate, shell syntax passes and the scheduler accepts the test-only
four-hour H100 request. No job is submitted. The real incomplete study cannot
produce a report. See [preflight evidence](execution-v1/preflight.json).

## Earlier source and analysis preparation

The [protocol](protocol.md) fixes sources 143–146, 5,500 raw alignment updates
per source and the grid-32 filtered endpoint. Source 142 motivated the design
and is excluded from the primary replication estimate. The six-output matrix
includes frozen and archived Data controls both with and without the same filter.
No additional grid, learning rate or source seed is selected from new outcomes.

The [preparation receipt](preparation-v1/receipt.json) authenticates 294 inputs
and four completed archived source/control histories. All four production Base
imports completed on CPU and match their original weights tensor-for-tensor.
They performed zero new optimizer updates. Their identities and validation
cohort are in [imports.json](preparation-v1/imports.json); the fixed acquisition
settings and source list are in [plan.json](preparation-v1/plan.json).

The new `cases/canonical_filtered/replication.py` path completes raw alignment,
imports its selected weights into the already verified filtered endpoint, and
evaluates all six controls into separate study outputs. Two CPU engineering
integration checks pass: full spent budget and zero-update import provenance,
exact sensors, complete paired evaluation, unchanged source weights, and
rejection of an incomplete archived control before optimization/output creation.
These small-model checks are not production training or a GPU memory result.

The [analysis](frozen_analysis.py) retains all 55 native/common-band metrics,
seven fixed contrasts, per-source and leave-one-source-out differences, and the
two primary development comparisons. Thirteen checks pass, including explicit
independent arithmetic for the crossed bootstrap, uncertain/failed adverse-source
screens, rejection of source142 and incomplete/corrupt cohorts, and unavailable
relative effects when a reference error is zero. Lint passes.

Production outputs are reserved under
`/scratch/zituoc/phycoflow-scaleup.lG3n7e/brusselator_filtered_replication_v1`.
Only the four raw Base imports exist. The prepared single H100 allocation is capped
at four hours, with 22,000 updates and 198,000 training batch forward calls.
No job has been submitted. Complete-cohort collection/authentication, independent
verification and the authenticated launcher/release are now complete above.
Actual source optimization, evaluation and the scientific report remain pending.

Run the engineering checks from the workspace root for analysis, and from the
code project for model integration:

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python -m pytest docs/brusselator-filtered-replication-v1/test_frozen_analysis.py -q
```

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 /home/zituoc/PhyCoFlow/.venv/bin/python -m pytest tests/test_canonical_filtered_replication.py -q
```

Do not rerun `prepare.py` into its completed output. It preserves its original
observation rather than replacing identities after further code changes. This
preparation is not source promotion, confirmation, or completion of CURRENT_GOAL.
