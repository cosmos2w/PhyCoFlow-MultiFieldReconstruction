# KS residual matched-search report protocol v1

This prospective report analyzes the already sealed full-activity search: 21
coherence candidates, 21 PDE candidates and seven learning-rate Data controls.
It changes neither training nor checkpoint/strategy selection. It requires a
completed authenticated driver, all 49 completed 300-update budgets, the exact
validation cohort and the production activity and first-update memory gates.
An incomplete production run produces no report and no partial selection.

Frozen Base and Fourier/cubic interpolation use the authenticated residual-source
pilot evaluations on the same 32 validation ICs and two draws. Candidate and
control identities, 15 native metrics, source hashes, complete coverage and
derivative-composite arithmetic are checked. Current selection must exactly
reproduce the driver's sealed selector: the common 5% MSE safeguard, then minimum
derivative composite; failed safeguards and no-op checkpoints remain visible.

Average the two draws within each IC before averaging ICs. Generate 10,000 paired
IC bootstrap samples with NumPy default_rng seed 20260908. Use the same samples
for every role and metric. Report mean differences and changes relative to the
comparator mean, with percentile 2.5% and 97.5% intervals. A zero comparator mean
makes the relative point estimate undefined; any zero bootstrap comparator makes
its relative interval undefined. Absolute differences remain available.

Report all 15 metrics for these ten planned comparisons: selected coherence
versus selected Data, exact-rate Data, selected PDE, frozen Base and interpolation;
selected PDE versus selected Data and exact-rate Data; ABC versus best single and
best proper subset; and selected Data versus frozen Base. Role selection follows
the existing MSE guard throughout. The PDF emphasizes MSE and the independent
derivative composite; the JSON and CSV retain all specified contrasts. No
comparison or outcome is dropped because of its sign.

These are descriptive validation intervals conditional on one source and methods
selected using those same validation ICs. They omit checkpoint/strategy-selection
uncertainty and source variability, carry no multiplicity correction, and do not
establish fresh confirmation. No new confirmation margins are introduced.
Independent source replication and separately approved confirmation locks remain
required. Equal candidate counts do not establish equal wall time or equal
effective statistical complexity.

Record candidate updates, selected no-ops, candidate phase seconds, source Native
and Base seconds, calibration preparation and evaluation/cache invocations.
Do not add these overlapping phase measures to allocated GPU-hours. Setup and
interruption costs are incompletely timed; measured inference latency is absent.
Calibration is repeated per learning rate; first-update memory gates count toward
the fixed optimizer budget. Preserve calibration RMS norms and zero C batches.

The synthetic engineering report has all 49 candidates and all 32 ICs but no
scientific measurements. Each page is labeled accordingly. Production reporting
authenticates the report implementation and inputs, archives text/JSON sources,
and retains hashes for large binary data and checkpoints. Numerical replay and
visual review of every production page are still required after actual execution.
