# Stage II: family contributions and PDE-comparator search

Status: frozen for Stage II after the complete three-source Stage I analysis and
before Stage II training or fresh-test evaluation. The selected B definition is
`B_relF_v1`, implemented by `full_complex_p0_b1`: full Fourier support, complex
same-mode coherence and cross-band energy covariance, with no explicit modal
log-power matching. See `kolmogorov-b-selection-v1.json` and its selection note
for exact factors, development evidence hashes and limitations. This is prospective
for Stage II, not a preregistration of earlier work.

## Information and reconstruction contracts

All children start from the same immutable diffusion Base for a given source seed.
Retain the existing eight-step endpoint reconstruction, observations, random draws,
200 optimizer updates, learning rate 1e-5, batch size four, and endpoint MSE plus
0.1 native-diffusion retention. Every run retains its step-zero candidate, selected
checkpoint, fixed step-200 checkpoint and no-op indicator. Coherence continues to
use paired dense training references, but not equations or DNS temporal labels.

Reuse A and C without redefining them in response to Stage I results. Give the
selected spectral definition an explicit versioned identifier. Retain the original
graph B and historical B_F* as historical evidence; do not silently relabel them.
If power-only is competitive, keep it as a control rather than describing its loss
as demonstrated cross-field coherence.

## Coherence family and combination grid

Evaluate A, B_selected, C, AB, AC, BC and ABC at lambda in {0.01, 0.1, 1}:
21 candidates per source seed. Each enabled family has its own fixed training-only
parameter-gradient calibration, using the existing three batches and retention
gradient convention. Combine enabled calibrated families by their arithmetic mean,
then multiply by lambda. Thus ABC does not receive three times the nominal family
coefficient. Calibration is not adaptive during post-training, and gradient
alignment/cancellation can still change the combined gradient norm.

These are joint-objective children. They are not Flow-OPD specialist distillation.
Keep the earlier separately labeled Flow-OPD adaptation and its mixed/negative
outcomes. Any new specialist-composition trial needs its own training/tuning-cost
account and must not quietly expand this grid's search budget. `kl_only` stays
deferred.

## PDE information regimes and search budget

Report both regimes separately; never merge their access to supervision:

1. **Assisted momentum:** existing u/v momentum residuals using DNS instantaneous
   temporal derivatives, divergence and pressure gauge.
2. **Static constraints:** divergence, pressure-Poisson compatibility and pressure
   gauge only. No temporal labels, dense reference states, Reynolds number or
   forcing coefficients enter this auxiliary. It exploits the known periodic,
   divergence-free-forcing equation structure; it is not the full unsteady PDE.

The separate `static_physics.py` operator uses the same spectral divergence of
advection as the existing pressure diagnostic. Analytic-vortex, label-exclusion,
physical-normalization, finite-gradient, grid-contract and metric-consistency tests
are implemented. This does not establish that the comparator is competitive yet.
Once this residual is used for training, its divergence/pressure metrics are
in-objective diagnostics for that arm, not independent evidence of physical value.

For **each PDE regime**, use 21 candidates: three internal balances times seven
global weights. Global lambda values are {0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1}.
The three presets are:

- `raw`: all residual squared-loss weights are one. The assisted version retains
  the historical raw residual exactly.
- `balanced_equal`: for each non-gauge residual, set its fixed coefficient to the
  median retention gradient norm divided by its median raw component gradient
  norm, clipped to [1e-6, 1e6], using the same three training-only source batches.
  This matches individual component norms at initialization, not throughout
  training. Momentum-u and momentum-v are separate components in this regime.
- `balanced_primary10`: start from those same calibrated coefficients and multiply
  both momentum coefficients (assisted) or pressure-Poisson coefficient (static)
  by ten. Divergence retains its calibrated coefficient.

Pressure gauge remains at raw coefficient one in every preset, including when its
source gradient is zero; do not divide by its near-zero norm. A non-gauge component
with an invalid or zero calibration gradient fails visibly. After fixing component
coefficients, calibrate each whole preset once against retention, with the same
[1e-6, 1e6] whole-family scale bounds. Log raw norms, effective coefficients,
gradient conflicts, clipping and runtime. No adaptive component weights are used.

This replaces the earlier *unrun* draft of raw primary-residual multipliers
{0.1, 1, 10}. The training-only 256-grid preflight found median pressure-Poisson and
divergence gradient norms about 496,347 and 20.57, respectively. Such a roughly
24,000-fold imbalance means that the old multipliers would all leave pressure
dominant. The revision occurred before Stage II training or validation selection,
retains the 21-candidate budget, and uses no held-out performance feedback.

This matches the **whole coherence strategy's** 21-candidate search budget with
each PDE regime's 21 candidates. Comparing best-of-seven coherence families with
a three-weight PDE sweep would not be equal strategy-level tuning. Historical
mechanism development and PDE-label generation costs remain additional disclosed
costs, not hidden in this count. Matched Data continuation has no auxiliary weight
to tune; duplicating identical Data runs is not a meaningful search budget.

## Selection, comparisons and stopping

Use the existing validation-MSE checkpoint rule within each child. On the complete
three-source validation panel, select one shared candidate per family and one per
PDE regime by lowest mean full-grid vorticity error among candidates whose mean
MSE is at most 1.05 times matched Data. Break ties by lower lambda, then fixed
lexical identifier. Record no-op sources rather than excluding unfavorable ones.
Report all candidates and all protected metrics, including enstrophy/dissipation.
Selection on vorticity means its validation improvement is exploratory, not a test
of superiority. Do not tune separately on fresh confirmation outcomes.

Predeclare best-single versus ABC and leave-one-out ABC versus AB/AC/BC contrasts
before opening confirmation data. Do not claim combination advantage unless the
held-out incremental benefit and protected-endpoint criteria in the main plan are
met. Retain selected sensor-preserving Base/Data filters as inexpensive controls;
their free-filter counterparts remain explicitly observation-violating controls.

Complete the grid without selectively extending a disappointing method. Numerical
failures are recorded; exact interrupted resumes do not constitute new trials.
Any later grid expansion gets a new manifest and remains development evidence.
Freeze selected weights, definitions, checkpoint rules, confirmation contrasts,
metric-family multiplicity rules and trade-off guardrails before Stage III.

Stage II alone does not authorize the claim that Kolmogorov is finished. Fresh
trajectories, independent source replication and the approved robustness checks
remain required before the conditional Brusselator and KS execution gates.
