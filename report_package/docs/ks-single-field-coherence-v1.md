# KS single-field spectral coherence: approved prototype

## Approved scope and current status

On September 7, 2026 the user approved: "omit the B in its original form, and
develop single-field variant." Original cross-field B is **not applicable** to
KS. The new variant is provisionally labeled `B_SF` / `single_field_spectrum_v1`;
it is not an unchanged implementation of B and is not B_F*.

The user subsequently approved the concrete two-component formula, interface and
test plan with "Yes." The case-local loss prototype is now implemented using the
research/TDD workflow. The implementation and numerical settings are described
below. This is not yet integrated into a KS diffusion-training runner; no KS
training or reconstruction-accuracy claim accompanies the prototype. Existing
Kolmogorov numerical locks and historical results remain unchanged.

## Repository evidence and reuse boundary

Paths below are relative to `code/PhyCoFlow-MultiFieldReconstruction-main/`.

- `cases/ks/case.py` declares one physical field, `u`, and reconstruction of a
  complete space-time trajectory, not forecasting.
- `cases/ks/README.md` specifies the existing `[401,256,1]` logical trajectory.
- `src/phycoflow_reconstruction/coherence/families/cross_spectrum/family.py`
  explicitly requires unique pairs of distinct fields. Do not relax this rule or
  pass `(u,u)` through it to make original B appear applicable.
- Its neighboring `statistics.py` supplies a differentiable squared normalized
  band-energy covariance statistic. Reuse its statistical convention where
  appropriate, but select distinct spatial bands of one field, not field pairs.
- `cases/kolmogorov/fourier_coherence.py` provides the local precedent for
  full-complex normalized spectral relationships. The proposed KS relationship
  is across nonzero temporal lags, not between simultaneous physical fields.

Keep the initial implementation case-local. Do not modify the global family
registry, original B, or pinned Kolmogorov modules as part of this prototype.

## Approved definition

Let `z_j(t,k)` be the spatial Fourier coefficient of one reconstructed trajectory
`u_j(t,x)`, after the existing training-only field normalization. Transform the
periodic **space axis only**. Exclude the spatial DC mode from these descriptors;
mean-field error remains covered by the data loss and independent diagnostics.

1. **Lagged complex spectral coherence.** For each predeclared positive lag `l`,
   compute

   `R_j(k,l) = mean_t[z_j(t,k) conj(z_j(t+l,k))] /
   sqrt(mean_t[|z_j(t,k)|^2] mean_t[|z_j(t+l,k)|^2])`.

   Both means use the same valid, non-wrapped pairs, `0 <= t < T-l`.
   Compare the full complex values against the paired dense **training**
   trajectory using squared complex distance. This preserves temporal phase
   information that magnitude-squared coherence alone discards. Lag zero is
   forbidden: comparing a mode with itself at zero lag is degenerate.

2. **Within-field cross-band energy coupling.** Partition the retained spatial
   modes into fixed, nonoverlapping physical-wavenumber bands. Compute correctly
   weighted one-sided Fourier energy `E_j(t,b)` in each band. For distinct bands,
   compare squared normalized temporal covariance,

   `Q_j(b,c) = Cov_t(E_j(:,b), E_j(:,c))^2 /
   [Var_t(E_j(:,b)) Var_t(E_j(:,c))]`, for `b < c`.

   This follows the existing squared-correlation convention; it does not retain
   the sign of energy co-variation. It is a coupling descriptor, not an energy
   conservation law or a measurement of nonlinear energy transfer.

Compute descriptors and discrepancies per trajectory, then average trajectories
with equal weight. Time points are used to estimate each trajectory's descriptor,
not counted as independent trajectories for confidence intervals.

The implemented combination is `B_SF = 0.5 L_lag + 0.5 L_band`, with each
component averaged over its declared valid entries. Keep both raw component
losses visible. Any outer loss-scale calibration must use training data only and
be frozen before validation selection; neither component is silently rescaled
using test outcomes. Do not add a log-power matching term implicitly.

Use explicit numerical floors and reference-derived support for weak modes and
zero-variance bands. Report retained/excluded counts. A component with no usable
reference support must fail visibly rather than appear to achieve perfect
coherence or silently change the 50/50 weighting. Exact floor values, physical
lags and band edges must be recorded in a versioned config before experiments.

## Public interface and information contract

The case-local `cases/ks/single_field_spectrum.py` exposes one public entrypoint:

`single_field_components(prediction, reference, *, times, domain_length,
lag_steps, band_edges, floor, support_fraction)`.

Inputs are real `[batch,time,x]` tensors on the same uniform spatial grid;
`times` are strictly increasing and uniformly spaced. Lags are unique positive
integers with enough valid time pairs, accompanied by their physical time values
in diagnostics. Physical-wavenumber band edges must define at least two populated
bands within resolved support. The public result contains differentiable `lag`,
`band`, and equal-weight `total` losses plus support and resolved-geometry
diagnostics. The reference is detached; gradients reach prediction only.

For this first prototype use paired dense **training** references, already
available for the retained reconstruction/data loss. This is not a sparse-only
or label-free training claim. Dense references never enter model conditioning;
no PDE coefficients, residuals, derivative channels, validation references or
test references enter B_SF. An unpaired reference-bank formulation would be a
separate explicitly documented variant, not a silent substitution.

## Implemented behavior-first tests

The implementation was developed in individual red-green slices through the
public entrypoint, followed by additional analytic and regression checks:

1. Matching nondegenerate trajectories give zero loss; a nonstationary-point
   perturbation gives finite, nonzero prediction gradients and no reference
   gradients. Inputs and existing original-B behavior remain unchanged.
2. Analytic traveling waves with identical spatial power but different temporal
   evolution are distinguished by the lag component. A common, time-independent
   periodic spatial shift does not change either descriptor.
3. Correlated versus decorrelated band-amplitude sequences with matched per-band
   power distributions are distinguished by the band component.
4. A hand-computed endpoint fixture verifies that the first and last times are
   never paired by wrapping; invalid lags, spacing, layouts and bands are rejected.
5. Weak/constant-reference modes and bands produce explicit support diagnostics
   or a visible all-inactive failure, not NaNs or silently successful zero loss.
6. Sampled analytic fields on 256 and 512 spatial points agree on common physical
   bands, including correct real-FFT weighting; batch permutation does not change
   the average. A real optimizer step demonstrates the intended gradient path.

These are numerical/behavior checks, not evidence of better KS reconstruction.

Verification: **59 focused tests pass**; the broader relevant suite reports
**95 passed, 1 skipped** (an optional `conflictfree` integration test). Formatting
and lint checks pass. The existing Kolmogorov analysis/implementation/approval
hash binding was independently rechecked unchanged. See the
[verification receipt](ks-single-field-coherence-results/prototype-v1/verification.json)
for exact commands, source hashes and scope.

## Implemented numerical conventions and integration boundary

- Real float32/float64 fields, matching shape/device/dtype, with at least one
  trajectory, three time points and four spatial points. No silent half-precision
  promotion. A common, strictly increasing floating-point time vector must be
  uniformly spaced (`rtol=1e-5`, `atol=0` on increments); each requested lag has at
  least two valid pairs. Lags and band edges are explicit lists/tuples.
- Spatial FFT uses `norm="forward"`. Band edges are angular wavenumbers
  (radians per unit length), left-inclusive and right-exclusive, except the last
  upper edge is inclusive. Bands must be nonempty and stay within resolved
  nonzero modes. The caller must provide correctly ordered uniform space samples
  without a duplicated periodic endpoint; the tensor-only API cannot verify
  absent spatial coordinates.
- Real-FFT energies double positive modes except the even-grid Nyquist mode,
  which is counted once. DC is excluded. Both losses use the declared bands only.
- A lag mode is active when its reference power exceeds
  `max(floor, support_fraction * maximum_reference_power)` on **both** sides of
  that lag, independently per trajectory. The lag denominator is
  `sqrt(max(P_left * P_right, floor**2))`. Average squared complex distances over
  active `(lag, mode)` entries per trajectory, then average trajectories equally.
- A band is active when its reference temporal energy variance exceeds
  `max(floor, support_fraction * maximum_reference_band_variance)`. Both bands
  must be active for a pair. The existing repository helper computes covariance
  squared divided by `(variance_product + floor**2)`. Average distinct-band-pair
  discrepancies per trajectory, then average trajectories equally. These are
  biased/population temporal moments, not independent-sample uncertainty estimates.
- An inactive trajectory/lag or trajectory/band component raises a descriptive
  error identifying the trajectory indices. A valid batchmate cannot hide it.
  Invalid inputs, unrepresentable floors and non-finite losses fail visibly.
- Diagnostics record the variant, 50/50 weights, floors, support fraction, lags
  in steps and physical time, valid time-pair counts, domain/shape/dtype,
  band edges/counts/mean reference energies, and active/excluded counts. Reference
  tensors and temporal metadata are detached. There is no fitted normalization,
  reference-bank lookup, file access or model conditioning inside the loss.

The synthetic tests use explicit engineering settings (typically `floor=1e-12`,
`support_fraction=1e-8`, lags `[1,3]` and prescribed analytic bands). These are **not**
a selected or locked KS experiment configuration. Unit checks cover 401-frame
256/512 spatial layouts, but do not generate or validate a KS DNS dataset.

The implementation reuses the original band-coupling helper unchanged; it does
not register itself as original `cross_spectrum`. Future runner integration must
enforce train-only split provenance, normalized fields, reversible tensor layout,
information isolation, matched diffusion sampling and calibrated outer weights.
Returning a detached target does not by itself prove dataset provenance.

Tests also explicitly demonstrate an important failure mode: fixed per-mode
phase rotations, common rescaling and a DC offset can produce a near-zero B_SF
loss despite large MSE. Finite-difference/autograd agreement and an optimizer
step through a small trainable endpoint map establish a gradient path only—not
successful diffusion post-training or improved physics.

## Required comparisons and limits

Start with Data continuation, frozen diffusion Base, explicit KS PDE supervision,
and the applicable original A/C components. Include B_SF alone, A+B_SF, B_SF+C,
A+B_SF+C, and the A+C control. Report the lag-only and band-only ablations under a
declared selection budget. Label the triple `A+B_SF+C`, never unqualified original
ABC. Match sampling, data exposure, selection opportunities and stopping rules.

Both descriptors are invariant to a common spatial translation and to fixed
per-mode phase rotations applied throughout time. They therefore cannot establish
correct absolute localization or inter-mode phase coupling. Normalized coherence
also does not enforce the correct energy magnitude; constant scaling can leave it
unchanged. Reference support masks leave excluded modes unconstrained by that
component. MSE retention and independent diagnostics are essential, not optional.

Evaluate held-out spatial/temporal derivative errors, pattern localization and
PDE/energy-balance errors in addition to MSE. Spectrum and lag-coherence scores
overlap the training descriptors and cannot alone establish independent physical
improvement. Freeze case-specific endpoints and margins before fresh confirmation;
Kolmogorov's margins and success do not transfer automatically to KS.
