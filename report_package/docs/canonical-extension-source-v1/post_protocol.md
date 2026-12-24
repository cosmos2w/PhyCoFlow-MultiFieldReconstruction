# Canonical extension development post-training protocol v1

Recorded before production post-training, 2026-09-07. `post_settings.json` is the
executable specification. This is development, not fresh confirmation.

## Matched controls and selection budget

Require an authenticated completed Base with validation MSE at most half that of
observed-only interpolation. This engineering quality gate is not a claim of
convergence; all native/alignment learning curves remain reportable.

Use frozen Base, Data-only continuation, and PDE-residual continuation as controls.
Every child gets 300 updates, identical batches of four independent training ICs,
sensor masks, diffusion noise, retention timesteps and optimizer settings. Endpoint
gradients traverse all eight DDIM steps. Retain endpoint MSE plus 0.1 native
v-prediction loss in every arm. This is not the prior FlowOPD distillation trial.
Keep step zero; select a checkpoint every 50 updates by validation MSE, reporting
all no-op selections and all adverse outcomes.

On source seed 142, test each applicable family, each pair and the triple at
lambda = 0.01, 0.1 and 1.0. Give PDE the same grid. KS additionally tests the
lag-only and band-only B_SF components. Select one weight per arm using minimum
validation physical error among candidates whose MSE is within 5% of matched
Data. This 5% is an explicitly provisional development selection heuristic, not
an approved inferential non-inferiority margin. If all weights fail it, retain
the minimum-MSE failed candidate and label it; do not drop the arm.

Lock every selected weight and the best eligible coherence candidate, best single,
best proper subset and full combination before any development-test access.
Replicate those weights on sources 143--146 without reselecting weights. Each
source still selects its checkpoint using validation MSE under the fixed schedule.
Evaluation uses all 32 development-test ICs and two matched diffusion draws.
Brusselator uses fixed frames 1, 120 and 239; KS uses the whole trajectory.
Average frames/draws within IC before crossed source/IC bootstrap intervals.

## Objective definitions and calibration

The outer auxiliary is the equal mean of active calibrated families. Calibration
uses eight predeclared training batches from frozen Base, RMS parameter-gradient
norms relative to the retained Data objective, and fixed bounds [1e-12,1e12].
RMS includes sparse-but-real topology gradients; an all-zero family is explicitly
unavailable. No inactive term is silently removed and no combination silently
renormalized. Archive raw losses, gradient norms, scales and reference support.

KS: A is the self marginal distribution term on all times and a 64-point spatial
Fourier-resampled grid. B_SF is the approved 50/50 lagged complex coherence and
within-field cross-band squared energy correlation; no original cross-field B,
no derivative pseudo-fields and no added log-power term. Lags are 0.25, 1 and 4
physical time units; spatial bands contain modes 1--4, 5--8 and 9--16. B_SF uses
the native spatial FFT. C is self H0 super/sublevel Betti curves on 17 uniformly
selected spatial slices, 64 points each, with space periodic and time not wrapped.

Brusselator: A retains self, mutual and joint components. B uses equal contributions
of full-complex same-mode u/v coherence and cross-band u/v energy coupling on
the native spatial grid, reusing the current repository mechanism implementation.
This B is not B_F*: it has no log-power matching term. C uses existing self/mutual
H0/H1 curves on a Fourier-resampled 32-by-32 periodic spatial grid. A also uses
that coarse grid. Fixed normalized training units, reference-derived quantile
thresholds and existing projection-bank seeds are preserved.

All coherence references are paired dense training targets. This is neither a
sparse-only nor a label-free claim. Model conditioning uses only observations.
KS PDE computes time differences from the reconstructed trajectory. Brusselator's
PDE control alone receives paired finite-difference temporal labels; its reported
comparability therefore includes that explicitly privileged information contract.

## Physical characterization and claim boundary

KS's development selection error is the equal mean of normalized temporal-
derivative and curvature squared errors. Also report spatial gradients, energy,
production, dissipation, energy balance, mean field, spectrum, and native PDE
residual with its target discretization floor. Brusselator selects on unobserved-v
gradient squared error and additionally reports both fields' MSE/gradients/
Laplacians, reaction-rate and mean-concentration errors, positivity, fluctuation
spectrum and paired residual/integral balances.

Spectrum and topology/distribution descriptors overlap training information and
are not independent confirmations. MSE improvement alone, low residual alone,
or matching energy alone is insufficient to establish physical reconstruction.
No universal ABC necessity or unknown-PDE reliability follows from these tests.
Case-specific fresh-confirmation endpoints, tolerances and gates still require
the separately requested approval and a lock before fresh data release.
