# Stage-I spectral mechanism protocol v1

Fixed before new ablation training/results; implementation approved 2026-09-05.

Reuse source seeds 142/143/144 and their immutable Base checkpoints. Primary
development sweep uses seed 142; all 16 factorial arms are prespecified for
replication rather than selecting favorable factor contrasts. No fresh test data
are opened during this stage. Existing test data are not used for selection.

## Loss and factors

Let S be a Fourier support, P log-power discrepancy, Q normalized same-mode
cross-field discrepancy, and R normalized cross-band energy-coupling discrepancy.
The raw loss is `0.5*Q + 0.5*power_enabled*P + 0.5*band_enabled*R`.
There is no division by the number of enabled components.

- Support: `restricted` is `|kx|,|ky| < 16`, excluding zero; `full` is every
  nonzero FFT mode, including the historical even-grid boundary modes. Both use
  FFT of the original full-grid fields, not separate graph bases or interpolation.
- Same-mode statistic: `complex` compares C directly; `magnitude` compares |C|^2.
  C is the batch-mean cross-spectrum divided by the geometric mean auto-powers.
- Power: off/on. Compare batch-mean auto-powers in log space with floor 1e-12.
- Bands: off/on. Fixed radial intervals [0,4), [4,12), [12,infinity), intersected
  with S. Sum modal powers per sample/field/band. Compare squared normalized
  cross-band energy covariances across distinct bands and field pairs; use the
  existing graph-family statistic with epsilon 1e-12. No reference-selected bands.
- Same-mode mask requires both reference powers above 1e-12 and 1e-8 times their
  respective maximum power on S. Denominator power-product floor is 1e-24.
- All ensemble statistics use four distinct training trajectories, fields u/v/p
  in source model units. Differentiation is with respect to predictions only.

The 2x2x2x2 factorial contains 16 arms. Add full-grid power-only (`0.5*P`).
Full/complex/power-on/bands-off is the historical B_F* anchor and must agree in
loss and gradient with the untouched implementation; it is not an extra unique
factorial arm. Original graph B and B_energy remain external comparators, not
an isolated basis-effect test.

## Optimization and calibration

Primary matrix uses the SAME frozen per-source historical B_F* family scale for
every arm, loaded from that source's existing training-only calibration. Preserve
lambda=0.1, endpoint MSE + 0.1 native diffusion loss, AdamW lr=1e-5, weight decay
1e-4, clipping=1, 200 updates, batch/noise schedules, and validation every 50 steps.
Reproduce the historical anchor and Data control to check the adapter contract.
Source selection remains validation MSE including step zero. Keep last checkpoints
as a separately reported fixed-step sensitivity analysis.

Because gradient size is part of changing an objective, a second, separately
labeled sensitivity matrix will calibrate each arm to the retention gradient
using the SAME three historical training batches. Record all raw norms, floor
and clipping behavior. Do not present this as the fixed-coefficient factorial.
Use identical update counts and data exposure; report wall time separately.

## Evaluation and interpretation

Evaluate three validation frames and two draws per trajectory, full-grid and
common-64-support metrics, using the existing immutable evaluation contract.
Report all 16 arms, four prespecified factor contrasts averaged over the other
factors, and interactions as exploratory. Show raw and calibrated gradient norms.
Do not declare superiority from a single primary-seed result.

The family-scale comparison is a mechanism test, not an expanded hyperparameter
search competing with PDE. Stage II separately freezes matched tuning budgets.
Any unsupported component, nonfinite loss, changed source or resume mismatch
must fail visibly; do not drop a failed arm silently.

Preserve old scripts, reports and checkpoints. New profile:
`post_mechanism_v1/<factor-name>/B_fourier_w0.1/`; Data uses its own new profile.
Save protocol/config/calibration hashes and the source snapshot before launch.

## Smoothing and structure controls (fixed before their evaluation)

For frozen Base and matched Data, compare identity and sharp periodic Fourier
low-pass masks `|kx|,|ky| < c` with c in {8,16,32,64}. Evaluate each mask both
without and with final exact reimposition of the existing sparse observations.
Identity is one control, not two. Report observation discrepancy in model units
and every existing physical diagnostic. Validation selects minimum vorticity
error subject to MSE <=1.05 times unfiltered Data; preserve all candidates.

Additional spatial diagnostic: signed vorticity-excursion overlap error, averaged
over positive and negative excursion sets, at thresholds 1 and 2 times the existing
training-only vorticity RMS. For each sign, error is one minus intersection/union;
two empty sets have error zero. Report full-grid and common-64-support versions.
Also report the contribution of reference-tail regions (|omega_ref| > 2*train_RMS)
to vorticity relative L2 error, normalized by total reference vorticity energy,
and reference tail fraction. This is not conditional-tail RMSE and does not reward
removing the reference tail from the evaluation mask. No thresholds are selected
using validation or test outcomes.

## Numerical-reproduction audit

The first current GPU Data/anchor repetitions select the same step (150) as the
historical runs, but are not bitwise-identical parameter reproductions. Selected
validation-MSE relative differences are below 0.001%; this observation does not
identify the cause. CPU fixture optimizer/resumption equivalence is exact.
Use current rerun Data as the primary matrix denominator. Add two same-source,
same-seed Data/anchor engineering repetitions to quantify numerical variability;
these are NOT additional independent training seeds. Do not interpret changes
comparable to this variability as established mechanistic effects.
