# KS residual-diffusion source trial v1

Development trial authorized by the user's “OK, resume the goal” after the
separately versioned adapter and critical tests were proposed. Existing sources
and reports are preserved. No new baseline success or confirmation claim is made.

## Model and information contract

Learn standardized residuals `r = (u_normalized - I(observations)) / s`, where I
is the repository's Fourier-space/nonperiodic-cubic-time interpolator and s is
the uncentered RMS over **all 192 training trajectories only**. The denoiser sees
the observation-derived interpolation and sensor mask, never dense targets or
PDE labels as conditioning. Residual values at observed locations are zero;
decoded full-field samples exactly restore the original sensor values. The
zero-residual control is deterministic interpolation, not relabeled diffusion.

The U-Net, v-prediction objective, periodic-space/nonperiodic-time convolutions,
DDIM sampler, source training loop and full-field evaluator reuse the repository
implementations. New code is isolated under `cases/canonical_residual/`; executed
canonical and Kolmogorov modules are not changed. Source identities bind the
adapter, interpolation dependencies, calibration, data and configuration.

## First bounded trial

- Source seed 142; existing 256-IC development dataset and audited numerical solver.
- 401 by 256 trajectories, identical 4-by-4 sensor stride; 192 train / 32 validation
  / 32 development test. This trial evaluates validation only.
- 8,000 Native updates, 1,500 Base updates; batch four; existing architecture and
  learning rates (Native 2e-4, Base 2e-5), checkpoint/validation every 250 updates.
- Eight DDIM steps for the first source trial, holding inference cost fixed to
  isolate the residual parameterization. The earlier full-field 16-step result
  remains a separate comparison; a residual sampler sweep is not yet promoted.
- Native loss is standard v-prediction MSE on standardized residuals. Base loss is
  `full_field_MSE + 0.1*s^2*native_loss`. The factor s^2 explicitly converts the
  retained native loss to full-field units. The scalar objective equals
  `s^2*(residual_MSE + 0.1*native_loss)`. This algebra does **not** imply exact
  optimizer invariance, since Adam epsilon and gradient clipping have scales.
- Keep raw/EMA validation-MSE checkpoint selection and step-zero candidates from
  the existing trainer. No physics-based checkpoint re-selection after inspection.

## Evaluation and decisions

After each completed phase: all 32 validation ICs, two draws, complete trajectories;
same source noise/mask contracts and all native physical metrics. Include the
strong interpolant explicitly. Native and Base are separate checkpoints. Report
training time, source cost, NFE, no-ops and failures, not just a selected outcome.

A development competitiveness screen asks whether Base MSE and derivative-composite
error are each at most 1.05 times the strong interpolation control. This is an
engineering selection heuristic, **not a new confirmation noninferiority margin**.
Failure is retained and reviewed; it does not authorize changing sensors or test
data. Do not transfer positive conclusions from historical weak-source comparisons.

Only after establishing source strength should a newly recorded matched
Data/PDE/coherence search use this source. All arms must share its residual-unit
retention convention and inference contract. Original B remains omitted for KS;
B_SF is the applicable spectral family. Forecasting and kl_only remain deferred.

## Execution and compute boundary

Launch Native first within verified GPU headroom. Full-gradient Base alignment
must not overlap an unsafe memory load; sequence it after legacy training workers
finish, or use a separately authorized project allocation. Persist optimizer
checkpoints and exact commands. Do not restart live workers or use another
user-owned allocation merely because it appears in the scheduler listing.
