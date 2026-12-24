# Next-stage implementation proposal: Brusselator and KS

The fresh Kolmogorov usefulness and joint PDE-comparability prerequisites passed;
see `canonical-extension-gate-v1.json`. ABC increment failed, limiting necessity
claims but not the approved extension. This is a proposal for the next code phase,
not a claim that either new case has been trained or validated.

## Reuse and public interfaces

Preserve the existing case contracts and historical dataset identifiers. Build
explicitly versioned generator/audit entrypoints from the workspace notebooks,
returning the repository's existing HDF5 schema and an immutable generation/audit
manifest. Keep the existing reader and model-adapter interfaces where applicable;
add case-local physics/diagnostic provider factories rather than changing the
meaning of older artifacts. Any changed resolution or data distribution receives
a new dataset ID and new checksum, not the absent historical payload's hash.

For Brusselator, retain true u/v fields and the declared sparse-u-to-full-u/v task,
with reverse-field observations as a separate diagnostic. Its periodic PDE provider
already exists and requires explicitly labeled paired temporal context. Reuse that
information contract; do not let dense context enter the reconstruction model.

For KS, retain the single physical u field and complete space-time interpolation
task. Space is periodic; the finite time interval is not. Add and test a genuine
differentiable KS residual provider; no such case-local provider was found. The
existing cross-spectrum family requires distinct field pairs, so it cannot be
applied unchanged. The user has now approved omitting original B and developing a
separately named single-field variant. See `ks-single-field-coherence-v1.md` for
the approved B_SF definition, interface and tests. The case-local loss prototype
is implemented and behavior-tested, but is not yet a trained or physically
validated KS method. Do not silently invent
measured derivative channels or claim unchanged full ABC coverage.

## Behavior-first tests before production runs

1. Generator reproducibility, explicit independent initial-condition IDs, complete
   finite HDF5 shapes, and train-only normalization. No adjacent-window splitting
   presented as independent trajectories. Identical continuous initial fields must
   be used for matched numerical refinements; resolution-dependent white-noise
   arrays cannot be mistaken for the same initial condition across grids.
2. Numerical operators and analytic limiting cases; time-step/spatial refinement;
   case-specific integral-balance checks and transparent failure. Fix the numerical
   audit criteria before production outcomes. Long chaotic KS trajectories need
   a justified distinction between short-time pathwise convergence and statistical
   convergence, not retrospective relaxation after trajectory decorrelation.
3. Observation/model information isolation, faithful logical layouts, exact intended
   sensor consistency, and no periodic wrap across the KS time endpoints.
4. Applicable coherence components only; stable gradients, train-only references,
   explicit inactive/no-op terms, and matched Data/PDE reconstruction sampling.
5. Complete trajectory-aware evaluation, cache integrity, and retention of all
   adverse physics diagnostics, method choices and source seeds.

## Scientific endpoints and locks

Use validation-only method selection and separate fresh confirmation for each case.
Keep Data continuation, frozen diffusion Base and explicit PDE post-training as
controls. Do not assume Kolmogorov's margins or vorticity endpoint transfer to
different systems. The initial endpoint candidates are unobserved-field/gradient
accuracy, pattern localization and reaction/integral balances for Brusselator;
space/time derivative accuracy, energy balance, spectrum and structure statistics
for KS. Some descriptors overlap coherence losses and must not be portrayed as
independent confirmations. Final endpoint lists, margins and selection budgets
must be agreed and frozen before each new confirmation, with no favorable-result
selection afterward.

The research/TDD workflow calls for settling these interfaces and priority behaviors
before new case implementation. The present turn implemented and verified the
approved Kolmogorov report/decision/evaluation path; this next phase still needs its
case-specific scientific contract. The KS applicability decision is resolved;
the single-field implementation contract is approved and its loss prototype is
implemented. Dataset validation, runner/PDE integration, selection budgets and
case-specific confirmation endpoints still remain.
