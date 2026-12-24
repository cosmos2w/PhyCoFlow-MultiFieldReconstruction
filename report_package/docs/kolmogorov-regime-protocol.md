# Shifted-Reynolds zero-shot data and numerical validation

Status: prospective data-generation and solver-audit protocol. No reconstruction
model has been evaluated on these shifted regimes. This does not replace the
separate Re=40 confirmation test or its claim gates.

## Data and information contract

Generate **32 held-out trajectories at Re=30** using initial seeds 61000–61031,
and **32 at Re=60** using seeds 62000–62031. Keep forcing `sin(4y) e_x`, the
endpoint-free 2pi-periodic square, 256-by-256 primary grid, burn-in 40, recorded
duration 30, saved interval 0.5 and primary solver step 0.005. Each corpus has
61 frames, empty train/validation splits and an exhaustive test split.

The new versioned `regime_dataset.py` is based on the validated confirmation
writer and uses the unchanged ETDRK4 solver with an explicit Reynolds argument.
Copy mean/std exactly from the existing Re=40 development training corpus. Do not
estimate normalization from the shifted fields or use these corpora for adaptation.
Reject initial seeds overlapping the development, legacy pilot, existing numerical
refinement, interrupted-development, or fresh Re=40 confirmation corpora. Preserve
generator/solver source text, runtime versions, conditions, seed exclusions, full
file checksums and exact interrupted-resume identities.

The separate `RegimeData` reader verifies the declared Re against metadata and
every stored condition, requires the known forcing and physical grid, keeps source
normalization and rejects training batches. It reuses the existing observation and
stress batching. The original Re=40 reader remains unchanged and restrictive.

All reconstruction weights and auxiliary choices must remain fixed from the Re=40
development protocol. The model receives sparse observations, not the target
Reynolds number or DNS temporal labels. Those labels may be used to evaluate the
correct shifted momentum residual. The existing momentum provider already reads
Re from batch conditions; analytic Re=30/60 tests verify this. `regime_metrics.py`
recomputes dissipation errors at the requested Re while preserving the Re=40
metrics exactly. Do not silently evaluate Re=30/60 dissipation with viscosity 1/40.

## Matched numerical refinements

For the first **12 seeds in each shifted corpus**, additionally generate:

- 256-by-256 at step 0.0025, to assess time-step sensitivity.
- 512-by-512 at step 0.0025, to assess spatial sensitivity at the same finer step.

Keep initial seeds, analytic perturbations, burn-in, final time and saved times
matched. These paired refinements deliberately reuse their corresponding primary
seeds; they are not extra independent trajectories. They still exclude all earlier
development and Re=40-confirmation seeds. Copy the same source normalization even
at 512 resolution. A 512-grid DNS refinement is not a 512-grid reconstruction model.

Audit every saved frame of the 12 matched trajectories. Compare primary with
half-step fields, and half-step fields with Fourier-restricted 512 fields on the
256 grid, using the existing periodic resampling convention. Report per-trajectory
and pooled velocity/vorticity relative errors, spectra, integral diagnostics and
maxima; use the actual Re for dissipation. Validate identical time arrays, seeds,
parameters and finite stored fields/derivatives first.

Before reconstruction evaluation, require mean velocity and vorticity relative-L2
discrepancies no larger than 1%, and each of their per-frame maxima no larger than
5%, for both refinement comparisons in each regime. These are numerical-screening
tolerances, not proof of exact DNS or statistical independence. Report actual
numerical error relative to the observed reconstruction effect scale. If screening
fails, preserve the failed dataset/audit and prepare a finer explicitly versioned
reference before making shifted-regime reconstruction claims; do not loosen the
tolerances based on model outcomes.

## Claim boundary

DNS generation/auditing is preparation and can overlap Stage II training without
opening reconstruction outcomes. Use separate regime-labeled evaluation outputs,
with paired source/trajectory uncertainty and all unfavorable physical changes.
This tests zero-shot transfer across two nearby Reynolds numbers, not universality
across turbulence, forcing families or unknown physical systems. Final confirmation
analysis, sensor/noise stress and ensemble sensitivity remain separate requirements.
