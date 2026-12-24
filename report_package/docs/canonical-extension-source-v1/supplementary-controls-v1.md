# Supplementary physical-resolution and interpolation controls

Recorded during the initial source-142 development sweep, before inspecting
development-test results and before running these supplementary controls.
Primary native-grid endpoints, post-training settings and selections stay frozen.

Why: the first KS calibration shows a very large native fourth-derivative PDE
gradient. This motivates checking whether comparisons are driven by high-spatial-
frequency reconstruction noise. It does not establish that this is the only cause.

1. Report the same physical metrics on common spatial Fourier grids, 32 and 64
   for KS and 64 and 128 for Brusselator. Do not transform KS time periodically.
   Report prediction/reference power fractions outside each retained spatial band.
   These supplementary metrics never replace a failed native primary endpoint.
2. Add a KS observation-only deterministic control: Fourier interpolation in space
   and nonperiodic, not-a-knot cubic interpolation in physical time, then exact
   observation restoration. It has no fitted weights, PDE inputs or dense labels.
   This is a stronger interpolation check than the conditioning bilinear baseline.
3. Add observation-preserving spatial smoothing of the matched Data-continuation
   output. KS candidate spatial grids: 16, 32, 64; Brusselator: 32, 64, 128.
   Select a grid on source-142 validation using the same development physical-error
   ranking and 5% MSE heuristic. Preserve failed constraints. Lock the grid before
   supplementary test evaluation and replicate it without reselecting on other
   sources. This is a deterministic non-PDE control, not a coherence specialist.

Use the same sensor masks, two sampling draws, complete IC cohorts and frame sets
as the original evaluation. All supplementary output has separate mode, grid,
source-code, checkpoint, dataset and normalization identity/checksum metadata.
The native metric values must reproduce the original evaluation before the
common-band metrics are added. Store fixed first-two-IC examples for transparent
visual comparison; do not choose visually favorable examples afterward.

This is an explicitly supplementary development sensitivity analysis, not an
additional confirmatory claim, a changed PDE discretization or permission to
reinterpret a failed native-grid comparison as success.
