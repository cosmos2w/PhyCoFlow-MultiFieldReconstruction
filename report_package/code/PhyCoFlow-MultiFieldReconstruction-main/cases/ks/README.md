# KS Quasi-Super-Resolution Case

Uniform sparse samples in both time and space condition reconstruction of the complete `[401,256,1]` trajectory. Temporal and spatial ratios are independent; the default is `(4,4)`. This is not future forecasting.

Named sensor configs cover `(time,space)` ratios `(2,4)`, `(4,4)`, and `(4,8)`. Point models flatten the state to `(t,x)` tokens; grid adapters retain the full reversible `[time,x]` logical shape.

The Phase-7 gate reconstructed the exact 401×256 query state for both `(2,4)` and `(4,8)` protocols through `evaluate-run`. Reports include errors aggregated independently over time and space plus temporal- and spatial-derivative MSE. `configs/posttrain/global_distribution_reference.yaml` enables only the valid single-field marginal component.

## Single-field B_SF prototype

Original cross-field B remains inapplicable to this one-field case. The separately
named `single_field_spectrum.py` implements `single_field_spectrum_v1` (B_SF):
equal-weight lagged complex spatial-Fourier coherence and within-field cross-band
energy coupling. It uses paired training references, never a `(u,u)` field pair
or periodic wrapping of time. Import `single_field_components` from this case
module and pass normalized `[batch,time,x]` prediction/reference tensors plus
explicit `times`, `domain_length`, `lag_steps`, `band_edges`, `floor` and
`support_fraction`. It returns differentiable `lag`, `band`, `total` losses and
JSON-safe `diagnostics`; references are detached.

This loss primitive is integrated into the separately versioned
`cases/canonical_extension` diffusion development runner; it is not an enabled
generic CLI/config family or a completed confirmatory KS experiment. Existing
configs above are unchanged. The detailed
[approved definition and integration limits](../../../../docs/ks-single-field-coherence-v1.md)
explain support rules, numerical floors and mandatory train-only provenance.
Tests in `tests/test_ks_single_field_spectrum.py` include independent analytic
oracles, finite-difference gradients, an optimizer-step fixture, and full
401×256/512 tensor layouts. Coherence agreement alone is not evidence of correct
MSE, absolute localization, energy magnitude, or PDE/energy balance.

## Canonical diffusion development study

The current audited 256-point dataset, five-source training and coherence/PDE
comparison use the [versioned source and post-training protocol](../../../../docs/canonical-extension-source-v1/README.md).
The [live progress note](../../../../docs/canonical-extension-progress-2026-09-07.md)
distinguishes completed numerical work from ongoing reconstruction experiments
and records the stronger Fourier/cubic interpolation caveat.

The general case factory now exposes the case-local `KSSpaceTimePhysics` provider
for explicit PDE residual evaluation. Original cross-field B remains disabled;
the general factory does not silently substitute B_SF for it.
