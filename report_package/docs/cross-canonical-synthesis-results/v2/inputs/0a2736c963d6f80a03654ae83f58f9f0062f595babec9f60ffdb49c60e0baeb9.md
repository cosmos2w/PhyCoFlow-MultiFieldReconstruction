Locked confirmation of coherence post-training

## Abstract

This report displays the complete frozen canonical analysis: usefulness: PASS; pde_comparability: PASS; abc_increment: NOT PASSED. These decisions use the predeclared ordered, all-required endpoint rules. Later numerical passes cannot replace an earlier failed gate. PDE comparability means non-inferiority on named endpoints, not equality or superiority to every physical diagnostic.

The analysis includes 5 source models, 64 initial-condition trajectories, 3 interior frames and 2 diffusion draws, with all selected/final checkpoints retained. Intervals use 20,000 paired crossed source/trajectory bootstrap draws, seed 202709. Frames and diffusion draws are averaged within cells; pixels are not independent replications.

![Figure 1. Every primary numerical check. Points and lines show error changes and two-sided 95% intervals; black ticks mark strict upper-bound margins. Teal/red indicate individual numerical checks, not permission to bypass the ordered sequence. Undefined ratios cannot establish a gate.](ordered_checks.png)

## 1. Exact checks and engineering margins

Usefulness requires native-vorticity superiority, MSE non-inferiority at 5%, and enstrophy/dissipation guardrails at 10%, against Data. PDE comparability requires MSE below 5% and vorticity below 10% against both PDE controls. ABC increment requires vorticity superiority and the MSE/integral guardrails against both B and AB. Usefulness and increment also require actual nonzero updates on every source.

| Comparison / error | Point change [95% interval] | Upper bound | Check passed |
| --- | --- | --- | --- |
| B / Data: MSE | +0.03% [-0.23, +0.37] | <5% | yes |
| B / Data: Native vorticity | -2.53% [-4.29, -1.20] | <0% | yes |
| B / Data: Enstrophy | +4.22% [+1.45, +7.74] | <10% | yes |
| B / Data: Dissipation abs. | +0.28% [-8.83, +9.12] | <10% | yes |
| B / PDE_assisted: MSE | -0.50% [-1.09, +0.13] | <5% | yes |
| B / PDE_assisted: Native vorticity | +1.96% [+0.95, +3.08] | <10% | yes |
| B / PDE_static: MSE | -0.42% [-0.96, +0.11] | <5% | yes |
| B / PDE_static: Native vorticity | +1.64% [+0.60, +2.79] | <10% | yes |
| ABC / B: MSE | -0.07% [-0.32, +0.10] | <5% | yes |
| ABC / B: Native vorticity | +1.04% [+0.22, +1.81] | <0% | no |
| ABC / B: Enstrophy | -5.49% [-7.72, -3.34] | <10% | yes |
| ABC / B: Dissipation abs. | -0.43% [-8.66, +9.42] | <10% | yes |
| ABC / AB: MSE | +0.02% [-0.05, +0.09] | <5% | yes |
| ABC / AB: Native vorticity | +0.60% [+0.24, +0.99] | <0% | no |
| ABC / AB: Enstrophy | -1.20% [-2.23, -0.16] | <10% | yes |
| ABC / AB: Dissipation abs. | +0.92% [-2.85, +5.46] | <10% | yes |

Margins are engineering tolerances, not physical constants. A nonsignificant superiority comparison is not a non-inferiority result. These approximate percentile intervals with only five source models do not have an exact coverage guarantee; claim ordering does not remove that limitation.

## 2. Physical accuracy beyond MSE

![Figure 2. Every selected method versus selected Data. Negative error changes favor the method. Stars mark ordinary descriptive intervals excluding zero in either direction, not separate confirmatory discoveries. The color scale is symmetric and does not clip extremes. All 67 computed metrics are retained in the numerical archive and CSV exports.](selected_physics.png)

B versus Data, MSE: +0.03% [-0.23, +0.37].

B versus Data, Native vorticity: -2.53% [-4.29, -1.20].

B versus Data, Enstrophy: +4.22% [+1.45, +7.74].

B versus Data, Dissipation abs.: +0.28% [-8.83, +9.12].

Native-grid vorticity, common-support vorticity, integral errors and structure localization address different aspects of reconstruction. Better residual or high-frequency error alone is not universal physical recovery. B is the current full-complex spectral-relation/cross-band-covariance objective, not historical B_F*. ABC directly averages calibrated A/B/C losses; it is not FlowOPD specialist distillation.

## 3. Final-checkpoint sensitivity

![Figure 3. Selected checkpoints (teal circles) and final checkpoints (orange squares), each against Data at the same stopping policy. Base is unchanged. Final sensitivity is not a fallback test or replacement for an unfavorable selected result. All family methods, including selected no-ops, remain visible.](stopping_sensitivity.png)

The selected recipe was fixed using development data before this confirmation. A/C/AC step-zero selections are not successful refinements. Fixed-coefficient deletions and matched-exposure ensemble-size trials are separate development controls and do not justify swapping these checkpoints.

## 4. Source and cohort sensitivity

![Figure 4. B versus Data on the four primary/guardrail metrics: full aggregate, declared source cohorts, each source and every leave-one-source-out aggregate. These are descriptive sensitivities, not alternate source-selection rules. No source is removed from the main test.](source_sensitivity.png)

The first three source models participated in method selection. Sources 145/146 are limited additional-source replication, not a high-powered independent model cohort. Fresh trajectories avoid reuse of development states but do not erase method-selection history. The common crossed resampling keeps candidate/comparator pairing intact.

## 5. Control comparators and sensitivity margins

| PDE / baseline comparison | MSE | Native vorticity | Enstrophy | Dissipation abs. |
| --- | --- | --- | --- | --- |
| candidate_vs_base | -0.02% [-1.24, +1.15] | -2.12% [-3.23, -1.08] | -5.89% [-10.65, -0.23] | -7.83% [-15.04, -1.10] |
| pde_assisted_vs_data | +0.53% [-0.02, +1.09] | -4.40% [-6.31, -2.65] | +35.80% [+27.52, +44.72] | +40.32% [+20.78, +56.82] |
| pde_assisted_vs_base | +0.48% [-0.77, +1.70] | -4.00% [-5.66, -2.43] | +22.63% [+13.33, +31.44] | +28.98% [+13.46, +41.53] |
| pde_static_vs_data | +0.46% [-0.03, +0.95] | -4.10% [-5.98, -2.37] | +36.09% [+27.97, +44.47] | +40.40% [+21.01, +56.75] |
| pde_static_vs_base | +0.41% [-0.79, +1.60] | -3.70% [-5.37, -2.12] | +22.89% [+14.00, +31.03] | +29.05% [+13.84, +40.78] |

PDE-versus-Data/Base effects are retained so that comparability cannot be interpreted as matching a universally superior oracle. In particular, adverse integral errors remain scientific evidence even when PDE vorticity improves.

| MSE / PDE-vorticity margins | Usefulness | PDE comparison | ABC increment |
| --- | --- | --- | --- |
| 0% / 0% | not passed | not passed | not passed |
| 0% / 5% | not passed | not passed | not passed |
| 0% / 10% | not passed | not passed | not passed |
| 2% / 0% | pass | not passed | not passed |
| 2% / 5% | pass | pass | not passed |
| 2% / 10% | pass | pass | not passed |
| 5% / 0% | pass | not passed | not passed |
| 5% / 5% | pass | pass | not passed |
| 5% / 10% | pass | pass | not passed |

The primary margins remain 5% MSE and 10% PDE-vorticity. Tighter alternatives are displayed without retrospective margin selection. Integral guardrails remain 10% throughout.

## 6. Scope, next systems and reproducibility

| Checkpoint | Frozen step by source |
| --- | --- |
| A | 142: 0; 143: 0; 144: 0; 145: 0; 146: 0 |
| AB | 142: 150; 143: 150; 144: 150; 145: 150; 146: 150 |
| ABC | 142: 150; 143: 150; 144: 150; 145: 150; 146: 150 |
| ABC_final | 142: 200; 143: 200; 144: 200; 145: 200; 146: 200 |
| AB_final | 142: 200; 143: 200; 144: 200; 145: 200; 146: 200 |
| AC | 142: 0; 143: 0; 144: 0; 145: 0; 146: 0 |
| AC_final | 142: 200; 143: 200; 144: 200; 145: 200; 146: 200 |
| A_final | 142: 200; 143: 200; 144: 200; 145: 200; 146: 200 |
| B | 142: 150; 143: 150; 144: 150; 145: 150; 146: 150 |
| BC | 142: 150; 143: 150; 144: 150; 145: 150; 146: 150 |
| BC_final | 142: 200; 143: 200; 144: 200; 145: 200; 146: 200 |
| B_final | 142: 200; 143: 200; 144: 200; 145: 200; 146: 200 |
| Base | 142: 1500; 143: 1500; 144: 1500; 145: 1500; 146: 1500 |
| C | 142: 0; 143: 0; 144: 0; 145: 0; 146: 0 |
| C_final | 142: 200; 143: 200; 144: 200; 145: 200; 146: 200 |
| Data | 142: 150; 143: 150; 144: 150; 145: 150; 146: 150 |
| Data_final | 142: 200; 143: 200; 144: 200; 145: 200; 146: 200 |
| PDE_assisted | 142: 150; 143: 150; 144: 150; 145: 150; 146: 150 |
| PDE_assisted_final | 142: 200; 143: 200; 144: 200; 145: 200; 146: 200 |
| PDE_static | 142: 150; 143: 150; 144: 150; 145: 150; 146: 150 |
| PDE_static_final | 142: 200; 143: 200; 144: 200; 145: 200; 146: 200 |

Brusselator/KS extension is conditional on the primary usefulness and joint PDE-comparability gates. ABC-increment failure limits claims that all three families are needed; it is not alone a stop for extension if the first two gates pass. Canonical success cannot establish performance in an unknown-PDE complex system without application-specific evidence.

The Re=30 and sensor/noise conditions are separately labeled descriptive transfer studies, not alternate chances to pass the canonical test. Re=60 remains withheld after failed DNS screens. No forecasting, kl_only or 512-grid reconstruction claim is made. Numerical refinements and independent metrics reduce specific caveats, not every possible modeling uncertainty.

This presentation does not recompute decisions, resample intervals or select methods. The complete input analysis is copied byte-for-byte, with all metrics and provenance preserved. Locked source, checkpoint, data and code hashes are recorded in the original analysis and evaluation receipts. Analysis SHA256: 3753f763996543645fa76f16c0930a02643abf706d54206604b9ca383fb74751.
