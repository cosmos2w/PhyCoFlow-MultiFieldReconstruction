Coherence post-training for canonical sparse reconstruction

KS and Brusselator | Development results and scientific limitations

## Abstract and claim boundary

Presentation revision v3 preserves the archived outcomes and figures; it qualifies search budgets, topology/resolution and the source-142 baseline comparison, and repairs pagination.

This report evaluates fixed-source diffusion post-training across 5 initialization seeds and complete held-out development IC cohorts. We compare retained-data continuation, applicable data-driven coherence terms and explicit PDE supervision. We preserve single-family, paired and three-family candidates, selected zero-update checkpoints and unavailable source cohorts. These are development results: PDE comparability is not established as a fresh confirmatory claim. Nominal bootstrap intervals do not establish universal ABC necessity or reliability in an unknown-PDE system.

ks: validation-selected candidate A+C; held-out development MSE change versus Data -2.35% [-9.27, +4.56]; primary physical-error change +1.96% [-4.21, +10.12]. Versus PDE, primary physical-error change +19.14% [+5.04, +30.07].

brusselator: validation-selected candidate B; held-out development MSE change versus Data +1.84% [-1.68, +6.18]; primary physical-error change +123.69% [-7.68, +282.19]. Versus PDE, primary physical-error change +132.24% [-5.34, +299.47].

## 1. Scientific design and information contracts

The initiating PhyCoFlow objective is to improve sparse reconstruction with three data-driven post-training families, test comparability to explicit PDE supervision on canonical systems, and only then assess unknown-PDE applications using independently meaningful physical measurements. Reconstruction is not forecasting. Each IC is a split unit; time frames, grid points and diffusion draws are not independent ICs.

Every arm starts from the same completed Base within a source seed. Native training uses conditional v-prediction; Base aligns the eight-step DDIM endpoint with dense training targets. Post-training retains endpoint MSE and 0.1 native loss. All children share update budgets, optimizer settings, sensor masks, sampled batches and denoising seeds. This is the repository endpoint-alignment recipe, not FlowOPD distillation. The original cross-field B is inapplicable to KS and is never relabeled as valid.

| Family | KS | Brusselator |
| --- | --- | --- |
| A | Self marginal distribution | Self, mutual and joint distributions |
| B / B_SF | B_SF: equal lagged complex coherence and within-field band-energy coupling | Equal full-complex u/v same-mode coherence and cross-band energy coupling; no added log-power term |
| C | Self H0 on periodic spatial slices; no time wrap | Self and mutual H0/H1 on a periodic spatial raster |
| PDE control | Time derivative from reconstructed trajectory | Explicitly privileged paired finite-difference time labels |

Coherence uses paired dense training references in fixed training-normalized units; it is not sparse-only, label-free or PDE-supervised. Calibration uses training-only RMS parameter-gradient norms from frozen Base; outer combinations average calibrated families equally. Missing support and all-zero calibration gradients remain explicit. B_SF has known amplitude/DC/static-phase blind spots; its descriptors alone cannot certify physical correctness.

Each production dataset contains 256 independent initial-condition realizations with 192/32/32 train/validation/development-test splits. KS has 256 spatial points on a periodic length-60 domain and 401 saved frames from t=50 to 150 (spacing 0.25). Its sparse contract observes every fourth time and spatial index, including time endpoints: 6,464 observations per trajectory. Brusselator has a 256 by 256 periodic length-20 square, A=1, B=3, Du=1 and Dv=0.1, with 241 frames from t=0 to 12. Each snapshot observes 128 u values and no v values. Evaluation covers all 32 held-out ICs, two draws and, for Brusselator, frames 1, 120 and 239.

The conditional diffusion U-Net has base width 32, channel multipliers 1/2/4/4, one residual block per level and no attention. Native training uses 1,000 diffusion timesteps; reconstruction uses eight DDIM steps. Conditioning and exact observation restoration use only sparse measurements. The Brusselator snapshot model receives no physical-time input; this is a stated limitation of the fixed conditioning contract, not proof that all useful observation-side information has been exploited. Numerical generation and 512-resolution convergence checks are documented in the separate dataset report.

Training-resolution and gradient contract: KS A/C use a 64-point spatial projection and C uses 17 time slices; Brusselator A/C use 32 by 32 fields. PDE supervision and the native physical endpoints retain 256 spatial resolution. C reports hard topology discrepancies but propagates a straight-through surrogate gradient, not the exact derivative of the hard score. Positive gradient activity does not establish improved physical reconstruction.

## 2. Frozen sources and baseline strength

![Figure 1. Full predeclared source-training learning curves, including step zero. Curves show best validation MSE under the raw/EMA checkpoint rule. The dashed conditioning-interpolation comparator is not a claim to be the strongest possible non-neural reconstruction baseline.](source_learning.png)

Production source budgets are 8,000 native updates and 1,500 endpoint-alignment updates, with five seeds 142--146. The release gate requires Base to beat observed-only conditioning interpolation by at least a factor of two. Passing this gate is neither proof of optimization convergence nor state-of-the-art reconstruction. Stronger deterministic controls and common-band comparisons must also be considered.

Source-142 validation limitation: the observation-only Fourier-space/cubic-time control has validation MSE 1.24203e-06, versus 1.62797e-05 for source-142 diffusion Base (13.11 times the interpolation error). This prevents calling the diffusion source competitive with the stronger deterministic control. A new source-strengthening trial is a separate design decision, not a silent change to this study.

## 3. Selection, replication and uncertainty

Strategy-level search limitation: each individual arm receives three lambda candidates, but selecting the best of seven coherence singles/pairs/triple uses 21 candidates against three PDE candidates. The archived search matches opportunities per arm, not between best-coherence and PDE strategies. KS B_SF component ablations are excluded from that primary selector. These historical results cannot establish comparability to an equally tuned PDE strategy. New-source studies require a prospectively matched strategy budget and matched Data controls for additional optimization choices.


Source 142 screens lambda = 0.01, 0.1 and 1.0 for every applicable arm, including PDE, with 300 matched updates and checkpoint selection every 50 updates by validation MSE. A weight is selected by validation physical error subject to the provisional 5% MSE heuristic relative to Data; a failed arm is retained at minimum MSE. Weights and representative roles are locked before test access and replicated without reselecting weights on sources 143--146. The heuristic is not an approved fresh-confirmation non-inferiority margin.

All reported relative contrasts use 20,000 paired crossed source/IC bootstrap draws and the existing two-sided 95% percentile convention. Frames and diffusion draws are averaged within IC first. Intervals are nominal exploratory summaries, not multiplicity-adjusted tests or exact finite-source coverage. With one source they are conditional on that source; five sources still provide limited model-seed uncertainty.

## 4. Post-training comparisons under the archived search

![Figure 2. Held-out development contrasts for all fully covered selected arms. Left: MSE versus Data continuation. Right: the case-specific physical endpoint versus PDE continuation. Negative is lower error. Missing comparisons are displayed as unavailable; crossing or not crossing zero does not constitute a fresh-confirmation verdict.](selected_contrasts.png)

| Arm | Selected lambda | Validation MSE heuristic | Selected updates by source |
| --- | --- | --- | --- |
| ks PDE | 1 | pass | 142:250, 143:250, 144:250, 145:250, 146:0 |
| ks B_SF | 0.01 | pass | 142:50, 143:250, 144:250, 145:50, 146:50 |
| ks A | 0.01 | pass | 142:50, 143:250, 144:250, 145:200, 146:50 |
| ks C | 1 | pass | 142:200, 143:50, 144:200, 145:200, 146:50 |
| ks A+B_SF | 0.01 | pass | 142:50, 143:250, 144:250, 145:200, 146:50 |
| ks A+C | 1 | pass | 142:200, 143:150, 144:250, 145:200, 146:50 |
| ks B_SF+C | 0.01 | pass | 142:50, 143:250, 144:250, 145:200, 146:50 |
| ks A+B_SF+C | 0.01 | pass | 142:50, 143:250, 144:250, 145:200, 146:50 |
| ks B_SF_lag | 0.01 | pass | 142:50, 143:250, 144:250, 145:50, 146:50 |
| ks B_SF_band | 0.01 | pass | 142:50, 143:250, 144:250, 145:50, 146:50 |
| brusselator PDE | 1 | pass | 142:150, 143:50, 144:0, 145:50, 146:50 |
| brusselator B | 1 | pass | 142:150, 143:50, 144:150, 145:0, 146:0 |
| brusselator A | 0.01 | pass | 142:150, 143:150, 144:200, 145:150, 146:0 |
| brusselator C | 0.1 | pass | 142:300, 143:50, 144:200, 145:50, 146:0 |
| brusselator A+B | 0.1 | pass | 142:150, 143:150, 144:200, 145:150, 146:0 |
| brusselator A+C | 0.1 | pass | 142:150, 143:50, 144:200, 145:50, 146:200 |
| brusselator B+C | 1 | pass | 142:0, 143:0, 144:0, 145:0, 146:0 |
| brusselator A+B+C | 0.01 | pass | 142:150, 143:150, 144:200, 145:200, 146:150 |

Zero-update selections are true no-ops and are not discarded. Entirely inactive specialists and source-cohort gaps are listed in analysis.json. No full-cohort confidence interval is computed by silently dropping a missing source. The highest-performing single term need not be the full combination; necessity of all three terms requires its own incremental test.

## 5. Physics beyond MSE

![Figure 3. Native-grid physical characterization versus matched Data continuation, including adverse outcomes. Cell text is the untruncated percentage change; color saturates at +/-30%. Undefined ratios remain undefined and their absolute differences are retained in contrasts.csv. Spectrum overlap with a trained descriptor is not independent physical confirmation.](physical_characterization.png)

KS physical characterization includes temporal derivatives, curvature, spatial gradients, energy, production/dissipation, energy balance, mean field and native residual with its target discretization floor. Brusselator emphasizes gradients of the unobserved v field, alongside both fields' MSE, gradients/Laplacians, reaction rates, concentration means, positivity and paired residual/integral balances. Residuals using privileged time labels must not be described as label-free measurements.

Matching marginal distributions, spectral relationships or topology does not guarantee correctly localized or evolving fields. Common-spatial-band checks and non-PDE smoothing controls are separate sensitivity analyses: they can expose grid-noise effects but cannot replace a failed native primary endpoint. No evidence in this report establishes forecasting skill, parameter-distribution transfer, a universal optimum for lambda, or reliable unknown-PDE reconstruction.

## 6. Stronger controls and spatial-resolution sensitivities

![Figure 4. Supplementary native-grid comparisons versus matched Data continuation, including the deterministic observation-preserving smoothing control and KS Fourier/cubic interpolation when available. Error bars are nominal paired development intervals. These controls are not coherence specialists; favorable filtered metrics cannot replace the native primary endpoint.](supplementary_physics.png)

| Case | Method | Physical endpoint | Mean error | Error / Data |
| --- | --- | --- | --- | --- |
| ks | Base | derivative_composite | 0.053327 | 1.187 |
| ks | Base | common32_derivative_composite | 0.0001755 | 1.12 |
| ks | Base | common64_derivative_composite | 0.00031148 | 1.17 |
| ks | Data | derivative_composite | 0.044938 | 1 |
| ks | Data | common32_derivative_composite | 0.00015672 | 1 |
| ks | Data | common64_derivative_composite | 0.00026634 | 1 |
| ks | PDE | derivative_composite | 0.038458 | 0.8558 |
| ks | PDE | common32_derivative_composite | 0.00015786 | 1.007 |
| ks | PDE | common64_derivative_composite | 0.00026905 | 1.01 |
| ks | A+C | derivative_composite | 0.045818 | 1.02 |
| ks | A+C | common32_derivative_composite | 0.00015677 | 1 |
| ks | A+C | common64_derivative_composite | 0.0002668 | 1.002 |
| ks | C | derivative_composite | 0.045838 | 1.02 |
| ks | C | common32_derivative_composite | 0.00015952 | 1.018 |
| ks | C | common64_derivative_composite | 0.0002692 | 1.011 |
| ks | A+B_SF+C | derivative_composite | 0.044947 | 1 |
| ks | A+B_SF+C | common32_derivative_composite | 0.00015662 | 0.9994 |
| ks | A+B_SF+C | common64_derivative_composite | 0.00026625 | 0.9997 |
| ks | Data+Smoothing | derivative_composite | 0.0046769 | 0.1041 |
| ks | Data+Smoothing | common32_derivative_composite | 0.00015339 | 0.9787 |
| ks | Data+Smoothing | common64_derivative_composite | 0.00024287 | 0.9119 |
| ks | FourierCubic | derivative_composite | 0.00010386 | 0.002311 |
| ks | FourierCubic | common32_derivative_composite | 4.5325e-05 | 0.2892 |
| ks | FourierCubic | common64_derivative_composite | 6.7264e-05 | 0.2526 |
| brusselator | Base | v_gradient | 6.014 | 0.9546 |
| brusselator | Base | common128_v_gradient | 1.1907 | 0.9968 |
| brusselator | Base | common64_v_gradient | 0.83254 | 1.012 |
| brusselator | Data | v_gradient | 6.3002 | 1 |
| brusselator | Data | common128_v_gradient | 1.1945 | 1 |
| brusselator | Data | common64_v_gradient | 0.82267 | 1 |
| brusselator | PDE | v_gradient | 6.0681 | 0.9632 |
| brusselator | PDE | common128_v_gradient | 1.1481 | 0.9611 |
| brusselator | PDE | common64_v_gradient | 0.81459 | 0.9902 |
| brusselator | B | v_gradient | 14.093 | 2.237 |
| brusselator | B | common128_v_gradient | 1.7924 | 1.501 |
| brusselator | B | common64_v_gradient | 0.96304 | 1.171 |
| brusselator | A+B+C | v_gradient | 6.3236 | 1.004 |
| brusselator | A+B+C | common128_v_gradient | 1.1831 | 0.9905 |
| brusselator | A+B+C | common64_v_gradient | 0.82978 | 1.009 |
| brusselator | Data+Smoothing | v_gradient | 0.77157 | 0.1225 |
| brusselator | Data+Smoothing | common128_v_gradient | 0.77157 | 0.6459 |
| brusselator | Data+Smoothing | common64_v_gradient | 0.77157 | 0.9379 |

Both reconstruction and reference are projected to the same spatial Fourier grid for common-band measurements; KS time is never periodic. Coarsening can create a nonzero reference PDE residual through nonlinear closure, so raw residuals across grids must be interpreted with their reference floors. Native and common-band means, residual floors, tail-power fractions and signed control contrasts are retained in analysis.json. No resolution is selected by test performance.

## Fixed example: ks, ic70224_fall, source 142

![Prospectively fixed first-two-IC examples, sampling draw zero; the middle of the declared evaluation frames for Brusselator, and the full KS trajectory. KS displays u; Brusselator displays the unobserved v field. Shared color limits and absolute-error scales within each figure include every displayed method. Axes use grid indices and field colors use physical units. Examples were not selected by reconstruction quality.](ks_ic70224_fall_reconstruction.png)

## Fixed example: ks, ic70225_fall, source 142

![Prospectively fixed first-two-IC examples, sampling draw zero; the middle of the declared evaluation frames for Brusselator, and the full KS trajectory. KS displays u; Brusselator displays the unobserved v field. Shared color limits and absolute-error scales within each figure include every displayed method. Axes use grid indices and field colors use physical units. Examples were not selected by reconstruction quality.](ks_ic70225_fall_reconstruction.png)

## Fixed example: brusselator, ic70224_f120, source 142

![Prospectively fixed first-two-IC examples, sampling draw zero; the middle of the declared evaluation frames for Brusselator, and the full KS trajectory. KS displays u; Brusselator displays the unobserved v field. Shared color limits and absolute-error scales within each figure include every displayed method. Axes use grid indices and field colors use physical units. Examples were not selected by reconstruction quality.](brusselator_ic70224_f120_reconstruction.png)

## Fixed example: brusselator, ic70225_f120, source 142

![Prospectively fixed first-two-IC examples, sampling draw zero; the middle of the declared evaluation frames for Brusselator, and the full KS trajectory. KS displays u; Brusselator displays the unobserved v field. Shared color limits and absolute-error scales within each figure include every displayed method. Axes use grid indices and field colors use physical units. Examples were not selected by reconstruction quality.](brusselator_ic70225_f120_reconstruction.png)

## 7. Reproducibility and next claim gate

The companion analysis.json records input hashes, all means, signed/relative contrasts, selected updates, missing cohorts and explicit false confirmation flags. means.csv and contrasts.csv retain numerical detail beyond the plotted metrics; provenance contains locked selections. The separate numerical/data report retains failed KS dt=0.025 and successful dt=0.00625 audits as well as the Brusselator refinement checks.

Fresh-confirmation endpoint definitions, tolerances and ordered claim gates require a separate approved lock before fresh IC release. A favorable development point estimate is not sufficient. The current KS stronger-interpolation limitation must remain visible in any PhyCoFlow paper, even if coherence post-training improves the chosen diffusion model.
