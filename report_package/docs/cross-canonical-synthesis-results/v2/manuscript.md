## PhyCoFlow: current evidence across three canonical reconstruction problems

Results-and-discussion integration draft | 8 September 2026 | Existing analyses, no new selection

Sparse reconstruction can achieve similar MSE while differing in derivatives, integral quantities and unobserved-field structure. PhyCoFlow tests distributional, spectral and topological post-training families against continued data fitting and explicit PDE supervision. The evidence supports a restricted Kolmogorov result. A stronger KS source and a strategy-budget-matched search do not establish a broader coherence advantage; longer-sampler Brusselator alignment fails its source screens.

On fresh Kolmogorov trajectories, spectral family B reduces native-vorticity error by 2.53% versus Data while passing the locked MSE and integral guardrails. Its PDE comparisons pass endpoint-specific non-inferiority checks; ABC does not pass the required incremental-vorticity checks. In the archived five-source extensions, KS A+C and Brusselator B do not establish physical usefulness over Data. On the separate competitive KS residual source, selected A has higher derivative error than best Data and PDE. These new single-source validation outcomes retain their distinct evidence status.

![Selected physical contrasts, with separate axes and evidence stages.](physical_effects.png)

Figure 1. Frozen selected-method physical contrasts. Negative changes favor the candidate. Panels have independent scales and different physical endpoints; neither effect size nor absolute error is pooled across systems. Lines reproduce existing nominal two-sided 95% crossed source/IC bootstrap intervals. KS/Brusselator panels do not carry confirmation verdicts.

| Case / evidence | MSE versus Data | Physical error versus Data |
|---|---|---|
| Kolmogorov / B | +0.03% [-0.23, +0.37] | -2.53% [-4.29, -1.20] |
| KS / A+C | -2.35% [-9.27, +4.56] | +1.96% [-4.21, +10.12] |
| Brusselator / B | +1.84% [-1.68, +6.18] | +123.69% [-7.68, +282.19] |

Kolmogorov uses five sources and 64 fresh ICs; each extension uses five sources and 32 held-out development ICs. Shared ICs across sources are crossed repetitions, not 320 or 160 independent trajectories. Method selection involved earlier source models. Five-source percentile intervals have limited model-seed precision.

## What the comparisons establish

The Kolmogorov confirmation retains its original ordered gates: usefulness passed; PDE comparability passed; ABC increment did not pass. The primary tolerances are 5% for MSE, 10% for PDE-vorticity comparison, and 10% for the integral guardrails. These engineering tolerances belong to that historical lock and are not new thresholds for KS or Brusselator.

| Material Kolmogorov result | Change [95% interval] |
|---|---|
| B versus Data: enstrophy error | +4.22% [+1.45, +7.74] |
| ABC versus B: native vorticity | +1.04% [+0.22, +1.81] |
| ABC versus AB: native vorticity | +0.60% [+0.24, +0.99] |

B has higher enstrophy error than Data while remaining within its guardrail. PDE controls lower vorticity error more than B but raise several integral errors. Non-inferiority on named endpoints therefore establishes neither equality nor universal PDE superiority. ABC improves some integral quantities without meeting the required vorticity increment over B and AB. Selected A/C/AC no-ops remain in the full confirmation report.

In the archived extension, source 142 selected a weight for each arm using validation; weights and representative roles were frozen for sources 143–146 before development-test access. Seven coherence groups with three weights provide 21 opportunities against three PDE candidates. This per-arm search cannot establish comparability to an equally tuned PDE strategy. Its unfavorable results remain informative under the recorded design.

KS A+C physical error is +19.14% [+5.04, +30.07] versus archived PDE. Brusselator B physical error is +132.24% [-5.34, +299.47] versus PDE. Neither extension establishes selected-method physical usefulness over Data. The broad Brusselator interval retains substantial source variability; no adverse source is removed.

Observation-preserving smoothing sharply improves native physical errors in both archived extensions, and KS Fourier/cubic interpolation is a strong observation-only control. Common-band evaluations probe frequency sensitivity; they cannot replace the native primary endpoint. These controls preclude attributing every derivative gain to a uniquely physical effect of coherence training.

No cross-system average is reported: Kolmogorov vorticity relative L2, KS temporal-derivative/curvature relative squared error, and unobserved Brusselator v-gradient error measure different reconstruction properties. Full native diagnostics and unfavorable trade-offs remain in the source reports.

## Source strength, objective information and mechanisms

The new KS residual source learns corrections to the observation-only Fourier/cubic interpolant and restores exact sensors. Its single-source validation MSE/interpolation ratio is 0.006001; the derivative-composite ratio is 0.021548. Native and Base complete 8,000 and 1,500 updates respectively. These results pass the existing two-endpoint 1.05 competitiveness screen; validation-selected source performance is not evidence that subsequent coherence training helps.

| KS validation metric | Interpolation | Residual Base |
|---|---|---|
| normalized mse | 1.24203e-06 | 7.45294e-09 |
| derivative composite error | 0.0001106 | 2.38319e-06 |
| mean field error | 2.97583e-17 | 4.72834e-11 |
| pde residual mse | 0.456658 | 0.0374804 |
| target pde residual mse | 3.62354e-06 | 3.62354e-06 |

Mean-field error remains higher than interpolation, and reconstructed PDE residual remains above the target discretization floor. The old source-142 Base/interpolation MSE ratio of 13.11 and the residual-source ratios refer to validation; they must not be presented as five-source means or fresh-test source replication.

| Information / family | Contract that must remain explicit |
|---|---|
| A: distributions | Paired dense training references; KS spatial projection to 64 points, Brusselator to 32 by 32. |
| B: spectra | Relational cross-field B for multifield cases; separately defined single-field B_SF for KS. No relabeling of cross-field B as applicable to KS. |
| C: topology | KS spatial H0 at 17 time slices; Brusselator periodic H0/H1. Hard forward scores use straight-through gradients. |
| PDE | KS time derivatives come from reconstructed trajectories. Assisted Kolmogorov/Brusselator controls use privileged paired temporal information. |
| Independent physics | Native derivatives, integral/balance diagnostics and localization remain necessary beyond trained descriptor or residual reduction. |

The completed three-case gradient audit samples three fixed training batches on each original source-142 Base. Equal RMS scaling leaves directional disagreement; these local cosines neither demonstrate optimization damage nor explain held-out effects causally. KS residual calibration uses eight training batches: C is nonzero in one CPU batch and two production-GPU batches, satisfying the predeclared aggregate activity rule in each execution. All seven production families are active in aggregate. This activity check is not a confirmation or causal performance study.

Direct joint training averages calibrated enabled families. The separately labeled specialist adaptation changes the training path and adds teacher acquisition; mixed or negative specialist findings remain in its development report. Neither local gradient agreement nor equal student update counts establish a combination advantage.

## Competitive KS source: completed matched search

All 49 candidates completed 300 updates each: seven coherence families times three weights, 21 PDE rate/weight candidates, and seven exact-rate Data controls. Every candidate had seven checkpoint opportunities including step zero. Coherence and PDE have equal strategy-level candidate counts, but search different axes: coherence varies family and weight at learning rate 2e-5; PDE varies seven rates and three weights. The comparison establishes behavior on these fixed grids, not exhaustive or axis-identical tuning.

Selection minimizes the native derivative composite under the predeclared 5% MSE safeguard against the common rate-2e-5 Data anchor, with recorded tie-breaks and all-fail fallback. Best Data and PDE use learning rate 1.6e-4, the upper tested boundary; PDE and A use weight 1. Selected A also supplies the best-single and best-proper-subset roles. The fixed grid is retained without outcome-driven expansion.

| Residual KS comparison | MSE change [95% interval] | Derivative change [95% interval] |
|---|---|---|
| A versus best Data | +2.77% [-1.93, +9.00] | +8.59% [+6.91, +10.23] |
| A versus same-rate Data | -1.11% [-1.90, -0.50] | -0.76% [-0.94, -0.57] |
| A versus selected PDE | +7.14% [+3.77, +12.11] | +27.41% [+24.37, +30.64] |
| PDE versus best Data | -4.07% [-5.74, -1.78] | -14.77% [-15.81, -13.85] |
| ABC versus A | +0.92% [+0.29, +1.48] | +0.40% [+0.27, +0.54] |

![KS matched-search derivative contrasts.](ks_matched_effects.png)

Figure 2. Existing nominal paired-IC 95% intervals on the same 32 validation ICs used for selection, with two draws per IC. They omit source-seed and selection uncertainty and have no multiplicity adjustment. Negative changes favor the candidate. No fresh confirmation or new numerical margin is implied.

A improves the derivative composite by less than 1% against same-rate Data but is worse than best Data and selected PDE. ABC is worse than A, so neither broader usefulness nor an ABC increment is established. PDE improves MSE and derivatives versus Data while worsening energy, production, dissipation and spectrum relative errors. The full 15-metric report retains those trade-offs and the one selected no-op that still spent 300 updates.

## Brusselator: failed alignment screens and source preparation

The three completed alignment arms share the archived source-142 Base. Align32 and Align8_updates each spent 1,500 updates; Align8_calls spent 5,500. The first and last spend 49,500 training batch forward calls, compared with 13,500 for the short eight-step arm. These counts include native-loss forwards but omit backward and validation work. The long arm selected update 3,250 after its full budget, with 23 checkpoint opportunities versus seven for each short arm.

| Brusselator validation output | MSE | Native v-gradient error |
|---|---|---|
| Frozen32 | 0.186233 | 1.988910 |
| Align32 | 0.169263 | 2.010636 |
| Align8_updates | 0.176439 | 7.084888 |
| Align8_calls | 0.147860 | 5.248124 |
| Align8_calls+Smoothing32 | 0.147527 | 0.737066 |
| ArchivedData+Smoothing32 | 0.181607 | 0.851098 |

| Predeclared raw Align32 screen | Result |
|---|---|
| Alignment mechanism | Failed: native v-gradient error exceeds Frozen32. |
| Training-call advantage | Failed: MSE exceeds Align8_calls. |
| Competitive raw source | Failed: native v-gradient error exceeds archived Data + smoothing. |

Align32 has 14.48% higher MSE than Align8_calls and 2.3624 times the archived smoothed control's v-gradient error. Its MSE difference versus Frozen32 has a nominal paired-IC 95% interval spanning zero. All three screens remain failed; favorable filtered outputs do not replace the prespecified raw source or retroactively pass its screen. The 32-IC, three-frame, two-draw evaluation is single-source development evidence.

The resulting source-design review proposes a separately identified eight-step endpoint with differentiable periodic filtering to a 32-by-32 grid and back, followed by exact observed-u restoration. This proposal is motivated post hoc by the sensitivity results. It preserves all source acquisition costs and does not demonstrate identification of the unobserved v field; conditioning still contains only sparse u observations.

Engineering checks establish native-grid forward behavior, differentiability and sensor restoration. A fixed paired raw/filtered CPU gradient audit completed three four-sample training batches per variant with unchanged source weights. A/B/C/PDE remain active through filtering. Filtered ABC has MSE-gradient cosines +0.4158 to +0.4935 and PDE-gradient cosines of both signs; local conflicts persist. This does not establish a performance benefit.

An authenticated zero-update import of the completed Align8_calls weights passed an exact production training-sample forward comparison against the filtered endpoint. It retains the 5,500 updates spent and the selected step 3,250. Independent-source validation, matched Data/PDE/coherence post-training and fresh confirmation remain required. This preparation does not promote a source or add a new training phase.

## Costs, reproducibility and the remaining scientific tests

The completed phase ledger covers 674 declared phases and 42.117 recorded phase-hours, including the 49 KS candidates and three Brusselator alignment phases. Its 62 selected no-op outputs still consumed 14,300 updates and 2.858 phase-hours. Sixteen distinct additional specialist teachers cost 1,863.0 recorded seconds; their acquisition is already included in direct post-training and must not be counted twice. Timers omit several preparation, evaluation and interruption costs.

The four named completed allocations total 27.285278 H100-hours, including idle time and all work inside those jobs. This allocation measure overlaps the phase ledger; adding the two would manufacture a campaign total. Eight-step inference requires 16 denoiser calls per KS IC or 48 per three-frame Kolmogorov/Brusselator IC with two draws. A 32-step Brusselator comparison requires 192 calls. Calls are not measured hardware latency.

| Remaining test | Prepared work and required evidence |
|---|---|
| KS independent replication | Freeze the selected source-142 recipes and replicate the negative/mixed matched-search outcomes on independent residual-source seeds; preserve full physical diagnostics. |
| Brusselator filtered source | Define an independent-source development protocol for the fixed filtered endpoint, retain raw and strong smoothed controls, then run matched post-training if justified. |
| Independent replication | Replicate selected recipes across independent new-source seeds without outcome-driven changes to weights or endpoints. |
| Fresh confirmation | Freeze methods, fresh cohorts, endpoints and separately approved numerical margins before opening outcomes. Earlier confirmation ICs are already observed. |
| Complete cost/claim audit | Measure missing operations and matched inference latency on authorized hardware; integrate production outcomes and verify every final claim. |

Both approved bounded GPU trials completed successfully and have no live worker. Further independent-source work requires its own concrete execution protocol within the resource authorization. This draft changes neither experiment budgets nor confirmation margins. Forecasting, kl_only and unknown-PDE application experiments remain deferred. The full cross-canonical research goal is unfinished.

## Evidence provenance and integration scope

This draft composes authenticated existing analyses and reviewed reports. The original 24 effects are preserved. New exports retain all 150 KS matched-search contrasts, 220 Brusselator sampler comparisons, their means and the existing selection/screen records. Existing intervals and ordered decisions are copied without resampling or reselection. Analysis digests, supporting reports and extracted records are archived with hashes. Raw model execution, numerical solvers and bootstrap draws were not repeated here.

Source reports: Kolmogorov canonical confirmation (five-source-v1); archived extensions (five-source-v3); KS residual source and matched search (source142-v1); Brusselator sampler (source142-v1/source142-paper-v1); original and filtered-source gradient audits; cost ledger (v3) and allocation-v3; methodology and numerical dataset reports (v1). These retain all metrics, example-selection rules, resolution checks and historical limitations. This is a results/discussion integration draft, not a completed literature introduction or a new confirmation report.
