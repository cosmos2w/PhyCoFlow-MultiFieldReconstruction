Sampler and objective audits before cross-canonical post-training

PhyCoFlow | Development methodology report | 7 September 2026

## Abstract

Three canonical inverse problems require distinct baseline repairs. On the same frozen source-142 weights, additional DDIM steps improve KS and Brusselator validation reconstruction but worsen Kolmogorov. A three-batch parameter-gradient audit does not support the hypothesis that native diffusion retention dominates the endpoint-MSE gradient. These findings motivate competitive baseline development and matched PDE/coherence searches; they are not new evidence that coherence post-training improves physics.

## 1. Matched inference audit

Native denotes v-prediction diffusion training; Base adds endpoint alignment specifically at eight DDIM steps. Both checkpoints are evaluated at 8, 16, 32 and 64 steps on all 32 existing validation ICs with two draws. Observations and initial-noise seeds are held fixed within each case across step counts. KS uses complete 401-by-256 trajectories; the two 256-by-256 systems use their existing three-snapshot contracts. No weight updates, test evaluation or new confirmation ICs enter this audit.

![Figure 1. Complete validation sampler sweeps, including unsuccessful candidates. Lower is better. KS uses logarithmic vertical axes. More steps cost more denoiser calls and do not necessarily improve an eight-step-aligned source. These are single-source means, not uncertainty intervals or confirmatory tests.](sampler_sensitivity.png)

At 16 steps, KS Base MSE falls 12.0% and its derivative-composite error falls 14.2% versus eight steps. Brusselator at 32 steps reduces unobserved-v gradient error by 65.8% while MSE falls 0.77%, at four times the network evaluations. Kolmogorov at 64 steps worsens MSE by 20.0% and vorticity error by 15.3%. Sampler gains must not be attributed to coherence post-training.

## 2. Exact Base results and the strong KS control

| Case / steps | Normalized MSE | Primary physical error | Relative NFE |
| --- | --- | --- | --- |
| Kolmogorov / 8 | 0.12725 | 0.51033 | 1x |
| Kolmogorov / 16 | 0.130908 | 0.518165 | 2x |
| Kolmogorov / 32 | 0.142157 | 0.559314 | 4x |
| Kolmogorov / 64 | 0.152639 | 0.588329 | 8x |
| KS / 8 | 1.62797e-05 | 0.0374828 | 1x |
| KS / 16 | 1.43321e-05 | 0.0321419 | 2x |
| KS / 32 | 1.49364e-05 | 0.0364398 | 4x |
| KS / 64 | 1.45859e-05 | 0.0354777 | 8x |
| Brusselator / 8 | 0.187676 | 5.81837 | 1x |
| Brusselator / 16 | 0.186021 | 2.78137 | 2x |
| Brusselator / 32 | 0.186233 | 1.98891 | 4x |
| Brusselator / 64 | 0.187213 | 1.85298 | 8x |

Physical error is vorticity relative L2 for Kolmogorov, the mean of temporal-derivative and curvature relative squared errors for KS, and unobserved-v gradient error for Brusselator. These quantities have different definitions; absolute values must not be ranked across cases.

The observation-only Fourier-space / nonperiodic cubic-time KS control achieves validation MSE 1.24203e-06 and derivative-composite error 0.0001106. Even the best MSE sampler in this Base sweep is 11.54 times worse in MSE. A strong baseline remains an unresolved prerequisite; interpolation is not relabeled as diffusion. Residual diffusion around this control is a proposed separately versioned source trial, not an achieved improvement.

## 3. Native retention: magnitude is not scalar loss

![Figure 2. Three fixed training batches per system, CPU diagnostic execution, no optimizer updates. Each point is one batch; offsets only prevent overlap. Ratios below one mean the weighted native gradient is smaller than the MSE gradient. A negative cosine indicates local opposition, not proven damage to held-out reconstruction.](retention_gradients.png)

Weighted native/MSE gradient ratios are 0.017-0.027 for Kolmogorov, 0.252-0.436 for KS and 0.024-0.062 for Brusselator. KS gradients are consistently aligned in these batches (cosines 0.746-0.857). Brusselator has one negative cosine (-0.264), but a small weighted native gradient. These local measurements do not justify deleting retention or asserting compatibility throughout training.

## 4. Evidence standard accepted under the relaxed budget

The initiating goal remains three data-driven coherence families for sparse reconstruction, canonical comparison with explicit-PDE post-training, and eventually useful unknown-PDE applications characterized beyond MSE. The accepted standard is a competitive frozen source, matched strategy-level tuning, independent physical endpoints with an MSE safeguard, and evidence-based choice of singles or combinations. ABC is not required to win.

| Priority | Next action | Interpretation boundary |
| --- | --- | --- |
| Baseline strength | KS residual-diffusion trial; longer-sampler source alignment for Brusselator; preserve Kolmogorov eight-step reference | No new source is promoted by this report. The KS interface/test choice is separately pending. |
| Family mechanisms | Training-only A/B/C/PDE gradient activity and pairwise/combined compatibility audit | Local gradients and topology surrogate derivatives are not held-out physical success. |
| Fair comparator search | Match total PDE and best-coherence search opportunities; add Data controls for new optimization choices | Current extension search is 21 coherence versus 3 PDE candidates, not strategy-matched. |
| Replication and confirmation | Complete archived studies; replicate new selected development methods; freeze a fresh confirmation cohort | Do not reuse earlier observed confirmation outcomes as pristine tests. |

## 5. Scientific caveats retained

The three systems do not share identical supervision: KS obtains u_t from the reconstructed trajectory, while the assisted Kolmogorov and Brusselator residuals use paired temporal information. PDE is a comparator, not a guaranteed universal optimum. Coherence and PDE also see different effective spatial resolutions; native physical endpoints must be retained alongside any common-band diagnostics.

The topology family uses hard forward counts with a straight-through surrogate backward pass. Smaller count discrepancy or nonzero autograd does not verify the exact derivative or better reconstruction. Equal means of calibrated families do not ensure equal combined gradient magnitudes or resolve conflict. The separately launched family-gradient audit addresses this local optimization question without changing any model weights.

Existing Kolmogorov confirmation is preserved: the restricted usefulness and PDE noninferiority checks passed, whereas the required ABC increment did not. New source or objective choices need separately frozen confirmation. Numerical margins for that new confirmation are not set by relaxing the budget. Forecasting and kl_only remain deferred.

## 6. Provenance and scope

All 24 sampler evaluations passed SHA-256 checks and complete IC/frame/draw coverage checks. Displayed MSE/physical means were independently recomputed from saved rows. The three retention artifacts and strong interpolation control passed checksum checks. Input copies and their digests accompany this report, with a machine-readable table of every sampler candidate. No executed scientific source module was edited for this report.

This report uses the repository paper typography and measured data figures. The current allocation is finite despite the relaxed study budget. Running source, post-training, supplement and report queues remain governed by their archived protocols. Completion of the audits does not mean all three canonical studies or the full paper are complete.

