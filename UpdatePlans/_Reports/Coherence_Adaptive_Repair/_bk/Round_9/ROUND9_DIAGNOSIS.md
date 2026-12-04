# Round 9 startup diagnosis

The progressive-budget experiment is justified as a test of reduced initial fidelity slack. The rise in R8 field error is partly real on fixed inputs, and the existing controller arithmetic is correct. This diagnosis does not identify an optimizer defect, justify changing PI gains, or establish that the proposed schedule will improve learning. The static controls retain their original scientific protocol and the candidates change only the declared startup envelope and its setpoint-safe filter semantics.

## Plotted risk, LR and PI

The displayed `data_loss` and `endpoint_data_loss` are the arithmetic mean of five model-normalized physical member-MSE estimates on fixed SSS support plus a fresh C512 complement, then averaged over 12 changing online actions per reporting epoch. They are not native training losses or fixed-panel SOURCE ratios. The summed coherence trace is a reporting value, not a scalar objective optimized by ConFIG.

Scalar history values are epoch averages; nested field mappings retain the last action. Per-field epoch means were therefore reconstructed from the complete signed PI action journal. The saved PI recursion reproduces its filter exactly and its multipliers within 1.7e-16. Feedback first activates on action 1. The unchanged model LR warms from 5e-6 toward 5e-5 over 50 epochs; PI gamma is 11.621005062848388, with kI=0.013945206075418064, kP=0.13945206075418065 and tau=1 epoch.

For BaseShape, epochs 41–50 average online SOURCE ratios of 1.1393 for CO, 1.1373 for U_1 and 1.1399 for p; SpatialShape p averages 1.1484. The BaseShape weighted field-direction norm rises from 0.191 in epochs 1–10 to 1.396 in epochs 91–100, while the coherence-direction norm rises from 5.572 to 6.904; the mean clipping coefficient falls from 0.183 to 0.137. These aligned histories describe increasing constraint influence and displacement during warmup, not a causal proof about PI or Adam.

## Fixed inputs, mean error and spread

The new TRAIN64 probe uses the first predeclared TRAIN-reference batch, its original padded random T192–384 observations, exact B64 J2 RFF coefficients and all 40,300 positive-mass native nodes. Calls are split only over conditions, in batches of four. SOURCE is recomputed under these identical inputs; subsequent probes reuse that exact SOURCE result. Sensor T MSE is zero for both SOURCE and child. Other fields have no sensor observations in this input law.

| BaseShape age-100 ratio to matched SOURCE | CH4 | CO | T | U_1 | p |
|---|---:|---:|---:|---:|---:|
| Expected member MSE, J2 | 1.06450 | 1.08190 | 1.09039 | 1.09961 | 1.11231 |
| Mean-output MSE | 1.20026 | 1.19438 | 1.15950 | 1.18142 | 1.12925 |
| Unbiased member variance | 0.50958 | 0.58816 | 0.72282 | 0.66928 | 0.93865 |

The J2 identity member MSE = mean-output MSE + 0.5 times unbiased variance holds to a maximum absolute residual of 1.4e-8 in model-normalized squared units. Mean errors rise while spread decreases. This establishes neither calibrated uncertainty nor generator collapse. The fixed TRAIN64 p ratio exceeds 1.10; it is diagnostic evidence on that cohort, not a replacement population constraint or an emergency stopping threshold.

The cached VALIDATION100/J4 member-MSE ratios are [1.02667, 1.07663, 1.06681, 1.02350, 0.98739] for BaseShape and [1.03115, 1.07553, 1.05608, 1.02677, 1.00291] for SpatialShape, in the same field order. All pass the existing 1.10 point limits on that different split and fixed T256 observation law. These retained results coexist with approximately 10% fair PH improvement and approximately 5.4% worse fair Scale; lower Scale attraction did not offset the loss of separation. No broad positional advantage was established.

The fixed TRAIN64 SOURCE risks differ from the TRAIN800 calibration reference by approximately [0.0%, +2.2%, -0.9%, -3.2%, -7.6%]. Different cohorts and finite conditional draws are not identical references. All source, observation, field, prior and normalizer bindings used by the matched probe agree. No denominator inflation, new allowance or rebaseline is justified. Cached T256 coherence probes and online-law field probes remain separately labeled.

## Actual finite Adam replay

One disposable B64/J2 action was taken at SOURCE and one from the exact saved BaseShape age-100 model, Adam, sampler and multiplier state. Parameters, optimizer, sampler and CPU/CUDA randomness were restored and verified; copied PI state was never advanced. The diagnostic runtime now reconstructs the saved 10-epoch uniform allocation phase instead of inheriting an older helper's zero-epoch default.

At both states, all three family first-order products and finite changes are favorable on the action's own draws and on independently changed observations, members, descriptor queries and risk complements. Same-draw field risks decrease for all five fields. Independent-draw field changes are mixed: SOURCE U_1 increases, and mature CH4/T increase. These local observations support stochastic transfer limitations, not widespread actual-direction reversal. There is no concrete need for a half-LR shadow or optimizer search.

## Existing support and quadrature

The existing implementation already separates fixed Q4096 SSS from the fresh without-replacement C512 risk complement. It uses native total physical mass, the original observations, matching per-member RFF realizations and the retained member-MSE semantics. No second implementation or new geometry was introduced.

At SOURCE and BaseShape100 on one matched condition with J2, S versus S union C has identical selected prediction values; physically weighted parameter VJPs differ by about 3e-7 in relative L2. Native-query selected values differ by about 2e-7 and VJPs by less than 8e-7. Prediction/VJP tolerances pass. Elementwise prior checks fail near zeros despite approximately 3e-7 relative-L2 differences, so bitwise prior or general query-set invariance is not claimed. Native and selected assessment banks remain separately generated; no union/context reuse optimization is adopted.

The bounded cached SOURCE TRAIN64/J4 T256 quadrature diagnostic gives pooled B64 conditional design SDs of 1.76–3.89% of native field risk for C512 and 1.24–2.73% for C1024. This quantifies spatial sampling variance but does not demonstrate consequential PI distortion. C512 stays unchanged. The six overlapping J2 pairs average to the J4 fair score on the fixed represented distances, within floating precision; they are not six independent experiments. Offline mean/spread probes expose the expected MSE-versus-separation tension without introducing a spread constraint.

## Treatment, coverage and execution decision

Admit the single default-off `lr_warmup_smoothstep` treatment: release relative allowance from zero to the original 10% over the existing 50-epoch LR warmup. Smooth normalized measured SOURCE risk drift for the proportional response and integrate the signed temporary-control violation. Keep current multipliers in the primal action and commit feedback only after an accepted update. Final-budget and temporary-control violations remain separately recorded. All PI gains, LR, AdamW, fresh parameter-space ConFIG rows, batch/member counts, fair scoring, descriptors, observer weights and support settings remain fixed.

The real production B64/J2 qualification covers five epoch exposures: uninterrupted two epochs, a one-epoch pause followed by fresh-process saved-config recovery, and a one-epoch sibling without component capture. Scientific state, PI, complete histories and typed A/R/S rows match; component capture is observational. Existing R8 static/executor qualifications and the affected numerical tests are retained. Successful two-epoch qualification timings are 81.86–84.22 seconds per complete epoch, with about 37 GiB peak allocation. They establish execution, not learning efficacy.

Continue the two copied static controls from age 100 through 500 and train both scheduled candidates from original SOURCE through 500. Age 100 is an observation, not an elimination rule. After the matched age-300 review, prepare one fixed-Shape static/scheduled pair with an independent training seed through 300 each. Early static epochs 25/50/75 are unavailable: fixed-panel early AUC contrasts use only common observed ages, while complete changing-draw online histories remain separate. The second-seed pair will have matched early fixed probes.

All new payloads remain under verified DATA2 through the safe `round_9` alias. The 2,400 planned new learning epochs, at a conservative 88 seconds per epoch, require 58.67 training GPU-hours before the explicitly budgeted assessment path. Maximum grants for all six learning jobs total 65 hours with assessment included. Hard limits remain 72 summed GPU-hours, 2,630 additional epoch exposures and age 500 per trajectory; preparation is capped at six GPU-hours and 30 exposures. Unknown launch-closeout time is conservatively bounded and charged, not reconstructed as an exact measurement. Persistent tmux ownership is checked after two detached-shell lease parents disappeared while successful children completed.

TEST stays locked. Figures in the final publication will be PDF only. No full-scale 5,000-epoch job is launched or queued. Detailed immutable input identities are in `assessment/Startup_Diagnosis_Readout_v1.json`; the matched learning result, multi-axis adoption decision and final cost belong to `ROUND9_REPORT.md` after the declared comparisons finish.
