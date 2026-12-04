# Round 11 coherence assessment: the fixed last checkpoint at epoch 1500

Epoch 1500 delivers a useful PH coherence improvement with acceptable expected-member field cost under the user’s 5% pooled-RMSE guard. TRAIN/VALIDATION/TEST PH gains are 29.27%/11.66%/12.48%, and worst member-RMSE increases are 3.00%/4.44%/3.69%; all fields pass in each panel. State and complete Scale improve on TRAIN but worsen on both held-out panels, including 7.19%/8.33% worse on TEST. This is a PH-focused improvement, not broad coherence repair. The earlier field-first epoch-300 preference is superseded.

Useful PH-focused improvement with acceptable member-RMSE cost; no broad coherence improvement or general SOURCE replacement claimed. No epoch-300 preference. SOURCE/C8 remains protected; completed last-1500 state and all history remain intact. No further learning is queued.

The accepted guard concerns pooled expected-member RMSE. Ensemble-mean error rises by up to 11.94% on TRAIN, 5.47% on VALIDATION and 5.01% on TEST and is reported separately; a member-guard pass does not imply a mean-field guard pass. The TEST event score worsens by +0.814855 frozen TRAIN units, with paired 95% [0.639625, 0.996032] and ten-block 95% [0.468912, 1.167358]; location fair score worsens by 5.7217%, while regional change is unresolved. These costs accompany the PH-focused adoption.

The completed campaign records 42.758177 of 48 GPU-hours across 33 closed leases with zero active. 5.241823 GPU-hours remain. Main recommends only a separately authorized exact-state 1500-to-1700 continuation, not a launch: its 4.956045-hour forecast including assessment and recovery projects 47.714222 inclusive GPU-hours. Current authorized learning still ends at 1500.

The assessed terminal is `Progressive100_MemberMSE03_BaseShape` at actual epoch 1500; it is not labeled the best checkpoint. The separately authorized TEST100 comparison is fixed to this state and performs no checkpoint selection. [Assessment outcome and formal-run proposal](FORMAL_RUN_PROPOSAL.md).

## Coherence first, with the accepted field-error guard

The user’s clarified priority is coherence improvement, with per-field pooled member RMSE at most 5% above matched SOURCE (member-MSE ratio at most 1.1025). The original 1.03/1.05 member-MSE targets are historical diagnostics and unchanged training constraints, not the current reporting rejection rule. Lower fair S = A − R is better. Signed gains below are 100 × (1 − candidate S / SOURCE S); State, complete Scale and PH are not combined into a new scalar. Each split uses its own matched SOURCE, so the gains are descriptive across splits.

| Fixed last at 1500 panel | State fair gain | Complete Scale fair gain | PH fair gain | Maximum member-RMSE increase | All fields within 5% member-RMSE guard | Maximum ensemble-mean-RMSE increase |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| TRAIN800 | +24.4868% | +8.9618% | +29.2729% | +2.9972% | True | +11.9419% |
| VALIDATION100 | -3.4222% | -7.5612% | +11.6565% | +4.4379% | True | +5.4735% |
| TEST100 | -7.1888% | -8.3304% | +12.4847% | +3.6931% | True | +5.0129% |

Pooled RMSE is the square root after pooling condition/member MSE on the declared physical mask. It is not the mean of conditionwise RMSE. The accepted guard concerns expected-member error; an ensemble-mean-RMSE increase above 5% is disclosed separately. Member risk equals ensemble-mean MSE plus population spread. Lower spread can moderate member risk without improving the mean field or establishing calibration.

| Panel | Field | Member MSE change | Member pooled RMSE change | Ensemble-mean MSE change | Ensemble-mean pooled RMSE change |
| --- | --- | ---: | ---: | ---: | ---: |
| TRAIN800 | CH4 | +4.1208% | +2.0396% | +25.3098% | +11.9419% |
| TRAIN800 | CO | +4.0518% | +2.0058% | +24.9715% | +11.7907% |
| TRAIN800 | T | +6.0842% | +2.9972% | +17.6364% | +8.4603% |
| TRAIN800 | U_1 | +3.7533% | +1.8594% | +19.2724% | +9.2119% |
| TRAIN800 | p | +2.6349% | +1.3089% | +5.1348% | +2.5353% |
| VALIDATION100 | CH4 | +4.8931% | +2.4173% | +7.3331% | +3.6017% |
| VALIDATION100 | CO | +7.2871% | +3.5795% | +11.2466% | +5.4735% |
| VALIDATION100 | T | +9.0727% | +4.4379% | +10.7872% | +5.2555% |
| VALIDATION100 | U_1 | +2.5620% | +1.2729% | +3.9701% | +1.9658% |
| VALIDATION100 | p | +0.5541% | +0.2767% | +0.7145% | +0.3566% |
| TEST100 | CH4 | +3.0278% | +1.5026% | +5.8802% | +2.8981% |
| TEST100 | CO | +5.9687% | +2.9411% | +10.2771% | +5.0129% |
| TEST100 | T | +7.5225% | +3.6931% | +9.6225% | +4.7008% |
| TEST100 | U_1 | +4.0842% | +2.0217% | +5.8876% | +2.9017% |
| TEST100 | p | +3.2736% | +1.6236% | +3.3667% | +1.6694% |

TRAIN is a fitting diagnostic, VALIDATION is a reused development panel, and the separately authorized TEST100 comparison assesses only the fixed last at 1500 checkpoint. TEST did not select among ages or fit an observer.

## What the completed trajectory shows

The exact last checkpoint at epoch 1000 resumed in the same run through 1250 and 1500, with unchanged model/AdamW/PI/RNG/cursor state, ordered recording definitions, twelve B64/J2 actions per reporting epoch, completed release/warmup and saved LR. Epoch 1250 was informational and did not cancel the committed endpoint. Native and selected VALIDATION100/J4/T256 outputs were generated once at each new age. Terminal TRAIN800/J4 belongs to epoch 1500; the new TEST100 comparison is fixed to that same terminal and does not select among checkpoints.

Coherence is primary under the user's clarification. PH fair-score gains versus SOURCE are 10.6303%, 11.3015%, 11.2782%, 10.2639%, 12.0389% and 11.6565% at actual epochs 100, 300, 500, 1000, 1250 and 1500. All these ages retain a PH gain. Complete State and Scale fair scores remain worse than SOURCE on the reused VALIDATION panel, even though their attraction terms fall; the stronger decline in positive separation offsets that benefit in the fair score. The trajectory is not reduced to a single scalar or a preference for epoch 300.

Between epochs 1000 and 1250, State S changes by −0.013346 and PH S by −0.048937. Their paired and original ten-block intervals both favor 1250. At 1500, PH S remains lower than at 1000 by −0.038395, with paired 95% [−0.065958, −0.012924] and ten-block 95% [−0.077527, −0.002239]. State S changes by −0.004395 and complete Scale by +0.019570, with intervals spanning zero. Direct State/Scale/PH differences between 1500 and 1250 are unresolved. Epoch 1250 has stronger State and PH point values, but no new checkpoint selection is performed on TEST.

The accepted guard is 5% pooled member RMSE against matched SOURCE, equivalent to a member-MSE ratio of 1.1025. Last at 1500 passes all five field point guards on completed TRAIN and VALIDATION. VALIDATION member-MSE changes for CH4/CO/T/U1/p are +4.8931/+7.2871/+9.0727/+2.5620/+0.5541%, corresponding to pooled-member-RMSE changes +2.4173/+3.5795/+4.4379/+1.2729/+0.2767%. These measured costs accompany the PH benefit; failure of the old 1.03/1.05 MSE targets no longer decides rejection. Ensemble-mean RMSE and contraction of member spread remain separate, material costs.

Unoptimized event and location tradeoffs remain visible. Last at 1500 improves the event task versus epochs 300, 1000 and 1250, but remains worse than SOURCE and epoch 500; its ten-block change versus SOURCE is positive. Regional change versus SOURCE is unresolved. Location fair S is above SOURCE and improves relative to the epoch-1000 excursion; it is not a complete spatial-repair result.

## Complete TRAIN histories retain continuing progress

The selected trajectory contains all 1500 completed epochs and 18000 accepted actions, or 1,152,000 objective-bearing condition visits and 144 TRAIN8000 pass equivalents. The other arm retains its complete 300 epochs, 230,400 visits and 28.8 pass equivalents. Together these are 1800 reporting epochs, distinct from qualification and assessment occupation. Exact first-1000 JSONL prefixes, saved definitions and all assessed checkpoints are preserved; the prior report remains unchanged.

Last-100 sampled State/complete Scale/PH fair scores change by −2.157%/−1.886%/−1.485% relative to epochs 901–1000. State and Scale keep falling, while PH fluctuates with a small rise in its last-50 mean relative to the last-100 mean. The paired endpoint data diagnostic stays near 0.0297 and receives no direct data-loss update. Saved PI multipliers remain active. No scalar ConFIG objective or TRAIN-convergence criterion is invented, and online changing-draw risks are not substituted for native assessment errors.

The 500 additional epochs average 80.92881 seconds of complete-epoch wall time (80.53687 seconds of training work), below the conservative 95-second forecast. The unchanged action/recovery/timing qualification is reused; generation, CPU scoring and final queue tails remain separate. All extension GPU work used physical GPU1, with no learning beyond epoch 1500 authorized.

## What the fixed TEST decomposition adds

On TEST, State attraction improves by 0.007457 but positive separation falls by 0.028057; complete Scale attraction improves by 0.068943 but separation falls by 0.227716. Loss of separation outweighs attraction gains, worsening fair S=A-R. PH improves through both lower attraction and greater separation. These measured observer decompositions do not establish causal training mechanisms.

The earlier field-first preference is retained only as superseded history. The current report assesses the actual last checkpoint at epoch 1500 and does not claim it is the best age or select it using TEST.

![Round 11 split coherence page 1](figures/split_coherence_01.png)

Figure 1. Fixed last at 1500 State/complete Scale/PH signed fair-score gains and native member versus ensemble-mean pooled RMSE costs. Each split uses matched SOURCE. Dashed 5% guard applies to member RMSE only; no cross-split paired inference. [PDF master](figures/split_coherence_01.pdf).

![Round 11 coherence trajectory page 1](figures/coherence_trajectory_01.png)

Figure 2. Complete assessed Selected03 VALIDATION trajectory: attraction A, positive separation R and fair S=A−R, with matched SOURCE. Lower S is better. The late extension is shaded; no scalar aggregate or checkpoint preference is inferred. [PDF master](figures/coherence_trajectory_01.pdf).

![Round 11 late coherence page 1](figures/late_coherence_01.png)

Figure 3. Later-minus-earlier State/complete Scale/PH fair scores over epochs 1000 → 1250 → 1500, with distinct paired 100-condition and original ten-block 95% intervals. Negative changes favor the later checkpoint. [PDF master](figures/late_coherence_01.pdf).

![Round 11 rmse cost page 1](figures/rmse_cost_01.png)

Figure 4. Fieldwise member and ensemble-mean errors as MSE and pooled-RMSE changes against SOURCE. Accepted 5% member RMSE equals 10.25% member MSE; the ensemble-mean costs remain separate. [PDF master](figures/rmse_cost_01.pdf). ## Engineering decision and mathematical correspondence

Adopt the joint selected-family/field schedule for this measured workload. Fresh endpoint cotangents are built before two batched selected reversals [State, Scale] and [PH, weighted field]; active complement feedback uses one weighted complement reversal. Zero multipliers omit field derivative reversals while required risk observations remain available for feedback. Three complete parameter rows still feed fresh full-FP64 TorchJD ConFIG in parameter space; detached multipliers compose the selected-plus-complement physical member-MSE field row before unchanged clipping, Adam and accepted-action PI feedback. Incumbent factored execution remains selectable. Qualified action and fresh-process recovery support this numerical contract, not bitwise equality of long learning trajectories. Two independently restored epochs per method give a 0.978% local reduction and about 52.93MiB extra allocated peak, with reserved memory unchanged. This small gain applies to the measured device and workload.

The action comparison uses its predeclared componentwise absolute-plus-relative criterion and separately records near-zero absolute errors. Relative-L2 values below are diagnostics; they are not all bounded by the relative coefficient in the componentwise rule. Instrumented action durations are excluded from the speed result. The exact saved tolerance declaration is `{"action_atol": 2e-07, "action_rtol": 2e-05, "basis": "existing fixed FP32 action contract; incumbent repeats assessed first; no relaxation", "row_atol": 2e-07, "row_rtol": 2e-05}`.

| State / replay | Quantity | Componentwise pass | Maximum absolute difference | Maximum leaf relative L2 |
| --- | --- | --- | ---: | ---: |
| R10_BaseShape300 / Incumbent_Repeat2 | clipped | True | 0 | 0 |
| R10_BaseShape300 / Incumbent_Repeat2 | composed | True | 0 | 0 |
| R10_BaseShape300 / Incumbent_Repeat2 | config_direction | True | 0 | 0 |
| R10_BaseShape300 / Incumbent_Repeat2 | displacement | True | 0 | 0 |
| R10_BaseShape300 / Incumbent_Repeat2 | endpoint_cotangents | True | 0 | 0 |
| R10_BaseShape300 / Incumbent_Repeat2 | family_rows | True | 0 | 0 |
| R10_BaseShape300 / Incumbent_Repeat2 | family_values | True | 0 | 0 |
| R10_BaseShape300 / Incumbent_Repeat2 | field_row | True | 0 | 0 |
| R10_BaseShape300 / Incumbent_Repeat2 | model | True | 0 | 0 |
| R10_BaseShape300 / Incumbent_Repeat2 | next_pi | True | 0 | 0 |
| R10_BaseShape300 / Incumbent_Repeat2 | optimizer | True | 0 | 0 |
| R10_BaseShape300 / Incumbent_Repeat2 | risk | True | 0 | 0 |
| R10_BaseShape300 / Incumbent_Repeat2 | score_components | True | 0 | 0 |
| R10_BaseShape300 / Incumbent_Repeat2 | selected_endpoints | True | 0 | 0 |
| R10_BaseShape300 / Joint_Selected_Family_Field_VJP | clipped | True | 2.608e-08 | 6.863e-07 |
| R10_BaseShape300 / Joint_Selected_Family_Field_VJP | composed | True | 1.732e-07 | 6.843e-07 |
| R10_BaseShape300 / Joint_Selected_Family_Field_VJP | config_direction | True | 3.202e-07 | 7.372e-07 |
| R10_BaseShape300 / Joint_Selected_Family_Field_VJP | displacement | True | 1.229e-07 | 3.404e-05 |
| R10_BaseShape300 / Joint_Selected_Family_Field_VJP | endpoint_cotangents | True | 0 | 0 |
| R10_BaseShape300 / Joint_Selected_Family_Field_VJP | family_rows | True | 4.768e-07 | 1.046e-06 |
| R10_BaseShape300 / Joint_Selected_Family_Field_VJP | family_values | True | 0 | 0 |
| R10_BaseShape300 / Joint_Selected_Family_Field_VJP | field_row | True | 1.49e-08 | 8.488e-08 |
| R10_BaseShape300 / Joint_Selected_Family_Field_VJP | model | True | 1.229e-07 | 4.345e-07 |
| R10_BaseShape300 / Joint_Selected_Family_Field_VJP | next_pi | True | 0 | 0 |
| R10_BaseShape300 / Joint_Selected_Family_Field_VJP | optimizer | True | 2.794e-09 | 6.713e-07 |
| R10_BaseShape300 / Joint_Selected_Family_Field_VJP | risk | True | 0 | 0 |
| R10_BaseShape300 / Joint_Selected_Family_Field_VJP | score_components | True | 0 | 0 |
| R10_BaseShape300 / Joint_Selected_Family_Field_VJP | selected_endpoints | True | 0 | 0 |
| SOURCE / Incumbent_Repeat2 | clipped | True | 0 | 0 |
| SOURCE / Incumbent_Repeat2 | composed | True | 0 | 0 |
| SOURCE / Incumbent_Repeat2 | config_direction | True | 0 | 0 |
| SOURCE / Incumbent_Repeat2 | displacement | True | 0 | 0 |
| SOURCE / Incumbent_Repeat2 | endpoint_cotangents | True | 0 | 0 |
| SOURCE / Incumbent_Repeat2 | family_rows | True | 0 | 0 |
| SOURCE / Incumbent_Repeat2 | family_values | True | 0 | 0 |
| SOURCE / Incumbent_Repeat2 | field_row | True | 0 | unavailable |
| SOURCE / Incumbent_Repeat2 | model | True | 0 | 0 |
| SOURCE / Incumbent_Repeat2 | next_pi | True | 0 | 0 |
| SOURCE / Incumbent_Repeat2 | optimizer | True | 0 | 0 |
| SOURCE / Incumbent_Repeat2 | risk | True | 0 | 0 |
| SOURCE / Incumbent_Repeat2 | score_components | True | 0 | 0 |
| SOURCE / Incumbent_Repeat2 | selected_endpoints | True | 0 | 0 |
| SOURCE / Joint_Selected_Family_Field_VJP | clipped | True | 0 | 0 |
| SOURCE / Joint_Selected_Family_Field_VJP | composed | True | 0 | 0 |
| SOURCE / Joint_Selected_Family_Field_VJP | config_direction | True | 0 | 0 |
| SOURCE / Joint_Selected_Family_Field_VJP | displacement | True | 0 | 0 |
| SOURCE / Joint_Selected_Family_Field_VJP | endpoint_cotangents | True | 0 | 0 |
| SOURCE / Joint_Selected_Family_Field_VJP | family_rows | True | 0 | 0 |
| SOURCE / Joint_Selected_Family_Field_VJP | family_values | True | 0 | 0 |
| SOURCE / Joint_Selected_Family_Field_VJP | field_row | True | 0 | unavailable |
| SOURCE / Joint_Selected_Family_Field_VJP | model | True | 0 | 0 |
| SOURCE / Joint_Selected_Family_Field_VJP | next_pi | True | 0 | 0 |
| SOURCE / Joint_Selected_Family_Field_VJP | optimizer | True | 0 | 0 |
| SOURCE / Joint_Selected_Family_Field_VJP | risk | True | 0 | 0 |
| SOURCE / Joint_Selected_Family_Field_VJP | score_components | True | 0 | 0 |
| SOURCE / Joint_Selected_Family_Field_VJP | selected_endpoints | True | 0 | 0 |

| Executor | Complete epoch seconds (both repeats) | Peak allocated GiB (both) | Peak reserved GiB (both) |
| --- | --- | --- | --- |
| `factored` | 85.9 / 87.01 | 36.99 / 36.99 | 42.05 / 42.05 |
| `joint_selected_family_field` | 85.71 / 85.51 | 37.04 / 37.04 | 42.05 / 42.05 |

The balanced complete-epoch reduction is 0.9778%. Balanced incumbent/candidate/candidate/incumbent order; each epoch independently restored from the literal historical Base300 10% objective and Adam/PI state. Two replicates describe this device and workload; they do not establish a broad hardware speed claim.

Fresh-process recovery status is `completed`, qualified `True`; saved-config reload, model/Adam/PI/RNG/cursors, ordered recording columns and loss accumulation are judged by the bound recovery receipt. Existing unaffected qualifications remain historical evidence.

| Changed seam | Concrete change | Preserved mathematics / recording | Decision |
| --- | --- | --- | --- |
| Generic member-pair indexing | Share the left-major unordered pair iteration and fair-U/empirical-V denominator helpers. | Each caller retains its norm, summation order, J1 no-separation branch and family-specific aggregation. State core joint norms remain distinct from expanded projections. | Adopt the bounded cleanup; no speed claim. |
| Shape attraction and separation | Share generic endpoint A-minus-R reduction, PH normalization and ordered component accumulation. | Keep the direct historical J2 half-sum, finite/essential factors0.9/0.1, self/mutual categories, PH/location mixing order, compiled/direct arithmetic differences and detached records. | Adopt; bitwise scoring/gradient fixtures and real action/recovery checks support mathematical preservation. |
| Frozen artifact compatibility | Place helpers in member_pairs.py and retain the historical Shape compatibility pins alongside the qualified current source. | Restore base.py byte-for-byte after the rejected first placement; original State artifacts and SOURCE/Base300 loaders remain readable. Failed qualification evidence is retained. | Adopt the repaired helper location; reject the initial base.py placement. |
| Joint selected family and field VJP | Build fresh field-space cotangents, batch the selected State/Scale and PH/weighted-field reversals, and evaluate the active weighted complement once. | Fresh full-FP64 parameter-space ConFIG, every independent member, detached multipliers, exact selected/complement coupling, zero-multiplier derivative omission, atomic refusal and all accepted-action PI semantics. | Adopt after actual SOURCE/Base300 action, fresh-process resume/append and balanced timing; retain incumbent selectable. Initial conjugate and J1 fixture failures were repaired and preserved. |

## Fixed-state feedback mechanism

Fixed-state action mechanism only. Same observations; same-draw and independent-latent/complement finite risk checks. This is neither a learning trajectory nor a VALIDATION retention test. SOURCE starts with zero multipliers, so ordinary and disabled feedback omit the same primal field row; future PI feedback may differ from future disabled actions.

| Literal state | Draw law | Field | Ordinary delta | Disabled delta | Ordinary minus disabled |
| --- | --- | --- | ---: | ---: | ---: |
| R10_BaseShape300 | action | CH4 | -0.0002904 | -4.09e-05 | -0.0002495 |
| R10_BaseShape300 | action | CO | -0.001746 | -0.0003417 | -0.001404 |
| R10_BaseShape300 | action | T | -0.000276 | -5.818e-05 | -0.0002178 |
| R10_BaseShape300 | action | U_1 | -0.0007842 | -0.0004665 | -0.0003177 |
| R10_BaseShape300 | action | p | -0.0002643 | -0.0001438 | -0.0001205 |
| R10_BaseShape300 | independent | CH4 | -0.0001223 | -1.26e-05 | -0.0001097 |
| R10_BaseShape300 | independent | CO | -0.000799 | -0.0001891 | -0.0006099 |
| R10_BaseShape300 | independent | T | -0.0001341 | -3.093e-05 | -0.0001031 |
| R10_BaseShape300 | independent | U_1 | -0.0005214 | -0.0002858 | -0.0002355 |
| R10_BaseShape300 | independent | p | -0.0001845 | -9.835e-05 | -8.613e-05 |
| SOURCE | action | CH4 | -0.0001011 | -0.0001011 | 0 |
| SOURCE | action | CO | -0.0004758 | -0.0004758 | 0 |
| SOURCE | action | T | -0.0001323 | -0.0001323 | 0 |
| SOURCE | action | U_1 | -0.000275 | -0.000275 | 0 |
| SOURCE | action | p | -8.401e-05 | -8.401e-05 | 0 |
| SOURCE | independent | CH4 | -5.692e-05 | -5.692e-05 | 0 |
| SOURCE | independent | CO | -0.0002384 | -0.0002384 | 0 |
| SOURCE | independent | T | -9.483e-05 | -9.483e-05 | 0 |
| SOURCE | independent | U_1 | -5.787e-05 | -5.787e-05 | 0 |
| SOURCE | independent | p | -5.138e-05 | -5.138e-05 | 0 |

| Literal state | Feedback policy | Field | Batches predicting descent / independently restored batches |
| --- | --- | --- | ---: |
| R10_BaseShape300 | feedback_disabled | CH4 | 13 / 13 |
| R10_BaseShape300 | feedback_disabled | CO | 13 / 13 |
| R10_BaseShape300 | feedback_disabled | T | 13 / 13 |
| R10_BaseShape300 | feedback_disabled | U_1 | 13 / 13 |
| R10_BaseShape300 | feedback_disabled | p | 13 / 13 |
| R10_BaseShape300 | ordinary | CH4 | 13 / 13 |
| R10_BaseShape300 | ordinary | CO | 13 / 13 |
| R10_BaseShape300 | ordinary | T | 13 / 13 |
| R10_BaseShape300 | ordinary | U_1 | 13 / 13 |
| R10_BaseShape300 | ordinary | p | 13 / 13 |
| SOURCE | feedback_disabled | CH4 | 13 / 13 |
| SOURCE | feedback_disabled | CO | 13 / 13 |
| SOURCE | feedback_disabled | T | 13 / 13 |
| SOURCE | feedback_disabled | U_1 | 13 / 13 |
| SOURCE | feedback_disabled | p | 13 / 13 |
| SOURCE | ordinary | CH4 | 13 / 13 |
| SOURCE | ordinary | CO | 13 / 13 |
| SOURCE | ordinary | T | 13 / 13 |
| SOURCE | ordinary | U_1 | 13 / 13 |
| SOURCE | ordinary | p | 13 / 13 |

These are model-field-unit squared errors on selected-plus-rotating-complement physical quadrature, not native VALIDATION errors. Negative batch risk-gradient products with the actual Adam displacement predict descent. All finite mean/spread decompositions and numerical products remain in the portable engineering summary. Independently restored batches are not a sequence of training updates.

## Held-out field and represented-law results

VALIDATION100 is a reused development and selection panel from one correlated trajectory. J4/T256 observation/member identities, the native physical field mask and fixed selected SSS observer are retained. Paired and ten-block intervals quantify within-panel uncertainty, not independent training seeds.

| Recipe | Epoch | Field | Member-MSE ratio | Historical training MSE target (diagnostic) | Member RMSE in dataset units | Ensemble-mean RMSE | Spread contribution |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `Progressive100_BaseShape` | 300 | CH4 | 1.008 | 1.10 | 0.009306 | 0.009206 | 1.841e-06 |
| `Progressive100_BaseShape` | 300 | CO | 1.067 | 1.10 | 0.00671 | 0.006607 | 1.365e-06 |
| `Progressive100_BaseShape` | 300 | T | 1.049 | 1.10 | 279.3 | 276.2 | 1743 |
| `Progressive100_BaseShape` | 300 | U_1 | 1.019 | 1.10 | 34.72 | 34.56 | 11.24 |
| `Progressive100_BaseShape` | 300 | p | 1.003 | 1.10 | 5647 | 5635 | 1.337e+05 |
| `Progressive100_BaseShape` | 500 | CH4 | 1.03 | 1.10 | 0.009407 | 0.009315 | 1.731e-06 |
| `Progressive100_BaseShape` | 500 | CO | 1.075 | 1.10 | 0.006734 | 0.006638 | 1.281e-06 |
| `Progressive100_BaseShape` | 500 | T | 1.069 | 1.10 | 282 | 279 | 1662 |
| `Progressive100_BaseShape` | 500 | U_1 | 1.027 | 1.10 | 34.86 | 34.69 | 11.94 |
| `Progressive100_BaseShape` | 500 | p | 1.01 | 1.10 | 5668 | 5656 | 1.344e+05 |
| `Progressive100_BaseShape` | 1000 | CH4 | 1.027 | 1.10 | 0.009389 | 0.009303 | 1.618e-06 |
| `Progressive100_BaseShape` | 1000 | CO | 1.067 | 1.10 | 0.006709 | 0.006619 | 1.191e-06 |
| `Progressive100_BaseShape` | 1000 | T | 1.068 | 1.10 | 281.9 | 279 | 1590 |
| `Progressive100_BaseShape` | 1000 | U_1 | 1.014 | 1.10 | 34.63 | 34.47 | 11.03 |
| `Progressive100_BaseShape` | 1000 | p | 0.9738 | 1.10 | 5565 | 5553 | 1.373e+05 |
| `Progressive100_MemberMSE03_BaseShape` | 100 | CH4 | 1.046 | 1.03 | 0.009477 | 0.009394 | 1.583e-06 |
| `Progressive100_MemberMSE03_BaseShape` | 100 | CO | 1.086 | 1.03 | 0.006767 | 0.006675 | 1.235e-06 |
| `Progressive100_MemberMSE03_BaseShape` | 100 | T | 1.086 | 1.03 | 284.3 | 281.6 | 1506 |
| `Progressive100_MemberMSE03_BaseShape` | 100 | U_1 | 1.024 | 1.03 | 34.81 | 34.63 | 12.45 |
| `Progressive100_MemberMSE03_BaseShape` | 100 | p | 0.9757 | 1.03 | 5570 | 5562 | 8.984e+04 |
| `Progressive100_MemberMSE03_BaseShape` | 300 | CH4 | 1.012 | 1.03 | 0.009321 | 0.009236 | 1.577e-06 |
| `Progressive100_MemberMSE03_BaseShape` | 300 | CO | 1.053 | 1.03 | 0.006665 | 0.006584 | 1.081e-06 |
| `Progressive100_MemberMSE03_BaseShape` | 300 | T | 1.051 | 1.03 | 279.6 | 276.8 | 1555 |
| `Progressive100_MemberMSE03_BaseShape` | 300 | U_1 | 1.014 | 1.03 | 34.65 | 34.52 | 8.858 |
| `Progressive100_MemberMSE03_BaseShape` | 300 | p | 1.009 | 1.03 | 5663 | 5655 | 9.005e+04 |
| `Progressive100_MemberMSE03_BaseShape` | 500 | CH4 | 1.038 | 1.03 | 0.009442 | 0.009363 | 1.485e-06 |
| `Progressive100_MemberMSE03_BaseShape` | 500 | CO | 1.087 | 1.03 | 0.00677 | 0.00669 | 1.075e-06 |
| `Progressive100_MemberMSE03_BaseShape` | 500 | T | 1.075 | 1.03 | 282.8 | 280.2 | 1464 |
| `Progressive100_MemberMSE03_BaseShape` | 500 | U_1 | 1.018 | 1.03 | 34.7 | 34.56 | 9.644 |
| `Progressive100_MemberMSE03_BaseShape` | 500 | p | 0.9986 | 1.03 | 5635 | 5627 | 9.574e+04 |
| `Progressive100_MemberMSE03_BaseShape` | 1000 | CH4 | 1.022 | 1.03 | 0.009368 | 0.009294 | 1.393e-06 |
| `Progressive100_MemberMSE03_BaseShape` | 1000 | CO | 1.061 | 1.03 | 0.00669 | 0.006618 | 9.573e-07 |
| `Progressive100_MemberMSE03_BaseShape` | 1000 | T | 1.061 | 1.03 | 281 | 278.5 | 1400 |
| `Progressive100_MemberMSE03_BaseShape` | 1000 | U_1 | 1.006 | 1.03 | 34.51 | 34.37 | 9.332 |
| `Progressive100_MemberMSE03_BaseShape` | 1000 | p | 1.004 | 1.03 | 5650 | 5641 | 9.925e+04 |
| `Progressive100_MemberMSE03_BaseShape` | 1250 | CH4 | 1.049 | 1.03 | 0.00949 | 0.009411 | 1.481e-06 |
| `Progressive100_MemberMSE03_BaseShape` | 1250 | CO | 1.076 | 1.03 | 0.006736 | 0.00666 | 1.025e-06 |
| `Progressive100_MemberMSE03_BaseShape` | 1250 | T | 1.089 | 1.03 | 284.6 | 282.1 | 1437 |
| `Progressive100_MemberMSE03_BaseShape` | 1250 | U_1 | 1.023 | 1.03 | 34.79 | 34.67 | 8.6 |
| `Progressive100_MemberMSE03_BaseShape` | 1250 | p | 0.9798 | 1.03 | 5582 | 5573 | 1.064e+05 |
| `Progressive100_MemberMSE03_BaseShape` | 1500 | CH4 | 1.049 | 1.03 | 0.009491 | 0.009409 | 1.551e-06 |
| `Progressive100_MemberMSE03_BaseShape` | 1500 | CO | 1.073 | 1.03 | 0.006727 | 0.006647 | 1.066e-06 |
| `Progressive100_MemberMSE03_BaseShape` | 1500 | T | 1.091 | 1.03 | 284.9 | 282.3 | 1492 |
| `Progressive100_MemberMSE03_BaseShape` | 1500 | U_1 | 1.026 | 1.03 | 34.84 | 34.71 | 8.938 |
| `Progressive100_MemberMSE03_BaseShape` | 1500 | p | 1.006 | 1.03 | 5655 | 5645 | 1.143e+05 |
| `Progressive100_MemberMSE05_BaseShape` | 100 | CH4 | 1.027 | 1.05 | 0.009391 | 0.009303 | 1.645e-06 |
| `Progressive100_MemberMSE05_BaseShape` | 100 | CO | 1.077 | 1.05 | 0.006741 | 0.006647 | 1.259e-06 |
| `Progressive100_MemberMSE05_BaseShape` | 100 | T | 1.066 | 1.05 | 281.6 | 278.9 | 1536 |
| `Progressive100_MemberMSE05_BaseShape` | 100 | U_1 | 1.016 | 1.05 | 34.68 | 34.49 | 12.99 |
| `Progressive100_MemberMSE05_BaseShape` | 100 | p | 0.9809 | 1.05 | 5585 | 5577 | 9.338e+04 |
| `Progressive100_MemberMSE05_BaseShape` | 300 | CH4 | 1.024 | 1.05 | 0.009377 | 0.009286 | 1.7e-06 |
| `Progressive100_MemberMSE05_BaseShape` | 300 | CO | 1.068 | 1.05 | 0.006712 | 0.006622 | 1.203e-06 |
| `Progressive100_MemberMSE05_BaseShape` | 300 | T | 1.068 | 1.05 | 281.9 | 279.1 | 1615 |
| `Progressive100_MemberMSE05_BaseShape` | 300 | U_1 | 1.022 | 1.05 | 34.77 | 34.63 | 9.756 |
| `Progressive100_MemberMSE05_BaseShape` | 300 | p | 0.9771 | 1.05 | 5574 | 5565 | 1.02e+05 |
| `StaticBudget_BaseShape` | 300 | CH4 | 1.013 | 1.10 | 0.009329 | 0.009234 | 1.765e-06 |
| `StaticBudget_BaseShape` | 300 | CO | 1.067 | 1.10 | 0.006709 | 0.006609 | 1.333e-06 |
| `StaticBudget_BaseShape` | 300 | T | 1.049 | 1.10 | 279.4 | 276.4 | 1696 |
| `StaticBudget_BaseShape` | 300 | U_1 | 1.033 | 1.10 | 34.96 | 34.8 | 11.75 |
| `StaticBudget_BaseShape` | 300 | p | 0.9903 | 1.10 | 5612 | 5599 | 1.395e+05 |
| `StaticBudget_BaseShape` | 500 | CH4 | 1.039 | 1.10 | 0.009448 | 0.009354 | 1.766e-06 |
| `StaticBudget_BaseShape` | 500 | CO | 1.083 | 1.10 | 0.00676 | 0.00666 | 1.342e-06 |
| `StaticBudget_BaseShape` | 500 | T | 1.077 | 1.10 | 283.1 | 280.2 | 1662 |
| `StaticBudget_BaseShape` | 500 | U_1 | 1.021 | 1.10 | 34.75 | 34.57 | 12.27 |
| `StaticBudget_BaseShape` | 500 | p | 0.9962 | 1.10 | 5628 | 5616 | 1.399e+05 |

MSE and spread contributions use squared decoded dataset-field units; RMSE uses decoded dataset-field units. Unknown unit names remain unknown. TRAIN SOURCE references and native VALIDATION denominators are distinct; the historical 1.10 rule is not a 3%/5% verdict.

The following flags retain the original MSE-target diagnostics. The current decision guard is 5% pooled member RMSE (MSE ratio 1.1025), shown separately above; failure of an old flag is not automatic rejection.

| Recipe | Epoch | Historical all-field MSE1.03 flag | Historical all-field MSE1.05 flag | Historical MSE target | Historical target flag |
| --- | ---: | --- | --- | ---: | --- |
| `Progressive100_BaseShape` | 300 | False | False | 1.1 | True |
| `Progressive100_BaseShape` | 500 | False | False | 1.1 | True |
| `Progressive100_BaseShape` | 1000 | False | False | 1.1 | True |
| `Progressive100_MemberMSE03_BaseShape` | 100 | False | False | 1.03 | False |
| `Progressive100_MemberMSE03_BaseShape` | 300 | False | False | 1.03 | False |
| `Progressive100_MemberMSE03_BaseShape` | 500 | False | False | 1.03 | False |
| `Progressive100_MemberMSE03_BaseShape` | 1000 | False | False | 1.03 | False |
| `Progressive100_MemberMSE03_BaseShape` | 1250 | False | False | 1.03 | False |
| `Progressive100_MemberMSE03_BaseShape` | 1500 | False | False | 1.03 | False |
| `Progressive100_MemberMSE05_BaseShape` | 100 | False | False | 1.05 | False |
| `Progressive100_MemberMSE05_BaseShape` | 300 | False | False | 1.05 | False |
| `StaticBudget_BaseShape` | 300 | False | False | 1.1 | True |
| `StaticBudget_BaseShape` | 500 | False | False | 1.1 | True |

The current pooled-member-RMSE guard is inclusive; the old MSE flags remain diagnostics. Paired and original ten-block intervals are sensitivity summaries, not extra acceptance gates. Both interval sets and all predeclared paired recipe/age comparisons are retained in the portable numerical summary.

| Recipe | Epoch | Family | SOURCE A / R / S | Candidate A / R / S | Change A / R / S [fair-score interval] |
| --- | ---: | --- | --- | --- | --- |
| `Progressive100_BaseShape` | 300 | State | 0.4166 / 0.05618 / 0.3604 | 0.4029 / 0.03423 / 0.3687 | -0.01372 / -0.02195 / 0.008234; S [1.472e-05, 0.01575] |
| `Progressive100_BaseShape` | 300 | Complete expanded Scale | 2.697 / 0.4948 / 2.202 | 2.625 / 0.3032 / 2.322 | -0.07224 / -0.1916 / 0.1193; S [0.095, 0.1429] |
| `Progressive100_BaseShape` | 300 | PH Shape | 3.632 / 0.8744 / 2.757 | 3.337 / 0.9451 / 2.392 | -0.2946 / 0.07071 / -0.3653; S [-0.4173, -0.3142] |
| `Progressive100_BaseShape` | 300 | Location / TRAIN unit | 12.82 / 1.713 / 11.11 | 12.5 / 1.138 / 11.36 | -0.3194 / -0.5758 / 0.2564; S [0.04071, 0.4637] |
| `Progressive100_BaseShape` | 500 | State | 0.4166 / 0.05618 / 0.3604 | 0.4051 / 0.03372 / 0.3714 | -0.01153 / -0.02246 / 0.01094; S [0.003783, 0.01839] |
| `Progressive100_BaseShape` | 500 | Complete expanded Scale | 2.697 / 0.4948 / 2.202 | 2.644 / 0.3032 / 2.341 | -0.05333 / -0.1916 / 0.1383; S [0.1138, 0.1623] |
| `Progressive100_BaseShape` | 500 | PH Shape | 3.632 / 0.8744 / 2.757 | 3.393 / 0.9418 / 2.451 | -0.2385 / 0.06734 / -0.3059; S [-0.3529, -0.2573] |
| `Progressive100_BaseShape` | 500 | Location / TRAIN unit | 12.82 / 1.713 / 11.11 | 12.62 / 1.146 / 11.47 | -0.2039 / -0.5674 / 0.3635; S [0.1534, 0.5811] |
| `Progressive100_BaseShape` | 1000 | State | 0.4166 / 0.05618 / 0.3604 | 0.4003 / 0.03208 / 0.3682 | -0.01635 / -0.0241 / 0.007745; S [-0.002536, 0.0173] |
| `Progressive100_BaseShape` | 1000 | Complete expanded Scale | 2.697 / 0.4948 / 2.202 | 2.626 / 0.2894 / 2.337 | -0.07092 / -0.2054 / 0.1345; S [0.1085, 0.1608] |
| `Progressive100_BaseShape` | 1000 | PH Shape | 3.632 / 0.8744 / 2.757 | 3.37 / 0.9344 / 2.436 | -0.2611 / 0.06002 / -0.3211; S [-0.3631, -0.2789] |
| `Progressive100_BaseShape` | 1000 | Location / TRAIN unit | 12.82 / 1.713 / 11.11 | 12.55 / 1.095 / 11.45 | -0.2715 / -0.6183 / 0.3468; S [0.08888, 0.6099] |
| `Progressive100_MemberMSE03_BaseShape` | 100 | State | 0.4166 / 0.05618 / 0.3604 | 0.401 / 0.03506 / 0.3659 | -0.01567 / -0.02112 / 0.005447; S [-0.001858, 0.01234] |
| `Progressive100_MemberMSE03_BaseShape` | 100 | Complete expanded Scale | 2.697 / 0.4948 / 2.202 | 2.653 / 0.304 / 2.349 | -0.04435 / -0.1909 / 0.1465; S [0.1284, 0.1638] |
| `Progressive100_MemberMSE03_BaseShape` | 100 | PH Shape | 3.632 / 0.8744 / 2.757 | 3.376 / 0.912 / 2.464 | -0.2555 / 0.03756 / -0.2931; S [-0.3335, -0.2515] |
| `Progressive100_MemberMSE03_BaseShape` | 100 | Location / TRAIN unit | 12.82 / 1.713 / 11.11 | 12.51 / 1.144 / 11.37 | -0.3068 / -0.5689 / 0.2621; S [0.04734, 0.4728] |
| `Progressive100_MemberMSE03_BaseShape` | 300 | State | 0.4166 / 0.05618 / 0.3604 | 0.4057 / 0.03204 / 0.3737 | -0.01089 / -0.02414 / 0.01324; S [0.00553, 0.02052] |
| `Progressive100_MemberMSE03_BaseShape` | 300 | Complete expanded Scale | 2.697 / 0.4948 / 2.202 | 2.641 / 0.2787 / 2.362 | -0.05645 / -0.2161 / 0.1596; S [0.1381, 0.1819] |
| `Progressive100_MemberMSE03_BaseShape` | 300 | PH Shape | 3.632 / 0.8744 / 2.757 | 3.358 / 0.9123 / 2.445 | -0.2737 / 0.03787 / -0.3116; S [-0.3652, -0.2598] |
| `Progressive100_MemberMSE03_BaseShape` | 300 | Location / TRAIN unit | 12.82 / 1.713 / 11.11 | 12.65 / 1.074 / 11.57 | -0.1716 / -0.6396 / 0.4681; S [0.2601, 0.6718] |
| `Progressive100_MemberMSE03_BaseShape` | 500 | State | 0.4166 / 0.05618 / 0.3604 | 0.4008 / 0.03221 / 0.3686 | -0.01585 / -0.02397 / 0.008127; S [-0.002863, 0.01949] |
| `Progressive100_MemberMSE03_BaseShape` | 500 | Complete expanded Scale | 2.697 / 0.4948 / 2.202 | 2.655 / 0.283 / 2.372 | -0.04245 / -0.2118 / 0.1694; S [0.1415, 0.2005] |
| `Progressive100_MemberMSE03_BaseShape` | 500 | PH Shape | 3.632 / 0.8744 / 2.757 | 3.362 / 0.9158 / 2.446 | -0.2696 / 0.0414 / -0.3109; S [-0.3627, -0.2598] |
| `Progressive100_MemberMSE03_BaseShape` | 500 | Location / TRAIN unit | 12.82 / 1.713 / 11.11 | 12.47 / 1.078 / 11.39 | -0.3507 / -0.6358 / 0.2852; S [0.03605, 0.552] |
| `Progressive100_MemberMSE03_BaseShape` | 1000 | State | 0.4166 / 0.05618 / 0.3604 | 0.4083 / 0.03109 / 0.3772 | -0.008362 / -0.02509 / 0.01673; S [0.006839, 0.02733] |
| `Progressive100_MemberMSE03_BaseShape` | 1000 | Complete expanded Scale | 2.697 / 0.4948 / 2.202 | 2.623 / 0.2741 / 2.349 | -0.07374 / -0.2207 / 0.147; S [0.1201, 0.1711] |
| `Progressive100_MemberMSE03_BaseShape` | 1000 | PH Shape | 3.632 / 0.8744 / 2.757 | 3.382 / 0.9083 / 2.474 | -0.2491 / 0.03389 / -0.283; S [-0.3278, -0.239] |
| `Progressive100_MemberMSE03_BaseShape` | 1000 | Location / TRAIN unit | 12.82 / 1.713 / 11.11 | 12.85 / 1.05 / 11.8 | 0.02909 / -0.6632 / 0.6923; S [0.4711, 0.9456] |
| `Progressive100_MemberMSE03_BaseShape` | 1250 | State | 0.4166 / 0.05618 / 0.3604 | 0.3944 / 0.03057 / 0.3638 | -0.02222 / -0.02561 / 0.003384; S [-0.003831, 0.01076] |
| `Progressive100_MemberMSE03_BaseShape` | 1250 | Complete expanded Scale | 2.697 / 0.4948 / 2.202 | 2.629 / 0.2732 / 2.355 | -0.0686 / -0.2216 / 0.153; S [0.1328, 0.1731] |
| `Progressive100_MemberMSE03_BaseShape` | 1250 | PH Shape | 3.632 / 0.8744 / 2.757 | 3.347 / 0.9222 / 2.425 | -0.2842 / 0.04772 / -0.3319; S [-0.3828, -0.2854] |
| `Progressive100_MemberMSE03_BaseShape` | 1250 | Location / TRAIN unit | 12.82 / 1.713 / 11.11 | 12.38 / 1.064 / 11.32 | -0.4375 / -0.6494 / 0.2119; S [0.01626, 0.414] |
| `Progressive100_MemberMSE03_BaseShape` | 1500 | State | 0.4166 / 0.05618 / 0.3604 | 0.4036 / 0.03084 / 0.3728 | -0.013 / -0.02534 / 0.01234; S [0.003765, 0.02121] |
| `Progressive100_MemberMSE03_BaseShape` | 1500 | Complete expanded Scale | 2.697 / 0.4948 / 2.202 | 2.641 / 0.2718 / 2.369 | -0.05645 / -0.223 / 0.1665; S [0.1439, 0.1898] |
| `Progressive100_MemberMSE03_BaseShape` | 1500 | PH Shape | 3.632 / 0.8744 / 2.757 | 3.349 / 0.9136 / 2.436 | -0.2822 / 0.03915 / -0.3214; S [-0.3725, -0.2738] |
| `Progressive100_MemberMSE03_BaseShape` | 1500 | Location / TRAIN unit | 12.82 / 1.713 / 11.11 | 12.63 / 1.05 / 11.58 | -0.1911 / -0.6629 / 0.4718; S [0.214, 0.7385] |
| `Progressive100_MemberMSE05_BaseShape` | 100 | State | 0.4166 / 0.05618 / 0.3604 | 0.4031 / 0.03599 / 0.3671 | -0.01357 / -0.02019 / 0.006616; S [-0.002394, 0.01554] |
| `Progressive100_MemberMSE05_BaseShape` | 100 | Complete expanded Scale | 2.697 / 0.4948 / 2.202 | 2.632 / 0.3111 / 2.321 | -0.06541 / -0.1837 / 0.1183; S [0.09388, 0.1411] |
| `Progressive100_MemberMSE05_BaseShape` | 100 | PH Shape | 3.632 / 0.8744 / 2.757 | 3.377 / 0.9246 / 2.452 | -0.2549 / 0.05016 / -0.3051; S [-0.3498, -0.2611] |
| `Progressive100_MemberMSE05_BaseShape` | 100 | Location / TRAIN unit | 12.82 / 1.713 / 11.11 | 12.48 / 1.174 / 11.31 | -0.3407 / -0.5398 / 0.1991; S [-0.02163, 0.4115] |
| `Progressive100_MemberMSE05_BaseShape` | 300 | State | 0.4166 / 0.05618 / 0.3604 | 0.3994 / 0.03244 / 0.3669 | -0.01727 / -0.02374 / 0.006473; S [-0.00158, 0.01407] |
| `Progressive100_MemberMSE05_BaseShape` | 300 | Complete expanded Scale | 2.697 / 0.4948 / 2.202 | 2.632 / 0.2854 / 2.346 | -0.06564 / -0.2095 / 0.1438; S [0.1249, 0.1627] |
| `Progressive100_MemberMSE05_BaseShape` | 300 | PH Shape | 3.632 / 0.8744 / 2.757 | 3.348 / 0.9241 / 2.424 | -0.2831 / 0.04967 / -0.3327; S [-0.3862, -0.2811] |
| `Progressive100_MemberMSE05_BaseShape` | 300 | Location / TRAIN unit | 12.82 / 1.713 / 11.11 | 12.45 / 1.087 / 11.36 | -0.3698 / -0.6266 / 0.2567; S [0.04254, 0.4746] |
| `StaticBudget_BaseShape` | 300 | State | 0.4166 / 0.05618 / 0.3604 | 0.4012 / 0.03389 / 0.3673 | -0.01546 / -0.02229 / 0.006826; S [-0.001021, 0.01383] |
| `StaticBudget_BaseShape` | 300 | Complete expanded Scale | 2.697 / 0.4948 / 2.202 | 2.629 / 0.3045 / 2.325 | -0.06791 / -0.1903 / 0.1224; S [0.1015, 0.1438] |
| `StaticBudget_BaseShape` | 300 | PH Shape | 3.632 / 0.8744 / 2.757 | 3.343 / 0.9428 / 2.4 | -0.2886 / 0.0684 / -0.357; S [-0.4098, -0.3058] |
| `StaticBudget_BaseShape` | 300 | Location / TRAIN unit | 12.82 / 1.713 / 11.11 | 12.49 / 1.159 / 11.33 | -0.3337 / -0.5544 / 0.2206; S [-0.0081, 0.4375] |
| `StaticBudget_BaseShape` | 500 | State | 0.4166 / 0.05618 / 0.3604 | 0.4 / 0.03445 / 0.3655 | -0.01667 / -0.02173 / 0.005066; S [-0.003254, 0.01374] |
| `StaticBudget_BaseShape` | 500 | Complete expanded Scale | 2.697 / 0.4948 / 2.202 | 2.651 / 0.3096 / 2.342 | -0.04574 / -0.1853 / 0.1395; S [0.1128, 0.1665] |
| `StaticBudget_BaseShape` | 500 | PH Shape | 3.632 / 0.8744 / 2.757 | 3.38 / 0.9573 / 2.423 | -0.2516 / 0.08286 / -0.3344; S [-0.3878, -0.2834] |
| `StaticBudget_BaseShape` | 500 | Location / TRAIN unit | 12.82 / 1.713 / 11.11 | 12.57 / 1.165 / 11.4 | -0.2495 / -0.5482 / 0.2987; S [0.1019, 0.5076] |

Attraction, positive member separation and fair score retain A-minus-R semantics. No training-loss decrease, attraction-only decrease, PH gain or point field pass establishes complete physical-law recovery or posterior calibration. Complete Scale and unoptimized task/location costs remain part of the choice.

## Fixed terminal TEST100 assessment

The actual first 100 of 1000 TEST frames share T256 observations, J4 member seeds, Q4096 observer support, native physical masks and TRAIN-fitted definitions between SOURCE and last at 1500. The authorization opens only this declared panel; it does not retroactively change historical TEST-lock metadata. Paired-condition and ten contiguous ten-frame block intervals remain distinct.

| Observer | SOURCE A / R / S | Last at 1500 A / R / S | ΔS [paired 95%] | ΔS [ten-block 95%] |
| --- | --- | --- | --- | --- |
| State | 0.3454 / 0.05889 / 0.2866 | 0.338 / 0.03083 / 0.3072 | 0.0206 [0.01229, 0.02826] | 0.0206 [0.00963, 0.03111] |
| Complete expanded Scale | 2.397 / 0.4915 / 1.906 | 2.329 / 0.2638 / 2.065 | 0.1588 [0.1358, 0.1811] | 0.1588 [0.1285, 0.1905] |
| PH Shape | 2.818 / 0.7953 / 2.023 | 2.616 / 0.8458 / 1.77 | -0.2526 [-0.2851, -0.2183] | -0.2526 [-0.3018, -0.2] |
| Location / TRAIN unit | 12.67 / 1.676 / 11 | 12.62 / 0.9992 / 11.63 | 0.6292 [0.3651, 0.8815] | 0.6292 [0.2783, 0.9838] |

| Field | SOURCE member RMSE | Last at 1500 member RMSE | Member-RMSE ratio [paired 95%; ten-block 95%] | SOURCE mean RMSE | Last at 1500 mean RMSE |
| --- | ---: | ---: | --- | ---: | ---: |
| CH4 | 0.008942 | 0.009076 | 1.015 [1.005, 1.026]; [1.004, 1.025] | 0.008741 | 0.008994 |
| CO | 0.006465 | 0.006655 | 1.029 [1.022, 1.037]; [1.02, 1.037] | 0.006265 | 0.006579 |
| T | 262.6 | 272.3 | 1.037 [1.027, 1.048]; [1.026, 1.046] | 257.7 | 269.8 |
| U_1 | 26.6 | 27.13 | 1.02 [1.01, 1.031]; [1.008, 1.034] | 26.23 | 26.99 |
| p | 4831 | 4910 | 1.016 [0.9919, 1.041]; [0.9862, 1.054] | 4819 | 4899 |

Absolute RMSE uses decoded dataset-field units; unknown physical unit names remain explicitly unknown. Complete MSE/spread quantities and both mean/member RMSE interval sets are saved in the portable TEST evidence.

| Frozen component | SOURCE A / R / S | Last at 1500 A / R / S | ΔS [paired 95%] | ΔS [ten-block 95%] |
| --- | --- | --- | --- | --- |
| Scale blocks / signed | 0.4642 / 0.07762 / 0.3865 | 0.464 / 0.0469 / 0.4171 | 0.0306 [0.02644, 0.03431] | 0.0306 [0.02404, 0.03689] |
| Scale blocks / joint | 2.569 / 0.54 / 2.029 | 2.517 / 0.2788 / 2.238 | 0.2084 [0.1749, 0.2413] | 0.2084 [0.1686, 0.2502] |
| Scale blocks / log_power_self | 0.8835 / 0.2491 / 0.6344 | 0.7906 / 0.1147 / 0.6759 | 0.04149 [0.02543, 0.05765] | 0.04149 [0.02468, 0.05754] |
| Scale blocks / rho | 0.1733 / 0.03475 / 0.1386 | 0.1681 / 0.02023 / 0.1478 | 0.009239 [0.004372, 0.0139] | 0.009239 [0.005346, 0.01338] |
| Scale blocks / third_order | 0.122 / 0.02007 / 0.1019 | 0.12 / 0.01329 / 0.1067 | 0.00476 [0.001588, 0.007937] | 0.00476 [1.454e-05, 0.009901] |
| PH Shape components / self.finite | 1.397 / 0.4201 / 0.9767 | 1.262 / 0.4468 / 0.8154 | -0.1613 [-0.183, -0.1388] | -0.1613 [-0.1955, -0.1217] |
| PH Shape components / self.essential | 0.07798 / 0.0162 / 0.06178 | 0.06549 / 0.009456 / 0.05604 | -0.005744 [-0.009962, -0.001736] | -0.005744 [-0.01051, -0.0007576] |
| PH Shape components / mutual.finite | 1.21 / 0.336 / 0.8736 | 1.166 / 0.3689 / 0.7971 | -0.07647 [-0.08834, -0.06406] | -0.07647 [-0.09038, -0.06256] |
| PH Shape components / mutual.essential | 0.134 / 0.02301 / 0.111 | 0.1225 / 0.02059 / 0.1019 | -0.009034 [-0.01537, -0.00302] | -0.009034 [-0.01549, -0.002985] |
| State groups / marginal | 0.263 / 0.03972 / 0.2233 | 0.2596 / 0.02197 / 0.2376 | 0.01425 [0.007706, 0.02036] | 0.01425 [0.005567, 0.02275] |
| State groups / mixed | 0.223 / 0.04329 / 0.1798 | 0.2157 / 0.0215 / 0.1942 | 0.01445 [0.009097, 0.01931] | 0.01445 [0.007544, 0.02088] |

| Frozen task | SOURCE raw | Last at 1500 raw | TRAIN normalizer | Normalized Δ [paired 95%] | Normalized Δ [ten-block 95%] |
| --- | ---: | ---: | ---: | --- | --- |
| event | 0.01691 | 0.02418 | 0.008918 | 0.8149 [0.6396, 0.996] | 0.8149 [0.4689, 1.167] |
| regional | 0.05766 | 0.06302 | 0.3541 | 0.01514 [-0.005092, 0.03618] | 0.01514 [-0.01477, 0.04736] |

Negative task changes favor last at 1500. These unoptimized tasks and location remain visible even when PH improves. No cross-split paired interval or independent training-seed conclusion is claimed.

## TRAIN-to-VALIDATION transfer

Each entry is candidate minus its matched SOURCE under the same fixed observer: attraction / positive separation / fair score. Brackets describe the paired within-split fair-score interval. The last column subtracts the VALIDATION change from the TRAIN change; it is a descriptive cross-panel difference, with no independent cross-panel interval. VALIDATION is a reused development panel on the same trajectory.

| Recipe | Epoch | Observer | TRAIN A / R / S | VALIDATION A / R / S | TRAIN − VALIDATION S |
| --- | ---: | --- | --- | --- | ---: |
| `Progressive100_MemberMSE03_BaseShape` | 1500 | State | -0.02768 / -0.01886 / -0.008824; S [-0.00942, -0.00825] | -0.013 / -0.02534 / 0.01234; S [0.003765, 0.02121] | -0.02116 |
| `Progressive100_MemberMSE03_BaseShape` | 1500 | Complete expanded Scale | -0.1838 / -0.1592 / -0.02468; S [-0.02805, -0.02147] | -0.05645 / -0.223 / 0.1665; S [0.1439, 0.1898] | -0.1912 |
| `Progressive100_MemberMSE03_BaseShape` | 1500 | PH Shape | -0.3822 / 0.01912 / -0.4014; S [-0.4119, -0.3916] | -0.2822 / 0.03915 / -0.3214; S [-0.3725, -0.2738] | -0.07998 |
| `Progressive100_MemberMSE03_BaseShape` | 1500 | Location / TRAIN unit | -0.4561 / -0.3875 / -0.06864; S [-0.08234, -0.05582] | -0.1911 / -0.6629 / 0.4718; S [0.214, 0.7385] | -0.5404 |

For each TRAIN field, the J4 candidate mean-error and 3/4 unbiased member-variance contributions are divided by the matched TRAIN SOURCE member MSE; their sum is the TRAIN member-MSE ratio.

| Recipe | Epoch | Field | TRAIN ratio | TRAIN mean / 3/4 variance | VALIDATION ratio | TRAIN − VALIDATION ratio |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| `Progressive100_MemberMSE03_BaseShape` | 1500 | CH4 | 1.041 | 0.9008 / 0.1404 | 1.049 | -0.007723 |
| `Progressive100_MemberMSE03_BaseShape` | 1500 | CO | 1.041 | 0.9235 / 0.117 | 1.073 | -0.03235 |
| `Progressive100_MemberMSE03_BaseShape` | 1500 | T | 1.061 | 0.9052 / 0.1557 | 1.091 | -0.02988 |
| `Progressive100_MemberMSE03_BaseShape` | 1500 | U_1 | 1.038 | 0.9401 / 0.09743 | 1.026 | 0.01191 |
| `Progressive100_MemberMSE03_BaseShape` | 1500 | p | 1.026 | 0.9205 / 0.1059 | 1.006 | 0.02081 |

## Unoptimized task evidence

Event and regional changes use the frozen TRAIN task-normalizer units; negative candidate-minus-SOURCE changes favor the candidate. Both matched-condition and original ten-block intervals are shown. These tasks are evaluated from cached members and remain distinct from the optimized observers.

| Recipe | Epoch | Task | SOURCE raw mean | Candidate raw mean | Normalized change [paired 95%] | Original ten-block 95% |
| --- | ---: | --- | ---: | ---: | --- | --- |
| `Progressive100_BaseShape` | 300 | event | 0.01887 | 0.03004 | 1.253 [1.082, 1.427] | [0.9329, 1.602] |
| `Progressive100_BaseShape` | 300 | regional | 0.07647 | 0.0819 | 0.01533 [-0.004677, 0.0353] | [-0.01506, 0.04713] |
| `Progressive100_BaseShape` | 500 | event | 0.01887 | 0.01775 | -0.1252 [-0.2438, -0.005242] | [-0.2598, 0.01072] |
| `Progressive100_BaseShape` | 500 | regional | 0.07647 | 0.08512 | 0.02442 [0.004724, 0.04445] | [-0.01077, 0.05885] |
| `Progressive100_BaseShape` | 1000 | event | 0.01887 | 0.01817 | -0.07778 [-0.2026, 0.0454] | [-0.2225, 0.1028] |
| `Progressive100_BaseShape` | 1000 | regional | 0.07647 | 0.08305 | 0.01857 [0.001184, 0.03665] | [-0.004022, 0.04103] |
| `Progressive100_MemberMSE03_BaseShape` | 100 | event | 0.01887 | 0.02662 | 0.8695 [0.6885, 1.047] | [0.5368, 1.199] |
| `Progressive100_MemberMSE03_BaseShape` | 100 | regional | 0.07647 | 0.07791 | 0.004045 [-0.01377, 0.02061] | [-0.02578, 0.03528] |
| `Progressive100_MemberMSE03_BaseShape` | 300 | event | 0.01887 | 0.02892 | 1.127 [0.9601, 1.298] | [0.8372, 1.437] |
| `Progressive100_MemberMSE03_BaseShape` | 300 | regional | 0.07647 | 0.08078 | 0.01215 [-0.005969, 0.02963] | [-0.01451, 0.03707] |
| `Progressive100_MemberMSE03_BaseShape` | 500 | event | 0.01887 | 0.02008 | 0.1355 [0.004311, 0.2729] | [-0.007458, 0.2918] |
| `Progressive100_MemberMSE03_BaseShape` | 500 | regional | 0.07647 | 0.08557 | 0.02568 [0.004915, 0.04587] | [-0.0006439, 0.05048] |
| `Progressive100_MemberMSE03_BaseShape` | 1000 | event | 0.01887 | 0.03162 | 1.43 [1.254, 1.613] | [1.107, 1.776] |
| `Progressive100_MemberMSE03_BaseShape` | 1000 | regional | 0.07647 | 0.078 | 0.004317 [-0.01543, 0.02429] | [-0.03085, 0.04057] |
| `Progressive100_MemberMSE03_BaseShape` | 1250 | event | 0.01887 | 0.02978 | 1.223 [1.051, 1.393] | [0.9089, 1.612] |
| `Progressive100_MemberMSE03_BaseShape` | 1250 | regional | 0.07647 | 0.07963 | 0.008904 [-0.01598, 0.03458] | [-0.03927, 0.06602] |
| `Progressive100_MemberMSE03_BaseShape` | 1500 | event | 0.01887 | 0.02102 | 0.2412 [0.1218, 0.36] | [0.117, 0.3639] |
| `Progressive100_MemberMSE03_BaseShape` | 1500 | regional | 0.07647 | 0.07605 | -0.001204 [-0.02162, 0.01831] | [-0.03023, 0.03313] |
| `Progressive100_MemberMSE05_BaseShape` | 100 | event | 0.01887 | 0.02178 | 0.327 [0.1807, 0.4637] | [0.1057, 0.5521] |
| `Progressive100_MemberMSE05_BaseShape` | 100 | regional | 0.07647 | 0.08012 | 0.01031 [-0.004681, 0.02583] | [-0.007194, 0.02784] |
| `Progressive100_MemberMSE05_BaseShape` | 300 | event | 0.01887 | 0.02614 | 0.8154 [0.6572, 0.9787] | [0.5491, 1.087] |
| `Progressive100_MemberMSE05_BaseShape` | 300 | regional | 0.07647 | 0.07999 | 0.009922 [-0.008672, 0.02816] | [-0.01638, 0.03612] |
| `StaticBudget_BaseShape` | 300 | event | 0.01887 | 0.02296 | 0.4593 [0.3127, 0.6062] | [0.2503, 0.6689] |
| `StaticBudget_BaseShape` | 300 | regional | 0.07647 | 0.07921 | 0.007723 [-0.01328, 0.02863] | [-0.02173, 0.03821] |
| `StaticBudget_BaseShape` | 500 | event | 0.01887 | 0.01823 | -0.07144 [-0.1918, 0.0425] | [-0.2314, 0.08926] |
| `StaticBudget_BaseShape` | 500 | regional | 0.07647 | 0.08425 | 0.02197 [0.004458, 0.04007] | [-0.009673, 0.04843] |

## Inclusive training and assessment cost

Recorded R11 closed occupation is 42.76 GPU-hours against the inclusive 48-hour ceiling, with 33 closed leases and 0 active leases. Failed/paused work remains charged. Known CPU process time is 2.28e+05 seconds, including 2.241e+05 seconds inside GPU leases and 3980 seconds of standalone work. These CPU clocks are not added to GPU occupation. Missing quantities remain unavailable.

| Closed lease phase | Occupied GPU-hours |
| --- | ---: |
| assessment | 0.4765 |
| learning | 41.7 |
| preparation | 0.5815 |

| Recorded device UUID | Closed leases | Occupied GPU-hours |
| --- | ---: | ---: |
| `GPU-233fcd85-5c6a-6212-3f44-655252afec70` | 13 | 7.413 |
| `GPU-3ceda40c-fd5c-4b88-6c47-b3301711571e` | 20 | 35.35 |

Simultaneous device durations add to occupation; this is not elapsed campaign wall time. Earlier GPU0 costs remain included, while the final continuation and assessments obey the later GPU1-only runtime restriction. Device metadata remains in the compact cost summary.

| Recipe | Complete timed epochs | Mean epoch wall seconds | Mean train seconds | Mean callback/reporting seconds |
| --- | ---: | ---: | ---: | ---: |
| `Progressive100_MemberMSE05_BaseShape` | 300 | 81.15 | 80.87 | 0.2796 |
| `Progressive100_MemberMSE03_BaseShape` | 1500 | 83.79 | 83.44 | 0.3469 |

| Recipe | Epochs with update / data-wait records | Mean update seconds/action | Mean data-wait seconds/action |
| --- | ---: | ---: | ---: |
| `Progressive100_MemberMSE05_BaseShape` | 300 / 300 of 300 | 6.642 | 0.07612 |
| `Progressive100_MemberMSE03_BaseShape` | 1500 / 1500 of 1500 | 6.852 | 0.07958 |

The preserved terminal TRAIN companion queue tail is 762.8 seconds and is distinct from the initial epoch-300 sequence tails. Complete-epoch clocks include data wait; update and wait columns are means of recorded epoch-mean action times. Failed/paused leases account for 112.2 seconds, and failed CPU work with known scope for 195.7 seconds. Measured CPU work with unknown lease scope is 1519 seconds and stays outside the known CPU total. Source pretraining and historical SOURCE cache creation are outside this R11 ledger; absent clocks and untimed report overhead are not reconstructed as zeros.

The separately authorized TEST assessment adds 93.165 occupied GPU1 seconds and 247.599 known standalone CPU process seconds; generation CPU remains enclosed once. Its distinct scoring tail is 170.307 wall seconds, with 168.237 active scoring and 2.070 unattributed elapsed seconds. It does not replace or add to the earlier TRAIN tail as a CPU process clock.

## Material limitations

VALIDATION was reused during development. The new TEST100 panel assesses only the fixed last checkpoint at epoch 1500; it does not select an age, fit an observer or establish performance over all TEST frames.

The current 5% guard applies to pooled expected-member RMSE. Ensemble-mean RMSE is reported separately and can exceed 5%; lower spread does not establish uncertainty calibration.

State, complete Scale, PH, location and unoptimized tasks retain separate observables and scales. A PH gain does not imply every family or physical field improves.

Complete changing-draw TRAIN curves continue to improve and do not establish convergence. Split differences are descriptive; no independent training-seed or paired cross-panel interval is claimed.

Recorded GPU/CPU cost includes known failures and explicit timers. Untimed pre-lease and report overhead remain unknown, so recorded CPU work is a lower bound. Historical SOURCE cache creation is excluded.

## Figure index

| Figure | Evidence / page |
| --- | --- |
| 1 | split coherence / 1 |
| 2 | coherence trajectory / 1 |
| 3 | late coherence / 1 |
| 4 | rmse cost / 1 |
| 5 | fidelity / 1 |
| 6 | fidelity / 2 |
| 7 | fidelity / 3 |
| 8 | tradeoff / 1 |
| 9 | morphology / 1 |
| 10 | morphology / 2 |
| 11 | morphology / 3 |
| 12 | morphology / 4 |
| 13 | state scale / 1 |
| 14 | state scale / 2 |
| 15 | state scale / 3 |
| 16 | state scale / 4 |
| 17 | state scale / 5 |
| 18 | training / 1 |
| 19 | training / 2 |
| 20 | training / 3 |
| 21 | training / 4 |
| 22 | startup / 1 |
| 23 | startup / 2 |
| 24 | startup / 3 |
| 25 | mean spread / 1 |
| 26 | mean spread / 2 |
| 27 | mean spread / 3 |
| 28 | engineering / 1 |
| 29 | mechanism / 1 |
| 30 | physical examples / 1 |
| 31 | physical examples / 2 |
| 32 | physical examples / 3 |
| 33 | physical examples / 4 |
| 34 | physical examples / 5 |
| 35 | physical examples / 6 |
| 36 | regional excursion / 1 |
| 37 | regional excursion / 2 |
| 38 | example ph scale / 1 |
| 39 | example ph scale / 2 |

![Round 11 fidelity page 1](figures/fidelity_01.png)

Figure 5. Matched VALIDATION100/J4 native pooled-member-RMSE ratios with paired 95% intervals. The current user guard is 1.05 RMSE (1.1025 MSE); original 3%/5% MSE flags are historical diagnostics, not rejection gates. [PDF master](figures/fidelity_01.pdf).

![Round 11 fidelity page 2](figures/fidelity_02.png)

Figure 6. Matched VALIDATION100/J4 native pooled-member-RMSE ratios with paired 95% intervals. The current user guard is 1.05 RMSE (1.1025 MSE); original 3%/5% MSE flags are historical diagnostics, not rejection gates. [PDF master](figures/fidelity_02.pdf).

![Round 11 fidelity page 3](figures/fidelity_03.png)

Figure 7. Matched VALIDATION100/J4 native pooled-member-RMSE ratios with paired 95% intervals. The current user guard is 1.05 RMSE (1.1025 MSE); original 3%/5% MSE flags are historical diagnostics, not rejection gates. [PDF master](figures/fidelity_03.pdf).

![Round 11 tradeoff page 1](figures/tradeoff_01.png)

Figure 8. Held-out PH fair-score gain versus worst field pooled-member-RMSE ratio at actual assessed ages. Dashed1.05 is the accepted member-RMSE guard. Historical references retain their different learning histories. [PDF master](figures/tradeoff_01.pdf).

![Round 11 morphology page 1](figures/morphology_01.png)

Figure 9. Fixed PH and location attraction, positive separation and fair score, candidate minus SOURCE. PH finite/essential and self/mutual components retain their frozen definitions. [PDF master](figures/morphology_01.pdf).

![Round 11 morphology page 2](figures/morphology_02.png)

Figure 10. Fixed PH and location attraction, positive separation and fair score, candidate minus SOURCE. PH finite/essential and self/mutual components retain their frozen definitions. [PDF master](figures/morphology_02.pdf).

![Round 11 morphology page 3](figures/morphology_03.png)

Figure 11. Fixed PH and location attraction, positive separation and fair score, candidate minus SOURCE. PH finite/essential and self/mutual components retain their frozen definitions. [PDF master](figures/morphology_03.pdf).

![Round 11 morphology page 4](figures/morphology_04.png)

Figure 12. Fixed PH and location attraction, positive separation and fair score, candidate minus SOURCE. PH finite/essential and self/mutual components retain their frozen definitions. [PDF master](figures/morphology_04.pdf).

![Round 11 state scale page 1](figures/state_scale_01.png)

Figure 13. State groups and complete Scale blocks retain their original A/R/S arithmetic and fixed aggregation factors. Complete Scale and raw joint Scale remain visible. [PDF master](figures/state_scale_01.pdf).

![Round 11 state scale page 2](figures/state_scale_02.png)

Figure 14. State groups and complete Scale blocks retain their original A/R/S arithmetic and fixed aggregation factors. Complete Scale and raw joint Scale remain visible. [PDF master](figures/state_scale_02.pdf).

![Round 11 state scale page 3](figures/state_scale_03.png)

Figure 15. State groups and complete Scale blocks retain their original A/R/S arithmetic and fixed aggregation factors. Complete Scale and raw joint Scale remain visible. [PDF master](figures/state_scale_03.pdf).

![Round 11 state scale page 4](figures/state_scale_04.png)

Figure 16. State groups and complete Scale blocks retain their original A/R/S arithmetic and fixed aggregation factors. Complete Scale and raw joint Scale remain visible. [PDF master](figures/state_scale_04.pdf).

![Round 11 state scale page 5](figures/state_scale_05.png)

Figure 17. State groups and complete Scale blocks retain their original A/R/S arithmetic and fixed aggregation factors. Complete Scale and raw joint Scale remain visible. [PDF master](figures/state_scale_05.pdf).

![Round 11 training page 1](figures/training_01.png)

Figure 18. Complete saved changing-draw TRAIN histories, PI field feedback, LR and sampled family A/R/S. These histories do not define a scalar ConFIG objective. [PDF master](figures/training_01.pdf).

![Round 11 training page 2](figures/training_02.png)

Figure 19. Complete saved changing-draw TRAIN histories, PI field feedback, LR and sampled family A/R/S. These histories do not define a scalar ConFIG objective. [PDF master](figures/training_02.pdf).

![Round 11 training page 3](figures/training_03.png)

Figure 20. Complete saved changing-draw TRAIN histories, PI field feedback, LR and sampled family A/R/S. These histories do not define a scalar ConFIG objective. [PDF master](figures/training_03.pdf).

![Round 11 training page 4](figures/training_04.png)

Figure 21. Complete saved changing-draw TRAIN histories, PI field feedback, LR and sampled family A/R/S. These histories do not define a scalar ConFIG objective. [PDF master](figures/training_04.pdf).

![Round 11 startup page 1](figures/startup_01.png)

Figure 22. Fixed TRAIN800/J2 field-only startup banks at 50 and 100 under the original padded random-T192–384 law. Lines connect observations and do not replace the complete online history. Original 3%/5% member-MSE lines are historical training diagnostics, not the current 5% member-RMSE decision guard. [PDF master](figures/startup_01.pdf).

![Round 11 startup page 2](figures/startup_02.png)

Figure 23. Fixed TRAIN800/J2 field-only startup banks at 50 and 100 under the original padded random-T192–384 law. Lines connect observations and do not replace the complete online history. Original 3%/5% member-MSE lines are historical training diagnostics, not the current 5% member-RMSE decision guard. [PDF master](figures/startup_02.pdf).

![Round 11 startup page 3](figures/startup_03.png)

Figure 24. Fixed TRAIN800/J2 field-only startup banks at 50 and 100 under the original padded random-T192–384 law. Lines connect observations and do not replace the complete online history. Original 3%/5% member-MSE lines are historical training diagnostics, not the current 5% member-RMSE decision guard. [PDF master](figures/startup_03.pdf).

![Round 11 mean spread page 1](figures/mean_spread_01.png)

Figure 25. Native J4 member MSE equals ensemble-mean MSE plus three quarters of unbiased member variance on the same physical mask. Each side uses its matched SOURCE denominator. Dashed 1.1025 MSE corresponds to the accepted 5% pooled-member-RMSE guard. [PDF master](figures/mean_spread_01.pdf).

![Round 11 mean spread page 2](figures/mean_spread_02.png)

Figure 26. Native J4 member MSE equals ensemble-mean MSE plus three quarters of unbiased member variance on the same physical mask. Each side uses its matched SOURCE denominator. Dashed 1.1025 MSE corresponds to the accepted 5% pooled-member-RMSE guard. [PDF master](figures/mean_spread_02.pdf).

![Round 11 mean spread page 3](figures/mean_spread_03.png)

Figure 27. Native J4 member MSE equals ensemble-mean MSE plus three quarters of unbiased member variance on the same physical mask. Each side uses its matched SOURCE denominator. Dashed 1.1025 MSE corresponds to the accepted 5% pooled-member-RMSE guard. [PDF master](figures/mean_spread_03.pdf).

![Round 11 engineering page 1](figures/engineering_01.png)

Figure 28. Balanced independently restored complete epochs and measured allocated/reserved peak memory on the recorded device. Instrumented action times are excluded from the speed comparison. [PDF master](figures/engineering_01.pdf).

![Round 11 mechanism page 1](figures/mechanism_01.png)

Figure 29. TRAIN800 independently restored one-action clones at SOURCE and mature Base300. Ordinary-minus-disabled finite physical-risk changes are shown for the action and independent latent/complement draws; this is not a learning trajectory or a VALIDATION retention test. [PDF master](figures/mechanism_01.pdf).

![Round 11 physical examples page 1](figures/physical_examples_01.png)

Figure 30. SOURCE-selected conditions and the assessed terminal checkpoint's actual age. Plotted predictions are ensemble means; their physical-mask weighted RMSE is distinct from member-MSE risk. Every field panel displays that computed RMSE in decoded dataset units; unknown physical units are labeled explicitly. [PDF master](figures/physical_examples_01.pdf).

![Round 11 physical examples page 2](figures/physical_examples_02.png)

Figure 31. SOURCE-selected conditions and the assessed terminal checkpoint's actual age. Plotted predictions are ensemble means; their physical-mask weighted RMSE is distinct from member-MSE risk. Every field panel displays that computed RMSE in decoded dataset units; unknown physical units are labeled explicitly. [PDF master](figures/physical_examples_02.pdf).

![Round 11 physical examples page 3](figures/physical_examples_03.png)

Figure 32. SOURCE-selected conditions and the assessed terminal checkpoint's actual age. Plotted predictions are ensemble means; their physical-mask weighted RMSE is distinct from member-MSE risk. Every field panel displays that computed RMSE in decoded dataset units; unknown physical units are labeled explicitly. [PDF master](figures/physical_examples_03.pdf).

![Round 11 physical examples page 4](figures/physical_examples_04.png)

Figure 33. SOURCE-selected conditions and the assessed terminal checkpoint's actual age. Plotted predictions are ensemble means; their physical-mask weighted RMSE is distinct from member-MSE risk. Every field panel displays that computed RMSE in decoded dataset units; unknown physical units are labeled explicitly. [PDF master](figures/physical_examples_04.pdf).

![Round 11 physical examples page 5](figures/physical_examples_05.png)

Figure 34. SOURCE-selected conditions and the assessed terminal checkpoint's actual age. Plotted predictions are ensemble means; their physical-mask weighted RMSE is distinct from member-MSE risk. Every field panel displays that computed RMSE in decoded dataset units; unknown physical units are labeled explicitly. [PDF master](figures/physical_examples_05.pdf).

![Round 11 physical examples page 6](figures/physical_examples_06.png)

Figure 35. SOURCE-selected conditions and the assessed terminal checkpoint's actual age. Plotted predictions are ensemble means; their physical-mask weighted RMSE is distinct from member-MSE risk. Every field panel displays that computed RMSE in decoded dataset units; unknown physical units are labeled explicitly. [PDF master](figures/physical_examples_06.pdf).

![Round 11 regional excursion page 1](figures/regional_excursion_01.png)

Figure 36. The same saved J4 members, physical mask and conditions: regional exceedance residuals at physical-mass-weighted reference medians. This diagnostic is distinct from the frozen smooth Shape observer. [PDF master](figures/regional_excursion_01.pdf).

![Round 11 regional excursion page 2](figures/regional_excursion_02.png)

Figure 37. The same saved J4 members, physical mask and conditions: regional exceedance residuals at physical-mass-weighted reference medians. This diagnostic is distinct from the frozen smooth Shape observer. [PDF master](figures/regional_excursion_02.pdf).

![Round 11 example ph scale page 1](figures/example_ph_scale_01.png)

Figure 38. Saved same-condition PH and complete Scale attraction, positive separation and fair scores for the members behind the reconstruction plots; these are condition diagnostics. [PDF master](figures/example_ph_scale_01.pdf).

![Round 11 example ph scale page 2](figures/example_ph_scale_02.png)

Figure 39. Saved same-condition PH and complete Scale attraction, positive separation and fair scores for the members behind the reconstruction plots; these are condition diagnostics. [PDF master](figures/example_ph_scale_02.pdf).

## Evidence and page inspection

The [compact numerical summary](evidence/numerical_summary.json) and [evidence index](evidence/index.json) bind exact configurations, checkpoints, prediction banks, complete histories, engineering and task records. Raw paths in JSON are local DATA2 provenance locators, not portable Markdown dependencies. [Every main PDF page](PAGE_PREVIEWS.md) has a relative PNG preview.

[fieldwise absolute and ratios](evidence/fieldwise_absolute_and_ratios.csv).

[family ARS](evidence/family_ARS.csv).

[state scale ph components ARS](evidence/state_scale_ph_components_ARS.csv).

[task scores](evidence/task_scores.csv).

[terminal train fieldwise absolute](evidence/terminal_train_fieldwise_absolute.csv).

[Final cached mathematical review](evidence/mathematical_review.json).

[Complete histories and continuing TRAIN progress](evidence/history_review.json).

[Terminal fitting, split-gap and cost arithmetic](evidence/terminal_math_review.json).

[Historical Report_v1 disposition, superseded by the user’s coherence-first clarification](evidence/Scientific_Disposition_v1.json).

[Exact saved definitions, prefixes, checkpoints and curve preservation](evidence/Terminal_Preservation_v1.json).

[Explicit terminal1500 CPU tail](evidence/final_cpu_tail.json).

[Bounded extension authorization](evidence/authorization.json).

[Affected horizon and fresh-process qualification](evidence/Launch_Qualification_v1.json).

[Cached readout and separate report horizon qualification](evidence/ReadoutSupport_Qualification_v1.json).

[Original pre-lease failure with unknown CPU cost](evidence/failed_launch_record.json).

[Preserved CPU analysis-helper error](evidence/failed_math_attempt_v1.json).

[Cached coherence-first trajectory and direct contrasts](evidence/review.json).

[Full selected trajectory: State/Scale/PH/location A/R/S](evidence/family_trajectory_ARS.csv).

[Full selected trajectory: member/mean/spread MSE and pooled roots](evidence/field_trajectory_MSE_RMSE.csv).

[Affected explicit TEST report scope and RMSE guard CPU qualification](evidence/renderer_qualification.json).

[Last1500 complete TRAIN/VALIDATION/TEST field MSE, pooled RMSE and spread](evidence/last1500_three_split_fields_MSE_RMSE.csv).

[Last1500 complete TRAIN/VALIDATION/TEST family A/R/S and signed gains](evidence/last1500_three_split_families_ARS.csv).

[TEST100 complete State groups, Scale blocks and PH components with paired/block intervals](evidence/TEST100_complete_components_ARS.csv).

[Main revised coherence-first scientific disposition](evidence/Scientific_Disposition_v2.json).

[Independent fixed TEST identity and arithmetic review:986 checks](evidence/review.json).

[Separate fixed TEST scoring tail](evidence/test_scoring_tail.json).

[Closed cost delta and preservation receipt](evidence/receipt.json).
