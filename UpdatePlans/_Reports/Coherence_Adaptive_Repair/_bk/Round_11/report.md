# Round 11: tighter member-MSE protection and fresh-gradient execution

Retain SOURCE/C8 operationally. Nominate `Progressive100_MemberMSE03_BaseShape` at its literal epoch 300 as the preferred R11 research checkpoint; the selected trajectory actually completed epoch 1000. The nominee retains an 11.30% SOURCE-relative PH fair-score gain but misses both all-field point bounds: CO/T ratios are 1.053336/1.050666. The last checkpoint at epoch 1000 recovers CO from its epoch-500 excursion, yet has CO/T ratios 1.061168/1.061384, PH gain 10.26% and worse event loss than epoch 300. It does not earn a better field–PH tradeoff. Recommend against another long run of the unchanged recipe; this is not a claim of TRAIN convergence.

Adopt the qualified `joint_selected_family_field` execution schedule and bounded SSS cleanup. Balanced complete epochs improve locally by 0.978% (86.452 to 85.607 seconds), with 55,502,336 additional allocated bytes and unchanged reserved peak. Action and recovery checks preserve the declared numerical contract. This engineering result is separate from learning efficacy and does not meet the aspirational 5% speed target. TEST remains locked and no work beyond epoch 1000 is queued.

The closed campaign used 31.3713 of the authorized 48 GPU-hours across 26 leases, with no active lease. The explicit terminal assessment CPU tail was 620.18 seconds; unknown process clocks remain unknown.

The preferred measured checkpoint is `Progressive100_MemberMSE03_BaseShape` at epoch 300; the selected recipe's actual training terminal is epoch 1000. SOURCE/C8 remains the operational reference and TEST stays locked. [Formal-run proposal](FORMAL_RUN_PROPOSAL.md).

## Last versus preferred assessed checkpoint

Best assessed means the declared 3% checkpoints at epochs 300, 500 and 1000 on matched VALIDATION100/J4/T256. There is no saved TRAIN-selected best or scalar ConFIG objective. Epoch 300 is retained under the field-retention-first policy; it is neither a global winner over historical studies nor a formal tighter-retention success. The actual last checkpoint is epoch 1000, SHA256 `e73c2b9ae2ab154425a360aa7996250083e362ecde83d49840bfe0cef9510dfa`; the nominee is epoch 300, SHA256 `506052150ee2c4d20305b284ea4570ca87d19248a5b6439c2210850c6b356e63`.

| Assessed age | CH4 ratio | CO ratio | T ratio | U1 ratio | p ratio | PH gain versus SOURCE |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
|300|1.011571|1.053336|1.050666|1.014398|1.008511|11.30%|
|500|1.038114|1.086600|1.075083|1.017636|0.998624|11.28%|
|1000|1.021936|1.061168|1.061384|1.006390|1.003776|10.26%|

At the nominee, PH attraction/separation/fair changes versus SOURCE are −0.273725/+0.037869/−0.311594. State changes are −0.010894/−0.024137/+0.013243, and complete Scale changes are −0.056447/−0.216070/+0.159624. Lower attraction alone therefore hides the loss of positive separation in State and Scale. The native J4 decomposition also shows ensemble-mean MSE increases of 1.09–9.13% across the five fields while population-spread contributions fall 37.7–64.0%. Member-MSE retention is not improved ensemble-mean accuracy, and smaller spread is not evidence of calibrated uncertainty.

The continuation from epoch 500 to 1000 answered a useful recovery question. CO member MSE decreases by 2.543 SOURCE-relative percentage points, with ten-block 95% interval [−4.805, −0.273]. CH4/T/U1 improve in point value, but their block intervals include zero; p rises slightly. PH fair S changes by +0.027964 [−0.006856, +0.064784], event raw loss rises by +0.011542 [+0.009225, +0.013898], and regional raw loss falls by 0.007565 [−0.014095, −0.000368]. Keep both recovery and task reversal visible.

Against epoch 300, the last checkpoint has field changes of +1.036, +0.783, +1.072, −0.801 and −0.474 percentage points in CH4/CO/T/U1/p; all five ten-block intervals include zero. PH fair S changes by +0.028608 [−0.013366, +0.070718], State by +0.003487 [−0.007382, +0.014484], complete Scale by −0.012669 [−0.040105, +0.014780], and location / TRAIN unit by +0.224260 [−0.026222, +0.461486]. The resolved task cost is event loss +0.002702 [+0.001213, +0.004309]. These results do not demonstrate universal superiority of either age; the later checkpoint does not earn nomination under the declared priorities.

Epoch 500 remains the event-favorable alternative: raw event loss 0.020076 is much closer to SOURCE 0.018868 than epoch 300’s 0.028915 or epoch 1000’s 0.031618. The final choice explicitly accepts that event cost to retain epoch 300’s lower chemistry-field ratios and useful PH. At epoch 300, the 3% recipe’s CO/T ratios 1.053336/1.050666 improve on the 5% recipe’s 1.06814/1.06828, earning the tighter recipe over the workplan’s 5% tie preference. Its pressure, State, Scale, location and event costs remain visible in the full tables.

## Historical context and continuing TRAIN progress

The nominee is only the preferred R11 research tradeoff. Against matched-age R10 Base300, its CO point ratio is 1.399 percentage points lower, but the ten-block interval [−2.973, +0.192] includes zero; PH fair S is worse by 0.053704 [+0.035719, +0.071204], and complete Scale by 0.040284 [+0.014891, +0.061135]. Against R9 StaticBase300 it has worse PH/Scale and most field differences are unresolved. The last checkpoint at epoch 1000 likewise has worse PH, State, location and event scores than matched-age R10 Base1000; pressure is 2.997 percentage points worse [1.064, 5.407]. Historical controls are cached same-protocol references, not a new randomized concurrent control. Epoch 300 versus StaticBase500 and other unequal-age comparisons are descriptive.

Complete histories show continuing sampled TRAIN progress. Epochs 901–1000 versus 801–900 improve State/Scale/PH fair scores by 0.395%/0.355%/0.363% and the sampled data diagnostic by 0.121%. The last 50 versus preceding 50 improve State/Scale by 0.154%/0.713%, while PH rises 0.065% and the sampled data diagnostic rises 0.222%. Changing-draw diagnostics do not establish held-out convergence or guarantee native retention. PI feedback remains active: late-50 online risk means for CH4/CO/T/U1/p are 1.00042/1.03041/1.03172/1.02913/1.02859, distinct from fixed native-panel ratios.

Both initial arms retain complete 300-epoch histories; the selected arm retains all 1000 epochs and 12,000 accepted actions. Its 768,000 objective-bearing condition visits equal 96 TRAIN8000 pass equivalents; the 5% arm’s 230,400 visits equal 28.8. These are exposure metadata, not alternative training horizons. Training uses 12 accepted B64/J2 actions per reporting epoch; VALIDATION and terminal transfer use J4/T256. Startup TRAIN800/J2 field-only banks retain their original random-observation law and cannot substitute for terminal TRAIN800/J4.

## Terminal fitting versus held-out transfer

The complete fixed TRAIN800/J4/T256 assessment belongs to the last checkpoint at epoch 1000, not to the preferred epoch 300 state. Its CH4/CO/T/U1/p member-MSE ratios are 0.991441/0.994796/1.021263/1.032737/1.028623: all five pass the 1.05 point limit, while U1 misses 1.03. The corresponding VALIDATION ratios remain 1.021936/1.061168/1.061384/1.006390/1.003776, so CO and T miss both held-out limits. The within-TRAIN CH4 and CO member-risk gains are point changes, with paired intervals spanning no change.

TRAIN ensemble-mean MSE ratios versus its matched SOURCE are 1.21346/1.20741/1.14246/1.18536/1.06870. Thus pooled ensemble-mean error is higher for every field, and reduced member spread contributes to the lower CH4/CO member risk. Neither member-risk improvement nor spread contraction establishes improved ensemble-mean reconstruction or uncertainty calibration. The complete absolute field MSE/RMSE and spread values remain in the linked terminal table and transfer summary.

| Terminal TRAIN observer | SOURCE A / R / S | Epoch 1000 A / R / S | Fair-score gain |
| --- | --- | --- | ---: |
| State | 0.080110 / 0.044072 / 0.036038 | 0.053972 / 0.025453 / 0.028519 | 20.863% |
| Complete expanded Scale | 0.642809 / 0.367419 / 0.275390 | 0.461042 / 0.208869 / 0.252173 | 8.431% |
| PH Shape | 2.166822 / 0.795723 / 1.371099 | 1.800806 / 0.815205 / 0.985601 | 28.116% |
| Location / TRAIN unit | 1.928319 / 1.180165 / 0.748154 | 1.523748 / 0.796944 / 0.726804 | 2.854% |

The same final weights improve TRAIN PH/State/complete Scale fair scores by 28.116%/20.863%/8.431%, versus a smaller 10.264% PH gain and worse State/Scale scores on VALIDATION. Positive separation and attraction changes remain separate in the transfer table below. Differences between split-wise SOURCE-relative changes are descriptive; no independent cross-panel interval is asserted. This is a fitting-to-held-out gap under the frozen observables, not a causal diagnosis or evidence about the unassessed TRAIN performance of the epoch 300 nominee.

## Affected qualification and recording checks

The changed executor passed 171 focused CPU cases, with one CUDA-only case skipped under the declared CPU-only run; the actual deterministic J1 Senseiver action also passed. The bounded mechanism calculations passed four cases. The SSS cleanup qualified 89 distinct selected cases after targeted fixture repairs, retaining its failed attempts. These qualification collections overlap and are not combined into one test total. The report-only State aggregation regression passes, and all 1300 complete saved epochs reconcile to their actual State/Scale/PH accumulation definitions. The terminal arithmetic review passes 72 cached checks.

The new production recovery compared a full two-epoch J2 run against a fresh-process pause at epoch 1, saved-configuration reload and resume through epoch 2. Model, Adam, PI, RNG/cursors, all 24 component records and ordered definitions matched within the saved contract; capture-on/off was observationally matched. Explicit epoch-one milestone files were unavailable in both replay branches, so the qualification does not claim that additional file-to-file comparison. Unchanged historical checks were reused. No report check added model inference, learning or TEST access.

## Engineering decision and mathematical correspondence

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

| Recipe | Epoch | Field | Member-MSE ratio | Declared point limit | Member RMSE in dataset units | Ensemble-mean RMSE | Spread contribution |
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

| Recipe | Epoch | All fields at 1.03 | All fields at 1.05 | Declared pooled point limit | Declared all-field pass |
| --- | ---: | --- | --- | ---: | --- |
| `Progressive100_BaseShape` | 300 | False | False | 1.1 | True |
| `Progressive100_BaseShape` | 500 | False | False | 1.1 | True |
| `Progressive100_BaseShape` | 1000 | False | False | 1.1 | True |
| `Progressive100_MemberMSE03_BaseShape` | 100 | False | False | 1.03 | False |
| `Progressive100_MemberMSE03_BaseShape` | 300 | False | False | 1.03 | False |
| `Progressive100_MemberMSE03_BaseShape` | 500 | False | False | 1.03 | False |
| `Progressive100_MemberMSE03_BaseShape` | 1000 | False | False | 1.03 | False |
| `Progressive100_MemberMSE05_BaseShape` | 100 | False | False | 1.05 | False |
| `Progressive100_MemberMSE05_BaseShape` | 300 | False | False | 1.05 | False |
| `StaticBudget_BaseShape` | 300 | False | False | 1.1 | True |
| `StaticBudget_BaseShape` | 500 | False | False | 1.1 | True |

The pooled point rule is inclusive; paired and original ten-block intervals are sensitivity summaries, not extra acceptance gates. Both interval sets and all predeclared paired recipe/age comparisons are retained in the portable numerical summary.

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

## TRAIN-to-VALIDATION transfer

Each entry is candidate minus its matched SOURCE under the same fixed observer: attraction / positive separation / fair score. Brackets describe the paired within-split fair-score interval. The last column subtracts the VALIDATION change from the TRAIN change; it is a descriptive cross-panel difference, with no independent cross-panel interval. VALIDATION is a reused development panel on the same trajectory.

| Recipe | Epoch | Observer | TRAIN A / R / S | VALIDATION A / R / S | TRAIN − VALIDATION S |
| --- | ---: | --- | --- | --- | ---: |
| `Progressive100_MemberMSE03_BaseShape` | 1000 | State | -0.02614 / -0.01862 / -0.007519; S [-0.00809, -0.006952] | -0.008362 / -0.02509 / 0.01673; S [0.006839, 0.02733] | -0.02425 |
| `Progressive100_MemberMSE03_BaseShape` | 1000 | Complete expanded Scale | -0.1818 / -0.1585 / -0.02322; S [-0.02646, -0.02025] | -0.07374 / -0.2207 / 0.147; S [0.1201, 0.1711] | -0.1702 |
| `Progressive100_MemberMSE03_BaseShape` | 1000 | PH Shape | -0.366 / 0.01948 / -0.3855; S [-0.3957, -0.3754] | -0.2491 / 0.03389 / -0.283; S [-0.3278, -0.239] | -0.1025 |
| `Progressive100_MemberMSE03_BaseShape` | 1000 | Location / TRAIN unit | -0.4046 / -0.3832 / -0.02135; S [-0.03497, -0.007403] | 0.02909 / -0.6632 / 0.6923; S [0.4711, 0.9456] | -0.7137 |

For each TRAIN field, the J4 candidate mean-error and 3/4 unbiased member-variance contributions are divided by the matched TRAIN SOURCE member MSE; their sum is the TRAIN member-MSE ratio.

| Recipe | Epoch | Field | TRAIN ratio | TRAIN mean / 3/4 variance | VALIDATION ratio | TRAIN − VALIDATION ratio |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| `Progressive100_MemberMSE03_BaseShape` | 1000 | CH4 | 0.9914 | 0.8723 / 0.1192 | 1.022 | -0.03049 |
| `Progressive100_MemberMSE03_BaseShape` | 1000 | CO | 0.9948 | 0.8922 / 0.1026 | 1.061 | -0.06637 |
| `Progressive100_MemberMSE03_BaseShape` | 1000 | T | 1.021 | 0.8791 / 0.1422 | 1.061 | -0.04012 |
| `Progressive100_MemberMSE03_BaseShape` | 1000 | U_1 | 1.033 | 0.9343 / 0.09844 | 1.006 | 0.02635 |
| `Progressive100_MemberMSE03_BaseShape` | 1000 | p | 1.029 | 0.9356 / 0.09298 | 1.004 | 0.02485 |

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
| `Progressive100_MemberMSE05_BaseShape` | 100 | event | 0.01887 | 0.02178 | 0.327 [0.1807, 0.4637] | [0.1057, 0.5521] |
| `Progressive100_MemberMSE05_BaseShape` | 100 | regional | 0.07647 | 0.08012 | 0.01031 [-0.004681, 0.02583] | [-0.007194, 0.02784] |
| `Progressive100_MemberMSE05_BaseShape` | 300 | event | 0.01887 | 0.02614 | 0.8154 [0.6572, 0.9787] | [0.5491, 1.087] |
| `Progressive100_MemberMSE05_BaseShape` | 300 | regional | 0.07647 | 0.07999 | 0.009922 [-0.008672, 0.02816] | [-0.01638, 0.03612] |
| `StaticBudget_BaseShape` | 300 | event | 0.01887 | 0.02296 | 0.4593 [0.3127, 0.6062] | [0.2503, 0.6689] |
| `StaticBudget_BaseShape` | 300 | regional | 0.07647 | 0.07921 | 0.007723 [-0.01328, 0.02863] | [-0.02173, 0.03821] |
| `StaticBudget_BaseShape` | 500 | event | 0.01887 | 0.01823 | -0.07144 [-0.1918, 0.0425] | [-0.2314, 0.08926] |
| `StaticBudget_BaseShape` | 500 | regional | 0.07647 | 0.08425 | 0.02197 [0.004458, 0.04007] | [-0.009673, 0.04843] |

## Inclusive training and assessment cost

Recorded R11 closed occupation is 31.37 GPU-hours against the inclusive 48-hour ceiling, with 26 closed leases and 0 active leases. Failed/paused work remains charged. Known CPU process time is 1.675e+05 seconds, including 1.649e+05 seconds inside GPU leases and 2568 seconds of standalone work. These CPU clocks are not added to GPU occupation. Missing quantities remain unavailable.

| Closed lease phase | Occupied GPU-hours |
| --- | ---: |
| assessment | 0.3358 |
| learning | 30.45 |
| preparation | 0.5815 |

| Recorded device UUID | Closed leases | Occupied GPU-hours |
| --- | ---: | ---: |
| `GPU-233fcd85-5c6a-6212-3f44-655252afec70` | 13 | 7.413 |
| `GPU-3ceda40c-fd5c-4b88-6c47-b3301711571e` | 13 | 23.96 |

Simultaneous device durations add to occupation; this is not elapsed campaign wall time. Earlier GPU0 costs remain included, while the final continuation and assessments obey the later GPU1-only runtime restriction. Device metadata remains in the compact cost summary.

| Recipe | Complete timed epochs | Mean epoch wall seconds | Mean train seconds | Mean callback/reporting seconds |
| --- | ---: | ---: | ---: | ---: |
| `Progressive100_MemberMSE05_BaseShape` | 300 | 81.15 | 80.87 | 0.2796 |
| `Progressive100_MemberMSE03_BaseShape` | 1000 | 85.22 | 84.9 | 0.3244 |

| Recipe | Epochs with update / data-wait records | Mean update seconds/action | Mean data-wait seconds/action |
| --- | ---: | ---: | ---: |
| `Progressive100_MemberMSE05_BaseShape` | 300 / 300 of 300 | 6.642 | 0.07612 |
| `Progressive100_MemberMSE03_BaseShape` | 1000 / 1000 of 1000 | 6.971 | 0.08115 |

The final assessment queue tail is 620.2 seconds and is distinct from the initial epoch-300 sequence tails. Complete-epoch clocks include data wait; update and wait columns are means of recorded epoch-mean action times. Failed/paused leases account for 112.2 seconds, and failed CPU work with known scope for 195.7 seconds. Measured CPU work with unknown lease scope is 783.6 seconds and stays outside the known CPU total. Source pretraining and historical SOURCE cache creation are outside this R11 ledger; absent clocks and untimed report overhead are not reconstructed as zeros.

The complete TRAIN800 result describes the terminal learned state, not the nominated earlier checkpoint. No extra inference is implied for that earlier nomination.

## Material limitations

VALIDATION100 is reused for development and checkpoint selection on one correlated trajectory and one training seed. Paired and original ten-block intervals describe within-panel sensitivity, not independent-regime or training-seed uncertainty.

TRAIN changing-draw J2 risks, original startup TRAIN800/J2 banks, fixed complete TRAIN800/J4 transfer and VALIDATION100/J4 scores have distinct roles and SOURCE denominators. Terminal1000 transfer is not evidence about the earlier 300 nominee.

Field unit names are unavailable in the underlying dataset metadata; decoded values retain dataset-field units and physical-mask weights. Reconstruction panels show computed fieldwise RMSE, without assigning unsupported physical units.

Finite SSS improvement is improvement in the frozen represented laws, not complete physical-law recovery, calibrated uncertainty, causality or universal generalization. Attraction and positive separation must be read through their complete fair A-minus-R score.

The exact solver still atomically refuses exactly zero/nonfinite family rows; no epsilon or fallback silently changes that domain. The real J1 adapter action and zero-row refusal fixtures cover changed boundaries; they do not establish universal deterministic trainability.

Local timing uses two independently restored complete epochs per executor on the same recorded device. Long learning histories across devices are not matched hardware speed experiments. Known recorded costs include failures; unavailable clocks remain unavailable.

The first epoch-1000 continuation coordinator failed during import before a GPU lease or training action. Its failure receipt is preserved; no GPU charge is omitted, while its unrecorded CPU process time remains unknown. Final costs are recorded-work lower bounds where clocks are missing, including untimed report overhead.

## Figure index

| Figure | Evidence / page |
| --- | --- |
| 1 | fidelity / 1 |
| 2 | fidelity / 2 |
| 3 | fidelity / 3 |
| 4 | tradeoff / 1 |
| 5 | morphology / 1 |
| 6 | morphology / 2 |
| 7 | morphology / 3 |
| 8 | morphology / 4 |
| 9 | state scale / 1 |
| 10 | state scale / 2 |
| 11 | state scale / 3 |
| 12 | state scale / 4 |
| 13 | state scale / 5 |
| 14 | training / 1 |
| 15 | training / 2 |
| 16 | training / 3 |
| 17 | training / 4 |
| 18 | startup / 1 |
| 19 | startup / 2 |
| 20 | startup / 3 |
| 21 | mean spread / 1 |
| 22 | mean spread / 2 |
| 23 | mean spread / 3 |
| 24 | engineering / 1 |
| 25 | mechanism / 1 |
| 26 | physical examples / 1 |
| 27 | physical examples / 2 |
| 28 | physical examples / 3 |
| 29 | physical examples / 4 |
| 30 | physical examples / 5 |
| 31 | physical examples / 6 |
| 32 | regional excursion / 1 |
| 33 | regional excursion / 2 |
| 34 | example ph scale / 1 |
| 35 | example ph scale / 2 |

![Round 11 fidelity page 1](figures/fidelity_01.png)

Figure 1. Matched VALIDATION100/J4 native member-MSE ratios against that panel's SOURCE, with paired 95% intervals. The 1.03 and 1.05 point limits remain distinct; no interval-based acceptance gate is added. [PDF master](figures/fidelity_01.pdf).

![Round 11 fidelity page 2](figures/fidelity_02.png)

Figure 2. Matched VALIDATION100/J4 native member-MSE ratios against that panel's SOURCE, with paired 95% intervals. The 1.03 and 1.05 point limits remain distinct; no interval-based acceptance gate is added. [PDF master](figures/fidelity_02.pdf).

![Round 11 fidelity page 3](figures/fidelity_03.png)

Figure 3. Matched VALIDATION100/J4 native member-MSE ratios against that panel's SOURCE, with paired 95% intervals. The 1.03 and 1.05 point limits remain distinct; no interval-based acceptance gate is added. [PDF master](figures/fidelity_03.pdf).

![Round 11 tradeoff page 1](figures/tradeoff_01.png)

Figure 4. Held-out PH fair-score improvement versus worst field member-MSE ratio at the literal assessed ages. Historical references and new treatments have different learning histories; these are development-panel tradeoffs. [PDF master](figures/tradeoff_01.pdf).

![Round 11 morphology page 1](figures/morphology_01.png)

Figure 5. Fixed PH and location attraction, positive separation and fair score, candidate minus SOURCE. PH finite/essential and self/mutual components retain their frozen definitions. [PDF master](figures/morphology_01.pdf).

![Round 11 morphology page 2](figures/morphology_02.png)

Figure 6. Fixed PH and location attraction, positive separation and fair score, candidate minus SOURCE. PH finite/essential and self/mutual components retain their frozen definitions. [PDF master](figures/morphology_02.pdf).

![Round 11 morphology page 3](figures/morphology_03.png)

Figure 7. Fixed PH and location attraction, positive separation and fair score, candidate minus SOURCE. PH finite/essential and self/mutual components retain their frozen definitions. [PDF master](figures/morphology_03.pdf).

![Round 11 morphology page 4](figures/morphology_04.png)

Figure 8. Fixed PH and location attraction, positive separation and fair score, candidate minus SOURCE. PH finite/essential and self/mutual components retain their frozen definitions. [PDF master](figures/morphology_04.pdf).

![Round 11 state scale page 1](figures/state_scale_01.png)

Figure 9. State groups and complete Scale blocks retain their original A/R/S arithmetic and fixed aggregation factors. Complete Scale and raw joint Scale remain visible. [PDF master](figures/state_scale_01.pdf).

![Round 11 state scale page 2](figures/state_scale_02.png)

Figure 10. State groups and complete Scale blocks retain their original A/R/S arithmetic and fixed aggregation factors. Complete Scale and raw joint Scale remain visible. [PDF master](figures/state_scale_02.pdf).

![Round 11 state scale page 3](figures/state_scale_03.png)

Figure 11. State groups and complete Scale blocks retain their original A/R/S arithmetic and fixed aggregation factors. Complete Scale and raw joint Scale remain visible. [PDF master](figures/state_scale_03.pdf).

![Round 11 state scale page 4](figures/state_scale_04.png)

Figure 12. State groups and complete Scale blocks retain their original A/R/S arithmetic and fixed aggregation factors. Complete Scale and raw joint Scale remain visible. [PDF master](figures/state_scale_04.pdf).

![Round 11 state scale page 5](figures/state_scale_05.png)

Figure 13. State groups and complete Scale blocks retain their original A/R/S arithmetic and fixed aggregation factors. Complete Scale and raw joint Scale remain visible. [PDF master](figures/state_scale_05.pdf).

![Round 11 training page 1](figures/training_01.png)

Figure 14. Complete saved changing-draw TRAIN histories, PI field feedback, LR and sampled family A/R/S. These histories do not define a scalar ConFIG objective. [PDF master](figures/training_01.pdf).

![Round 11 training page 2](figures/training_02.png)

Figure 15. Complete saved changing-draw TRAIN histories, PI field feedback, LR and sampled family A/R/S. These histories do not define a scalar ConFIG objective. [PDF master](figures/training_02.pdf).

![Round 11 training page 3](figures/training_03.png)

Figure 16. Complete saved changing-draw TRAIN histories, PI field feedback, LR and sampled family A/R/S. These histories do not define a scalar ConFIG objective. [PDF master](figures/training_03.pdf).

![Round 11 training page 4](figures/training_04.png)

Figure 17. Complete saved changing-draw TRAIN histories, PI field feedback, LR and sampled family A/R/S. These histories do not define a scalar ConFIG objective. [PDF master](figures/training_04.pdf).

![Round 11 startup page 1](figures/startup_01.png)

Figure 18. Fixed TRAIN800/J2 field-only startup banks at 50 and 100 under the original padded random-T192–384 law. Lines connect observations and do not replace the complete online history. [PDF master](figures/startup_01.pdf).

![Round 11 startup page 2](figures/startup_02.png)

Figure 19. Fixed TRAIN800/J2 field-only startup banks at 50 and 100 under the original padded random-T192–384 law. Lines connect observations and do not replace the complete online history. [PDF master](figures/startup_02.pdf).

![Round 11 startup page 3](figures/startup_03.png)

Figure 20. Fixed TRAIN800/J2 field-only startup banks at 50 and 100 under the original padded random-T192–384 law. Lines connect observations and do not replace the complete online history. [PDF master](figures/startup_03.pdf).

![Round 11 mean spread page 1](figures/mean_spread_01.png)

Figure 21. Native J4 member MSE equals ensemble-mean MSE plus three quarters of unbiased member variance on the same physical mask. Each side uses its matched SOURCE denominator. [PDF master](figures/mean_spread_01.pdf).

![Round 11 mean spread page 2](figures/mean_spread_02.png)

Figure 22. Native J4 member MSE equals ensemble-mean MSE plus three quarters of unbiased member variance on the same physical mask. Each side uses its matched SOURCE denominator. [PDF master](figures/mean_spread_02.pdf).

![Round 11 mean spread page 3](figures/mean_spread_03.png)

Figure 23. Native J4 member MSE equals ensemble-mean MSE plus three quarters of unbiased member variance on the same physical mask. Each side uses its matched SOURCE denominator. [PDF master](figures/mean_spread_03.pdf).

![Round 11 engineering page 1](figures/engineering_01.png)

Figure 24. Balanced independently restored complete epochs and measured allocated/reserved peak memory on the recorded device. Instrumented action times are excluded from the speed comparison. [PDF master](figures/engineering_01.pdf).

![Round 11 mechanism page 1](figures/mechanism_01.png)

Figure 25. TRAIN800 independently restored one-action clones at SOURCE and mature Base300. Ordinary-minus-disabled finite physical-risk changes are shown for the action and independent latent/complement draws; this is not a learning trajectory or a VALIDATION retention test. [PDF master](figures/mechanism_01.pdf).

![Round 11 physical examples page 1](figures/physical_examples_01.png)

Figure 26. SOURCE-selected conditions and the nominated checkpoint's actual age. Plotted predictions are ensemble means; their physical-mask weighted RMSE is distinct from member-MSE risk. Every field panel displays that computed RMSE in decoded dataset units; unknown physical units are labeled explicitly. [PDF master](figures/physical_examples_01.pdf).

![Round 11 physical examples page 2](figures/physical_examples_02.png)

Figure 27. SOURCE-selected conditions and the nominated checkpoint's actual age. Plotted predictions are ensemble means; their physical-mask weighted RMSE is distinct from member-MSE risk. Every field panel displays that computed RMSE in decoded dataset units; unknown physical units are labeled explicitly. [PDF master](figures/physical_examples_02.pdf).

![Round 11 physical examples page 3](figures/physical_examples_03.png)

Figure 28. SOURCE-selected conditions and the nominated checkpoint's actual age. Plotted predictions are ensemble means; their physical-mask weighted RMSE is distinct from member-MSE risk. Every field panel displays that computed RMSE in decoded dataset units; unknown physical units are labeled explicitly. [PDF master](figures/physical_examples_03.pdf).

![Round 11 physical examples page 4](figures/physical_examples_04.png)

Figure 29. SOURCE-selected conditions and the nominated checkpoint's actual age. Plotted predictions are ensemble means; their physical-mask weighted RMSE is distinct from member-MSE risk. Every field panel displays that computed RMSE in decoded dataset units; unknown physical units are labeled explicitly. [PDF master](figures/physical_examples_04.pdf).

![Round 11 physical examples page 5](figures/physical_examples_05.png)

Figure 30. SOURCE-selected conditions and the nominated checkpoint's actual age. Plotted predictions are ensemble means; their physical-mask weighted RMSE is distinct from member-MSE risk. Every field panel displays that computed RMSE in decoded dataset units; unknown physical units are labeled explicitly. [PDF master](figures/physical_examples_05.pdf).

![Round 11 physical examples page 6](figures/physical_examples_06.png)

Figure 31. SOURCE-selected conditions and the nominated checkpoint's actual age. Plotted predictions are ensemble means; their physical-mask weighted RMSE is distinct from member-MSE risk. Every field panel displays that computed RMSE in decoded dataset units; unknown physical units are labeled explicitly. [PDF master](figures/physical_examples_06.pdf).

![Round 11 regional excursion page 1](figures/regional_excursion_01.png)

Figure 32. The same saved J4 members, physical mask and conditions: regional exceedance residuals at physical-mass-weighted reference medians. This diagnostic is distinct from the frozen smooth Shape observer. [PDF master](figures/regional_excursion_01.pdf).

![Round 11 regional excursion page 2](figures/regional_excursion_02.png)

Figure 33. The same saved J4 members, physical mask and conditions: regional exceedance residuals at physical-mass-weighted reference medians. This diagnostic is distinct from the frozen smooth Shape observer. [PDF master](figures/regional_excursion_02.pdf).

![Round 11 example ph scale page 1](figures/example_ph_scale_01.png)

Figure 34. Saved same-condition PH and complete Scale attraction, positive separation and fair scores for the members behind the reconstruction plots; these are condition diagnostics. [PDF master](figures/example_ph_scale_01.pdf).

![Round 11 example ph scale page 2](figures/example_ph_scale_02.png)

Figure 35. Saved same-condition PH and complete Scale attraction, positive separation and fair scores for the members behind the reconstruction plots; these are condition diagnostics. [PDF master](figures/example_ph_scale_02.pdf).

## Evidence and page inspection

The [compact numerical summary](evidence/numerical_summary.json) and [evidence index](evidence/index.json) bind exact configurations, checkpoints, prediction banks, complete histories, engineering and task records. Raw paths in JSON are local DATA2 provenance locators, not portable Markdown dependencies. [Every main PDF page](PAGE_PREVIEWS.md) has a relative PNG preview.

[Fieldwise absolute MSE/RMSE, ensemble mean and population spread](evidence/fieldwise_absolute_and_ratios.csv).

[Complete family attraction, positive separation and fair scores](evidence/family_ARS.csv).

[Unchanged State, Scale and PH component scores](evidence/state_scale_ph_components_ARS.csv).

[Coordinator last/preferred assessed decision](evidence/Best_Assessed_Decision_v1.json).

[Literal checkpoint and saved-state preservation proof](evidence/checkpoint_preservation.json).

[Actual complete-history chart arithmetic and data diagnostic check](evidence/history_chart_qualification.json).

[Preserved pre-lease coordinator failure and unknown CPU clock](evidence/failed_launch_record.json).

[Final cached mathematical review](evidence/mathematical_review.json).

[Command and raw-evidence index](evidence/COMMAND_INDEX_v2.md).

[Completed terminal scientific disposition](evidence/Scientific_Disposition_v1.json).

[Terminal panel, cache, checkpoint and ledger verification](evidence/terminal_verification.json).

[Completed terminal arithmetic and TRAIN-to-VALIDATION gap review](evidence/terminal_math_review.json).

[Terminal TRAIN800 absolute field MSE, RMSE and population spread](evidence/terminal_train_fieldwise_absolute.csv).

[Explicit terminal1000 CPU queue tail](evidence/final_cpu_tail.json).

[Affected executor CPU qualification and retained failures](evidence/cpu_test_history.json).

[SSS cleanup exact qualification and retained fixture failures](evidence/qualification.json).
