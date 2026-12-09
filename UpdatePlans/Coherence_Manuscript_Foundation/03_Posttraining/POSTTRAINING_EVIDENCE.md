# Evidence for multi-field repair and the open diffusion question

The paper asks whether the same post-training intervention improves physical relationships across systems while controlling each reconstructed field. Its empirical unit is a matched **within-dataset change on one backbone**. The turbulent-combustion series below supplies local development evidence on one physical trajectory. It shows which measurements can move independently and exposes a specific difficulty with the native diffusion sampler. Collaborator applications of the same backbone to their own systems supply the cross-dataset comparison. Those results remain to be measured. [Portable method and evaluation design](POSTTRAINING_STRATEGY.md) · [Manuscript index](../00_Overall/README.md).

## 1. Design choices supported by the development history

| Development evidence | Consequence for the common method |
| --- | --- |
| Earlier scalarization and fidelity policies on main, merges `1b29b55` and `716f483`. In a historical topology study the final checkpoint improved its target while exceeding a field limit. The earlier C8 comparison used a blended output and another assessment protocol. | Report the actual raw or blended output, metric, exposure and every field at the checkpoint assessed. [Historical comparison](../../../docs/Posttraining_Results.md). |
| Adaptive Repair R1–R8. R2 improved optimized descriptors while regional and event utility worsened. Under the R7 signed mean-risk definition, improving PH coexisted with held-out Scale and field failures. The later member-risk protocol changed the quantity under feedback. | Keep a task outside training, retain distinct family scores and state which risk the constraint measures. Cross-round comparisons combine several changes. |
| R9–R12 (`ded38d3`, `323956f`, `d20d7a6`). PH gains recurred in two training seeds, the fixed FFM1500 TEST assessment, and later point and stochastic endpoints. Other observables responded differently. | Training seeds support repeatability on the same data. The fixed-checkpoint assessment, backbone change and independent dataset each address a different question. |
| Native-grid interface in R13 (`d24d7a5`, main merge `2a12c803`) and subsequent terminal pilot assessment | Successful execution of a native diffusion endpoint permits a direct test of its learned changes. Its complete Scale and Shape scores exposed the failure analyzed below. [Terminal assessment](assets/native_edm_epoch100_comparison.json). |

The source reports for R2, R7–R9, R11 and R12 are preserved at commit `2a12c803` under `UpdatePlans/_Reports/Coherence_Adaptive_Repair/_bk/`. The R13 launch report is under `UpdatePlans/_Reports/Coherence_Adaptive_Repair/Round_13/`. The historical C8 output identity is recorded in `UpdatePlans/_Plans/Coherence_Adaptive_Repair/_bk/Round_6/evidence/HISTORICAL_AUDIT.md` at the same commit.

## 2. Local development measurements on the combustion trajectory

The R12 combustion comparison uses 100 matched VALIDATION conditions from one trajectory. Each application has its own pretrained SOURCE, TRAIN field reference and objective scale. Assessment uses one common frozen FFM-derived observer. Five field errors are evaluated on all 40,300 valid native sites of each included condition. The observer uses its declared selected support for SSS. A reproducible native-field comparison fixes the inputs, latent streams where applicable, decoder, physical mask, units and quadrature. R12 VALIDATION was used for development and selection. The held-out point limit was 1.05 in pooled-member RMSE per field.

| Endpoint vs its own SOURCE | Evidence | State | Complete Scale | PH | Largest field RMSE increase |
| --- | --- | ---: | ---: | ---: | ---: |
| FFM `Progressive100_MemberMSE03_BaseShape` at 1500 | Fixed TEST100, J4 | +7.19% | +8.33% | −12.48% | +3.69% (T) |
| FFM `FFM_Progressive100_MemberMSE03_BaseShape_Continue1500to2000_R12` at 2000 | Development VALIDATION100, J4 | −0.49% | +7.58% | −11.97% | +4.71% (T) |
| Senseiver `Senseiver_Progressive100_MemberMSE03_BaseShape_R12` at 2000 | Development VALIDATION100, genuine J1 | −0.60% | −11.10% | −6.05% | +4.81% (T) |

Entries are signed percentages of the matched SOURCE score, with decreases favorable. Native field entries use the square root after pooling member squared errors. FFM1500 had one separately authorized TEST assessment with the terminal checkpoint fixed in advance. Its TRAIN PH/State/Scale improvements did not extend jointly to held-out data. The R12 endpoints have no new TEST assessment.

| R12 VALIDATION pooled-member RMSE ratio | CH4 | CO | T | U_1 | p |
| --- | ---: | ---: | ---: | ---: | ---: |
| FFM2000 / FFM SOURCE | 1.0265 | 1.0376 | 1.0471 | 1.0078 | 0.9832 |
| Senseiver2000 / Senseiver SOURCE | 1.0069 | 1.0378 | 1.0481 | 1.0343 | 1.0440 |

The allowance is a point criterion. For example, FFM's temperature ratio is 1.0471 but its ten-block interval spans 1.0337–1.0602. FFM reduced the event score 29.79% versus SOURCE and 36.97% versus its accepted epoch-1500 parent. Its regional improvement and small State change are sensitive to trajectory grouping. Its worst ensemble-mean RMSE increase was 5.71% on VALIDATION as member spread fell. Senseiver reduced the event score 35.20% versus its own SOURCE but increased regional error 10.76%. For Senseiver a point-mass endpoint implies zero separation and coincident member and mean errors. Its performance supplies evidence for deterministic feature matching. [Field and task estimates with intervals](../00_Overall/MANUSCRIPT_EVIDENCE.md#what-each-comparison-can-decide).

![Fixed FFM1500 gains on TRAIN, VALIDATION and TEST alongside member and ensemble-mean field retention.](assets/split_coherence_01.png)

Figure 1. The fixed FFM1500 checkpoint reduces PH error by 29.27%, 11.66% and 12.48% on TRAIN, VALIDATION and TEST. State and Scale worsen on both held-out panels. All five TEST member-RMSE increases stay below 5% while the largest mean-field increase reaches 5.01%. [PDF master](assets/split_coherence_01.pdf).

On that TEST panel, State attraction fell 0.007457 and positive separation fell 0.028057. Complete Scale attraction fell 0.068943 and separation fell 0.227716. Each family’s fair score increased because it subtracts separation. PH improved through both smaller attraction and larger separation. These are measured changes in the observer terms and explain how favorable paired distances can coexist with worse distributional scores. The source for this split is the archived R11 `Round_11_Extension1500/report.md`.

## 3. Why native DiffusionPDE still needs improvement

The native sampler uses an epoch-1400 EMA pretrained checkpoint, 32-step EDM/Heun and two independent members for each sensor condition. The static 3% post-training pilot reached its declared 100 reporting epochs (4,800 condition visits, 0.6 TRAIN-pass equivalents). At the endpoint, every field passed the 5% pooled-member RMSE point allowance on matched VALIDATION100. The largest increase was 0.39%. State improved while complete Scale and Shape deteriorated. The common frozen observer gives changes of −4.19%, +1.72% and +2.84%, respectively. The diffusion model's own observer gives −4.51%, +0.17% and +3.15%. The choice of observer affects magnitude and preserves all three directions in this comparison. [Terminal cohort record](assets/native_edm_epoch100_comparison.json).

The failure can be localized in the fair score $S=A-R$. The table subtracts the pretrained value from the learned value in each family's own common-observer units. The raw records give $\Delta S=\Delta A-\Delta R$ before rounding.

| Family | Attraction $\Delta A$ | Positive separation $\Delta R$ | Fair score $\Delta S$ |
| --- | ---: | ---: | ---: |
| State | −0.01726 | −0.00460 | −0.01266 |
| Complete Scale | −0.01458 | −0.03878 | +0.02420 |
| Shape | −0.02201 | −0.08763 | +0.06562 |

Predicted members moved closer on average to the paired reference in all three observers. In Scale and Shape, members moved closer to one another by more than the gain against the reference. The native field measurements also show contraction. Finite-member RMS spread fell 16.4–27.0% across the five fields, and the two-member mean-map RMSE rose in four. This explains the sign of the score changes without assigning a cause to the optimizer. SOURCE separation supplies a baseline for measuring change. The true conditional spread is unknown.

**Which mechanisms fit the records?** The SHA-bound PI action history records a positive pre-action multiplier on at least one field on 1,198 of 1,200 accepted actions. The gradient product with the realized displacement on the sampled TRAIN batch was negative on 1,177 State actions, 1,180 Scale actions and all 1,200 Shape actions. These are first-order local products. They show how frequent immediate descent directions on sampled batches coexisted with worse held-out scores. The member-MSE decomposition in the [strategy](POSTTRAINING_STRATEGY.md#2-why-the-method-needs-a-separate-field-risk-signal) makes its direct penalty on model variance a plausible contributor to the contraction. This run supplies no intervention isolating that penalty. Low exposure, J2 sampling variability and changes in the endpoint under optimization also remain compatible with the data. The longer FFM runs used a different sampler, exposure and allowance schedule.

**One matched follow-up.** Test whether removing the explicit model-variance term from TRAIN field feedback improves diffusion repair. From the same pretrained native state, compare one candidate with the saved 100-epoch control. Change the field statistic to $\langle X_1-Z,X_2-Z\rangle_w$, using independent members at the same observation. Conditional on $(Y,Z)$ its expectation is $\|\mathbb E[X\mid Y]-Z\|_w^2$, and an individual pair can give a negative value. Calibrate the candidate's own SOURCE mean-risk reference on the same TRAIN law. Set its TRAIN threshold to that mean-risk reference plus 0.03 times the original SOURCE member MSE for each field. Use the same floored SOURCE member-MSE denominator in both arms. This preserves the control’s absolute slack and scale, including fields with a near-zero signed reference. Hold the initial optimizer state, streams, observation and solver, family objectives, other controller settings and training exposure fixed. Reuse the control bank. The physical **assessment** criterion remains pooled-member RMSE.

The predicted mechanism is a smaller loss of Scale and Shape separation at comparable attraction. A useful repair would lower both held-out family scores relative to the pretrained checkpoint and the 100-epoch control, preserve the State gain over pretraining, and pass every field's existing 5% RMSE point limit. Use the fixed matched VALIDATION panel and its trajectory grouping to report precision. A rise in spread alone would not satisfy the repair objective. If the proposed change fails that comparison, the variance-penalty substitution has failed as a remedy at this exposure and the diffusion problem remains open. This is a proposed comparison without a measured outcome.

The terminal evidence is the case-owned `cases/turbulent_combustion/runs/coherence_adaptive_repair/round_13/reports/Native_Pilot_Epoch100_Assessment_R13/comparison.json`, SHA-256 `15b549dece7a71489bada8d181ea6997491c7e26df7e121f26ac19c9b1ce6b7c`. The table uses `coherence_results.common`. Controller counts use `epoch_calibrated_pi_updates.jsonl` (SHA-256 `f170336e57012ee865dfa81f97884f272d1e1335b7d6781d4b6b68c23efbefa8`). The relevant columns are `multipliers_before` and `action_family_products.actual_displacement`. The R13 report at the reviewed code revision ends at launch. This later case assessment used VALIDATION only. [Portable terminal comparison and input identities](assets/native_edm_epoch100_comparison.json).

## 4. Training cost, execution and code correspondence

R12 added 500 FFM epochs to its exact epoch-1500 parent and trained Senseiver for 2,000 epochs from its own SOURCE. Their median complete epochs were 81.378 s and 33.375 s respectively on separate devices. R12 charged 34.897644 occupied GPU-hours including failed preparation, with 818.202 GPU-seconds spent generating assessments. Separately, known external CPU work was 3,679.633 CPU-seconds. These totals exclude historical FFM training before R12. The native pilot recorded 12.437 known occupied GPU-hours with two early failed-import timers unmeasured. The runs establish costs for their own exposures.

Factoring endpoint gradients reduced a balanced first complete epoch by 39.15% against separate reverses on R8 FFM J2/B64, increasing allocated peak from 17.834 to 36.995 GiB. A later FFM joint schedule saved 0.978% against factored execution under the R11 protocol. R12 rejected optional invariant reuse after a 0.3176% gain. The FFM joint schedule exceeded tolerance for the Senseiver Shape gradient and two realized Adam displacement elements, so Senseiver used the qualified factored schedule. These comparisons concern exact derivatives and measured workload cost. Endpoint quality comes from the learning and assessment tables above.

| Manuscript quantity | Current code or evidence |
| --- | --- |
| Target-free reconstruction, shared stochastic endpoints and target-bearing feedback | `_without_target`, `_coherence_objective` and the external-policy path in [post_training.py](../../../src/phycoflow_reconstruction/training/post_training.py). |
| Unordered independent-member pairs, fair divisor and deterministic limit | [Member-pair utilities](../../../src/phycoflow_reconstruction/coherence/member_pairs.py) and [observer checks](../02_Computation/SSS_EVIDENCE.md#map-from-definitions-to-executable-evidence). |
| Physical member MSE, exact selected support and sampled complementary mass | [Physical risk](../../../src/phycoflow_reconstruction/coherence/physical_risk.py) and [field quadrature](../../../src/phycoflow_reconstruction/training/fidelity_quadrature.py). |
| Three full parameter rows, SOURCE scale, field penalty, clipping, optimizer and PI commit | `ExternalPolicy.update_with_coherence_aggregation` and `_commit_feedback` in [fidelity_budget.py](../../../src/phycoflow_reconstruction/training/fidelity_budget.py). |
| Factored reference executor and epoch-calibrated PI settings | [Portable field-constrained profile](../../../configs/defaults/field_constrained_sss.yaml) and [epoch-clock resolution](../../../src/phycoflow_reconstruction/training/update_budget.py). |

The [formal strategy](POSTTRAINING_STRATEGY.md) gives the action in mathematical notation. The [computation evidence](../02_Computation/SSS_EVIDENCE.md) identifies which observable each family score evaluates and how its calibration is frozen.
