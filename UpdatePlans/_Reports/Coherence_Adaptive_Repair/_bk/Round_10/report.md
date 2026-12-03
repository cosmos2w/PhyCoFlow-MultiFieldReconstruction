# Round 10: progressive fidelity protection and positional Shape through 1,000 epochs

[Main PDF](report.pdf) · [Supplementary PDF](supplement.pdf)

Adopt the qualified epoch-valued fidelity release, PH-preserving Shape option, ordered component recording and exact-state horizon continuation code. Nominate neither new recipe for long training. Retain R9 `StaticBudget_BaseShape` at epoch 300 as the PH-focused research incumbent and SOURCE/C8 as the operational reference. The existing static recipe at epoch 500 is an available event-oriented alternative, with its own field and coherence costs; it is not an operational replacement. Both new trajectories completed the separately authorized epoch-500-to-1000 continuations. No additional seed, correction or 5,000-epoch run is selected.

This decision follows complete valid continuations, not an early field-threshold stop. Both epoch-1000 endpoints satisfy every predeclared VALIDATION member-MSE point ratio of at most 1.10. Their remaining benefits do not justify a new long-training recipe against the existing alternatives. The final comparison uses the same approximately-10% prediction panels, member manifests, physical masks and frozen observers throughout. VALIDATION is development and selection evidence from one correlated trajectory; TEST remains locked.

## Field retention and the observed excursions

In CH4/CO/T/U1/p order, the epoch-1000 VALIDATION ratios are 1.02654/1.06708/1.06776/1.01354/0.97380 for `Progressive100_BaseShape`, and 1.03834/1.08327/1.07790/1.02081/0.99108 for `Progressive100_PH_Preserving_SpatialShape`. Their smallest point headrooms below 1.10 are 3.22 and 1.67 percentage points. These are pooled physical member-MSE ratios against the matching VALIDATION SOURCE, not sampled online TRAIN risk or ensemble-mean error.

Spatial's CO/T ratios were 1.10198/1.11174 at epoch 500, exceedances of 0.20/1.17 percentage points above 1.10. At epoch 1000 they are 1.08327/1.07790. The 1000-minus-500 SOURCE-normalized MSE changes are −0.01871/−0.03384; both paired-condition and ten-block intervals lie below zero for these two changes. The observed epoch-500 point exceedances therefore do not persist at the measured epoch-1000 endpoint. Spatial's final CO/T paired intervals are [1.06701,1.09950]/[1.05787,1.09881], while the temporal-block intervals [1.05945,1.10240]/[1.04763,1.10500] still cross 1.10. The point rule passes; the interval crossings describe panel uncertainty and do not introduce extra gates. Neither these correlated checkpoints nor their intervals establish training-seed instability, repeatability or a general recovery law.

## Morphology, location and complete coherence

Base PH fair scores at epochs 300/500/1000 are 2.39180/2.45124/2.43595. The final SOURCE-relative gain is 11.65%, versus 12.95% for incumbent300. The partial 500-to-1000 improvement, −0.01528, has paired and block intervals spanning zero; the final score remains worse than Base300 by +0.04416, with both intervals positive. Base1000 minus incumbent300 is +0.03591, paired [0.00601,0.06599] and block [−0.01306,0.08451]. This is a modest adverse point tradeoff, with temporal sensitivity, rather than evidence that a longer horizon will improve PH.

Spatial PH scores are 2.41651/2.40631/2.45752, leaving a 10.87% SOURCE-relative gain at 1000. Its 500-to-1000 PH change is +0.05121, paired [0.02502,0.07715] and block [0.01661,0.09035], while its fields improve. Spatial1000 minus Base1000 location fair score is +0.28967, paired [0.08158,0.49760] and block [−0.02612,0.67168]; lower is better. Native-to-raster location has the same adverse direction, +0.28295. The positional recipe supplies no useful established incremental location gain. SOURCE-relative selected location fair scores remain worse: 11.45290 for Base and 11.74256 for Spatial, against SOURCE 11.10609 and incumbent300 11.32674.

Neither recipe provides a complete held-out SSS improvement. SOURCE/Base1000/Spatial1000 State fair scores are 0.36045/0.36819/0.37668, and complete Scale scores are 2.20235/2.33682/2.34701. Scale attraction improves from SOURCE 2.69717 to 2.62625/2.63219, but positive separation falls from 0.49482 to 0.28943/0.28518, leaving worse fair scores. State likewise loses separation. PH improves through both lower attraction and greater separation. Raw, weighted, self/mutual, State-group and Scale-block evidence retain their separate definitions; an attractive mean or lower training diagnostic is not a joint distributional claim.

## Tasks and the existing alternative

Base1000 has a real event-task benefit over incumbent300: normalized fair-score difference −0.53712, paired [−0.65219,−0.41282] and block [−0.75947,−0.34170]. Against SOURCE its change is −0.07778, with both intervals spanning zero. Spatial1000 remains worse than SOURCE by +0.28867, with both intervals positive, although its event score improves from epoch 500. Task changes are frozen TRAIN task-normalizer units, not percentages. Regional changes do not establish a compensating benefit. The event uses the frozen joint CH4-low/CO-high/T-high definition; the [task decomposition](Task_Decomposition.md) separates member-reference attraction, positive separation and scalar area error.

The event benefit does not require a new recipe: cached R9 `StaticBudget_BaseShape` at epoch 500 already has event change −0.07144 versus SOURCE. Base1000 minus that existing checkpoint is −0.00634, paired [−0.10189,0.08604] and block [−0.16257,0.14170]. PH, location, State and complete Scale comparisons also span zero under both interval schemes. Base1000 has lower point MSE in all five fields, with worst ratio 1.06776 versus 1.08346, but every block field-difference interval spans zero. This practical tie, reached at 1000 rather than 500 reporting epochs, does not justify a new long-training nomination. Static300 remains the PH-focused incumbent; Static500 exposes the already available event/PH/field tradeoff rather than making the event benefit disappear.

## Population-specific learning evidence

The distinct online TRAIN, fixed startup TRAIN800, fixed transfer TRAIN800 and VALIDATION100 populations, observation laws and SOURCE denominators are declared in [Methods](Methods.md). Online risk uses changing B64/J2 draws and Q4096 plus rotating C512 quadrature. Startup probes use fixed TRAIN800/J2 original-law draws; transfer and VALIDATION use J4/T256 with their respective native physical-area SOURCE banks. Raw MSE magnitudes across these laws are not interchangeable. The soft PI allowance is not a hard projection.

Both fixed TRAIN800 epoch-1000 transfers improve PH, location, State and complete Scale against their own SOURCE. TRAIN PH changes are −0.38908/−0.38857 for Base/Spatial, versus VALIDATION −0.32114/−0.29957. TRAIN location changes are −0.04946/−0.07556, versus VALIDATION +0.34680/+0.63647. Thus the favorable fixed-TRAIN spatial change does not carry to this VALIDATION panel. The disjoint panels do not identify a causal overfitting mechanism or an independent physical regime. Base's fixed TRAIN U1 ratio is 1.10175; it is a separate diagnostic, not a failure of the VALIDATION point rule.

The startup result remains useful but narrower: release-100 Base reduced the coarse fixed TRAIN800 0/50/100 positive-drift area by approximately 24–37% across fields relative to the compatible historical release-50 run. This is not a fresh randomized schedule replication. Complete changing-draw action integrals and the 500-to-1000 portions are retained separately. The new SOURCE starts and the R9 static comparator's inherited age-100 state also prevent a causal schedule or matched-optimization-efficiency claim.

## Execution, recording and cost

Each trajectory completed 12,000 accepted actions and 768,000 objective-bearing condition visits. Exact accepted 100/300/500 history prefixes, original epoch-500 checkpoints and configuration hashes are preserved. The continued PI recursions, three fresh parameter-space ConFIG families, PH/location component identities and completed LR50/control-and-Shape100 schedules pass the closed-history review. All 211 scientific source files match the qualified continuation snapshot. Genuine fresh-process CPU/GPU save-reload-resume checks established the affected execution seam; short qualifications are not efficacy evidence. The loss-curve configuration retained its ten-epoch cadence, and final curves are retained; individual earlier refresh images were overwritten. The [controller and recording supplement](Controller_And_Recording.md) shows complete trajectories and the limits of the recording evidence.

The inclusive closed ledger records 46.91758 occupied GPU-hours, leaving 17.08242 of the 64-hour cap. The two added learning leases cost 22.85099 GPU-hours; expensive inference was limited to the declared endpoint panels. Runtime GPUs 0 and 1 operated in parallel, and CPU-only scoring followed GPU release. Their 500-to-1000 complete-epoch means were 82.02/82.47 seconds on different physical devices, not a controlled speed comparison. The known process-CPU lower bound is approximately 68.86 hours, including approximately 1.132 hours of separate CPU work; overlapping sequence wrappers are excluded. Untimed reporting/preparation work remains outside that lower bound, and GPU-enclosed CPU is not added again to GPU occupation. The [evidence and code index](Evidence_And_Code.md) identifies the closed ledger, final cost supplement, failed preparation evidence and literal artifacts. Remaining budget alone supplies no further model question: close optional learning with the measured tradeoff above.

The evidence uses matched VALIDATION100 IDs8000–8099, J4, fixed T256 observations, native physical field masks and the unchanged selected SSS geometry. VALIDATION supports development and selection; ten-block sensitivity and paired intervals do not establish a new physical regime. TEST remains locked.

## Endpoint readout

| Recipe | Epoch | Worst field ratio | PH fair gain vs SOURCE | Location fair | Complete Scale fair |
| --- | --- | --- | --- | --- | --- |
| `Progressive100_BaseShape` | 100 | 1.06914 | 11.38% | 11.44550 | 2.31213 |
| `Progressive100_BaseShape` | 300 | 1.06732 | 13.25% | 11.36253 | 2.32169 |
| `Progressive100_BaseShape` | 500 | 1.07518 | 11.09% | 11.46960 | 2.34066 |
| `Progressive100_BaseShape` | 1000 | 1.06776 | 11.65% | 11.45290 | 2.33682 |
| `Progressive100_PH_Preserving_SpatialShape` | 100 | 1.08099 | 11.90% | 11.30363 | 2.31866 |
| `Progressive100_PH_Preserving_SpatialShape` | 300 | 1.07733 | 12.35% | 11.51211 | 2.35257 |
| `Progressive100_PH_Preserving_SpatialShape` | 500 | 1.11174 | 12.72% | 11.36310 | 2.34950 |
| `Progressive100_PH_Preserving_SpatialShape` | 1000 | 1.08327 | 10.87% | 11.74256 | 2.34701 |
| `ProgressiveBudget_BaseShape` | 500 | 1.08318 | 12.30% | 11.55543 | 2.34643 |
| `ProgressiveBudget_SpatialShape` | 500 | 1.10825 | 11.69% | 11.38052 | 2.32890 |
| `StaticBudget_BaseShape` | 300 | 1.06720 | 12.95% | 11.32674 | 2.32473 |
| `StaticBudget_BaseShape` | 500 | 1.08346 | 12.13% | 11.40478 | 2.34187 |
| `StaticBudget_SpatialShape` | 500 | 1.10786 | 11.79% | 11.37111 | 2.32344 |

| Recipe | Epoch | Field | Member-MSE ratio | Margin to 1.10 |
| --- | ---: | --- | ---: | ---: |
| `Progressive100_BaseShape` | 100 | CH4 | 1.01188 | +0.08812 |
| `Progressive100_BaseShape` | 100 | CO | 1.06914 | +0.03086 |
| `Progressive100_BaseShape` | 100 | T | 1.04855 | +0.05145 |
| `Progressive100_BaseShape` | 100 | U_1 | 1.02783 | +0.07217 |
| `Progressive100_BaseShape` | 100 | p | 1.00715 | +0.09285 |
| `Progressive100_BaseShape` | 300 | CH4 | 1.00830 | +0.09170 |
| `Progressive100_BaseShape` | 300 | CO | 1.06732 | +0.03268 |
| `Progressive100_BaseShape` | 300 | T | 1.04854 | +0.05146 |
| `Progressive100_BaseShape` | 300 | U_1 | 1.01880 | +0.08120 |
| `Progressive100_BaseShape` | 300 | p | 1.00284 | +0.09716 |
| `Progressive100_BaseShape` | 500 | CH4 | 1.03046 | +0.06954 |
| `Progressive100_BaseShape` | 500 | CO | 1.07518 | +0.02482 |
| `Progressive100_BaseShape` | 500 | T | 1.06859 | +0.03141 |
| `Progressive100_BaseShape` | 500 | U_1 | 1.02726 | +0.07274 |
| `Progressive100_BaseShape` | 500 | p | 1.01034 | +0.08966 |
| `Progressive100_BaseShape` | 1000 | CH4 | 1.02654 | +0.07346 |
| `Progressive100_BaseShape` | 1000 | CO | 1.06708 | +0.03292 |
| `Progressive100_BaseShape` | 1000 | T | 1.06776 | +0.03224 |
| `Progressive100_BaseShape` | 1000 | U_1 | 1.01354 | +0.08646 |
| `Progressive100_BaseShape` | 1000 | p | 0.97380 | +0.12620 |
| `Progressive100_PH_Preserving_SpatialShape` | 100 | CH4 | 1.02800 | +0.07200 |
| `Progressive100_PH_Preserving_SpatialShape` | 100 | CO | 1.08099 | +0.01901 |
| `Progressive100_PH_Preserving_SpatialShape` | 100 | T | 1.06117 | +0.03883 |
| `Progressive100_PH_Preserving_SpatialShape` | 100 | U_1 | 1.02444 | +0.07556 |
| `Progressive100_PH_Preserving_SpatialShape` | 100 | p | 0.98251 | +0.11749 |
| `Progressive100_PH_Preserving_SpatialShape` | 300 | CH4 | 1.03124 | +0.06876 |
| `Progressive100_PH_Preserving_SpatialShape` | 300 | CO | 1.07733 | +0.02267 |
| `Progressive100_PH_Preserving_SpatialShape` | 300 | T | 1.07025 | +0.02975 |
| `Progressive100_PH_Preserving_SpatialShape` | 300 | U_1 | 1.03768 | +0.06232 |
| `Progressive100_PH_Preserving_SpatialShape` | 300 | p | 0.99349 | +0.10651 |
| `Progressive100_PH_Preserving_SpatialShape` | 500 | CH4 | 1.06996 | +0.03004 |
| `Progressive100_PH_Preserving_SpatialShape` | 500 | CO | 1.10198 | -0.00198 |
| `Progressive100_PH_Preserving_SpatialShape` | 500 | T | 1.11174 | -0.01174 |
| `Progressive100_PH_Preserving_SpatialShape` | 500 | U_1 | 1.02790 | +0.07210 |
| `Progressive100_PH_Preserving_SpatialShape` | 500 | p | 0.99034 | +0.10966 |
| `Progressive100_PH_Preserving_SpatialShape` | 1000 | CH4 | 1.03834 | +0.06166 |
| `Progressive100_PH_Preserving_SpatialShape` | 1000 | CO | 1.08327 | +0.01673 |
| `Progressive100_PH_Preserving_SpatialShape` | 1000 | T | 1.07790 | +0.02210 |
| `Progressive100_PH_Preserving_SpatialShape` | 1000 | U_1 | 1.02081 | +0.07919 |
| `Progressive100_PH_Preserving_SpatialShape` | 1000 | p | 0.99108 | +0.10892 |
| `ProgressiveBudget_BaseShape` | 500 | CH4 | 1.04177 | +0.05823 |
| `ProgressiveBudget_BaseShape` | 500 | CO | 1.07942 | +0.02058 |
| `ProgressiveBudget_BaseShape` | 500 | T | 1.08318 | +0.01682 |
| `ProgressiveBudget_BaseShape` | 500 | U_1 | 1.01745 | +0.08255 |
| `ProgressiveBudget_BaseShape` | 500 | p | 1.03279 | +0.06721 |
| `ProgressiveBudget_SpatialShape` | 500 | CH4 | 1.07344 | +0.02656 |
| `ProgressiveBudget_SpatialShape` | 500 | CO | 1.10240 | -0.00240 |
| `ProgressiveBudget_SpatialShape` | 500 | T | 1.10825 | -0.00825 |
| `ProgressiveBudget_SpatialShape` | 500 | U_1 | 1.04220 | +0.05780 |
| `ProgressiveBudget_SpatialShape` | 500 | p | 0.99749 | +0.10251 |
| `StaticBudget_BaseShape` | 300 | CH4 | 1.01337 | +0.08663 |
| `StaticBudget_BaseShape` | 300 | CO | 1.06720 | +0.03280 |
| `StaticBudget_BaseShape` | 300 | T | 1.04935 | +0.05065 |
| `StaticBudget_BaseShape` | 300 | U_1 | 1.03318 | +0.06682 |
| `StaticBudget_BaseShape` | 300 | p | 0.99031 | +0.10969 |
| `StaticBudget_BaseShape` | 500 | CH4 | 1.03939 | +0.06061 |
| `StaticBudget_BaseShape` | 500 | CO | 1.08346 | +0.01654 |
| `StaticBudget_BaseShape` | 500 | T | 1.07729 | +0.02271 |
| `StaticBudget_BaseShape` | 500 | U_1 | 1.02054 | +0.07946 |
| `StaticBudget_BaseShape` | 500 | p | 0.99616 | +0.10384 |
| `StaticBudget_SpatialShape` | 500 | CH4 | 1.07453 | +0.02547 |
| `StaticBudget_SpatialShape` | 500 | CO | 1.10413 | -0.00413 |
| `StaticBudget_SpatialShape` | 500 | T | 1.10786 | -0.00786 |
| `StaticBudget_SpatialShape` | 500 | U_1 | 1.03745 | +0.06255 |
| `StaticBudget_SpatialShape` | 500 | p | 0.99489 | +0.10511 |

## TRAIN-to-VALIDATION transfer

Each entry is candidate minus its matched SOURCE under the same fixed observer: attraction / positive separation / fair score. Brackets describe the paired within-split fair-score interval. The last column subtracts the VALIDATION change from the TRAIN change; it is a descriptive cross-panel difference, with no independent cross-panel interval. VALIDATION is a reused development panel on the same trajectory.

| Recipe | Epoch | Observer | TRAIN A / R / S | VALIDATION A / R / S | TRAIN − VALIDATION S |
| --- | ---: | --- | --- | --- | ---: |
| `Historical_StaticBudget_BaseShape_Epoch300` | 300 | State | -0.02356 / -0.0163 / -0.007265; S [-0.007858, -0.006705] | -0.01546 / -0.02229 / 0.006826; S [-0.001021, 0.01383] | -0.01409 |
| `Historical_StaticBudget_BaseShape_Epoch300` | 300 | Complete expanded Scale | -0.1472 / -0.1353 / -0.01181; S [-0.01541, -0.008544] | -0.06791 / -0.1903 / 0.1224; S [0.1015, 0.1438] | -0.1342 |
| `Historical_StaticBudget_BaseShape_Epoch300` | 300 | PH Shape | -0.3115 / 0.04616 / -0.3576; S [-0.3675, -0.3479] | -0.2886 / 0.0684 / -0.357; S [-0.4098, -0.3058] | -0.00057 |
| `Historical_StaticBudget_BaseShape_Epoch300` | 300 | Location / TRAIN unit | -0.3207 / -0.303 / -0.01774; S [-0.0309, -0.004731] | -0.3337 / -0.5544 / 0.2206; S [-0.0081, 0.4375] | -0.2384 |
| `Progressive100_BaseShape` | 500 | State | -0.02297 / -0.01635 / -0.006611; S [-0.007241, -0.005987] | -0.01153 / -0.02246 / 0.01094; S [0.003783, 0.01839] | -0.01755 |
| `Progressive100_BaseShape` | 500 | Complete expanded Scale | -0.1488 / -0.1369 / -0.01181; S [-0.01526, -0.008591] | -0.05333 / -0.1916 / 0.1383; S [0.1138, 0.1623] | -0.1501 |
| `Progressive100_BaseShape` | 500 | PH Shape | -0.3187 / 0.04894 / -0.3677; S [-0.3782, -0.3575] | -0.2385 / 0.06734 / -0.3059; S [-0.3529, -0.2573] | -0.06182 |
| `Progressive100_BaseShape` | 500 | Location / TRAIN unit | -0.3074 / -0.3141 / 0.006758; S [-0.00749, 0.0206] | -0.2039 / -0.5674 / 0.3635; S [0.1534, 0.5811] | -0.3567 |
| `Progressive100_BaseShape_Epoch1000` | 1000 | State | -0.02552 / -0.01752 / -0.008; S [-0.008598, -0.007423] | -0.01635 / -0.0241 / 0.007745; S [-0.002536, 0.0173] | -0.01575 |
| `Progressive100_BaseShape_Epoch1000` | 1000 | Complete expanded Scale | -0.1662 / -0.1457 / -0.02058; S [-0.02391, -0.01758] | -0.07092 / -0.2054 / 0.1345; S [0.1085, 0.1608] | -0.155 |
| `Progressive100_BaseShape_Epoch1000` | 1000 | PH Shape | -0.3491 / 0.03999 / -0.3891; S [-0.3993, -0.3792] | -0.2611 / 0.06002 / -0.3211; S [-0.3631, -0.2789] | -0.06794 |
| `Progressive100_BaseShape_Epoch1000` | 1000 | Location / TRAIN unit | -0.3981 / -0.3486 / -0.04946; S [-0.06325, -0.03594] | -0.2715 / -0.6183 / 0.3468; S [0.08888, 0.6099] | -0.3963 |
| `Progressive100_PH_Preserving_SpatialShape_Epoch1000` | 1000 | State | -0.02672 / -0.01819 / -0.008537; S [-0.009122, -0.007965] | -0.008242 / -0.02447 / 0.01623; S [0.006458, 0.02631] | -0.02476 |
| `Progressive100_PH_Preserving_SpatialShape_Epoch1000` | 1000 | Complete expanded Scale | -0.1793 / -0.1528 / -0.02647; S [-0.02997, -0.02342] | -0.06497 / -0.2096 / 0.1447; S [0.119, 0.1696] | -0.1711 |
| `Progressive100_PH_Preserving_SpatialShape_Epoch1000` | 1000 | PH Shape | -0.3552 / 0.03337 / -0.3886; S [-0.3991, -0.3783] | -0.2391 / 0.06044 / -0.2996; S [-0.3503, -0.2509] | -0.089 |
| `Progressive100_PH_Preserving_SpatialShape_Epoch1000` | 1000 | Location / TRAIN unit | -0.4885 / -0.413 / -0.07556; S [-0.08958, -0.06275] | -0.03696 / -0.6734 / 0.6365; S [0.3489, 0.9373] | -0.712 |

For each TRAIN field, the J4 candidate mean-error and 3/4 unbiased member-variance contributions are divided by the matched TRAIN SOURCE member MSE; their sum is the TRAIN member-MSE ratio.

| Recipe | Epoch | Field | TRAIN ratio | TRAIN mean / 3/4 variance | VALIDATION ratio | TRAIN − VALIDATION ratio |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| `Historical_StaticBudget_BaseShape_Epoch300` | 300 | CH4 | 1.067 | 0.9173 / 0.1495 | 1.013 | 0.05343 |
| `Historical_StaticBudget_BaseShape_Epoch300` | 300 | CO | 1.085 | 0.9392 / 0.1462 | 1.067 | 0.01825 |
| `Historical_StaticBudget_BaseShape_Epoch300` | 300 | T | 1.092 | 0.9214 / 0.1711 | 1.049 | 0.04315 |
| `Historical_StaticBudget_BaseShape_Epoch300` | 300 | U_1 | 1.096 | 0.9736 / 0.1223 | 1.033 | 0.06278 |
| `Historical_StaticBudget_BaseShape_Epoch300` | 300 | p | 1.107 | 0.9779 / 0.1287 | 0.9903 | 0.1163 |
| `Progressive100_BaseShape` | 500 | CH4 | 1.066 | 0.9202 / 0.1455 | 1.03 | 0.0353 |
| `Progressive100_BaseShape` | 500 | CO | 1.08 | 0.941 / 0.1391 | 1.075 | 0.004903 |
| `Progressive100_BaseShape` | 500 | T | 1.094 | 0.9288 / 0.1657 | 1.069 | 0.02589 |
| `Progressive100_BaseShape` | 500 | U_1 | 1.091 | 0.966 / 0.1251 | 1.027 | 0.06379 |
| `Progressive100_BaseShape` | 500 | p | 1.1 | 0.9758 / 0.1238 | 1.01 | 0.0893 |
| `Progressive100_BaseShape_Epoch1000` | 1000 | CH4 | 1.064 | 0.9209 / 0.1433 | 1.027 | 0.03771 |
| `Progressive100_BaseShape_Epoch1000` | 1000 | CO | 1.076 | 0.9424 / 0.134 | 1.067 | 0.009372 |
| `Progressive100_BaseShape_Epoch1000` | 1000 | T | 1.093 | 0.9275 / 0.1652 | 1.068 | 0.02491 |
| `Progressive100_BaseShape_Epoch1000` | 1000 | U_1 | 1.102 | 0.9839 / 0.1179 | 1.014 | 0.0882 |
| `Progressive100_BaseShape_Epoch1000` | 1000 | p | 1.081 | 0.9541 / 0.1264 | 0.9738 | 0.1067 |
| `Progressive100_PH_Preserving_SpatialShape_Epoch1000` | 1000 | CH4 | 1.065 | 0.9121 / 0.1526 | 1.038 | 0.02638 |
| `Progressive100_PH_Preserving_SpatialShape_Epoch1000` | 1000 | CO | 1.078 | 0.9322 / 0.1458 | 1.083 | -0.0052 |
| `Progressive100_PH_Preserving_SpatialShape_Epoch1000` | 1000 | T | 1.088 | 0.9173 / 0.1703 | 1.078 | 0.009723 |
| `Progressive100_PH_Preserving_SpatialShape_Epoch1000` | 1000 | U_1 | 1.099 | 0.9819 / 0.1176 | 1.021 | 0.07863 |
| `Progressive100_PH_Preserving_SpatialShape_Epoch1000` | 1000 | p | 1.076 | 0.9454 / 0.1303 | 0.9911 | 0.08463 |

## Unoptimized task evidence

Event and regional task changes are candidate minus SOURCE in frozen TRAIN task-normalizer units; negative values favor the candidate under the saved definitions. Intervals resample matched development conditions.

| Recipe | Epoch | Event change [95% CI] | Regional change [95% CI] |
| --- | ---: | ---: | ---: |
| `Progressive100_BaseShape` | 300 | 1.253 [1.082, 1.427] | 0.01533 [-0.004677, 0.0353] |
| `Progressive100_BaseShape` | 500 | -0.1252 [-0.2438, -0.005242] | 0.02442 [0.004724, 0.04445] |
| `Progressive100_BaseShape` | 1000 | -0.07778 [-0.2026, 0.0454] | 0.01857 [0.001184, 0.03665] |
| `Progressive100_PH_Preserving_SpatialShape` | 300 | 1.151 [0.9801, 1.325] | 0.01525 [-0.006439, 0.03678] |
| `Progressive100_PH_Preserving_SpatialShape` | 500 | 0.5231 [0.369, 0.6747] | 0.0243 [0.00775, 0.04064] |
| `Progressive100_PH_Preserving_SpatialShape` | 1000 | 0.2887 [0.152, 0.4287] | 0.01133 [-0.006491, 0.0287] |
| `StaticBudget_BaseShape` | 300 | 0.4593 [0.3127, 0.6062] | 0.007723 [-0.01328, 0.02863] |

## Whole-round cost

The separate final cost supplement adds 22.4030 process-CPU seconds for standalone prefix capture and controller review to the core subtotal below: the resulting known scientific-analysis lower bound is 247,896.12 seconds, including 4,075.32 CPU-only seconds. The independent task decomposition adds 0.4623 CPU seconds once. Figure rendering and publication are separate reporting scopes, rather than model-evaluation cost. [Cost supplement](evidence/final1000_cost_supplement.json).

Recorded closed Round 10 leases occupy 46.92 GPU-hours against the inclusive 64-hour cap; accounting status is `closed` and 0 leases remain active. Failed or paused leases account for 0 hours; a paused lease may include useful retained learning. GPU-enclosed CPU time is already charged to occupation.

| Closed lease phase | GPU-hours |
| --- | ---: |
| assessment | 0.4417 |
| learning | 45.94 |
| preparation | 0.5376 |

The core readout CPU subtotal is 68.85 hours; 0 applicable receipts lack CPU timing. CPU process time, GPU occupation and elapsed assessment tail are distinct quantities. SOURCE pretraining and historical preparation costs are outside this Round 10 ledger.

This core subtotal includes 67.73 hours inside GPU leases and 1.126 hours of CPU-only work. Measured work with unknown lease scope is 0 hours; unknown scope is not silently counted as GPU-enclosed work.

| Recipe | Timed complete epochs | Mean epoch wall seconds | Train seconds/epoch | Callback and reporting seconds/epoch |
| --- | ---: | ---: | ---: | ---: |
| `Progressive100_BaseShape` | 1000 | 81.76 | 81.46 | 0.3005 |
| `Progressive100_PH_Preserving_SpatialShape` | 1000 | 82.49 | 82.16 | 0.329 |

Complete-epoch wall and train times include data wait; callbacks and reporting are shown separately when their existing timings are complete. No missing duration is inferred.

| Recipe | Epochs with update / data-wait records | Mean update seconds/action | Mean data-wait seconds/action |
| --- | ---: | ---: | ---: |
| `Progressive100_BaseShape` | 1000 / 1000 of 1000 | 6.693 | 0.07552 |
| `Progressive100_PH_Preserving_SpatialShape` | 1000 / 1000 of 1000 | 6.75 | 0.07567 |

These are means of recorded epoch-mean action times; data wait includes batch-source wait and host-to-device enqueue without added GPU synchronization. Partial recording is labeled by coverage.


## Figure index

| Figure | Evidence |
| --- | --- |
| 1 | fidelity; page 1 |
| 2 | morphology; page 1 |
| 3 | morphology; page 2 |
| 4 | morphology; page 3 |
| 5 | state scale; page 1 |
| 6 | state scale; page 2 |
| 7 | state scale; page 3 |
| 8 | training; page 1 |
| 9 | training; page 2 |
| 10 | training; page 3 |
| 11 | training; page 4 |
| 12 | startup; page 1 |
| 13 | mean spread; page 1 |
| 14 | physical examples; page 1 |
| 15 | physical examples; page 2 |
| 16 | physical examples; page 3 |
| 17 | physical examples; page 4 |
| 18 | physical examples; page 5 |
| 19 | physical examples; page 6 |
| 20 | regional excursion; page 1 |
| 21 | regional excursion; page 2 |
| 22 | example ph scale; page 1 |
| 23 | example ph scale; page 2 |

![Round 10 fidelity page 1](figures/fidelity_01.png)

Figure 1. Matched VALIDATION100/J4 field ratios; five point limits remain 1.10. Paired intervals describe uncertainty. [PDF master](figures/fidelity_01.pdf).

![Round 10 morphology page 1](figures/morphology_01.png)

Figure 2. Matched unhalved PH and fixed-location A/R/S, candidate minus SOURCE. Native and selected location retain separate supports. [PDF master](figures/morphology_01.pdf).

![Round 10 morphology page 2](figures/morphology_02.png)

Figure 3. Mean absolute cross-field correlation-error changes by field pair and fixed spectral-basis band at the latest common age; bands are not physical wavelengths. [PDF master](figures/morphology_02.pdf).

![Round 10 morphology page 3](figures/morphology_03.png)

Figure 4. Finite and essential PH leaves: candidate minus SOURCE attraction, positive separation and fair score, with paired condition intervals. [PDF master](figures/morphology_03.pdf).

![Round 10 state scale page 1](figures/state_scale_01.png)

Figure 5. Direct attraction, positive separation and fair State/Scale blocks retain their declared aggregation factors. [PDF master](figures/state_scale_01.pdf).

![Round 10 state scale page 2](figures/state_scale_02.png)

Figure 6. Direct attraction, positive separation and fair State/Scale blocks retain their declared aggregation factors. [PDF master](figures/state_scale_02.pdf).

![Round 10 state scale page 3](figures/state_scale_03.png)

Figure 7. Direct attraction, positive separation and fair State/Scale blocks retain their declared aggregation factors. [PDF master](figures/state_scale_03.pdf).

![Round 10 training page 1](figures/training_01.png)

Figure 8. Complete saved training histories: sampled losses, member-risk feedback, raw and weighted Shape components. No scalar ConFIG objective is asserted. [PDF master](figures/training_01.pdf).

![Round 10 training page 2](figures/training_02.png)

Figure 9. Complete saved training histories: sampled losses, member-risk feedback, raw and weighted Shape components. No scalar ConFIG objective is asserted. [PDF master](figures/training_02.pdf).

![Round 10 training page 3](figures/training_03.png)

Figure 10. Complete saved training histories: sampled losses, member-risk feedback, raw and weighted Shape components. No scalar ConFIG objective is asserted. [PDF master](figures/training_03.pdf).

![Round 10 training page 4](figures/training_04.png)

Figure 11. Complete saved training histories: sampled losses, member-risk feedback, raw and weighted Shape components. No scalar ConFIG objective is asserted. [PDF master](figures/training_04.pdf).

![Round 10 startup page 1](figures/startup_01.png)

Figure 12. Fixed TRAIN800/J2 startup probes at ages0/50/100; matched original random observation law. [PDF master](figures/startup_01.pdf).

![Round 10 mean spread page 1](figures/mean_spread_01.png)

Figure 13. Mean-output error and member spread reconstruct native J4 member MSE on the same physical mask. [PDF master](figures/mean_spread_01.pdf).

![Round 10 physical examples page 1](figures/physical_examples_01.png)

Figure 14. SOURCE-selected representative and adverse cases; reference, SOURCE and child J4 means share fieldwise scales. Each candidate panel states its literal endpoint age and physical-mask weighted RMSE in decoded dataset values; physical-unit identities are unavailable. [PDF master](figures/physical_examples_01.pdf).

![Round 10 physical examples page 2](figures/physical_examples_02.png)

Figure 15. SOURCE-selected representative and adverse cases; reference, SOURCE and child J4 means share fieldwise scales. Each candidate panel states its literal endpoint age and physical-mask weighted RMSE in decoded dataset values; physical-unit identities are unavailable. [PDF master](figures/physical_examples_02.pdf).

![Round 10 physical examples page 3](figures/physical_examples_03.png)

Figure 16. SOURCE-selected representative and adverse cases; reference, SOURCE and child J4 means share fieldwise scales. Each candidate panel states its literal endpoint age and physical-mask weighted RMSE in decoded dataset values; physical-unit identities are unavailable. [PDF master](figures/physical_examples_03.pdf).

![Round 10 physical examples page 4](figures/physical_examples_04.png)

Figure 17. SOURCE-selected representative and adverse cases; reference, SOURCE and child J4 means share fieldwise scales. Each candidate panel states its literal endpoint age and physical-mask weighted RMSE in decoded dataset values; physical-unit identities are unavailable. [PDF master](figures/physical_examples_04.pdf).

![Round 10 physical examples page 5](figures/physical_examples_05.png)

Figure 18. SOURCE-selected representative and adverse cases; reference, SOURCE and child J4 means share fieldwise scales. Each candidate panel states its literal endpoint age and physical-mask weighted RMSE in decoded dataset values; physical-unit identities are unavailable. [PDF master](figures/physical_examples_05.pdf).

![Round 10 physical examples page 6](figures/physical_examples_06.png)

Figure 19. SOURCE-selected representative and adverse cases; reference, SOURCE and child J4 means share fieldwise scales. Each candidate panel states its literal endpoint age and physical-mask weighted RMSE in decoded dataset values; physical-unit identities are unavailable. [PDF master](figures/physical_examples_06.pdf).

![Round 10 regional excursion page 1](figures/regional_excursion_01.png)

Figure 20. For the same cases, mean J4 native physical-area member exceedance minus reference in coordinate quadrants LL/LR/UL/UR (lower left/right, upper left/right). Each field uses that case's physical-mass-weighted reference median as a common threshold. The diagnostic uses the members behind the displayed means; it is distinct from the frozen smooth Shape observer and fair location score. [PDF master](figures/regional_excursion_01.pdf).

![Round 10 regional excursion page 2](figures/regional_excursion_02.png)

Figure 21. For the same cases, mean J4 native physical-area member exceedance minus reference in coordinate quadrants LL/LR/UL/UR (lower left/right, upper left/right). Each field uses that case's physical-mass-weighted reference median as a common threshold. The diagnostic uses the members behind the displayed means; it is distinct from the frozen smooth Shape observer and fair location score. [PDF master](figures/regional_excursion_02.pdf).

![Round 10 example ph scale page 1](figures/example_ph_scale_01.png)

Figure 22. Saved PH and complete expanded Scale attraction, positive separation and fair score for the same cases, J4 members and literal endpoint ages as the physical maps. These are single-condition diagnostics, not population estimates; differing ages are not a same-age treatment comparison. [PDF master](figures/example_ph_scale_01.pdf).

![Round 10 example ph scale page 2](figures/example_ph_scale_02.png)

Figure 23. Saved PH and complete expanded Scale attraction, positive separation and fair score for the same cases, J4 members and literal endpoint ages as the physical maps. These are single-condition diagnostics, not population estimates; differing ages are not a same-age treatment comparison. [PDF master](figures/example_ph_scale_02.pdf).

## Evidence

The [numerical summary](evidence/numerical_summary.json) and [evidence index](evidence/index.json) identify literal checkpoints, prediction banks, complete histories, component definitions, task records and paired comparisons. Raw histories and machine evidence remain DATA2-owned; their local paths are provenance locators rather than portable publication dependencies.
