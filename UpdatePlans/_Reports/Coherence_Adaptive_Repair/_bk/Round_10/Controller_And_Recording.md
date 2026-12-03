# Round 10: 1,000-epoch controller and recording review

This supplement describes the controller, training records and execution timing for the completed Progressive100 BaseShape and Progressive100 PH-Preserving SpatialShape continuations. It uses the closed 1,000-epoch histories and the completed controller review; it adds no model inference. The matched VALIDATION comparisons and the resulting model decision belong to the main assessment, and TEST remained locked.

## Figure index

1. [Sampled field risk and PI multipliers](figures/controller_field_history.png).
2. [Shape fair scores and control introduction](figures/shape_recording_history.png).
3. [Sampled loss, learning rate and trainer timing](figures/loss_timing_history.png).
4. [BaseShape final trainer loss history](figures/trainer_base_loss_history.png).
5. [PH-Preserving SpatialShape final trainer loss history](figures/trainer_spatial_loss_history.png).

## Exposure and preserved history

Each arm completed 1,000 reporting epochs and 12,000 accepted optimization actions. With 64 objective-bearing condition visits per action, each recorded 768,000 visits across 8,000 distinct TRAIN condition IDs, or 96 dataset-pass equivalents of visits. Epochs 501-1,000 contributed 6,000 actions, 384,000 visits and 48 dataset-pass equivalents per arm. These visit equivalents describe exposure, not additional reporting epochs or optimization equivalence.

The saved inputs and draw-coupling streams match between arms for all 12,000 actions, including all 6,000 extension actions. The two members retain distinct member seeds and complementary observations; matched draws do not imply identical predictions. The controller review verified the accepted 100-, 300- and 500-epoch byte prefixes. The separate prefix check also verified the 500-epoch configuration and checkpoint bindings, checkpoint timing and seven pre-resume recording copies per arm. The saved scientific configuration continues to declare 500 epochs; the authorized runtime extension continued to 1,000 without restarting the learning-rate or controller schedules.

Across the complete history and the 500-1,000 extension, the recorded PI recursion reproduced the filtered risk, moving bound and violation exactly, with maximum absolute multiplier discrepancy below `7e-18`. The pre-action learning rate reached `5e-5` at age 50 and remained there; the mean over epoch 50 was `4.95125e-5`, and the mean over epoch 51 was `5e-5`. The fidelity-release and spatial-location control fractions reached one at pre-action age 100 and remained complete through the final recorded action. The final spatial-location coefficient was approximately `0.0891542` for PH-Preserving SpatialShape and zero for BaseShape.

## Field controller

The table reports sampled TRAIN member-averaged field MSE, `M`, relative to its SOURCE reference, `M0`, and the corresponding controller exposure. For each field, positive exposure is `sum(max(M/M0 - 1, 0))/12` over action records, expressed in reporting-epoch equivalents. It measures the accumulated positive source-relative sampled risk during training; it is not a fixed-panel error metric. `U1` denotes the recorded `U_1` field.

| Field | BaseShape positive exposure, 0-1,000 | PH-Preserving SpatialShape positive exposure, 0-1,000 | BaseShape positive exposure, 500-1,000 | PH-Preserving SpatialShape positive exposure, 500-1,000 | BaseShape mean risk ratio, epochs 991-1,000 | PH-Preserving SpatialShape mean risk ratio, epochs 991-1,000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CH4 | 64.65 | 58.40 | 34.97 | 31.37 | 1.0652 | 1.0529 |
| CO | 98.37 | 97.78 | 50.23 | 50.25 | 1.0997 | 1.0990 |
| T | 88.23 | 78.32 | 48.01 | 42.69 | 1.0977 | 1.0829 |
| U1 | 97.81 | 97.29 | 50.00 | 50.05 | 1.1018 | 1.1029 |
| p | 98.24 | 98.18 | 50.46 | 50.37 | 1.0986 | 1.0952 |

During the extension, PH-Preserving SpatialShape accumulated less positive exposure for CH4, T and p, while CO and U1 were close and slightly higher. The fraction of extension actions above the final moving bound was 29.43%, 48.38%, 45.70%, 48.35% and 42.45% for BaseShape, versus 25.68%, 48.62%, 38.00%, 48.63% and 41.85% for PH-Preserving SpatialShape, in the field order above. The controller multipliers were nonzero on at least 90.5% of actions for each field and arm. The 1.10 final bound is a controller target, not a hard projection that guarantees every sampled action remains below it.

![Sampled field risk and controller multipliers over the completed training histories.](figures/controller_field_history.png)

Figure 1. Sampled TRAIN field risk relative to SOURCE and PI multipliers through epoch 1,000; dashed markers show the 50-epoch learning-rate and 100-epoch control schedules. [PDF master](figures/controller_field_history.pdf).

## Shape components and recording

Recorded attraction (A), positive separation (R) and fair score (S) satisfy `A - R = S` across all 26 BaseShape and 34 PH-Preserving SpatialShape State/Scale/Shape component/unit triplets, with maximum absolute residuals of `2.98e-7` and `2.38e-7`, respectively. The frozen prefit scaling and spatial normalization contributions also reconstruct to within `1.18e-7`. PH raw observer values already include leaf normalization, query weighting and finite/essential blending; the weighted values apply the matching prefit. Spatial raw location is a regional occupancy distance, normalized by the frozen TRAIN unit before applying the prefit and location coefficient. The location unit was `0.00638709`; the self and mutual PH prefit values were `0.82250610` and `1.27517914`. These scalar recorded terms describe the reporting and accumulation values; they do not establish parameter-gradient shares.

| Epochs 991-1,000 mean component | BaseShape raw A / R / S | BaseShape weighted A / R / S | PH-Preserving SpatialShape raw A / R / S | PH-Preserving SpatialShape weighted A / R / S |
| --- | --- | --- | --- | --- |
| PH self | 1.05712 / 0.48688 / 0.57024 | 0.86949 / 0.40046 / 0.46903 | 1.05888 / 0.48837 / 0.57050 | 0.87093 / 0.40169 / 0.46924 |
| PH mutual | 0.81762 / 0.37406 / 0.44356 | 1.04261 / 0.47699 / 0.56561 | 0.81912 / 0.37466 / 0.44446 | 1.04453 / 0.47775 / 0.56677 |

For PH-Preserving SpatialShape in the same final window, normalized location self A / R / S was `0.74596 / 0.40322 / 0.34274` and weighted self was `0.05470 / 0.02957 / 0.02513`; normalized location mutual was `0.80871 / 0.43376 / 0.37495` and weighted mutual was `0.09194 / 0.04931 / 0.04263`. Figure 2 shows the trajectories and the completed control introduction.

Each arm retained 142 typed epoch columns, with 83 ordered component columns for BaseShape and 108 for PH-Preserving SpatialShape. The saved definitions, including types, units and meanings, were unchanged across accepted prefixes; rows matched their declared membership, and saved component columns matched the declared accumulation order. Object-key order alone was treated as formatting. Fresh finite products for all three gradient families were recorded on every action, with 36,000 logical family-gradient rows per arm over the full history and 18,000 in the extension. Each arm recorded 11,997 costly field-feedback evaluations over the full history and 6,000 during the extension. The factored executor recorded chunk size two and checkpointed rollout for every completed epoch. Rank was recorded only for the last action of each epoch: all 1,000 such records were full rank, while the other 11,000 actions per arm have no rank observation.

![PH and spatial Shape component histories with control introduction.](figures/shape_recording_history.png)

Figure 2. Raw and weighted PH fair scores, normalized and weighted spatial-location fair scores, and the control introduction through epoch 1,000. [PDF master](figures/shape_recording_history.pdf).

## Training timing and retained curves

Trainer epoch spans total 81,760.94 seconds for BaseShape and 82,488.99 seconds for PH-Preserving SpatialShape. The continuation timing below covers the completed 500-epoch extension. Update, data-wait and callback times are recorded components of the epoch span, not an exhaustive partition. Epoch spans exclude the offline pause and external assessment. The two arms used different physical devices, so their small timing difference is not a controlled hardware comparison; inclusive campaign cost is reported separately in the main assessment.

| Arm, epochs 501-1,000 | Epoch-span total, s | Mean span, s/epoch | Update, s | Data wait, s | Callback, s |
| --- | ---: | ---: | ---: | ---: | ---: |
| BaseShape | 41,008.84 | 82.02 | 40,281.86 | 448.20 | 160.21 |
| PH-Preserving SpatialShape | 41,236.89 | 82.47 | 40,480.25 | 457.67 | 175.87 |

The configured curve schedule saves the first available history and refreshes every ten completed epochs, at validation checkpoints, pauses and completion. The retained final loss-history PNG and PDF for each arm were written immediately before its completed trainer result and show the full history. Plot files are overwritten on refresh, so the surviving files do not independently prove every intermediate refresh. The freeze marker at epoch zero denotes the already frozen common prefit; it is separate from the 100-epoch control release.

![Sampled loss, reporting sum, learning rate and recorded epoch timing.](figures/loss_timing_history.png)

Figure 3. Sampled training loss and coherence reporting sum, learning-rate schedule, and trainer epoch timing over the completed histories. [PDF master](figures/loss_timing_history.pdf).

![BaseShape final trainer loss-history curves.](figures/trainer_base_loss_history.png)

Figure 4. BaseShape final trainer loss history through epoch 1,000; the paired TRAIN diagnostic and coherence reporting sum use separate axes. [PDF master](figures/trainer_base_loss_history.pdf).

![PH-Preserving SpatialShape final trainer loss-history curves.](figures/trainer_spatial_loss_history.png)

Figure 5. PH-Preserving SpatialShape final trainer loss history through epoch 1,000; the paired TRAIN diagnostic and coherence reporting sum use separate axes. [PDF master](figures/trainer_spatial_loss_history.pdf).

The compact evidence comprises the [controller metrics](evidence/controller_review_metrics.json), [controller receipt](evidence/controller_review_receipt.json), [prefix integrity receipt](evidence/prefix_integrity.json), [full raw trainer curve inventory and SHA-256 references](evidence/curve_inventory.json), and [asset and render verification](evidence/supplement_qa.json). The inventory records all retained loss, coherence and component curve PNG/PDF files for both arms, their source paths, hashes and final trainer-result bindings.
