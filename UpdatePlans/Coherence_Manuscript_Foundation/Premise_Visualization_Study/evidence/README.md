# Quantitative supplement

The pretrained comparisons use six fixed models on the same 100 previously exposed TEST conditions from one combustion trajectory. Each model sees the same 256 measured temperatures per condition. Pretrained generative endpoints contribute one archived realization per condition. The paired repair comparisons use each model's own pretrained weights and matched saved members within a lineage. The physical definitions, missing-value rules and resampling procedure are recorded in the measurement protocol. [Protocol and sample definitions](engineering_response_protocol.md) · [Sampled condition IDs](sampled_frames.csv) · [Bank and checkpoint hashes](engineering_response_roster.csv)

## Constituent field MSE at the six fixed endpoints

The ranking in the main atlases uses the last column below. Each field's native-area MSE is divided by its own training variance before the five fields are averaged. These pooled quantities use all 100 matched TEST frames. Each map in the atlas instead gives its native RMSE on just the illustrated frame. [Standardized and decoded MSEs](pretrained_model_results.csv)

| Pretrained endpoint | Methane | CO | Temperature | Velocity | Pressure | Mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DiffusionPDE | 0.064 | 0.294 | 0.069 | 0.449 | 0.248 | 0.225 |
| GeoFNO | 0.101 | 0.417 | 0.107 | 0.465 | 0.186 | 0.255 |
| DeepONet | 0.123 | 0.393 | 0.136 | 0.460 | 0.247 | 0.272 |
| Senseiver | 0.125 | 0.461 | 0.134 | 0.562 | 0.369 | 0.330 |
| Coverage FFM | 0.104 | 0.427 | 0.105 | 0.607 | 0.421 | 0.333 |
| MIMONet | 0.175 | 0.465 | 0.199 | 0.577 | 0.363 | 0.356 |

## Where lower field errors miss a region

The 100-frame comparison in the report uses mean area error. Location is a different test. Among 894 model-pair–frame comparisons with lower MSE in both temperature and velocity, 194 have worse IoU. Frame 9363 was chosen after scoring as the middle IoU loss among the 101 reversals with a gap of at least 0.05.

![Where all six predictions miss or falsely identify hot backflow at frame 9363, with native-area relative temperature and velocity L2.](../figures/hot_backflow_localization.png)

*DeepONet's lower temperature and velocity errors accompany poorer IoU than MIMONet (0.347 versus 0.461). Teal is correct overlap, gold is missed backflow, and purple is false hot backflow. Relative L2 measures the norm of the field residual against the norm of the reference on native area.* [PDF master](../figures/hot_backflow_localization.pdf) · [Measurements for this frame](hot_backflow_localization_frame.csv) · [All eligible comparisons](hot_backflow_location_order.csv)

## Monitoring traces for the generative backbones

These panels apply the same two research alerts as the main Senseiver traces. Each point forecast is the mean of the scalar readouts computed on the individual draws. Threshold calibration uses 800 systematic training references. The TRAIN repair assessment uses a separate random sample of 800. All comparisons preserve the original observed temperatures.

![Coverage FFM parent and repair against the reference across 100 consecutive conditions for hot CO burden and hot backflow area.](../figures/coverage_ffm_monitor_traces.png)

*Coverage FFM uses four draws per condition. Its repaired CO burden MAE is 22.59% lower on these frames. Its backflow area MAE is 6.32% higher. The fixed thresholds expose the differences between moving closer to the reference magnitude and changing a binary alert.* [PDF master](../figures/coverage_ffm_monitor_traces.pdf)

![DiffusionPDE parent and repair against the reference for the same two monitors and consecutive validation frames.](../figures/diffusion_monitor_traces.png)

*DiffusionPDE uses two draws per condition. Both endpoints detect all 47 high-CO frames and the number of false CO alerts increases from six to eight. [Framewise scalar forecasts](validation_physical_response_traces.csv).* [PDF master](../figures/diffusion_monitor_traces.pdf) · [All threshold counts](monitor_alert_counts.csv)

The [calibration values](monitor_alert_calibration.csv) reproduce the two TRAIN thresholds. The [paired decisions](monitor_paired_decisions.csv) give corrected and newly wrong decisions alongside the change in accuracy and its ten-block interval. Across VALIDATION the accuracy gains for Senseiver are 21 pp for CO (4–40 pp) and 13 pp for backflow area (2–27 pp). The [constituent-field comparison](monitor_pretrained_field_and_alerts.csv) identifies the 40 of 80 CO decisions and 36 of 76 area decisions still wrong when both constituent MSEs improve over the spatial training mean.

## Downstream transport diagnostic

Forward-flow temperature is the transverse average of temperature on the last recorded section, weighted by positive streamwise speed. Velocity therefore does enter the measure. A common scaling of all positive velocities cancels, and the value summarizes one line rather than the location or extent of a structure on the plane. If forward weight is zero, the temperature is undefined. It remains a test of downstream transport with its own support requirement. On the 98 common Senseiver TEST frames, MAE falls from 537.22 to 498.10 in decoded temperature units. The 7.28% decrease has a block interval from a 3.46% increase to an 18.14% decrease. [Exact definition](engineering_response_protocol.md) · [Reference and forecasts](test_physical_response_agreement.csv)

![Reference and all six model forecasts on frame 9030 with the outlet’s weighted temperature profile at right, beside their coupled in-plane responses.](../figures/native_monitor_responses.png)

*The right column preserves the downstream profile for each model. The transverse quadrature-weighted mean of the curve equals the scalar forward-flow temperature. The left and center columns give the corresponding plane quantities at the same instant. Each response uses its forecast’s own support.* [PDF master](../figures/native_monitor_responses.pdf) · [Frame scores](native_monitor_responses_frame.csv)

## Secondary readouts for all six pretrained models

Spatial covariance is the area mean of the product of deviations from each field's own plane mean. Temperature– and pressure–velocity covariance retain the sign of the alignment and the corresponding products of decoded units. Partial oxygen demand is the local oxygen mass required for complete oxidation of the two recorded combustible species. For the mass fractions $Y_{\mathrm{CH_4}}$ and $Y_{\mathrm{CO}}$, demand is $2(31.998/16.043)Y_{\mathrm{CH_4}}+0.5(31.998/28.010)Y_{\mathrm{CO}}$ in kg O₂ per kg mixture. The coefficients use molecular stoichiometry. The map measures the potential demand of these species. All three readouts use positive native-area weights and preserve the decoded predictions, including signed overshoots. [Covariance rows](engineering_response_endpoints.csv) · [Demand rows and constituent MSEs](endpoint_query_comparison.csv)

| Fixed pretrained endpoint | Temperature–velocity covariance MAE, $10^3$ decoded T × U₁ | Pressure–velocity covariance MAE, $10^3$ decoded p × U₁ | Oxygen demand map RMSE, kg O₂/kg mixture |
| --- | ---: | ---: | ---: |
| Coverage FFM | 1.788 | 15.147 | 0.03207 |
| DeepONet | 1.259 | 10.212 | 0.03508 |
| DiffusionPDE (EDM) | 1.034 | 10.265 | 0.02518 |
| GeoFNO | 1.174 | 10.490 | 0.03160 |
| MIMONet | 1.521 | 13.825 | 0.04209 |
| Senseiver | 1.399 | 12.073 | 0.03522 |

Mean absolute error (MAE) averages the size of the covariance error across 100 frames. For oxygen demand, the root mean square error (RMSE) takes the square root after pooling area-weighted squared map errors across those frames. DiffusionPDE has the smallest temperature–velocity covariance and demand errors. DeepONet has the smallest pressure–velocity covariance error. [All scalar estimates and availability](engineering_response_endpoints.csv) · [Pooled demand comparison](endpoint_query_comparison.csv)

![Reference and six pretrained maps of local temperature–velocity covariance contribution, pressure–velocity covariance contribution and partial oxygen demand on frame 9030.](../figures/native_covariance_and_demand.png)

*Secondary readout maps at TEST frame 9030, chosen by proximity to the median reference hot-zone CO burden. The first two columns show local signed products of within-plane deviations. Their native-area means yield the scalar covariances. Their color scales and in-panel RMSEs use $10^3$ decoded T × U₁ and $10^3$ decoded p × U₁. The demand color scale and RMSE use kg O₂/kg mixture. Every forecast map is evaluated against the displayed reference and uses the same color limits as the other models in its column.* [PDF master](../figures/native_covariance_and_demand.pdf) · [Frame-9030 map values and errors](response_map_errors.csv)

## Field ordering and physical readout ordering

One endpoint supplies the better constituent fields only when its MSE is strictly lower in every field required by the readout. A reversal occurs when that endpoint has the larger readout error on the same conditions. A field tie or an opposite ordering between constituents leaves the pair ineligible. An eligible pair with equal readout error contributes zero reversals. There are 15 candidate pairs per pooled comparison and 1,500 candidate pair–frame comparisons per readout. The pairs share endpoints and frames. [All engineering pair rows](engineering_response_pretrained_pairs.csv) · [Engineering count partitions](engineering_response_pretrained_order_counts.csv) · [Demand pair rows](endpoint_all_pooled_pairs.csv) · [Demand count partitions](endpoint_order_summary.csv)

| Readout | Constituent fields | Pooled reversed / eligible | Within-frame reversed / eligible |
| --- | --- | ---: | ---: |
| Hot-zone CO burden | CO, T | 0 / 11 | 306 / 1,163 |
| Downstream forward-flow-weighted temperature | T, U₁ | 0 / 9 | 370 / 880 |
| Hot backflow area | T, U₁ | 1 / 9 | 356 / 894 |
| Temperature–velocity covariance | T, U₁ | 0 / 9 | 351 / 894 |
| Pressure–velocity covariance | p, U₁ | 0 / 11 | 351 / 930 |
| Partial oxygen demand | CH₄, CO | 0 / 13 | 14 / 1,193 |

The forward-flow denominator is zero on at least one side in 39 pair–frame comparisons. Across all six pretrained endpoints and reference, 95 frames have a defined value. The forward-temperature baseline and all-six error comparison use those same 95 frames. Hot backflow area error uses the fraction of the plane in the joint mask. The location comparison uses intersection over union (IoU) and the same field error ordering. IoU is the area of correct overlap divided by the area labelled as hot backflow by either the prediction or the reference. [Common-support baseline](physical_response_baseline.csv) · [Overlap summaries](engineering_response_overlap_summary.csv) · [Location pairs](hot_backflow_location_order.csv)

## Signed post-training outcomes

Entries are point MAE changes in percent, computed as $100(\mathrm{repair}/\mathrm{SOURCE}-1)$. A decrease is favorable. Each cell uses its exact checkpoint pair and the same defined conditions, including for forward temperature where some denominators vanish. TRAIN measures exposed behavior, VALIDATION previously informed development, and systematic TEST revisits an exposed held-out sample of this trajectory. [Signed effects, point MAE and fair scores](engineering_response_effects.csv) · [Native field MSE and RMSE](engineering_response_field_mse.csv) · [Forward-support counts](engineering_response_endpoints.csv)

| Split and SOURCE → repair | Hot-zone CO | Forward temperature | Hot backflow area | T–U₁ covariance | p–U₁ covariance |
| --- | ---: | ---: | ---: | ---: | ---: |
| TRAIN, FFM → epoch 2000 | −31.11 | +6.89 | −1.13 | −23.65 | −10.15 |
| TRAIN, Senseiver → epoch 2000 | −62.04 | −0.37 | −57.16 | −17.69 | −6.89 |
| VALIDATION, FFM → epoch 2000 | −22.59 | −3.09 | +6.32 | −2.90 | −2.34 |
| VALIDATION, Senseiver → epoch 2000 | −52.75 | −12.19 | −43.89 | +5.26 | −1.44 |
| VALIDATION, DiffusionPDE → epoch 100 | −8.19 | +2.20 | −3.43 | +2.21 | −0.41 |
| TEST, Senseiver → epoch 2000 | −59.42 | −7.28 | −44.12 | +9.05 | −0.65 |

For the hot backflow area, the product of the separate hot and backflow area fractions gives a useful control. On Senseiver TEST, the MAE of that product falls 39.04%, while the MAE of the excess of joint area above that product rises 7.99%. Together with the missed and false area maps, this places the physical gain in estimating total extent. For CO burden, the independently measured CO–hot-mask covariance error falls on VALIDATION. [Backflow decomposition](engineering_response_overlap_summary.csv) · [CO decomposition](native_application_factorization_pairs.csv)

For the paired Senseiver TEST comparison, hot-zone CO MAE is lower on 99 of 100 frames and hot backflow area MAE on 88 of 100. Temperature–velocity covariance error rises on 59 of 100 frames, with a block interval of +1.92% to +16.51% for the increase. Forward-temperature and pressure–velocity covariance intervals span zero. The fixed burden threshold detects 4 of 23 reference-high frames after repair, versus 1 before repair, and false positives rise from 0 to 3. [Condition-level TEST forecasts](engineering_response_test_traces.csv) · [Threshold counts](engineering_response_hot_alerts.csv)

On VALIDATION, partial oxygen demand RMSE changes by +2.55% for FFM (block interval +1.31% to +3.68%), +0.59% for Senseiver (−0.71% to +1.92%), and +0.36% for DiffusionPDE (−0.86% to +1.62%). The demand table decomposes the demand-map MSE change into the methane and CO error energies and their signed cross term. [Matched demand-map results and decomposition](oxygen_demand_comparisons.csv)

## Source and figure records

| Evidence | Records |
| --- | --- |
| Matched-error perturbations | [Eight archived perturbations and reference](matched_perturbation_gallery.csv). The positive/negative shift controls use equal weight at every native node. A common cyclic shift preserves paired methane–CO occupancy exactly. [Shift and distribution ledger](v4_matched_field_error_control.csv) · [Joint bin counts](v4_matched_field_error_control_occupation.csv) |
| Individual-frame reconstruction and response figures | [Frame 9030 field RMSE and archive hashes](pretrained_native_fields_frame.csv) · [Reference-selection calculation](pretrained_hot_co_atlas.csv) · [Frame 9030 monitor estimates and localization errors](native_monitor_responses_frame.csv) · [Frame 9363 field relative L2 and hot backflow IoU](hot_backflow_localization_frame.csv) · [Supplementary local map and profile errors](response_map_errors.csv) |
| Native identities and Senseiver replay | [Pretrained checkpoint, solver and archive ledger](pretrained_roster.csv) · [Paired archive identities](engineering_response_roster.csv) · [Exact SOURCE and child replay hashes](test_repair_identity.json). The pretrained atlas uses the epoch-5000 Senseiver. The repair pair starts from its epoch-4930 checkpoint. The atlas uses the retrained coverage FFM EMA. |
| Reserved monitors and support | [TEST overlap and unary areas](engineering_response_test_overlap.csv) · [VALIDATION traces](validation_physical_response_traces.csv) · [Hot-burden event and alert counts](alert_episode_summary.csv) · [Matched spatial-prior and validation-monitor records](../../00_Overall/assets/v6_senseiver_monitor.csv) |
| State, Scale and Shape training | [Checkpoint-level observer scores](train_sss_checkpoints.csv) · [Complete families](train_sss_families.csv) · [Field pairs](train_sss_pair_queries.csv) · [Shape components](train_sss_shape_components.csv) · [Native fields](train_sss_native_fields.csv) · [Chronological windows](train_sss_time_windows.csv) · [Frozen provenance](train_sss_provenance.json) |
| Held-out observer scores and training cost | [Matched field and observer scores](repair_common_observer_and_field_summary.csv) · [Training and assessment receipts](../../03_Posttraining/POSTTRAINING_EVIDENCE.md) |

The source manifest identifies the measurement registration and the generators for every spatial and temporal comparison. The checkpoint and bank ledgers retain the data identities needed to reproduce the calculations. [Analysis source records](source_records.csv) · [Return to the study](../README.md)
