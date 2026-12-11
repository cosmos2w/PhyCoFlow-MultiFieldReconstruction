# What can a sparse reconstruction tell us about the flow?

## 1. Three questions for a combustion monitor

Temperature sensors can identify a hot patch. They cannot, on their own, tell an operator how much CO lies inside it, where hot gas travels upstream, or what temperature the forward-moving gas carries past a downstream station. Each question requires two fields to agree at the same place. In this backward-facing-step methane–air simulation, each reconstruction receives 256 temperature measurements and predicts five fields at 40,300 sites on a single plane. The reference supplies methane and CO mass fractions, temperature $T$, streamwise velocity $U_1$ and pressure $p$. We can therefore check each answer directly. In a laboratory step combustor, probe measurements found CO above equilibrium levels in the recirculation zone. The hot-region monitors ask where such concentrations could be missed in a reconstructed plane. [Experimental study of reacting step flow](https://ntrs.nasa.gov/citations/19800010831)

| Monitoring question | Calculation applied to each reference and forecast |
| --- | --- |
| How much CO occupies hot gas? | **Hot-zone CO burden** $H=\langle Y_{\mathrm{CO}} I_h\rangle_w$, in mass-fraction units. A flag marks a burden above 0.00483945, the fixed training-data cut. |
| How much of the plane is both hot and flowing upstream? | **Hot backflow area** $A=\langle I_h I_r\rangle_w$, reported as a percentage of the plane. We also compare the predicted region with the reference using their area of intersection divided by their area of union (IoU). |
| How hot is the forward flow at the downstream station? | **Forward-flow temperature** $T_f=\langle U_1^+T\rangle_y/\langle U_1^+\rangle_y$ on the last recorded cross-section. Positive speed weights each temperature reading. The value is undefined when there is no forward flow. |

Here $I_h=1[T>2068.46]$ uses the training-data 75th percentile, $I_r=1[U_1<0]$, and $U_1^+=\max(U_1,0)$. Brackets denote normalized trapezoidal integration over the plane ($w$) or the 100 sites on the downstream line ($y$). Each prediction supplies its own masks. The recorded units of $T,U_1,p$ are used throughout. Density and heat capacity would be needed for a mass-flow or enthalpy calculation. [Definition of bulk temperature in flow](https://doc.comsol.com/6.3/doc/com.comsol.help.heat/heat_ug_modeling.06.44.html)

![Reference maps of hot CO, hot backflow, two spatial covariance contributions and partial oxygen demand, with the forward-temperature profile on the downstream line.](figures/physical_response_definitions.png)

*Figure 1. On frame 9030 the first three panels locate the contributions to the monitoring quantities. The remaining panels show three additional checks. The plane averages of $T'U_1'$ and $p'U_1'$ measure within-frame spatial covariance, with primes denoting departures from the plane mean. The partial oxygen demand gives the mass of oxygen required for complete oxidation of the recorded methane and CO per unit mixture mass. These fields test different kinds of coupling.* [PDF master](figures/physical_response_definitions.pdf) · [Formulas and support](evidence/engineering_response_protocol.md)

## 2. Why a field-error budget leaves the physical answer open

Let $X$ be the complete state, $O$ the sparse observations and $e_i=\hat X_i-X_i$ the residual of field $i$. With finite second moments the best possible squared-error predictor from $O$ is the conditional mean. Its risk is the expected conditional variance. Sparse sensing creates irreducible ambiguity **when distinct states remain possible given the measured input**. Finite training data add uncertainty about the conditional law, particularly in rarely sampled regimes. Sample diversity alone determines no numerical accuracy ceiling. A second issue survives even when the attained field errors are known exactly.

For two fields in compatible or standardized units, put $G_{ij}=\langle e_i e_j\rangle_w$. Per-field MSE gives $G_{ii}$ and $G_{jj}$. The MSE of a difference field is $G_{ii}+G_{jj}-2G_{ij}$. If both diagonal entries equal $s^2$, aligned and opposed residuals can produce difference-field MSEs of zero and $4s^2$ respectively. A thresholded monitor has another sensitivity. An error near the temperature cut can move the boundary of the hot region precisely where CO is concentrated or the velocity changes sign. Reducing MSE can help both calculations. At finite error it supplies neither their value nor a guaranteed ranking. [Finite-error derivations](../01_Theory/LPC_THEORY.md#7-finite-error-results-for-relationship-queries)

![Eight signed CO residual maps for shared and field-specific noise, convolution, band-phase changes and warps on one reference flow.](figures/matched_perturbation_gallery.png)

*Figure 2. Eight perturbations preserve all 256 measured temperatures on frame 9867. Every field has the same equal-node MSE of 0.0004 in training-standardized units for every perturbation. CO relative L2 is 1.80% on that measure. Noise distributes residuals across the plane, phase changes introduce narrowband stripes, and filtering and displacements leave residuals along interfaces. Under native-area quadrature, relative CO L2 ranges from 1.48% to 1.71% and hot CO burden shifts from −2.81% to +1.02% relative to the reference. This controlled example establishes ambiguity at small error. Its operational size is measured on actual predictions below.* [PDF master](figures/matched_perturbation_gallery.pdf) · [All field budgets and burdens](evidence/matched_perturbation_gallery.csv)

## 3. Five reconstructed fields at six fixed pretrained endpoints

All six models receive the same archived sensor values. The four deterministic regressors use their native direct predictions. Coverage FFM and DiffusionPDE each contribute one archived draw. This compares the realized states available to a downstream user. Ensemble quality requires a member-matched assessment. We use 100 systematically spaced TEST frames from one trajectory. Frame 9030 is the lower-ID frame nearest the median reference hot CO burden, chosen using truth alone.

![The reference and all six pretrained reconstructions on frame 9030, with methane, CO, temperature, streamwise velocity and pressure shown together.](figures/native_reconstruction_atlas.png)

*Figure 3. The top row is the reference. Each remaining row is one reconstructed state. The five columns use field-specific color scales shared across rows. The number in every forecast panel is its native-area RMSE against the reference in the displayed units. Following a row from CO through temperature to velocity reveals which ingredients of the three monitors come from the same reconstruction.* [PDF master](figures/native_reconstruction_atlas.pdf) · [All 30 field errors and checkpoint identities](evidence/pretrained_native_fields_frame.csv)

Across all 100 frames, the constituent field MSEs below use each field's training variance as the unit. DiffusionPDE gives the smallest errors in four fields. GeoFNO gives the smallest pressure error. These pooled values establish how well each ingredient of a monitor was reconstructed. [Native and standardized field errors](evidence/pretrained_model_results.csv)

| Pretrained endpoint | Methane | CO | Temperature | Velocity | Pressure |
| --- | ---: | ---: | ---: | ---: | ---: |
| DiffusionPDE | 0.064 | 0.294 | 0.069 | 0.449 | 0.248 |
| GeoFNO | 0.101 | 0.417 | 0.107 | 0.465 | 0.186 |
| DeepONet | 0.123 | 0.393 | 0.136 | 0.460 | 0.247 |
| Senseiver | 0.125 | 0.461 | 0.134 | 0.562 | 0.369 |
| Coverage FFM | 0.104 | 0.427 | 0.105 | 0.607 | 0.421 |
| MIMONet | 0.175 | 0.465 | 0.199 | 0.577 | 0.363 |

## 4. What an operator would calculate from those fields

Threshold and multiply each model's own fields on the native grid, then integrate. For the outlet measurement, use only the fixed downstream line. On frame 9030, MIMONet has smaller CO and temperature RMSEs than Senseiver, yet its hot CO burden error is 0.001399 versus 0.000674. The reconstructed spatial support matters even when both constituent errors favor the other prediction.

![The reference and six models' hot CO maps, hot backflow masks and speed-weighted downstream temperature profiles on the same frame.](figures/native_monitor_responses.png)

*Figure 4. The first two columns show where burden accumulates and where hot gas flows upstream. In the last column the transverse quadrature-weighted mean of the plotted profile equals forward-flow temperature. Map or line RMSE measures the discrepancy before integration. Integrating gives the three scalar monitors. Pressure, species and velocity can also be inspected together in the six-model supplementary atlas.* [PDF master](figures/native_monitor_responses.pdf) · [Covariances and oxygen-demand atlas](evidence/README.md) · [Spatial and profile errors](evidence/response_map_errors.csv)

## 5. Does a lower MSE choose a better monitor?

The endpoints are ordered by their mean training-standardized field MSE. The next columns score the three monitors on the same sampled TEST panel. To give “poor” a measurable meaning, we also predict each scalar with its training-set median, without using any sensor readings. This is the best constant for absolute error on the sampled training references.

| Fixed endpoint | Field MSE | CO burden MAE ×10³ | Backflow area MAE (pp) | Forward T MAE | Backflow IoU | Burden hits / 23 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DiffusionPDE | 0.225 | 0.243 | 2.11 | 431 | 0.597 | 18 |
| GeoFNO | 0.255 | 0.466 | 2.23 | 504 | 0.557 | 4 |
| DeepONet | 0.272 | 1.777 | 4.89 | 596 | 0.427 | 0 |
| Senseiver | 0.330 | 0.513 | 2.69 | 513 | 0.512 | 6 |
| Coverage FFM | 0.333 | 0.407 | 2.80 | 551 | 0.530 | 8 |
| MIMONet | 0.356 | 1.925 | 4.57 | 633 | 0.411 | 0 |
| Training median | — | 0.623 | 3.24 | 557 | — | 0 |

The temperature column uses the 95 frames with forward support for the reference and all six models. All other scalar errors use 100. Area error is in percentage points (pp). IoU averages framewise spatial overlap, for which larger is better. DeepONet and MIMONet miss all 23 high-burden frames and exceed the constant's error on all three readouts. DiffusionPDE beats that baseline on all three. Good field fidelity can accompany good physical estimates, but the middle of the field ranking provides little guidance on which calculation will fail. [Per-quantity median benchmarks](evidence/physical_response_baseline.csv) · [True and false alerts](evidence/engineering_response_hot_alerts.csv)

There is also a reversal using **both relevant fields**. Pooled across the same 100 frames, DeepONet has smaller temperature MSE than MIMONet (81,874 versus 119,730) and smaller velocity MSE (637 versus 800). Its hot backflow area error is nevertheless 7.1% larger. Among nine model pairs strictly ordered in both fields, this is the one pooled area reversal. Within individual frames, 356 of 894 comparable pairs reverse on area and 194 of 894 reverse on IoU. Hot CO burden has zero pooled reversals among eleven eligible pairs and 306 reversals in 1,163 comparable pair–frames. A temporal average can conceal which physical decisions change on individual states. [All pair counts](evidence/engineering_response_pretrained_order_counts.csv) · [Localization comparisons](evidence/hot_backflow_location_order.csv)

![Hits, missed area and false area for all six pretrained hot backflow masks on frame 9363.](figures/hot_backflow_localization.png)

*Figure 5. On frame 9363 DeepONet has 57% lower temperature MSE and 7% lower velocity MSE than MIMONet, but its hot backflow overlaps the reference less well (IoU 0.347 versus 0.461). Colors locate the missed and spurious regions. This example was selected after comparing predictions, using the middle IoU loss among 101 strict reversals with a gap of at least 0.05. The counts above give its frequency.* [PDF master](figures/hot_backflow_localization.pdf)

## 6. Training on relationships within a fieldwise risk budget

The application measurements motivate a training signal for systems with different fields and equations. We observe reconstructed states at three levels. **State** compares joint field-value distributions and can detect unusual combinations of otherwise plausible values. **Scale** compares signed multiscale structure and alignment, so a smooth reconstruction can still incur error at a missing scale. **Shape** compares the births and deaths of connected structures and holes across thresholds. Together these observations give measurable views of the dependence relationships organized by the Local–Pair–Collective (LPC) framework. They can be computed on paired reference and predicted fields without specifying a governing PDE. None of the three application monitors entered the optimizer.

The trainer combines the three families' parameter gradients using ConFIG and adds feedback from each field's member-MSE budget. The training target allows a 3% increase relative to the exact pretrained parent for each field. The assessment checks each field's pooled member RMSE against a 5% allowance. The table reports percentage changes from each parent. Lower family scores are better. The last column is the largest increase across the five field RMSEs.

| Panel | Backbone | State | Scale | Shape | Max field RMSE |
| --- | --- | ---: | ---: | ---: | ---: |
| TRAIN | Coverage FFM | −25.40% | −10.39% | −29.74% | +2.04% |
| TRAIN | Senseiver | −32.06% | −44.17% | −12.46% | +1.83% |
| VALIDATION | Coverage FFM | −0.49% | +7.58% | −11.97% | +4.71% |
| VALIDATION | Senseiver | −0.60% | −11.10% | −6.05% | +4.81% |
| VALIDATION | DiffusionPDE | −4.19% | +1.72% | +2.84% | +0.39% |

Senseiver has the clearest joint result on VALIDATION. Coverage FFM improves Shape while Scale deteriorates. In DiffusionPDE the State gain coexists with higher Scale and Shape errors after 100 epochs. All fifteen held-out field RMSE point estimates meet the allowance. The upper block estimate for FFM temperature reaches +6.02%. The signed family changes and field costs should therefore be reported together. [Held-out family and field changes](evidence/repair_common_observer_and_field_summary.csv) · [Training family scores](evidence/train_sss_families.csv) · [Training field errors](evidence/train_sss_native_fields.csv)

The five fields give ten distinct field pairs. On TRAIN, Senseiver reduces both signed-amplitude error and normalized alignment error for every pair. Coverage FFM improves 16 of these 20 measurements. This makes the change in Scale traceable to particular field relationships. [Pair measurements](evidence/train_sss_pair_queries.csv)

The 2,000-epoch Senseiver repair used 20.57 learning GPU-hours. For coverage FFM the measured 13.33 learning GPU-hours cover only the continuation from epoch 1500 to 2000. DiffusionPDE used 11.25 learning GPU-hours for 100 epochs. The measurements span different devices and learning histories. Each repair uses its exact parent and paired member protocol (Senseiver 1, FFM 4, diffusion 2). In particular, the Senseiver repair starts from its epoch-4930 checkpoint, while the six-model comparison uses epoch 5000. [Checkpoint and sample identities](evidence/engineering_response_roster.csv) · [General method](../00_Overall/README.md)

## 7. Does repair change a decision on the same observations?

On the 100 consecutive VALIDATION frames the pretrained Senseiver already reduces standardized five-field MSE by 26.16% against a training-set spatial mean with the measured temperatures inserted. Both temperature and CO MSE improve on 80 frames. On 40 of those 80 frames the high-burden decision is still wrong. A physically consequential failure survives a clear improvement in field reconstruction.

![All 100 development frames, showing reference, parent and post-trained Senseiver burden against a fixed alert threshold.](figures/senseiver_hot_burden_alerts.png)

*Figure 6. With the same sensors and threshold, Senseiver detects 23 of the 47 high-burden frames after repair, up from one. False positives increase from zero to one. Across the single high episode (8045–8091), the first correct alert moves from frame 8060 to 8056. The remaining misses are visible on the trace.* [PDF master](figures/senseiver_hot_burden_alerts.pdf) · [Per-episode decisions](evidence/alert_episode_summary.csv)

Why does this decision change? Write $H=\langle Y_{\mathrm{CO}}\rangle_w\langle I_h\rangle_w+\operatorname{Cov}_w(Y_{\mathrm{CO}},I_h)$. On these frames, the repaired mask recovers more of the hot area and the absolute error of the CO–hot-mask covariance falls 53.32%. The covariance term accounts for 56.1% of the mean forecast increase. Meanwhile pointwise CO MAE increases from 0.003361 to 0.003453. Both region extent and better placement of CO within it contribute to the improved monitor. [Decomposition on paired frames](evidence/native_application_factorization_pairs.csv)

## 8. Three monitors through the same passage of flow

![Nine time traces of reference, pretrained and repaired hot CO burden, hot backflow area and downstream forward-flow temperature for three backbones on all 100 consecutive frames.](figures/validation_physical_response_traces.png)

*Figure 7. Each panel follows frames 8000–8099. Reading across a response compares three different pretrained parents and their repairs. Senseiver recovers more of the hot CO excursion and hot upstream-flowing area. The outlet-temperature curves show the substantial error that remains even when both area-integrated monitors improve. Gaps preserve undefined forward flow.* [PDF master](figures/validation_physical_response_traces.pdf) · [Plotted records](evidence/validation_physical_response_traces.csv)

Coverage FFM's held-out hot CO point MAE falls 22.59%, but its block interval includes zero and hot backflow area MAE rises 6.32%. The DiffusionPDE parent already detects all 47 high-burden frames here. Repair gives no consistent improvement across the registered engineering readouts or the three supervised families. This identifies a concrete repair problem for stochastic backbones, including whether agreement with the reference and separation among generated members can improve together. The six pretrained endpoints establish breadth of comparison. Only the three paired parents support repair claims. [Both point and ensemble scores](evidence/engineering_response_effects.csv)

## 9. Which benefits recur across sampled splits?

![Paired changes in hot CO burden, hot backflow area and forward-flow temperature MAE with chronological block intervals on available TRAIN, VALIDATION and TEST panels.](figures/paired_physical_response_gains.png)

*Figure 8. The same readout is applied to each paired parent and repair. Senseiver hot backflow area MAE falls 57.16%, 43.89% and 44.12% on TRAIN, VALIDATION and TEST. Hot CO burden MAE falls 62.04%, 52.75% and 59.42%. Intervals resample ten chronological blocks within each panel. Blank comparisons have no matched prediction archive.* [PDF master](figures/paired_physical_response_gains.pdf) · [Plotted estimates and intervals](evidence/paired_physical_response_gains.csv)

The panels contain 800 training conditions drawn reproducibly from 8,000, 100 consecutive development conditions from 1,000, and 100 systematically spaced test conditions from 1,000. These are different portions of one trajectory. TEST had been inspected in prior work. Only Senseiver has a matched parent–repair comparison on this TEST roster.

![Each matched Senseiver TEST frame plotted against the reference before and after repair for hot backflow area and forward-flow temperature.](figures/test_physical_response_agreement.png)

*Figure 9. Backflow area MAE falls from 4.97 to 2.78 percentage points on 100 TEST frames. Forward-temperature MAE falls from 537 to 498 on 98 common valid frames. Its 7.28% reduction has a block interval from a 3.46% increase to an 18.14% reduction. The diagonal marks exact agreement.* [PDF master](figures/test_physical_response_agreement.pdf) · [Frame values](evidence/test_physical_response_agreement.csv)

## 10. Spatial recovery and the scope of the result

![Reference, pretrained and repaired Senseiver fields and joint hot-backflow masks on a TEST frame selected using reference area alone.](figures/test_hot_backflow_repair.png)

*Figure 10. Frame 9433 was chosen by proximity to median reference hot backflow area, breaking the tie by frame ID. Senseiver recovers 15.96% of the plane as hot backflow after repair, up from 13.14%, against 17.32% in the reference. Missed area falls from 5.79 to 4.47 percentage points, false area rises from 1.61 to 3.11, and IoU improves from 0.609 to 0.629 even as temperature and velocity RMSE increase.* [PDF master](figures/test_hot_backflow_repair.pdf) · [Native-frame measurements](evidence/test_hot_backflow_repair.csv)

Across the 100 TEST frames, mean backflow IoU improves from 0.454 to 0.484. The 44.12% reduction in area MAE has a block interval of 36.34%–50.56%. Hot CO burden MAE drops from 0.001507 to 0.000612. Turning the forecast into a binary alert yields four true positives instead of one among 23 high frames, and three false positives instead of zero. The total number of wrong decisions stays at 22. The broader checks also set limits. On this panel the temperature–velocity covariance MAE increases 9.05%, even as the thresholded hot backflow mask improves. The same fields can support several physically different calculations. [Complete secondary results and atlas](evidence/README.md)

**The conclusion for this flow.** Use hot CO burden and hot backflow area as the two demonstrated benefits of the Senseiver repair. They recur at matched checkpoints on all three panels, measure different physics and have visible spatial or decision-level consequences. Forward-flow temperature remains an open measure of transport accuracy. DiffusionPDE needs improved held-out Scale, Shape and independent physical responses. A continuation from the same parent under the original training objective would test how much gain is specific to SSS at equal cost.

**The test on another system.** Select an independently meaningful physical calculation, such as a flux across an instrumented section or a conservation residual when its terms are observable. Register its units, support and decision threshold before scoring. Apply it to every fixed pretrained endpoint and to the same conditions after repair. Compare matched relationship scores, fieldwise fidelity, cost and that reserved physical calculation. This design applies to an arbitrary number of fields. Evidence for transfer requires repeating it on other systems and trajectories. [Collaborator protocol](COLLABORATOR_PROTOCOL.md)
