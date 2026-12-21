# Can sparse measurements recover coupled flow events?

## 1. Lower field error can still miss a coupled flow event

In a backward-facing-step combustor, the channel widens abruptly and some gas flows back toward the step. In a laboratory study, probes found carbon monoxide (CO) above its equilibrium concentration in the recirculation zone. A monitor observing only temperature cannot directly tell how much CO occupies hot gas or how far hot gas extends into the backflow. These are distinct reasons to inspect a reconstructed state. [Experimental study of reacting step flow](https://ntrs.nasa.gov/citations/19800010831)

In this methane–air simulation, each model receives temperatures at 256 sites and reconstructs methane and CO mass fractions, temperature $T$, streamwise velocity $U_1$ and pressure $p$ at 40,300 sites on a plane. The complete simulated state supplies the reference for two monitoring decisions.

| Question | Quantity reconstructed from the fields | When to flag a frame for inspection |
| --- | --- | --- |
| How much CO occupies hot gas? | **Hot-zone CO burden** $H=\langle Y_{\mathrm{CO}} I_h\rangle_w$. Hot sites contribute their CO mass fraction and cool sites contribute zero. | $H>0.00483945$ in mass-fraction units. |
| How much of the plane contains hot gas moving upstream, and where is it? | **Hot backflow area** $A=\langle I_h I_r\rangle_w$. The joint mask gives the location and its integral gives the area fraction. | $A>19.4383\%$ of the plane. |

Each state supplies its own masks $I_h=1[T>2068.46]$ and $I_r=1[U_1<0]$. Brackets average over the plane using the area represented by each site. The temperature cut and the two high-event thresholds come from training references. Both event thresholds use the upper quartile of 800 systematically sampled TRAIN frames. The area-alert rule was fixed after the continuous area analysis and before comparing the new alert outcomes. These cuts identify unusually high states within this simulation. [Measurement protocol](evidence/engineering_response_protocol.md) · [Threshold and decision records](evidence/monitor_alert_counts.csv)

![Temperature and CO combine into hot-zone CO burden, and hot gas and signed velocity combine into a hot backflow mask on the same reference frame.](figures/joint_monitor_definitions.png)

*Figure 1. Read each row from the reference fields to the joint quantity. On frame 9030, hot CO contributes 0.004319 mass fraction to the plane average and hot backflow occupies 14.73% of the plane. Rearranging values among equal-area elements can change either physical answer while preserving each field’s distribution.* [PDF master](figures/joint_monitor_definitions.pdf)

### What an improvement in field MSE buys

Start with a training-only spatial mean for each field and insert the 256 observed temperatures. Against this baseline, the pretrained Senseiver reduces **all five field MSEs** on 100 consecutive VALIDATION frames. Their equal-field mean in training-standardized units falls from 0.623 to 0.460, a **26.16% reduction**. Its CO burden MAE falls from 0.003063 to 0.001872 and its backflow area MAE from 7.42 to 5.02 percentage points. Yet the model detects only **1 of 47** high CO frames and **4 of 44** extensive hot-backflow frames. Even among the 76 frames on which temperature and velocity MSE both improve, it makes the wrong backflow decision on 36. Average field skill and an actual inspection decision answer different questions. [Matched spatial baseline, physical quantities and field comparisons](evidence/spatial_prior_and_monitors.csv)

Why can these errors coexist? Under squared error, the optimal predictor from sparse observations is the conditional mean. Its irreducible risk is the expected conditional variance of the target given those observations. Finite training data also leave uncertain how frequently different states occur at similar inputs. Even if the errors attained by a fitted model are known exactly, they do not determine how its residuals line up. For two fields in common or standardized units, write $e_i=\hat X_i-X_i$ and $G_{ij}=\langle e_i e_j\rangle_w$. The MSE of their difference is $G_{ii}+G_{jj}-2G_{ij}$. When both individual MSEs equal $s^2$, aligned and opposed residuals give difference errors of zero and $4s^2$. For the two monitors the unresolved quantity is the placement of CO or negative velocity relative to the hot boundary. [Finite-error derivations and threshold bounds](../../01_Theory/LPC_THEORY.md#7-finite-error-results-for-relationship-queries)

![Eight signed CO residual maps from common and field-specific noise, smoothing, phase changes and displacement, at matched error in all five fields.](figures/matched_perturbation_gallery.png)

*Figure 2. Eight perturbations preserve all 256 observed temperatures and give every field the same equal-site MSE, 0.0004 after training standardization. CO relative L2 is 1.80% with equal site weights and 1.48%–1.71% with native-area weights. Noise fills the plane, phase shifts form bands, and smoothing and displacement leave errors along interfaces. Integrated hot CO changes by −2.81% to +1.02%.* [PDF master](figures/matched_perturbation_gallery.pdf) · [All perturbations and field budgets](evidence/matched_perturbation_gallery.csv)

### Six fixed models on the same flow

Do models with better field errors also give better physical decisions? The six pretrained checkpoints are ordered by **mean five-field MSE over 100 matched TEST frames**, with each squared field residual divided by its training variance before averaging over sites, frames and fields. Four deterministic models return one prediction. Coverage FFM (flow matching) and DiffusionPDE (diffusion) each contribute one archived draw per condition. This order is fixed across the main tables and spatial comparisons.

![The reference and six pretrained models in order of increasing cohort field MSE, with all five native fields shown on the same frame.](figures/pretrained_fields_by_pooled_mse.png)

*Figure 3. Frame 9030 was chosen by proximity to the median reference hot CO burden, with the smaller frame ID breaking the tie. The number under each model is its cohort MSE. Each panel reports native-area RMSE against the displayed reference in that field's units. A column shares one color scale across models.* [PDF master](figures/pretrained_fields_by_pooled_mse.pdf) · [All 30 field errors on the illustrated frame](evidence/pretrained_native_fields_frame.csv) · [Pooled errors by field](evidence/README.md#constituent-field-mse-at-the-six-fixed-endpoints)

| Fixed predictor | Field MSE | Burden MAE ×10³ | Area MAE (pp) | Mask IoU | High CO hits / 23 | High area hits / 29 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DiffusionPDE | 0.225 | 0.243 | 2.11 | 0.597 | 18 | 21 |
| GeoFNO | 0.255 | 0.466 | 2.23 | 0.557 | 4 | 16 |
| DeepONet | 0.272 | 1.777 | 4.89 | 0.427 | 0 | 1 |
| Senseiver | 0.330 | 0.513 | 2.69 | 0.512 | 6 | 15 |
| Coverage FFM | 0.333 | 0.407 | 2.80 | 0.530 | 8 | 13 |
| MIMONet | 0.356 | 1.925 | 4.57 | 0.411 | 0 | 1 |
| Training median | — | 0.623 | 3.24 | — | 0 | 0 |

MAE averages absolute scalar errors over frames. Area error is in percentage points (pp). Intersection over union (IoU) divides the correctly located hot backflow area by the area identified by either mask. DeepONet ranks third in field MSE. It misses every high CO frame and 28 of 29 high-area frames. Both of its MAEs exceed those of a predictor that always returns the TRAIN median. DiffusionPDE leads on both physical quantities. For its 18 and 21 detections it also produces 3 and 7 false alerts, respectively. [Scalar baselines](evidence/physical_response_baseline.csv) · [Hits, misses and false alerts for every model](evidence/monitor_alert_counts.csv)

### When both constituent fields are better

A stricter comparison uses only the fields needed for a given monitor. On the 100 TEST frames, DeepONet has lower temperature MSE than MIMONet (81,874 versus 119,730) and lower velocity MSE (637 versus 800). **Its hot backflow area MAE is 7.1% larger.** This is one of nine model pairs strictly ordered in both pooled field errors. Within individual frames the area ordering reverses in 356 of 894 eligible comparisons. For CO burden the corresponding counts are zero of eleven pooled pairs and 306 of 1,163 within-frame pairs. The averaging interval matters when selecting a model for individual events. [All pair comparisons](evidence/engineering_response_pretrained_pairs.csv) · [Eligible and reversed counts](evidence/engineering_response_pretrained_order_counts.csv)

![All six models' spatial contributions, scalar burdens and joint hot-backflow masks and areas, beside the reference on frame 9030 in the same cohort order.](figures/pretrained_joint_monitors.png)

*Figure 4. On frame 9030 MIMONet has lower CO and temperature RMSE than Senseiver, yet its CO burden error is 0.001399 versus 0.000674. Its backflow area appears accurate to 0.57 pp because missed area (6.19% of the plane) and false area (5.61%) nearly cancel. The colored masks expose that cancellation. The points compare each integrated prediction with the same reference.* [PDF master](figures/pretrained_joint_monitors.pdf) · [Frame measurements](evidence/pretrained_joint_monitors.csv) · [Separate localization example](evidence/README.md#where-lower-field-errors-miss-a-region)

## 2. Training on field relationships within a fidelity budget

For a system of $N$ fields, the Local–Pair–Collective (LPC) framework distinguishes co-located cross-field statistics, second-order relationships between sites, and higher-order dependence spanning sites. Three computable observations of the predicted and reference states give the trainer a preference among reconstructions at finite field error. **State** compares the distributions of field values and their joint projections. **Scale** compares signed patterns and their alignment at different spatial scales. **Shape** compares when connected regions and holes appear and disappear as field thresholds vary. For stochastic predictions each family score compares draws to the reference and accounts for differences between independent draws. For a deterministic prediction it is the distance to the reference. These measurements use each system's fields, geometry and training references. Both combustion monitors were held out of the objective.

![A measured joint State projection, signed temperature–velocity alignment by scale and connectivity across joint thresholds for reference, pretrained and repaired Senseiver on one condition.](figures/frozen_relationship_observations.png)

*Figure 5. Frame 8024 is nearest the median pretrained risk on VALIDATION, after dividing each field MSE by its pretrained panel mean. The first frozen five-field projection has its largest weights on temperature and velocity. The distance between its quantile functions falls from 0.188 to 0.161, and mean absolute error in signed temperature–velocity alignment across three scales falls from 0.194 to 0.161. As a common threshold sweeps across standardized temperature and velocity on a 32 × 128 raster, the peak count of regions below both cuts moves from 14 to 19 against 28 in the reference. The complete Shape score also uses the pairing of births and deaths.* [PDF master](figures/frozen_relationship_observations.pdf) · [Plotted observer measurements](evidence/frozen_relationship_observations.csv)

The trainer combines gradients from the three families using ConFIG and applies feedback from each field's own error relative to its pretrained parent. During TRAIN it targets at most 3% extra member MSE in each field. The evaluation allowance is a 5% increase in each field's pooled member RMSE, the square root taken after averaging squared errors across members and conditions. [Observer definitions](../../02_Computation/SSS_COMPUTATION.md) · [Parameter update](../../03_Posttraining/POSTTRAINING_STRATEGY.md)

### Which changes survive on held-out conditions?

The cross-field part of Shape measures the persistence of regions and holes defined jointly by several fields. Its error falls on **88 of 100** held-out frames for Coverage FFM and **96 of 100** for Senseiver. DiffusionPDE worsens on the same panel. This directly tests a trained multi-field relationship across backbones before examining either physical monitor.

![Reductions in held-out single-field and cross-field Shape scores with block intervals for Coverage FFM, Senseiver and DiffusionPDE.](figures/heldout_shape_components.png)

*Figure 6. Cross-field Shape error falls 9.69% for Coverage FFM (95% block interval 6.97%–12.05%) and 8.69% for Senseiver (7.25%–9.95%). For DiffusionPDE it rises 2.09% (1.25%–2.96%). Each comparison uses the same frozen observer within the model’s paired assessment.* [PDF master](figures/heldout_shape_components.pdf) · [Single-field, cross-field and complete Shape scores](evidence/validation_shape_components.csv)

| Panel | Backbone | State | Scale | Shape | Largest field RMSE increase |
| --- | --- | ---: | ---: | ---: | ---: |
| TRAIN | Coverage FFM | −25.40% | −10.39% | −29.74% | +2.04% |
| TRAIN | Senseiver | −32.06% | −44.17% | −12.46% | +1.83% |
| VALIDATION | Coverage FFM | −0.49% | +7.58% | −11.97% | +4.71% |
| VALIDATION | Senseiver | −0.60% | −11.10% | −6.05% | +4.81% |
| VALIDATION | DiffusionPDE | −4.19% | +1.72% | +2.84% | +0.39% |

All entries are percentage changes from the exact pretrained parent. Lower family scores indicate better agreement. **Senseiver improves held-out Scale and Shape by 11.10% and 6.05%. Coverage FFM improves held-out Shape by 11.97%.** Both models reduce all three family scores on TRAIN. For the five fields there are ten distinct pairs. Senseiver improves both signed amplitude and normalized alignment for all ten on TRAIN, and Coverage FFM improves 16 of the 20 measurements. DiffusionPDE improves State while Scale and Shape deteriorate. State's block intervals span zero for all three models. The fifteen held-out field RMSE point estimates meet the allowance, with FFM temperature reaching +6.02% at the upper block estimate. [Held-out family and field changes](evidence/repair_common_observer_and_field_summary.csv) · [TRAIN families](evidence/train_sss_families.csv) · [Field-pair measurements](evidence/train_sss_pair_queries.csv)

The paired repair uses the original inference protocol for each model, with one output for Senseiver, four draws for FFM and two for diffusion. It used 20.57 learning GPU-hours for the full 2,000-epoch Senseiver repair, 13.33 for the final 500 epochs of the 2,000-epoch FFM repair, and 11.25 for the 100-epoch diffusion repair on different devices. The paired Senseiver parent is the epoch-4930 checkpoint selected during pretraining. The six-model native comparison uses epoch 5000. [Checkpoint identities](evidence/engineering_response_roster.csv) · [Measured costs](../../03_Posttraining/POSTTRAINING_EVIDENCE.md)

## 3. Senseiver detects more high CO and hot backflow frames

Return to the 100 consecutive VALIDATION frames on which the pretrained Senseiver missed most high events. Apply the same two TRAIN thresholds before and after repair. A flag marks a frame for inspection. The traces preserve the order of the frames so the reader can see when the forecast first enters the high region and how much of each excursion it detects.

![True, pretrained and repaired Senseiver hot-zone CO burden, with the TRAIN cut and the high reference episode on the consecutive validation frames.](figures/senseiver_hot_burden_alerts.png)

*Figure 7. Correct detections rise from 1 to 23 of 47 high CO frames. In the single reference excursion (8045–8091), the first correct alert advances from frame 8060 to 8056. The open circle marks one new false alert.* [PDF master](figures/senseiver_hot_burden_alerts.pdf)

![True, pretrained and repaired Senseiver hot backflow area across the same 100 frames, with the fixed extensive-backflow cutoff.](figures/senseiver_hot_backflow_alerts.png)

*Figure 8. The reference exceeds the high-area cut on 44 frames (8050–8093). The pretrained reconstruction detects four. Repair detects 17 and produces zero false area alerts. Each forecast uses its own hot mask on the same 100 conditions. The paired gain in correct decisions is 13 percentage points (95% block interval 2–27), compared with 21 points (4–40) for CO.* [PDF master](figures/senseiver_hot_backflow_alerts.pdf) · [Both decisions on every evaluated panel](evidence/monitor_alert_counts.csv)

The improvement in CO burden has a measurable spatial component. Exactly, $H=\langle Y_{\mathrm{CO}}\rangle_w\langle I_h\rangle_w+\operatorname{Cov}_w(Y_{\mathrm{CO}},I_h)$. On VALIDATION the absolute error of the covariance term falls **53.32%** and that term accounts for 56.1% of the increase in predicted mean burden. Meanwhile sitewise CO MAE rises from 0.003361 to 0.003453. The repaired model places CO inside the hot region more accurately. [Paired burden decomposition](evidence/native_application_factorization_pairs.csv)

### How often do both physical answers improve on the same frame?

![Pretrained and repaired mean absolute errors in physical units for hot CO burden and hot backflow area across available models and sampled splits.](figures/paired_monitor_absolute_errors.png)

*Figure 9. Compare the pretrained and repaired errors in each row. For Senseiver the hot CO burden MAE falls 62.04%, 52.75% and 59.42% on TRAIN, VALIDATION and TEST. Backflow area MAE falls 57.16%, 43.89% and 44.12%. On TEST that corresponds to a fall from 4.97 to 2.78 percentage points of the plane. The 95% block intervals for the TEST reductions are 54.99%–64.36% for burden and 36.34%–50.56% for area.* [PDF master](figures/paired_monitor_absolute_errors.pdf) · [Absolute effects and paired intervals](evidence/engineering_response_effects.csv)

Averages could improve on different sets of frames. Pairing both outcomes on each condition shows that **both errors fall on 777/800 TRAIN frames, 91/100 VALIDATION frames and 87/100 TEST frames** for Senseiver. On 46 TEST frames, its CO, temperature and velocity MSEs all increase. **On 40 of those 46 frames, both physical answers nevertheless improve.** Each monitor was computed from the reconstructed fields before its absolute error was scored. [Per-frame changes in both monitors and all three field errors](evidence/joint_monitor_frame_changes.csv) · [Joint counts by backbone and split](evidence/joint_monitor_outcomes.csv)

Coverage FFM's held-out CO burden MAE falls 22.59%, with a paired interval spanning zero, and its hot backflow area MAE rises 6.32%. DiffusionPDE's unmodified parent already detects all 47 high CO frames on VALIDATION. Its paired results show no consistent independent benefit. Both monitors use the same hot region. Their joint count measures how often the same reconstructed state becomes more useful for both tasks. [Generative-backbone traces and complete results](evidence/README.md#monitoring-traces-for-the-generative-backbones)

### Where the repaired hot region goes

![Reference, pretrained and repaired Senseiver temperature, streamwise velocity and classified hot backflow on a TEST frame selected using reference area.](figures/test_hot_backflow_repair.png)

*Figure 10. On frame 9433, nearest the median reference hot backflow area, repair moves predicted area from 13.14% to 15.96% against 17.32% in the reference. Missed area falls from 5.79 to 4.47 pp, while false area rises from 1.61 to 3.11 pp. IoU rises from 0.609 to 0.629 even as the two field RMSEs increase. The binary RMSE is the square root of the total misclassified area fraction.* [PDF master](figures/test_hot_backflow_repair.pdf) · [Native measurements](evidence/test_hot_backflow_repair.csv)

Across TEST, mean mask IoU rises from 0.454 to 0.484. Missed area falls from 7.78% to 6.40% of the plane and false area rises from 2.97% to 4.61%. The area alert detects 14 of 29 high frames after repair, up from 3, with five added false positives. The CO alert increases its detections from 1 to 4 of 23, with three added false positives and 22 wrong decisions at either endpoint. A more accurate physical magnitude can therefore change false alarms and missed events differently. [TEST overlap by frame](evidence/engineering_response_test_overlap.csv) · [All threshold counts](evidence/monitor_alert_counts.csv)

**What transfers to another system.** Fix the observations and a pretrained backbone. Choose an application quantity whose value depends on how fields coincide, such as species flux across a section with known density and normal velocity, or a conservation residual when its terms can be measured. Reserve it from training and fix its units, support and decision rule. Then compare the matched SSS scores, field costs and reserved physical answers at both endpoints. The repository’s Brusselator case offers a concrete example. A collaborator could reserve the coupled reaction term $u^2v$ or evaluate the periodic reaction–diffusion residual with its recorded finite-difference time context. Here the demonstrated gains are Senseiver’s estimates of CO in hot gas and of the extent of hot backflow. The 800 TRAIN, 100 VALIDATION and 100 previously inspected TEST frames belong to one simulation trajectory. Repeating this comparison on another physical system tests the general method's reach. [Brusselator measurement code](../../../../cases/brusselator/physics.py) · [Collaborator protocol](COLLABORATOR_PROTOCOL.md) · [Additional transport and covariance results](evidence/README.md)
