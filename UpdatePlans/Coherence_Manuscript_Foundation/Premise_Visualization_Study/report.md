# Can a sparse field reconstructor answer the monitoring question?

**V6 · A field-by-field and relationship-by-relationship study of turbulent methane–air combustion**

A temperature sensor cannot tell an operator how much carbon monoxide occupies hot gas, or how much lies in fluid moving upstream. A reconstructor must supply the missing fields and put them together at the right sites. On 100 shared test frames, DeepONet estimates both CO and velocity with lower mean squared error (MSE) than GeoFNO, yet its error in negative-component CO carriage is 2.14 times as large. We use that reversal to ask what field errors leave unresolved. We then measure which independent physical calculations improve when a fixed pretrained model receives additional supervision on field relationships. [Sampled populations](README.md)

<a id="1-the-application-determines-the-test"></a>

## 1. Which part of a physical prediction is easy to overlook?

In an $N$-field system, a pressure map, a temperature map and a species map can each be checked against its reference. The downstream calculation often acts on *the same parcel of fluid* in two or more maps. A velocity error in CO-poor fluid has little effect on CO carriage. The same error in a CO-rich return flow can change the estimate substantially. Squaring and averaging each field residual discards precisely this distinction. A flag based on a threshold can also switch when a small error moves CO-rich sites across the hot-region boundary.

**What limited observations leave uncertain.** Write $Y$ for the measured values, channels and sensor mask, $Z$ for the complete physical state and $m(Y)=\mathbb E[Z\mid Y]$. For a square-integrable state in a fixed field metric,
$$\mathbb E\|f(Y)-Z\|^2=\mathbb E\|Z-m(Y)\|^2+\mathbb E\|f(Y)-m(Y)\|^2.$$
The first term measures ambiguity among states consistent with the sensors. It is positive when those states still vary and can vanish on an identifiable class. The second measures the approximation and estimation error of the predictor. With finite training trajectories it depends on which regimes are represented, the model class and the fitting procedure. Dataset diversity alone cannot set a universal numerical ceiling. An autoencoder sees a different input, so its measured error would require a matching information and model-class argument to bound sparse reconstruction. [Sparse sensor reconstruction](https://arxiv.org/abs/1701.07569)

**What finite field error leaves uncertain.** Let $e_j$ be the residual of standardized field $j$ and $G_{jk}=\langle e_j,e_k\rangle_w$ its native-area residual Gram matrix. The squared error of a linear combination with coefficients $c$ is $c^\top Gc$. Field MSEs give the diagonal and can bound this quantity. They leave the cross terms undetermined. For a product, even the two optimal field means can miss $\mathbb E[Z_a Z_b\mid Y]-m_a(Y)m_b(Y)=\operatorname{Cov}(Z_a,Z_b\mid Y)$. Accurate fields therefore carry information about a physical query while finite errors can leave its ranking open. A controlled construction tests that logical possibility. Trained endpoints test whether it matters in practice. A paired intervention tests whether it can be improved. [Theory and finite-error bounds](../01_Theory/LPC_THEORY.md#7-finite-error-results-for-relationship-queries)

| Comparison | What it tells the reader |
| --- | --- |
| Hold both field errors fixed on reference data. | Can joint occupation change when every field-error check is identical? |
| Compare six fixed pretrained endpoints with identical sensors. | Would selecting the model with lower constituent MSE select the better physical calculation? |
| Compare each backbone with its own post-trained descendant. | How much does an independent monitor improve, what happens to the other queries, and what does it cost in field accuracy? |

## 2. What changes when both field error budgets are identical?

Take the recorded methane and CO fields on frame 9575. Shift both by eight grid columns. Then keep the methane shift and reverse the CO shift. A cyclic shift permutes each field's values, and its squared distance from the original is the same for forward and backward shifts under equal-node averaging. The two variants share the reference temperature field and all 256 measured temperatures. This V4 construction contains no model prediction.

![Reference, common and opposed shifts of methane and CO on frame 9575, with field error and joint-occupation comparisons.](figures/v4_matched_field_error_control.png)

*Figure 1. A common eight-column shift preserves the pairing of methane and CO at every sampled site. Reversing the CO shift preserves both individual value distributions and both field errors, while moving probability between joint bins. All 40,300 nodes have equal weight for this construction. The cyclic seam is part of the intervention.* [PDF master](figures/v4_matched_field_error_control.pdf) · [Numerical evidence](evidence/v4_matched_field_error_control.csv)

The two perturbed states have the same TRAIN-standardized methane and CO MSEs, 0.14231 and 0.52355. The same-site Pearson correlation is −0.6622 in the reference and the common shift. With opposed shifts it is −0.4959. The total variation distance of the joint occupation on the fixed ten-by-ten rank grid rises from zero to 0.1100. The construction isolates *which values occur together*. The common shift can still put the entire pattern in the wrong location. Its large CO error and index-space displacement make it an existence example. The actual endpoint comparisons below use physical area weights on the original geometry.

V4 also tests two other ways in which single-field checks lose information. Giving two periodic fields the same or opposite Fourier phase shifts preserves each power spectrum and individual MSE, but can change their relative phase. In the synthetic ribbon example, each field has one connected component and zero holes at level 0.50 under either displacement. The intersection splits into five components under opposed shifts and remains one under a common shift. At level 0.35 both intersections remain connected. These controls motivate State, Scale and Shape measurements of joint occupation, spatial alignment and joint excursions. Each measurement answers a different question about a pair or group of fields. [Control definitions and provenance](evidence/atlas_sources.md)

<a id="2-what-the-five-fields-actually-allow-us-to-measure"></a>

## 3. Which physical calculations can these five fields support?

The data card identifies a simulated methane–air backward-facing step and five fields on a 40,300-site rectilinear array. CH4 and CO are species mass fractions. T, one velocity component $U_1$, and pressure complete the endpoint. V6 uses the PhyCoFlow chronological split. Checkpoints reconstruct all five fields from the saved T256 observations. Positive native areas are normalized to sum to one. A verified coordinate permutation maps stored HDF5 order to bank order for TRAIN calibration. [Dataset description](https://github.com/cosmos2w/DMF-Gen/blob/2ce2403b2971609737b0ae586d1bc609b47b9e90/dataset/README.md#in-house-turbulent-combustion) · [Screening and identity notes](evidence/README.md)

| Fixed readout | Physical meaning and scoring contract |
| --- | --- |
| **Hot-zone CO burden**, $H=\sum_i w_iY_{\mathrm{CO},i}\,1[T_i>\tau]$ | The average mass-fraction signal contributed by hot sites across the recorded area. Each forecast supplies its own hot mask. $\tau=2068.45996$ in decoded temperature units is the existing TRAIN temperature upper quartile. The contribution increases with CO above and below any putative CO threshold. |
| **Negative-component CO carriage**, $K=\sum_i w_iY_{\mathrm{CO},i}\max(-U_{1i},0)$ | CO weighted by the magnitude of the negative recorded velocity component. It measures directional carriage in the recorded plane. Its units are mass fraction times decoded velocity. The data card describes $U_1$ as streamwise. A verified boundary normal, density and outflow surface would be necessary to translate this signal into an outlet mass rate. |
| **Partial stoichiometric oxygen-demand map**, $D_i=aY_{\mathrm{CH4},i}+bY_{\mathrm{CO},i}$ | Complete oxidation requires two moles of oxygen per mole of methane and half a mole per mole of CO. With nominal molar masses $31.998$, $16.043$, $28.010$, $a=3.9890$ and $b=0.5712$ approximately. $D_i$ has units kg O2 per kg of local mixture. Its native-area member RMSE assesses a physical map and allows an exact residual-Gram decomposition. The two recorded species account for only part of the chemical system. |

All primary scalars were fixed before inspecting their V6 values. The registration log retains the original signed carriage, superseded before scoring by negative-component carriage for the separated-flow geometry. The original signed readout remains supplementary. The chemistry-based map was registered separately before its computation, following verification of the species names. Numerical scoring uses the exact coefficients in the protocol and the decoded outputs, including any overshoot. Both scalar readouts integrate a function of co-located values against the snapshot's joint occupation. A common area-preserving permutation of the sites leaves them unchanged. They are physically specified, untrained tests closest to State. Their results alone cannot identify the incremental value of Scale or Shape. The demand map compares corresponding physical sites. The existing R12 three-field binary event measures area; it does not measure CO burden, directional carriage or oxygen demand.

**Monitoring action.** Flag each condition whose mean forecast readout exceeds the TRAIN upper quartile for that scalar. The two cuts, calibrated on 800 equally spaced TRAIN truth frames (0, 10, …, 7990), are 0.00483945 for $H$ and 0.20967028 for $K$. They produce 47 and 48 high conditions on this panel. These are reference-relative flags for a follow-up inspection. Operational action thresholds or penalties for false alarms require a user of the physical system. For stochastic forecasts also score the scalar distribution by mean absolute distance to truth minus half the expected distance between distinct independent members. For a deterministic forecast it reduces to absolute error. [Fixed query protocol](evidence/application_query_protocol.md) · [Chemistry contract](evidence/oxygen_demand_protocol.md)

**Where to stop the physical interpretation.** A species balance involves density, the velocity vector, diffusive fluxes and chemical sources. True emission rates, reaction rates, heat release and a closed PDE residual cannot be validated from these five output fields. An alternative HDF5 layout contains another velocity component but is a different output contract. The historical literature and the HDF5 metadata also differ on the time increment. V6 uses spatial readouts and ordered frame identities without a time derivative. [Example of species-balance terms](https://cantera.org/stable/reference/onedim/governing-equations.html)

## 4. How do six pretrained architectures reconstruct the same state?

Each model receives the same archived 256 temperature observations on each of 100 systematically spaced TEST frames (9000–9999). Four are direct regressors: branch/trunk DeepONet, multiplicative-branch MIMONet, latent-attention Senseiver and the rasterized Fourier operator used here as GeoFNO. Coverage FFM samples a conditional flow with four Euler updates. DiffusionPDE uses conditional EDM with a Heun solver. The two generative panels contain one archived draw per frame. The samplers apply their native temperature clamps, and the regressors use their native direct outputs. The results characterize these trained checkpoints, observation rules and samplers together. [Native solvers, checkpoints and prediction archives](evidence/pretrained_roster.csv)

The table gives native-area MSE, averaged over the shared TEST frames. Each field is expressed in squared TRAIN-standardized units. The final column gives equal weight to the five fields.

| Fixed endpoint | CH4 | CO | T | Velocity | Pressure | Mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DiffusionPDE | 0.064 | 0.294 | 0.069 | 0.449 | 0.248 | 0.225 |
| GeoFNO | 0.101 | 0.417 | 0.107 | 0.465 | 0.186 | 0.255 |
| DeepONet | 0.123 | 0.393 | 0.136 | 0.460 | 0.247 | 0.272 |
| Senseiver | 0.125 | 0.461 | 0.134 | 0.562 | 0.369 | 0.330 |
| Coverage FFM | 0.104 | 0.427 | 0.105 | 0.607 | 0.421 | 0.333 |
| MIMONet | 0.175 | 0.465 | 0.199 | 0.577 | 0.363 | 0.356 |

Mean MSE ranges from 0.225 to 0.356. DiffusionPDE leads on four individual fields, while GeoFNO has the lowest pressure MSE. DeepONet places third on mean MSE, but it beats second-place GeoFNO on CO and velocity, the two fields that enter CO carriage. Absolute decoded MSEs and frame identities accompany the table. [Native and standardized field MSEs](evidence/pretrained_model_results.csv)

**Which FFM is being compared?** Every current six-model panel uses the retrained coverage EMA at epoch 5000. Its weights also start the paired FFM post-training study, which samples four members per condition. V4 used an earlier cached-KV EMA at the same epoch. On the matched panel the retrained endpoint reduced mean field MSE by 7.69% and hot-burden MAE by 9.97% relative to that historical endpoint, while pressure–velocity covariance MAE rose 3.63%. The six-model Senseiver is the epoch-5000 checkpoint. Its separately evaluated repair parent was selected at epoch 4930. [Identities and historical comparison](evidence/atlas_sources.md)

### Five native fields on the same reference-selected frame

The next two figures use one row for the reference and one for every endpoint. Choose the frame closest to the median reference hot CO burden over the 100 test conditions, resolving the tie by smaller frame ID. Read down a column to compare a single field before combining fields into a physical measurement.

![Reference and all six pretrained maps of methane, CO and temperature on the same TEST frame.](figures/pretrained_native_fields_species_temperature.png)

*Figure 2. Methane, CO and temperature at frame 9030. Columns share a physical color scale down all seven rows. Each forecast is scored against the displayed reference with native-area RMSE over all 40,300 sites. Mass fractions use the printed multiplier. Temperature retains its decoded dataset units.* [PDF master](figures/pretrained_native_fields_species_temperature.pdf) · [Numerical evidence](evidence/pretrained_native_fields_frame.csv)

On this frame the EDM realization has the smallest RMSE for methane (0.00784), CO (0.00607) and temperature (229.93 decoded units). The area over which these concentrations coincide with hot fluid determines their contribution to the monitor.

![Reference and all six pretrained velocity and pressure maps on frame 9030.](figures/pretrained_native_fields_velocity_pressure.png)

*Figure 3. The velocity and pressure panels complete the five-field comparison on the same cells and sensor condition. Color bars and forecast RMSEs use the indicated decoded dataset units and scale factors.* [PDF master](figures/pretrained_native_fields_velocity_pressure.pdf) · [Numerical evidence](evidence/pretrained_native_fields_frame.csv)

GeoFNO gives the smallest velocity RMSE (19.26 decoded units), and DeepONet gives the smallest pressure RMSE (2,134.83 decoded units). Different endpoints lead on different physical fields even on this single sensor condition.

### Hot-zone CO from each of the six reconstructions

![Reference hot-zone CO loading alongside all six native pretrained predictions on one truth-selected TEST frame.](figures/pretrained_hot_co_atlas.png)

*Figure 4. The frame is selected by proximity to the median reference burden across the 100 TEST frames. The two central frames tie, so the lower frame ID, 9030, is displayed. Every forecast supplies its own hot mask and CO field on a common mass-fraction scale. The map RMSE beside each reconstruction measures spatial error. The burden integrates that map into one number.* [PDF master](figures/pretrained_hot_co_atlas.pdf) · [Numerical evidence](evidence/pretrained_hot_co_atlas.csv)

Reference hot area is 24.20% and reference burden is 0.004319. The table uses decoded temperature units and mass fractions.

| Frame 9030 | CO RMSE ×10³ | T RMSE | Hot area | Burden ×10³ | Abs. error ×10³ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Coverage FFM | 6.820 | 315.32 | 23.79% | 4.519 | 0.2003 |
| DeepONet | 6.418 | 329.68 | 14.07% | 2.418 | 1.9006 |
| DiffusionPDE | 6.073 | 229.93 | 23.60% | 4.325 | 0.0061 |
| GeoFNO | 6.352 | 275.65 | 22.21% | 3.957 | 0.3620 |
| MIMONet | 6.585 | 330.57 | 16.35% | 2.920 | 1.3994 |
| Senseiver | 7.207 | 333.48 | 19.40% | 3.645 | 0.6742 |

On the displayed frame MIMONet has lower CO and temperature RMSEs than Senseiver (0.00659 versus 0.00721 mass fraction and 330.6 versus 333.5 decoded temperature units). Yet its hot-burden error is 0.001399 versus 0.000674, about twice as large. The truth-based selection makes the picture interpretable. The full-panel comparison below determines how often this happens.

<a id="8-what-six-native-pretrained-models-reveal-about-physical-readouts"></a>

## 5. Do architecture rankings carry over to physical quantities?

The field errors can be ranked before looking at any application. Ask next how much error each endpoint makes when its five predicted fields are used together. The first three queries below were defined by combustion monitoring and stoichiometry. Three additional queries measure the location of hot methane, pressure–velocity covariance and three-field hot CO carriage. Each column keeps its own physical scale. The same six models appear in every column.

For normalized area weights $w_i$, a hot mask $B_i$, negative velocity magnitude $u_i^-$ and unit streamwise coordinate $x_i^*=(x_i-x_{\min})/(x_{\max}-x_{\min})$, the three additional quantities are:

- Hot CO carriage $J=\sum_i w_iY_{\mathrm{CO},i}u_i^-B_i$ measures a CO mass fraction times decoded velocity in hot fluid.
- Pressure–velocity covariance $W=\sum_i w_i(p_i-\bar p)(U_{1i}-\bar U_1)$ measures the nonuniform part of their product and is insensitive to a constant pressure offset.
- Hot methane moment $F=\sum_i w_i x_i^*Y_{\mathrm{CH4},i}B_i$ weights the hot methane mass fraction farther along the duct more heavily.


![Errors and within-column ranks for six pretrained models on six untrained physical readouts and five-field MSE.](figures/six_pretrained_readouts.png)

*Figure 5. Each row uses the same frames, sensor entries and area weights. The native MSE averages the five TRAIN-standardized field MSEs. Readout errors use their native units. Hot methane is the downstream-coordinate-weighted hot-zone methane moment; pressure–velocity is the within-frame covariance; hot reverse CO integrates the negative recorded velocity component, CO and the hot mask. Lower is favorable in every column.* [PDF master](figures/six_pretrained_readouts.pdf) · [Fidelity, readout scores and alerts](evidence/pretrained_model_results.csv) · [Expanded readouts](evidence/pretrained_extended_measures_summary.csv)

DiffusionPDE has the smallest aggregate MSE and the smallest errors in hot CO, CO carriage and oxygen demand. The rankings also change in physically consequential ways. Coverage FFM goes from fifth in aggregate MSE to second for hot CO. DeepONet goes from third in MSE to fifth in hot CO, yet has the lowest pressure–velocity covariance MAE. Its hot CO MAE is 0.001777, more than four times the coverage FFM value of 0.000407. DeepONet has the smaller CO MSE and coverage FFM the smaller temperature MSE, so this particular hot-burden pair has no strict ordering on both fields.

### What does the cohort average hide?

![Condition-level errors for all six models and six physical readouts on the same 100 TEST frames.](figures/v6_native_readout_error_distributions.png)

*Figure 6. All 100 frame errors contribute to each model and readout. The five scalar summaries are mean absolute errors. For oxygen demand, individual points are native-area map RMSEs and the pooled marker is the square root of mean frame MSE. Dots show individual conditions, bars span their interquartile range, and diamonds mark the pooled value. Models follow five-field MSE order. The horizontal axis for the weak hot methane signal uses a square-root scale.* [PDF master](figures/v6_native_readout_error_distributions.pdf) · [Numerical evidence](evidence/pretrained_condition_metrics.csv)

### Decisions at the fixed TRAIN thresholds

The identical hot-burden cut yields 23 reference-high frames and 77 other frames on TEST. The carriage cut yields 26 high and 74 other frames. DeepONet and MIMONet produce no positive flag on either task. Coverage FFM matches eight high frames on each task, with zero false positives for hot burden and seven for carriage. The discontinuous TEST sample supports a count of flagged frames. Episode duration and onset require a contiguous observation window. [All four confusion counts for every endpoint](evidence/pretrained_model_results.csv)

| Endpoint | Hot CO hits / 23 | False flags / 77 | Carriage hits / 26 | False flags / 74 |
| --- | ---: | ---: | ---: | ---: |
| Coverage FFM | 8 | 0 | 8 | 7 |
| DeepONet | 0 | 0 | 0 | 0 |
| DiffusionPDE | 18 | 3 | 6 | 2 |
| GeoFNO | 4 | 0 | 7 | 0 |
| MIMONet | 0 | 0 | 0 | 0 |
| Senseiver | 6 | 0 | 5 | 7 |

<a id="9-do-the-constituent-field-mses-rank-the-physical-readout-correctly"></a>

## 6. Can smaller errors in both fields give a worse CO carriage estimate?

All six models use the same signed velocity convention and native area measure. The CO column reports squared mass fraction multiplied by $10^5$. Velocity MSE is in squared decoded velocity. The two carriage columns are in mass fraction times decoded velocity. Signed bias is forecast minus reference, averaged across frames. A small bias can coexist with sizable errors of opposite sign on different frames.

| Endpoint | CO MSE $\times10^5$ | Velocity MSE | Carriage MAE | Signed bias |
| --- | ---: | ---: | ---: | ---: |
| Coverage FFM | 3.834 | 840.71 | 0.03358 | -0.00429 |
| DeepONet | 3.532 | 636.79 | 0.05223 | -0.05131 |
| DiffusionPDE | 2.643 | 622.76 | 0.02353 | -0.00999 |
| GeoFNO | 3.745 | 644.28 | 0.02438 | -0.01245 |
| MIMONet | 4.174 | 799.65 | 0.06495 | -0.06436 |
| Senseiver | 4.138 | 779.19 | 0.02822 | -0.00965 |

![Time-mean negative-component CO carriage on the native area for all six endpoints, compared with reference.](figures/pretrained_all_model_carriage.png)

*Figure 7. Every endpoint uses the same TEST100 conditions. Form local CO times negative velocity magnitude within each frame, then average the local contributions in time. The signed spatial error and the domain-integrated error summarize different effects. Each forecast panel gives its error on the displayed native-area map.* [PDF master](figures/pretrained_all_model_carriage.pdf) · [Numerical evidence](evidence/pretrained_all_model_carriage.csv)

### Reading a strict reversal on the native geometry

**A counterexample using two deterministic endpoints.** CO carriage weights local CO by the magnitude of the negative recorded velocity component. On the identical TEST panel, DeepONet has lower MSE in both required fields than GeoFNO. Choosing between them solely by these two MSEs would select the model with **2.14 times the carriage MAE**.

![Native spatial CO, velocity and CO-carriage comparisons for DeepONet and GeoFNO on the shared TEST frames.](figures/v4_native_co_carriage.png)

*Figure 8. CO carriage is formed from CO and negative velocity at the same site within each frame. Each map averages all 100 TEST frames. The white contour encloses half the mean reference carriage in 13.35% of the native area. Relative L2 badges score the displayed time means. The table scores field MSE and domain carriage MAE before averaging across frames.* [PDF master](figures/v4_native_co_carriage.pdf) · [Numerical evidence](evidence/v4_native_co_carriage.csv)

**What the field errors omit.** Write $C=Y_{\mathrm{CO}}$, $v^-=\max(-U_1,0)$ and use angle brackets for a native-area mean. The signed carriage error on one frame is exactly $\langle(\widehat C-C)v^-\rangle+\langle C(\widehat v^- -v^-)\rangle+\langle(\widehat C-C)(\widehat v^- -v^-)\rangle$. Thus a velocity residual has a different consequence depending on where CO is present and whether the velocity crosses zero. In the second term, substituting predicted velocity while keeping reference CO gives a mean signed contribution of −0.05061 for DeepONet and −0.02625 for GeoFNO. This directly locates a larger error in CO-weighted negative velocity for the endpoint with smaller full-field velocity MSE. Signed contributions sum before taking the absolute value on each frame. [All six error decompositions](evidence/endpoint_carriage_error_terms.csv)

## 7. How often does the field ordering reverse?

Freeze one native endpoint per model. For a physical readout, list only the fields used in its definition. On each of the 100 shared TEST frames compute the native-area MSE of each such field and the error in the readout. To choose a model for use across the panel, average each error across the 100 frames first, giving **one row per model per readout**. For the oxygen-demand map take the root of the pooled squared map error. For the five scalar readouts use mean absolute error. Of the 15 unordered pairs of six endpoints, a pair is eligible when the same model has strictly lower MSE in every constituent field. A reversal occurs when that model has strictly higher readout error. A tradeoff between two fields leaves the pair incomparable by this rule. [Each endpoint and its constituent field errors](evidence/endpoint_query_comparison.csv) · [Each of the 15 model pairs on all six readouts, with both errors and their ordering](evidence/endpoint_all_pooled_pairs.csv)

![Native endpoint field MSEs and negative-component CO carriage error, with strict ordering reversals across six physical quantities.](figures/endpoint_field_mse_vs_readout.png)

*Figure 9. The coordinates of each endpoint are its two field MSEs pooled over the 100 frames. Each label gives its carriage MAE. The right panel counts reversals among strictly comparable endpoint pairs, after pooling or within individual frames. Each readout uses the fields in its own formula.* [PDF master](figures/endpoint_field_mse_vs_readout.pdf) · [Eligibility, ties and reversals at both levels](evidence/endpoint_order_summary.csv)

**Choosing a model and judging an individual state.** Hot CO burden has zero reversals among 11 strictly comparable *pooled* endpoint pairs. Repeating the test *within each frame* gives 306 reversals among 1,163 comparable model-pair–frame cases, spread across 94 of 100 frames. CO carriage gives 3/13 pooled and 393/975 within frames. All three pooled reversals involve DeepONet, against Coverage FFM, GeoFNO and Senseiver. The deterministic GeoFNO contrast above is one of those three. The chemistry-based oxygen-demand map gives 0/13 and 14/1,193, respectively. On this panel field MSE is often informative, especially for the stoichiometric map. What the endpoint experiment rules out is a general implication that lower constituent MSEs ensure a more accurate physical readout. The separate source-to-descendant comparison tests whether post-training improves that readout.

![Whole-panel reversals for three physical tasks and pairwise historical conditional-mean and rank-copula controls.](figures/field_dominance_reversals.png)

*Figure 10. Left: any opposite readout ranking among same-frame pairs with strict two-field native MSE dominance. Right: V5.1's independently defined equal-node relative L2 match and materiality cutoffs. The fractions in the two panels describe different comparisons and thresholds. Each condition contributes several comparisons.* [PDF master](figures/field_dominance_reversals.pdf) · [Native counts](evidence/pretrained_query_reversals.csv) · [Historical field-pair counts](evidence/v51_fieldpair_controls.csv)

Across ten consecutive blocks of ten sampled frames, the hot CO, CO carriage and oxygen-demand reversal fractions range from 17.4–40.0%, 26.0–51.0% and 0–2.5%. The counts concern overlapping, serially dependent comparisons. The demand result is an informative limiting case: the linear stoichiometric query usually follows the field ordering on this trajectory. All ten spatial covariance readouts also show reversals, ranging from 22.7% (CH4–T) to 41.5% (T–pressure) of two-field-dominant comparisons. A covariance is computed across sites of one realized state after native-area centering. [Block counts](evidence/pretrained_block_counts.csv) · [Per-model-pair counts](evidence/pretrained_pair_counts.csv)

**How much could be inherited from individual fields?** V5.1 measured a conditional-mean gap on commonly supported bins. A second control compared bivariate histograms by total variation after ranking each field using its own marginal distribution. In 4,289 strict two-field rankings with both equal-node relative L2 errors within 20% across endpoints, there were 634 material conditional-mean reversals on 95 frames and 94 material rank-copula reversals on 55 frames. The cutoffs were 0.05 reference standard deviations in the target field and 0.10 total variation, respectively. CO–T supplied 68 of the 94 rank-copula reversals. A second inherited control demonstrates the opposite possibility: at frame 9544, coverage FFM's low-CH4/hot-T intersection has IoU 0.821843, exactly the hot-T unary IoU. In both fixed region examples with a central material reversal, the gap drops below the 0.10 threshold at one of the three perturbations. The single-frame signed CO–T spectrum also depends on its window. Over three commonly supported bands the coverage FFM/DeepONet errors are 0.0752/0.0925 (Hann) and 0.0532/0.1080 (rectangular). These windowed quantities are separate from the complete SSS Scale score. These controls explain why an application needs its own readout, an explicit aggregation measure and unary or dependence checks relevant to that readout. [Gate sensitivity](evidence/v51_gate_sensitivity.csv) · [Region controls](evidence/v51_fixed_regions.csv) · [Unary equality](evidence/v51_unary_control.csv) · [Window sensitivity](evidence/v51_signed_spectrum.csv)

<a id="3-does-better-field-prediction-solve-the-monitoring-problem"></a>

## 8. What is the consequence for a physical decision?

Consider a monitor that flags high hot-zone CO burden for inspection. The six-model comparison established a ranking failure across models. Here the same physical decision follows one deterministic model from a sensor-informed baseline through repair on a contiguous VALIDATION segment, where excursion onset and coverage can be measured.

The primary observation-light reference is a geometry-preserving per-site temporal mean from the TRAIN800 calibration frames, with the same observed temperatures overwritten at each validation frame. Compare this reference with the mature MSE-trained Senseiver and its SSS descendant. All three use the same 100 conditions (8000–8099), decoder, ordered grid and sensor values. The normalization in the aggregate field metric gives each of the five TRAIN-standardized fields equal weight.

| VALIDATION100 | Spatial mean with sensor clamp | Mature native Senseiver | SSS Senseiver, epoch 2000 |
| --- | ---: | ---: | ---: |
| Hot-burden mean absolute error | 0.003063 | 0.001872 | 0.000885 |
| Correct detections / 47 high conditions | 0 | 1 | 23 |
| False alarms / 53 other conditions | 0 | 0 | 1 |
| Carriage mean absolute error | 0.09499 | 0.02482 | 0.02616 |

From the spatial reference to the mature model, pooled native-area MSE falls in every field: CH4 **42.56%**, CO **7.59%**, T **57.73%**, $U_1$ **11.54%** and pressure **35.72%**. Equal-field standardized MSE falls from 0.62346 to 0.46035 (−26.16%, paired absolute change −0.16311, ten-block interval [−0.23954, −0.08917]). Hot-burden MAE also decreases by 38.87%. Yet 46 high-burden conditions are missed. Of 80 frames where both CO and T MSE improve, 40 still give the wrong alert. A temperature error near the hot cut can switch which sites contribute CO. An error in total burden near the separate alert cut can then switch the decision. Both margins enter the [field-to-monitor bounds](../01_Theory/LPC_THEORY.md#7-finite-error-results-for-relationship-queries). The spatial prior incorporates the TRAIN geometry and measured temperatures. It sets the reference level of field skill for this example.

![The hot-zone CO burden of the reference, native Senseiver and its repaired descendant across every validation condition, with the fixed TRAIN threshold.](figures/senseiver_hot_burden_alerts.png)

*Figure 11. All 100 consecutive conditions are shown. Recall increases from 1/47 to 23/47 after post-training. Both models detect the one high-burden episode. First detection comes 11 frames after onset versus 15, with one new false alarm at frame 8093. The score measures an area-averaged CO mass fraction and the threshold comes from TRAIN.* [PDF master](figures/senseiver_hot_burden_alerts.pdf)

<a id="11-which-relationships-did-post-training-fit"></a>

## 9. Which relationships does post-training fit?

Starting from a pretrained model, compare its reconstructed and reference fields through three families of observers. State measures the occupation of joint field values. Scale compares signed spatial coefficients and bandwise features. Shape compares persistence in individual and joint excursions. LPC organizes which labels, sites and orders can interact. Each finite observer retains selected aspects of that organization. The trainer combines the family gradients using ConFIG and applies member-MSE feedback for each field. The application formulas, including the CO monitors, do not enter this update. Known balance equations and boundary information can supply complementary measurements on systems where those inputs are available. [General method](../00_Overall/MANUSCRIPT_GUIDE.md)

The TRAIN diagnostic compares each pretrained endpoint with its repaired descendants on the same 800 of 8,000 training conditions, using the original 256 temperature sensors and one frozen observer. For FFM, four independent samples share each observation. Its fair score subtracts half the mean distance between distinct members from their mean distance to the reference. For deterministic Senseiver the separation is zero. The scorer evaluates all three families with the complete expanded Scale definition. Field RMSE compares all 40,300 native sites with physical area weights. Every number below comes from a checkpoint assessment. [Assessment identities and physical support](evidence/train_sss_provenance.json)

| Epoch 2000 versus own pretrained endpoint | State | Complete Scale | Shape | Largest pooled-member field RMSE increase |
| --- | ---: | ---: | ---: | ---: |
| FFM, four members | −25.40% | −10.39% | −29.74% | +2.04%, velocity |
| Senseiver, deterministic | −32.06% | −44.17% | −12.46% | +1.83%, methane |

For FFM, the three scores fall on 713, 598 and 800 of the 800 paired conditions, respectively. For Senseiver the counts are 800, 794 and 779. The average score of each family falls in each of ten successive 800-frame windows of the training trajectory, with 64–93 sampled conditions per window. The trajectories and physical costs differ. Much of Senseiver’s measured Scale reduction was already present by epoch 500 (−42.48%). FFM reduced Scale by 4.00% at 500 and by 10.39% at 2000. Its ensemble-mean methane RMSE increased 10.43% at epoch 2000 even though its pooled-member methane RMSE rose only 0.40%. [Checkpoint evaluations](evidence/train_sss_checkpoints.csv) · [Scores, attraction, separation and paired counts](evidence/train_sss_families.csv) · [Native fields](evidence/train_sss_native_fields.csv) · [Chronological windows](evidence/train_sss_time_windows.csv)

![FFM and Senseiver checkpoint scores for State, complete Scale and Shape on TRAIN800, with the five native field RMSE changes at epoch 2000.](figures/train_sss_and_field_repair.png)

*Figure 12. Both endpoints fit all three families on the same 800 training conditions. Filled markers in the lower panel show pooled-member risk. Open diamonds show the FFM ensemble mean. Its accuracy matters for downstream users who average spatial maps before acting.* [PDF master](figures/train_sss_and_field_repair.pdf)

**Which of the ten physical pairs changed?** For each unordered pair of fields the Scale observer measures signed sums and differences of modal coefficients, and separately measures their within-band alignment. The first readout depends on signed amplitudes and their spatial pattern. The second normalizes their bandwise inner product by their energies with fixed stabilizing floors. Neither pair score is a species balance or a causal coupling estimate. Senseiver reduces both scores on every pair. For FFM, 7/10 signed scores and 9/10 alignment scores fall. Methane–temperature worsens in both (by 4.79% and 6.85%), while temperature–velocity gives opposite signs (+2.95% and −16.58%). The complete Scale score also weights unary, joint, log-power and regional three-field terms. For mixed-field excursion topology, Shape’s mutual component decreases 26.58% in FFM and 17.83% in Senseiver, improving on every one of the 800 conditions for both models. [All pair scores](evidence/train_sss_pair_queries.csv) · [Single- and mixed-field excursion scores](evidence/train_sss_shape_components.csv)

![Every pair of methane, CO, temperature, recorded velocity and pressure, with signed modal pair score changes above each diagonal and within-band alignment score changes below.](figures/train_all_field_pair_scale.png)

*Figure 13. Each triangle answers a different physical question about the same pair. Cool colors mark decreases in error. All twenty entries decrease for Senseiver, while four increase for FFM. These quantities were supervised by the observer. The reserved physical readouts evaluate transfer beyond these features.* [PDF master](figures/train_all_field_pair_scale.pdf)

These measurements establish fitting on an exposed trajectory. The existing VALIDATION100 Scale changes remain +7.58% for FFM and −11.10% for Senseiver. The native diffusion pilot has a completed matched VALIDATION100 comparison; a common-observer TRAIN800 endpoint comparison was unavailable in its terminal assessment. The train figure draws its checkpoint lines only through the completed matched measurements for FFM and Senseiver.

<a id="4-what-did-sss-post-training-buy-and-at-what-field-cost"></a>

## 10. Does repair carry over to held-out observer scores within the field allowance?

The comparison has one flow-matching FFM with four independent members, one deterministic Senseiver and one native EDM/Heun DiffusionPDE with two members. Each descendant uses its own pretrained source, the same sensor conditions, geometry, member manifest and native decoder. One common frozen observer evaluates State (co-located values), complete Scale (signed spatial modes and the accompanying calibrated features) and Shape (persistence of components and holes). V5.1's histograms, Fourier diagnostics and threshold connected-component counts illustrate these scientific questions; substituting those historical measurements would change the estimands.

| Endpoint versus its own source | State | Complete Scale | Shape | Largest member RMSE increase |
| --- | ---: | ---: | ---: | ---: |
| FFM, epoch 2000 | −0.49% | +7.58% | −11.97% | +4.71%, T |
| Senseiver, epoch 2000 | −0.60% | −11.10% | −6.05% | +4.81%, T |
| Native DiffusionPDE, epoch 100 | −4.19% | +1.72% | +2.84% | +0.39%, CH4 |

A lower score is favorable. FFM improves Shape on 92 frames but improves complete Scale on only 10. Senseiver improves complete Scale on 98 and Shape on 88; both block intervals favor improvement. Across the three backbones the State intervals include zero. DiffusionPDE worsens Shape on 79 conditions, with a paired block interval for the raw change of [+0.0488, +0.0855]. Its Scale members move closer to the reference, yet the separation between members falls by more. This failure is a concrete target for improving stochastic post-training. [All fields, all families and paired intervals](evidence/repair_common_observer_and_field_summary.csv)

| Pooled member RMSE change | CH4 | CO | T | Velocity | Pressure |
| --- | ---: | ---: | ---: | ---: | ---: |
| FFM | +2.65% | +3.76% | +4.71% | +0.78% | −1.68% |
| Senseiver | +0.69% | +3.78% | +4.81% | +3.43% | +4.40% |
| DiffusionPDE | +0.39% | −0.31% | +0.06% | +0.10% | −4.63% |

The 3% TRAIN allowance pertains to member **MSE**. The held-out rule allows each pooled-member **RMSE** point estimate up to 5% above its source. All 15 points meet the latter. For FFM the temperature ratio is 1.0471 and the block interval extends to 1.0602. Its worst ensemble-mean field RMSE increases 5.71%. A field guard met in point estimate has a narrower meaning than an uncertainty-qualified guarantee for every use of the field.

**Cost of obtaining those endpoints.** R12 spent 13.33 learning GPU-hours on the FFM continuation from an existing epoch-1500 parent through epoch 2000, and 20.57 on the entire 2000-epoch Senseiver repair. Median complete epochs took 81.38 s and 33.38 s, on different devices. Total R12 occupied GPU time including preparation, failures and assessment was 34.90 h; earlier FFM training is outside that total. The 100-epoch diffusion pilot used 11.25 learning GPU-hours and 12.44 known occupied GPU-hours, with two early failed-import timers unmeasured. These figures let a collaborator judge an achievable application gain against its own budget. Different devices and learning histories preclude a direct architecture cost ranking. [Source receipts and epoch definitions](evidence/README.md)

The same update can be applied to the three backbone types. Its measured effects depend on the starting model, member spread and observer. A controlled training comparison would be needed to attribute a gain to one observer or optimizer component.

<a id="5-did-the-original-physical-quantities-improve"></a>

## 11. Do the independent physical quantities improve?

![Paired changes and ten-block intervals for three pretrained-to-post-trained comparisons on negative-component CO carriage, hot-zone burden and oxygen demand.](figures/application_readout_changes.png)

*Figure 14. Results on the 100 matched VALIDATION frames. The first two columns use fair absolute-distance scores and the third uses pooled oxygen-demand map RMSE. Intervals resample paired ten-condition blocks. Each percentage uses that backbone's own source. Lower values are favorable.* [PDF master](figures/application_readout_changes.pdf) · [Plotted estimates and intervals](evidence/application_readout_plot_intervals.csv)

| SOURCE → descendant | Hot burden score | Carriage score | Oxygen demand RMSE | Hot alert errors | Carriage alert errors |
| --- | ---: | ---: | ---: | ---: | ---: |
| FFM | −30.21% | +1.97% | +2.55% | 8 → 10 | 29 → 25 |
| Senseiver | −52.75% | +5.39% | +0.59% | 46 → 25 | 21 → 23 |
| DiffusionPDE | −7.89% | +0.65% | +0.36% | 6 → 8 | 17 → 18 |

Senseiver improves hot-burden error on 100 of 100 conditions, with a paired relative interval of [−58.23%, −48.16%]. FFM and diffusion give favorable point estimates but their intervals include zero. All carriage-score intervals include zero. FFM carriage point MAE improves 9.40%, while the fair score worsens 1.97% because the decrease in member separation offsets the improvement in attraction. Closer mean predictions and better distributional forecasts can be different outcomes. The early-to-terminal progression controls, including FFM1500 and Senseiver500, are retained alongside their pretrained comparisons. [Matched scalar estimates](evidence/native_application_pairs.csv)

**The value of an alarm depends on the action.** For hot CO, FFM reduces misses from six to one and increases false alarms from two to nine. With fixed costs per missed high frame and per false-positive frame, its net cost falls only if a miss costs more than 1.4 false alarms. Senseiver saves 22 missed frames for one additional false alarm. For an operator charged only once per missed episode, both models have detected the only episode. Diffusion has zero missed frames at both endpoints and adds two false alarms. A post hoc ranking check gives frame ROC AUC 0.964 before and 0.962 after repair for Senseiver hot burden. High and low frames were already well ordered. What improved was the physical magnitude and the coverage at the unchanged cut. A decision-only study would also compare a TRAIN-calibrated native monitor. [Episode boundaries and frame rankings](evidence/alert_episode_summary.csv)

**The chemistry map is an exact Gram audit.** Each local demand residual is $a e_{\mathrm{CH4}}+b e_{\mathrm{CO}}$. Its MSE is $a^2E_{\mathrm{CH4}}+b^2E_{\mathrm{CO}}+2abG_{\mathrm{CH4},\mathrm{CO}}$. In FFM, the changes in those three terms are respectively +7.34, +0.11 and −1.26 in units of $10^{-5}$ squared demand. Improved residual cancellation is real, but small relative to the methane error increase. Demand RMSE rises from 0.03462 to 0.03550 kg O2/kg mixture (+2.55%, block interval [+1.31%, +3.68%]). This physically specified linear readout is dominated by a consequential unary error. Its failure is informative and belongs next to the positive hot-burden result. [Direct and decomposed map errors](evidence/oxygen_demand_comparisons.csv)

<a id="6-is-the-hot-burden-gain-actually-about-co-location"></a>

## 12. How much of the hot-burden gain comes from co-location?

A joint query can improve when only an individual field's distribution improves. Test that possibility with an identity, evaluated separately per complete snapshot and member. Write $B=1[T>\tau]$ and denote native-area means by bars. Then $H=\bar Y_{\mathrm{CO}}\bar B+\operatorname{Cov}_w(Y_{\mathrm{CO}},B)$. The second term measures whether CO loading concentrates at hot sites beyond the product of the two means. It is a spatial statistic within a state; it has a different meaning from forecast spread across members given the same sensors.

| Panel mean | Product of means | Spatial covariance | Total hot-zone burden |
| --- | ---: | ---: | ---: |
| Reference | 0.002346 | 0.002342 | 0.004688 |
| Pretrained Senseiver | 0.001486 | 0.001330 | 0.002815 |
| Post-trained Senseiver | 0.001932 | 0.001901 | 0.003833 |

The average forecast increase is about 0.001018. The covariance term accounts algebraically for 56.1% of that increase. Its absolute prediction error falls **53.32%**, from 0.001012 to 0.000472, improving on 98 of 100 frames. The product-of-means error falls on all 100. The predicted hot-area fraction increases from 0.1672 to 0.2158 toward the reference 0.2674. Meanwhile the absolute positive bias in mean CO increases from 0.000087 to 0.000167, and pointwise native CO MAE grows from 0.003361 to 0.003453. Thus both improved gating and better spatial association are observed. As a post hoc check, divide the covariance by $p(1-p)$, where $p$ is the hot area fraction for each truth or forecast. The result is the mean CO mass fraction in hot fluid minus that in cooler fluid. Its error falls from 0.002698 to 0.001313 (−51.34%, 90/100 frames improve). The gain persists after removing the explicit area factor. Each forecast still supplies its own mask. [Hot–cool contrasts](evidence/senseiver_hot_cool_contrast.csv) [Factor estimates and uncertainty](evidence/native_application_factorization_pairs.csv)

![Native-grid time-mean local hot-zone CO and negative-component carriage across all 100 conditions, comparing reference, pretrained and repaired Senseiver maps.](figures/senseiver_time_mean_query_maps.png)

*Figure 15. No frame selection. The products were formed within each condition before averaging. Native-area relative L2 on each plotted map is computed against its displayed reference. The hot-loading map error falls from 40.70% to 26.83%. The carriage map error falls from 25.48% to 24.56% even as the per-condition scalar score worsens. A time-mean map and an alarm at an individual time answer different questions.* [PDF master](figures/senseiver_time_mean_query_maps.pdf)

**A whole-panel check of the motivating ambiguity.** Across all three pairs of pretrained backbones and the 100 matched frames, one model has lower member MSE in both constituent fields on 269 hot-burden comparisons. It still has higher absolute error in the mean scalar forecast on 45. For carriage the corresponding counts are 94 of 226. These are descriptive, overlapping comparisons with different forecast member counts. The deterministic native-to-repair comparison avoids that member-count difference. V5.1's exact witnesses, unary-inheritance controls and 20%-match ranking ledger remain useful theoretical and empirical context. They explain how an apparent joint failure can arise from one constituent field and why application readouts deserve a separate test. These counts concern the development panel. The six-endpoint study uses the separate historical TEST panel. [All source-pair comparisons](evidence/source_ranking_counts.csv)

<a id="10-does-the-physical-benefit-recur-across-the-sampled-splits"></a>

## 13. Does the physical benefit recur across the sampled splits?

One combustion trajectory supplies 800 archived randomly sampled TRAIN frames, the original contiguous VALIDATION frames 8000–8099, and 100 evenly spread TEST frames from 9000 to 9999. Each panel covers 10% of its split. The TEST roster and its 256 temperature sensor values per frame are the ones used in the earlier six-model study. Freeze the R12 Senseiver pretrained weights, its epoch-2000 descendant, and their common reconstruction rule before reopening this roster. Replaying each endpoint on its original validation anchor reproduced the stored normalized prediction within 0.000062 at every site. The older archived six-model Senseiver output differs from this R12 source even with identical observations. The repair comparison consequently uses its own exact source on these same TEST inputs. TRAIN measures fitting and VALIDATION was used during development. The reopened TEST sample spans one trajectory and one combustion configuration.

![Paired changes and temporal block intervals for six physical errors across the sampled TRAIN, VALIDATION and TEST splits.](figures/query_errors_by_split.png)

*Figure 16. Senseiver hot CO burden MAE falls 62.04%, 52.75% and 59.42% on TRAIN, VALIDATION and TEST. Hot negative-component CO carriage MAE falls 54.95%, 37.95% and 37.07%. The intervals resample ten chronologically ordered groups within each panel. The source-relative change in hot-methane MAE needs the absolute scale reported below.* [PDF master](figures/query_errors_by_split.pdf)

**The TEST readouts distinguish three kinds of application result.** Hot CO burden error decreases on 99 of 100 frames (−59.42%, ten-group interval −64.36% to −54.99%). Under the identical TRAIN alert cut, correct detections rise from 1 to 4 of 23 true high frames. False alarms rise from zero to three, leaving 22 total wrong flags at either endpoint. On TRAIN the corresponding counts were 10 to 62 of 192 with one added false alarm. On contiguous VALIDATION they were 1 to 23 of 47 with one added false alarm. The three prevalence values belong to distinct sampling schemes and times in the same simulation. The TEST frames are separated in time and cannot resolve episode onset.

Three-field hot carriage error on TEST falls from 0.03022 to 0.01902 (−37.07%, interval −47.74% to −28.15%, 79/100 frames improve). A diagnostic formed **after** scoring divides carriage by hot CO burden, $J/H$. Where $H>0$ this is the hot-CO-weighted magnitude of the negative velocity component; predicted species values enter with their raw signs. All paired denominators are positive. The resulting velocity error on TEST shifts only from 4.30 to 4.23 (−1.79%, interval −14.47% to +11.15%). Its TRAIN and VALIDATION intervals also include zero. The gain in the physically integrated three-field quantity recurs across splits. No distinct improvement in effective velocity is established. On the stochastic backbones, the TRAIN FFM epoch-1500 fair score for $J$ decreases 17.81%. FFM epoch 2000 gives a smaller 5.16% decrease on TRAIN. On VALIDATION the FFM epoch-2000 change is −11.50% and native DiffusionPDE epoch-100 gives +5.08%; both intervals include zero.

![All 100 test forecasts and paired ground truth for three-field hot CO carriage and the diagnostic carriage per unit hot CO burden.](figures/test_hot_carriage_and_speed.png)

*Figure 17. With identical sparse temperature inputs and a common native grid, post-training moves the predicted three-field carriage toward the reference. Removing the hot-CO burden factor leaves a small change in mean absolute speed error. The dashed line indicates agreement.* [PDF master](figures/test_hot_carriage_and_speed.pdf)

**Two limits are physically important.** Pressure–velocity covariance error decreases 6.89% on TRAIN (interval −11.29% to −2.18%), with VALIDATION and TEST changes of −1.44% and −0.65%; their intervals span zero. The downstream-weighted hot methane error drops 67.80% on TEST (0.00003635 to 0.00001170), yet the mean reference signal is only $4.43\times10^{-9}$ and the repaired integrated prediction has a negative sign on 47/100 frames versus 4/100 before. Report the methane result as a weak-signal and physical-admissibility test. A large relative error reduction by itself provides little evidence of accurate detection of residual fuel. TEST demand-map RMSE increases 0.65% and the five physical member-RMSE changes are +0.83% CH4, +3.66% CO, +4.22% temperature, +1.64% velocity and −1.24% pressure. Together these results identify where a measured gain accompanies a useful scientific readout, with explicit field costs and operational limits.

[Fixed query definitions and panel history](evidence/split_readout_protocol.md) · [Paired effects, raw scores and intervals](evidence/paired_split_effects.csv) · [Fixed-threshold confusion counts](evidence/fixed_threshold_confusion.csv) · [Absolute signal levels and forecast signs](evidence/endpoint_means.csv)

<a id="7-what-the-original-validation-study-established"></a>

<a id="12-transferring-the-argument-to-another-system"></a>

## 14. Which claims transfer to another physical system?

**What the combustion study establishes.** The controlled displacement proves that two different joint states can have identical per-field errors. The fixed TEST endpoints show an actual consequence for model choice. The paired Senseiver comparison shows that a fixed pretrained backbone can recover part of the missing relationship under the observed fieldwise costs. Hot CO burden and three-field hot CO carriage improve across all three sampled splits. On consecutive VALIDATION frames the fixed hot-burden cut also detects more of the one high episode. On TEST the total number of wrong flags stays at 22. An improvement in a physical magnitude and an improvement in a decision must each be measured.

**What still needs repair.** Coverage FFM fits all three observer families on TRAIN, yet its held-out complete Scale error rises 7.58%. Its improved mean carriage coexists with poorer ensemble separation and a worse fair score. Native DiffusionPDE's 100-epoch endpoint respects the held-out field guard, while its Scale and Shape errors increase and its independent physical scores show no consistent benefit. These outcomes motivate checking whether improved target agreement can be retained without eroding member separation. The oxygen-demand map also identifies a deterministic limitation of the objective: a lower cross term can be outweighed by a larger error in a constituent species. Include an application with a different sensitivity whenever judging a new repair.

**What collaborators can replicate.** Pick a calculation that matters to the user of the reconstructed state, then register one case that challenges it. Define the fields, support, units, weights, masks and decision threshold before comparing predictions. Use one truth-selected frame to show what the calculation measures, and matched cohorts to decide whether a ranking reverses. Report the supervised observers and each native field separately, followed by the same independent calculation at each source and descendant. A matched native-objective continuation would test the incremental value of SSS over an equal optimization budget. Repeated measurements on independent regimes or different physical systems are required to establish that the benefits transfer. [Collaborator protocol with two worked task definitions](COLLABORATOR_PROTOCOL.md) · [General method and shared chapters](../00_Overall/README.md)
