# Evaluating multiphysics reconstruction after post-training

**Across seven models, post-training lowers MAE for 12 of 23 cross-field quantities in every model.** One example uses two unobserved species. The CO fluctuation contrast between methane regimes improves by 9.3–67.0%, with a positive paired interval in each model. The signed velocity–pressure increment improves in only two.

**At epoch 2000**, State and Shape improve in all seven models and Scale improves in four. Section 4 connects these results to five physical questions, tests the role of each species and follows three quantities across the split boundary. All cross-model summaries give the seven models equal weight. The measurements were selected on this VALIDATION trajectory.

| Step | Question | Evidence |
|---|---|---|
| **1. Define the quantity** | Which field relationships affect it? | Reference maps and matched-error perturbations |
| **2. Establish the baseline** | Does lower field error give a better estimate? | Matched pretrained field and physical errors |
| **3. Measure coherence** | What changes after post-training? | State, Scale and Shape alongside field fidelity |
| **4. Evaluate physical accuracy** | Does the application estimate improve? | Paired errors, reductions and traces |

### Case setup · turbulent combustion

| Model | Pretrained checkpoint | Post-training checkpoint | Predictions per frame |
|---|---|---|---:|
| Senseiver | Epoch 4930, live weights | Epoch 2000 | 1 |
| Coverage FFM | Epoch 5000, EMA weights, smooth Euler-8 | Epoch 2000 | 4 |
| GeoFNO | Epoch 2580, live weights | Epoch 2000 | 1 |
| Latent FM | Epoch 5000, live weights, FreshGuarded Stage 1 | Epoch 2000 | 4 |
| DeepONet | Epoch 5000, live weights | Epoch 2000 | 1 |
| MIMONet | Epoch 5000, live weights, PointIndex256T | Epoch 2000 | 1 |
| MLP-RBF | Epoch 5000, live weights, Temperature256 | Epoch 2000 | 1 |

All models receive **the same 256 temperatures per frame**. TRAIN covers frames 7900–7999 and VALIDATION covers 8000–8099 of one trajectory. The readouts were selected on this validation window. Formal TEST remains reserved. TRAIN is a 100-frame boundary diagnostic. VALIDATION is a previously inspected 10% panel. These windows share one trajectory.

Live weights are the checkpoint weights. EMA uses an exponential moving average. Smooth Euler-8 uses eight integration steps with smoothed observation guidance. FreshGuarded Stage 1 identifies the Latent FM source run. [Checkpoint identities and measurement record](evidence/README.md)

## 1. Define and stress-test the physical quantity

**Start with a physical question and build a local contribution from the fields that answer it.** Integrate that map over a declared region to obtain the scalar quantity Q. The three examples use a mask, signed co-variation and a continuous weight.

In Figure 1a, ⟨·⟩ is the area-weighted average over the full plane (40,300 native sites). M and C are methane (CH₄) and carbon monoxide (CO) mass fractions, T is temperature, and U₁ is axial velocity. The fixed threshold Tₕ = 2068.4599609375 is in decoded temperature units. Each state supplies its own masks and plane means.

| Physical question | Construction | What Q measures |
|---|---|---|
| **Hot-zone CO burden.** How much of the plane’s CO signal lies in hot gas? | **Mask one field with another.** Set H = 1 where T > Tₕ and 0 elsewhere. Map C × H and compute Q = ⟨C H⟩. The teal contour marks the hot boundary. | The contribution of hot sites to the full-plane mean CO mass fraction. |
| **Methane–temperature segregation.** Does methane concentrate in cooler gas? | **Multiply signed departures.** Center M and T by their own plane means and multiply with a minus sign. Q = −⟨(M − ⟨M⟩)(T − ⟨T⟩)⟩. | Positive contributions mark methane-rich cool gas and methane-poor warm gas. Q is a spatial anticovariance in mass fraction × temperature. |
| **Speed-weighted temperature excess.** Where do above-threshold temperature and rapid axial motion coincide? | **Weight a continuous excess.** Set E = max(T − Tₕ, 0) and multiply it by abs(U₁). Q = ⟨E abs(U₁)⟩. | A plane average in temperature × axial speed. Both flow directions contribute. |

![Three rows tracing reference constituent fields to their joint contribution on the combustion plane](figures/01_joint_quantities.png)

*Figure 1a. On reference frame 8043, the rightmost column shows what is averaged to obtain Q. CO displays use thousandths of mass fraction.* [PDF master](figures/01_joint_quantities.pdf)

### How candidates were screened

**A search over ten field pairs informed the three choices.** The exploratory Senseiver study evaluated 722 candidate rows, including related variants and repeats. The constructions covered products and covariance, conditional means and overlap, spatial centers and widths, and conditional variance. Thirty-five rows met the four working criteria on the same 100 VALIDATION frames.

The screen required at least 40% lower curve mean absolute error (MAE), smaller absolute error on at least 85 of 100 frames, a post-training Pearson correlation of at least 0.75 with the reference trace, and a final MAE no larger than 0.65 times the reference interquartile range (75th minus 25th percentile). Hot-zone CO burden, methane–temperature segregation and speed-weighted temperature excess illustrate three field pairs and three ways of forming a contribution map.

![Exploratory Senseiver MAE reductions for seven physical quantities](figures/01_senseiver_candidate_screen.png)

*Figure 1b. The exploratory Senseiver comparison shows the percentage reduction in physical-unit MAE on 100 matched VALIDATION frames. This single-model example illustrates the screening procedure. Figure 8a compares all seven models. Whiskers show paired 95% block intervals.* [PDF master](figures/01_senseiver_candidate_screen.pdf)

The exploratory figure also compares the along-flow spread of hot CO, the cross-flow spread weighted by temperature excess and absolute pressure departures, the share of temperature variance in methane-poor gas, and temperature excess in backflow. [Candidate MAEs and screening scores](evidence/senseiver_candidate_screen.csv) · [Figure provenance](evidence/README.md)

### Five ways to construct a cross-field quantity

**Choose a question before choosing a field pair.** On a common physical support, define local factors from the available fields. Form their joint contribution map and decide what to retain when reducing it to a number. A change of species, threshold or axis can test robustness without introducing a new mechanism.

Here ⟨·⟩ is a normalized area average and A′ = A − ⟨A⟩. A mask I takes values zero or one. For a nonnegative map W with positive mass, μₓ(W) = ⟨xW⟩/⟨W⟩ and σₓ(W) = √(⟨(x−μₓ)²W⟩/⟨W⟩). All means, masks and centers belong to the state being scored.

| Physical question | Construction and examples | What can fool it? |
|---|---|---|
| **Amount.** How much occurs together? | ⟨AB⟩ or ⟨IAB⟩. Integrate a pollutant inside a hot zone, heat excess inside backflow or a concentration times normal speed. | A larger active area or larger marginal mean can explain the gain. Compare with ⟨A⟩⟨B⟩. |
| **Association.** Do departures coincide? | ⟨A′B′⟩ or ⟨A′B′C′⟩. Examine fuel–temperature segregation, velocity–concentration covariance or modulation by pressure. | The sign depends on orientation. Inspect positive and negative contributions separately. A zero moment permits dependence. |
| **Allocation.** How concentrated is a quantity within a regime? | ⟨IA⟩/⟨I⟩ gives a conditional mean. ⟨IW⟩/⟨W⟩ gives a share. Intersection over union gives overlap. | The denominator sets the question and units. Report its support. Nested masks can make overlap a ratio of areas. |
| **Geometry.** Where is the joint signal? | μₓ(W), σᵧ(W) or displacement relative to a single-field footprint. Examples include hot species extent and the width of a high-shear tracer plume. | Multiplying W by a positive constant leaves these moments unchanged. Show amount separately and compare with the footprint of each factor. |
| **Spatial change.** At what separation do fields change together? | ⟨ΔᵣA ΔᵣB⟩ over valid site pairs, with ΔᵣA = A(x+r)−A(x). Compare transverse fuel and heat changes or pressure and velocity changes along a flow. | Short separations expose interpolation error. Fix direction and physical distance, test neighboring distances and avoid wraparound across walls. |

Use the dominant operation to assign one family. A width of a gated product is geometry. A fraction of variance inside a mask is allocation. The number of fields is a separate design choice. Spatial change compares two locations at a specified separation.

**Figure 1b decoded.** Use C₊ = max(C,0), B = 1[U₁ < 0] and L = 1[M < F/2]. F ≈ 0.055166 is the median TRAIN 95th percentile of methane. H and E are the hot mask and temperature excess defined above. The table follows the figure order.

| Figure 1b quantity | Family | Exact operation | MAE reduction | Frames better |
|---|---|---|---:|---:|
| Hot-zone CO burden | Amount | ⟨HC⟩ | 52.8% | 100 |
| Methane–temperature segregation | Association | −⟨M′T′⟩ | 44.9% | 100 |
| Hot CO extent | Geometry | σₓ(HC₊) | 68.1% | 87 |
| Excess / pressure width | Geometry | σᵧ(E abs(p′)) | 49.3% | 90 |
| Speed-weighted excess | Amount | ⟨E abs(U₁)⟩ | 46.6% | 87 |
| Temperature variance in methane-poor gas | Allocation | ⟨L T′²⟩/⟨T′²⟩ | 45.5% | 92 |
| Temperature excess in backflow | Amount | ⟨BE⟩ | 42.8% | 75 |

The first six meet the numerical screen. Backflow excess misses its frame criterion. The 35 passing rows contain six repeated or sign-equivalent definitions, leaving 19 amounts, two associations, four allocations and four geometric measures. These 29 formulas include related variants. They do not represent 29 independent mechanisms. [Formula crosswalk](evidence/screen_catalog.csv) · [Notation and audit](evidence/README.md)

**Why keep both amount and geometry?** Hot CO width improves 68.1%, yet the error of its difference from the hot-mask width rises 6.0%. The footprint can improve through temperature recovery alone. This makes width useful for localization, with weaker evidence of CO-specific repair.

### Three examples with spatial controls

**Temperature in CO-rich gas is the most useful addition for a conditional question.** Ask whether gas with above-average CO is unusually warm. Define R = 1[C > ⟨C⟩]. Compare the conditional temperature ⟨RT⟩/⟨R⟩ with its excess above the plane mean. This contrast equals cov(R,T)/⟨R⟩. It retains a 38.3% error reduction [35.4%, 41.7%], although its post-training correlation is only 0.686. Keep it as a diagnostic alongside the absolute temperature.

![Three selected Senseiver trajectories and their contrasts with independent-site controls](figures/01_conditional_controls.png)

*Figure 1c. Left panels show three physical quantities. Right panels subtract a within-state independent-site control from each estimate and the reference before scoring. All panels use Senseiver epochs 4930 and 2000. Reductions compare MAE across frames.* [PDF master](figures/01_conditional_controls.pdf)

**Hot backflow area** ⟨HB⟩ improves by 43.9%. Removing ⟨H⟩⟨B⟩ leaves a 6.2% reduction [−10.0%, 21.8%]. This supports an area estimate with uncertain improvement in spatial association. Backflow excess in Figure 1b instead weights each site by its temperature above the cut.

**Hot / methane-poor overlap** ⟨HL⟩/⟨H+L−HL⟩ improves by 46.0%. Its control replaces the intersection with ⟨H⟩⟨L⟩ in numerator and denominator. Even the contrast improves by 44.0%. Yet every hot reference site is methane-poor on this panel. The reference overlap reduces to ⟨H⟩/⟨L⟩. The nesting check limits the interpretation of both results.

### When another field or another scale adds information

The examples below test directional width, conditional shares, three-field contributions and increment products on the same 100 VALIDATION frames. Positive changes below mean lower MAE.

![Identical reference trajectories after adding a methane mask and weak temporal tracking of opposite fuel and temperature increments](figures/01_redundancy.png)

*Figure 1d. The methane gate leaves the two-field reference unchanged on every frame. Opposed transverse increments improve on all 100 frames at 5% of the domain height, yet the predicted series misses the reference peak.* [PDF master](figures/01_redundancy.pdf)

| Physical quantity | Construction | Reduction [95% block interval], % | Better / 100 | Post r |
|---|---|---:|---:|---:|
| Backflow excess width | σᵧ(BE) | +43.8 [27.0, 55.4] | 79 | 0.822 |
| Reverse speed squared in low pressure | ⟨1[p′<0] V²⟩/⟨V²⟩ | −5.0 [−12.9, 2.6] | 48 | 0.113 |
| Thermal modulation of pressure–velocity association | ⟨T′p′U₁′⟩ | −3.0 [−12.0, 3.9] | 49 | 0.609 |
| Hot contribution to pressure–velocity association | ⟨Hp′U₁′⟩ | +1.1 [−6.9, 8.4] | 52 | 0.391 |
| Opposed methane and heat increments | −⟨ΔM ΔT⟩ | +22.2 [19.5, 24.7] | 100 | 0.255 |
| Pressure and velocity increments | ⟨Δp ΔU₁⟩ | +0.5 [−7.1, 9.1] | 47 | −0.009 |
| Methane-poor speed-weighted excess | ⟨LE abs(U₁)⟩ | +46.6 [31.6, 57.3] | 87 | 0.812 |
| Backflow excess weighted by pressure deficit | ⟨BE max(−p′,0)⟩ | +4.4 [−56.7, 34.5] | 53 | 0.637 |
| Temperature variance in methane-poor backflow | ⟨LB T′²⟩/⟨T′²⟩ | −9.9 [−28.0, 4.6] | 47 | 0.778 |

V = max(−U₁,0). Increments use 5% of the transverse span. At 2.5% and 10%, opposed methane and heat increments improve by 18.0% and 29.0%, still with weak tracking. The width measures the spread of excess temperature in reverse flow, with no density or heat capacity weighting. It misses the 85-frame criterion. Only the redundant methane gate passes all four numerical checks among these examples. [All effects](evidence/family_summary.csv) · [Per-frame values](evidence/family_traces.csv)

**A practical test of the third field.** For the pressure-deficit example, separate BE from G = max(−p′,0). The error of ⟨BE⟩⟨G⟩ falls by 24.2%, while the error of cov(BE,G) rises by 25.4%. Both intervals span zero. The full 4.4% gain gives little evidence of improved pressure coupling.

### Choosing a physical measurement

**Write the physical question as a sentence with a region, an action and a unit.** For example, “How much dissolved tracer crosses the outlet while the valve is open?” fixes a boundary, a time mask, a flow direction and an integral. A joint map on a plane answers a different question. Use the native area, volume, boundary or time measure. State whether the desired quantity is an integral or a normalized mean.

| Family | Transport through a section | Reaction and diffusion on a domain |
|---|---|---|
| Amount | Integrate concentration times outward normal speed over the outlet to obtain outward advective transport. | Integrate k a²b when that rate law is specified. Otherwise name a²b as an interaction proxy. |
| Association | Compute the covariance of concentration and signed normal velocity to isolate excess transport per area. | Compute cov(a²,b) to measure co-location beyond the independent-site product. |
| Allocation | Find the share of positive outward transport crossing a designated hot region. | Find the share of reaction activity within an inhibitor-rich region. |
| Geometry | Measure the transverse center and width of outward tracer transport. | Locate a reactive strip by the centroid of its nonnegative rate and compare its width with the reactant footprint. |
| Spatial change | Compare velocity and concentration increments at a physical mixing distance. | Measure opposed reactant increments normal to a front identified independently of the model. |

**Decide when two candidates are the same evidence.**

1. **Simplify the algebra.** Store the support, factors, centering, denominator and reduction. Merge sign reversals, unit conversions and equivalent products. Keep positive clipping explicit. A threshold sweep or another coordinate is a sensitivity analysis unless a different mechanism is specified.
2. **Remove one field.** On TRAIN truth, compare a three-field product ⟨ABG⟩ with the two-field series and with ⟨AB⟩⟨G⟩. Repeat for each factor. Check whether the new gate ever changes the active support. The residual cov(AB,G) can change simply because G covers a different fraction of the plane. A centered third moment probes a different question from a gated pair.
3. **Break alignment deliberately.** Preserve marginals with a measure-preserving rearrangement or boundary-valid relative shift. Pair it with a joint shift. A footprint location should respond to joint translation. A full-domain covariance should stay fixed under a shared measure-preserving shift. Require these expected responses above measurement noise.
4. **Lock one primary and one complementary outcome.** For this combustion panel use segregation for signed coupling and hot CO for application burden. Add variance allocation or width only when the claim requires it. Confirm roles on a fresh panel. Keep unsupported cases, small denominators, near-zero baselines and failures visible.

For the manuscript, separate the intervention from its independent consequences. State, Scale and Shape describe the training and assessment framework. These five questions describe downstream measurements. A width does not establish topology. A fixed-lag increment does not validate every spectral band. Reuse an optimized physical term only as an internal diagnostic.

### Equal field error allows different physical errors

The four operations change the spatial pattern at a **matched error budget**. Apply each to each TRAIN-standardized field z on the 100 × 403 index grid, with row y and column x. In the **shared** recipe use m = 0 for every field. In the **field-specific** recipe use the zero-based field index m in the order CH₄, CO, T, U₁, pressure. Each operation below defines a raw residual r.

| Operation | Raw residual and parameters |
|---|---|
| **Correlated noise** | Draw a grid of independent standard normals with NumPy’s default generator, seed 20261217 + m. Apply a Gaussian filter with standard deviations (2.5, 5) in (y, x) grid cells. The filtered draw is r. |
| **Convolution** | Smooth z with a Gaussian filter of standard deviations (1.6 + 0.25m, 3 + 0.45m) in (y, x) grid cells. Subtract z from the smoothed field. |
| **Band phase** | Take the 2-D real FFT of z. For 0.012 ≤ fₓ ≤ 0.10 and abs(fᵧ) ≤ 0.22 cycles per grid cell, multiply coefficients by exp(i(0.38 + 0.14m)), with the angle in radians. Use unit multipliers elsewhere. Take the inverse real FFT at the original grid shape and subtract z. |
| **Warp** | Sample z at (y + Δy, x + Δx), where Δx = 2.8 sin(2πy/100 + 0.35m) and Δy = 1.5 sin(2πx/403 + 0.45m), in grid cells. Use bilinear interpolation with nearest-edge extension and subtract z. |

Both Gaussian filters reflect at the grid edge and truncate at four standard deviations. For each recipe, **zero the T residual at the 256 observed sites first**. Then multiply each field’s residual by √(0.0004 / mean(r²)), using the equal-site mean over all 40,300 sites, and add it to z. This keeps all observed temperatures unchanged and fixes the per-field standardized **mean squared error (MSE)** at 0.0004.

Decode the perturbed fields before recomputing Q. In Figures 2a–c, **relative L2** is the standardized residual norm divided by the standardized reference norm. The signed residual maps use one symmetric-log colorbar per displayed field, linear near zero. Dots show 100 × (perturbed Q − reference Q) / abs(reference Q).

### Hot-zone CO burden under controlled degradation

![Signed residuals by operation and field, with the corresponding change in Hot-zone CO burden](figures/02_control_hot_co.png)

*Figure 2a. Smoothing gives the largest reduction, with residuals along the hot interface. Q changes by −4.97% to −0.97% at the matched field error budget.* [PDF master](figures/02_control_hot_co.pdf)

### Methane–temperature segregation under controlled degradation

![Signed residuals by operation and field, with the corresponding change in Methane–temperature segregation](figures/02_control_fuel_segregation.png)

*Figure 2b. Shared noise changes segregation by just 0.03%. Smoothing has the largest effect. Q changes by −1.31% to −0.03% at the matched field error budget.* [PDF master](figures/02_control_fuel_segregation.pdf)

### Speed-weighted temperature excess under controlled degradation

![Signed residuals by operation and field, with the corresponding change in Speed-weighted temperature excess](figures/02_control_moving_excess.png)

*Figure 2c. Smoothing and phase shifts give the largest drops. Q changes by −4.94% to −0.94% at the matched field error budget.* [PDF master](figures/02_control_moving_excess.pdf)

**Equal field errors can produce different physical errors.** On frame 8043, convolution changes all three quantities more than warp. Check another reference condition before generalizing that ordering. [Matched error budgets and measured effects](evidence/controlled_degradation.csv)

## 2. Compare pretrained field accuracy and physical accuracy

Evaluate pretrained checkpoints on matching conditions. Record errors for each input field and for Q to establish the **pretrained baseline**.

Figures 3–4 order models by **pooled five-field MSE**, averaged over native area, 100 VALIDATION frames and five TRAIN-standardized fields. Map **RMSE** is the square root of field MSE in decoded units. Pressure shares one scale of 100–132 in thousands of decoded units.

For ensembles, score the mean field for field error. Calculate Q on each member before averaging the estimates. **MAE** is the mean absolute difference from reference Q across frames.

![Five native fields for the reference and seven pretrained models, with common field color scales and RMSE labels](figures/03_pretrained_atlas.png)

*Figure 3. Frame 8043 is the lower-median VALIDATION frame by reference hot-zone CO burden. The labels under model names report pooled standardized MSE across the panel. Labels within maps report field RMSE on this frame.* [PDF master](figures/03_pretrained_atlas.pdf)

![Five native fields for the reference and before and after post-training for DeepONet, MIMONet and MLP-RBF](figures/03_paired_atlas.png)

*Figure 3b. Frame 8043. All three backbones use their exact epoch-5000 source and epoch-2000 child. Labels report native-area RMSE in decoded field units.* [PDF master](figures/03_paired_atlas.pdf)

| Pretrained model | Five-field MSE | Hot CO MAE × 10³ | Segregation MAE | Speed-weighted excess MAE |
|---|---:|---:|---:|---:|
| GeoFNO | 0.354 | 0.4265 | 0.5277 | 355.7 |
| DeepONet | 0.365 | 1.905 | 2.908 | 439.2 |
| Latent FM | 0.420 | 0.477 | 0.7692 | 403.9 |
| MLP-RBF | 0.426 | 1.744 | 2.782 | 662.5 |
| Coverage FFM | 0.443 | 0.3516 | 0.3811 | 249.4 |
| Senseiver | 0.460 | 1.872 | 2.634 | 518 |
| MIMONet | 0.562 | 2.289 | 3.684 | 738.3 |

**GeoFNO has the lowest pretrained field MSE.** The lowest pretrained readout MAEs come from Coverage FFM for hot-zone CO burden, Coverage FFM for methane–temperature segregation, Coverage FFM for speed-weighted temperature excess.

### When both constituent fields are better

A pair is **eligible** when one model has lower MSE in every constituent field. A **reversal** occurs when that model has higher error in Q. Count reversals within each frame and again using pooled MSEs and MAEs.

| Quantity | Within-frame reversals / eligible | Pooled reversals / eligible |
|---|---:|---:|
| Hot-zone CO burden | 295 / 1383 | 0 / 13 |
| Methane–temperature segregation | 347 / 1861 | 1 / 19 |
| Speed-weighted temperature excess | 289 / 1219 | 2 / 14 |

In Figure 4, **map RMSE** scores the local joint contribution and **constituent RMSE** scores each input field. The distance from each dot to the reference line is the absolute error in Q. [Framewise comparisons](evidence/pretrained_readouts.csv) · [Reversal counts](evidence/pretrained_reversal_counts.csv) · [Reversal cases](evidence/pretrained_reversals.csv)

### Hot-zone CO burden across fixed models

![Pretrained contribution maps, integrated estimates and constituent RMSEs for Hot-zone CO burden](figures/04_pretrained_hot_co.png)

*Figure 4a. Senseiver has lower RMSE than GeoFNO in both constituent fields on frame 8043. Its Q error is 2.794 versus 0.2551. The burden is underestimated.* [PDF master](figures/04_pretrained_hot_co.pdf)

### Methane–temperature segregation across fixed models

![Pretrained contribution maps, integrated estimates and constituent RMSEs for Methane–temperature segregation](figures/04_pretrained_fuel_segregation.png)

*Figure 4b. Senseiver has lower RMSE than GeoFNO in both constituent fields on frame 8043. Its Q error is 2.779 versus 0.05081.* [PDF master](figures/04_pretrained_fuel_segregation.pdf)

### Speed-weighted temperature excess across fixed models

![Pretrained contribution maps, integrated estimates and constituent RMSEs for Speed-weighted temperature excess](figures/04_pretrained_moving_excess.png)

*Figure 4c. Senseiver has lower RMSE than Coverage FFM in both constituent fields on frame 8043. Its Q error is 609.4 versus 86.44.* [PDF master](figures/04_pretrained_moving_excess.pdf)

Reversals occur in 19%–24% of eligible frame comparisons. 3 reversals remain after pooling.

## 3. Measure what changes in multiphysics coherence

Compare each post-trained checkpoint with its **exact pretrained parent** using matched observations and a fixed diagnostic. Report field RMSE alongside the coherence scores.

The combustion diagnostic uses a 24 × 96 area-averaged grid and four TRAIN-standardized pairs (CH₄–T, CO–T, T–U₁ and T–p). It scores each prediction against the reference, then averages over members and pairs per frame.

| Family | What the snapshot shows | How the score is calculated |
|---|---|---|
| **State** | **Joint distributions.** A mixed quantile is an area percentile of a combined field, such as (a + b) / √2 in Figure 6. | RMS quantile discrepancy over sum and difference directions. |
| **Scale** | **Spatial alignment.** Low bands capture broad patterns. High bands capture finer ones. Signed alignment is the normalized inner product of the paired field coefficients within a band. | Mean absolute alignment difference over four bands. |
| **Shape** | **Joint topology.** A sublevel region contains sites where both fields fall below or equal the threshold. Figure 6 counts connected components (H0) as the threshold changes. | Average bottleneck distance for components and holes (H1), based on the thresholds at which features appear and disappear. |

Field RMSE pools squared errors across area, frames and members before taking the root. In Figures 5, 8a and 8d, **positive reduction means lower error**. Whiskers show 95% intervals from resampling ten matched 10-frame blocks per split.

![State, Scale and Shape error reductions with paired block intervals on TRAIN and VALIDATION](figures/05_coherence_summary.png)

*Figure 5. Models with lower VALIDATION score after post-training by family. State 7/7, Scale 4/7, Shape 7/7.* [PDF master](figures/05_coherence_summary.pdf)

| Model | TRAIN State / Scale / Shape reduction | VALIDATION State / Scale / Shape reduction | Highest VALIDATION field RMSE change |
|---|---|---|---|
| Senseiver | +32.5% / +6.4% / +7.4% | +5.9% / +11.4% / +3.2% | Temperature, +4.81% |
| Coverage FFM | +33.9% / +0.6% / +13.0% | +11.4% / +5.7% / +7.9% | Axial velocity, +0.31% |
| GeoFNO | +19.3% / −6.1% / +12.6% | +2.4% / −0.3% / +4.4% | CO, +4.70% |
| Latent FM | +21.1% / −7.0% / −2.9% | +25.2% / −11.7% / +5.0% | CO, -0.17% |
| DeepONet | +10.8% / −3.8% / +4.5% | +12.1% / −1.0% / +3.2% | Methane, +2.24% |
| MIMONet | +10.9% / +8.4% / +7.3% | +11.6% / +6.4% / +3.8% | Methane, +1.70% |
| MLP-RBF | +10.7% / +2.4% / +2.7% | +9.1% / +5.4% / +2.1% | Pressure, +1.46% |

### Field retention on VALIDATION

| Model | CH₄ RMSE change | CO RMSE change | Temperature RMSE change | Axial velocity RMSE change | Pressure RMSE change |
|---|---:|---:|---:|---:|---:|
| Senseiver | +0.69% | +3.78% | +4.81% | +3.43% | +4.40% |
| Coverage FFM | −0.86% | +0.30% | −0.14% | +0.31% | −3.07% |
| GeoFNO | +1.51% | +4.70% | +1.49% | +1.32% | +1.62% |
| Latent FM | −6.58% | −0.17% | −5.29% | −3.32% | −11.45% |
| DeepONet | +2.24% | +1.13% | +2.22% | +2.03% | +1.26% |
| MIMONet | +1.70% | +1.01% | +1.66% | +0.68% | −0.43% |
| MLP-RBF | +0.93% | +1.14% | +0.62% | +0.57% | +1.46% |

Positive field changes indicate deterioration. MLP-RBF gives up 0.57%–1.46% RMSE across all five fields while improving the three physical quantities in Figure 8d. 0 of 35 exceed +5% on this panel. This descriptive RMSE check differs from the TRAIN MSE feedback tolerance. Latent FM warrants caution. Its original two-member review recorded CO RMSE up 7.29%, while this four-member panel gives a different estimate. Preserve the original failed retention decision under its own sampling rule.

### What the descriptors look like on one frame

![Temperature and axial-velocity quantiles, spectral alignment and component counts on the same frame for all seven models](figures/06_coherence_snapshot.png)

*Figure 6. Frame 8024 compares the T–U₁ descriptors. Ensemble curves are member averages. The full panel and frequency breakdown in Section 6 determine how representative this frame is.* [PDF master](figures/06_coherence_snapshot.pdf)

[Snapshot values](evidence/coherence_snapshot.csv) · [Scores and intervals](evidence/coherence_summary.csv) · [Per-pair scores](evidence/coherence_member_pair_scores.csv) · [Field RMSEs](evidence/field_fidelity.csv)

### Which changes accumulate across checkpoints?

![Senseiver State, Scale and Shape scores at five post-training ages, normalized to their pretrained values](figures/07_senseiver_history.png)

*Figure 7. Scores are divided by their pretrained values at epoch 0. State and Shape improve by epoch 100. Scale initially worsens, then improves through epoch 2000.* [PDF master](figures/07_senseiver_history.pdf)

Lower VALIDATION scores by family are **State 7/7, Scale 4/7, Shape 7/7**. [Senseiver milestone scores](evidence/senseiver_coherence_history.csv)

## 4. Independent physical consequences

A physical measurement can sit outside the training objective while still being selected on VALIDATION. We compare 23 measurements spanning five families. Each cell is 100 × (1 − post MAE / pre MAE) for the scalar time series. Twelve measurements improve across all seven models.

![Seven model comparisons for 23 quantities in five families, with seven-model medians](figures/08_cross_model.png)

*Figure 8a. Each cell compares a child with its own parent on 100 VALIDATION frames. Positive values mean lower MAE. A dot marks a paired 95% block interval excluding zero in either direction. Bars give the median of the seven model-specific reductions.* [PDF master](figures/08_cross_model.pdf)

[Definitions](evidence/panel_definitions.csv) · [Absolute MAEs and intervals](evidence/panel_effects.csv) · [Framewise estimates](evidence/panel_traces.csv)

### How consistently does each model improve?

State and Shape errors fall in every model. Scale and the physical measurements separate the models more clearly. The first table combines the common VALIDATION diagnostics in Section 3 with the 23 physical measurements. Positive percentages denote lower error throughout this table.

| Model | State | Scale | Shape | Median MAE drop | Lower MAE | After centering |
|---|---:|---:|---:|---:|---:|---:|
| Senseiver | +5.9% | +11.4% | +3.2% | +41.4% | 21/23 | 15/23 |
| Coverage FFM | +11.4% | +5.7% | +7.9% | +10.2% | 21/23 | 19/23 |
| GeoFNO | +2.4% | -0.3% | +4.4% | +12.8% | 22/23 | 18/23 |
| Latent FM | +25.2% | -11.7% | +5.0% | +4.7% | 13/23 | 11/23 |
| DeepONet | +12.1% | -1.0% | +3.2% | +12.8% | 19/23 | 17/23 |
| MIMONet | +11.6% | +6.4% | +3.8% | +18.9% | 21/23 | 18/23 |
| MLP-RBF | +9.1% | +5.4% | +2.1% | +15.9% | 21/23 | 18/23 |

**How to read the counts.** The median weights each row equally, including related variants. The last column counts reductions after removing each series’ time mean. A large gap suggests that removing offsets changes the assessment. These counts depend on the selected rows and their spacing.

| Model | Amount | Association | Allocation | Geometry | Spatial change | Clear gains / losses |
|---|---:|---:|---:|---:|---:|---:|
| Senseiver | 5/5 | 3/4 | 3/4 | 5/5 | 5/5 | 19 / 0 |
| Coverage FFM | 5/5 | 4/4 | 4/4 | 4/5 | 4/5 | 11 / 0 |
| GeoFNO | 5/5 | 3/4 | 4/4 | 5/5 | 5/5 | 17 / 0 |
| Latent FM | 3/5 | 2/4 | 3/4 | 3/5 | 2/5 | 9 / 6 |
| DeepONet | 4/5 | 4/4 | 4/4 | 3/5 | 4/5 | 17 / 2 |
| MIMONet | 5/5 | 3/4 | 4/4 | 5/5 | 4/5 | 20 / 1 |
| MLP-RBF | 4/5 | 4/4 | 4/4 | 5/5 | 4/5 | 19 / 1 |

The five family columns count lower MAEs. The final column counts paired intervals entirely above and below zero across all 23 rows. Intervals spanning zero are omitted from both counts.

**GeoFNO and Latent FM.** GeoFNO improves on 22 rows while its small Scale change of −0.3% has an interval spanning zero. Latent FM improves on 13 rows, including a 67.0% drop in CO fluctuation contrast error. Its Scale error rises by 11.7% and its signed pressure–velocity increment error increases more than fivefold. The Scale observer uses four temperature pairs, so these two losses concern different relationships.

**Coverage FFM and MLP-RBF.** Both improve on 21 rows. Only 11 intervals for Coverage FFM lie entirely above zero, compared with 19 for MLP-RBF. Yet Coverage FFM achieves the smaller final speed-weighted temperature error (207 versus 539). Compare absolute errors before drawing a conclusion about suitability for an application.

**Field retention.** None of the 35 field RMSEs rises by more than 5% on this panel. Senseiver gives up 4.81% on temperature and GeoFNO gives up 4.70% on CO. The field, structural and physical results describe distinct tradeoffs.

[Model and family summary](evidence/model_synthesis.csv) · [All panel effects](evidence/panel_effects.csv)

### What changes when temperature leaves the formula?

All models still receive 256 temperature observations. We can ask whether two **unobserved outputs** agree with one another in a physically meaningful way. For example, does the reconstruction place large CO fluctuations on the correct side of a methane threshold?

The table gives one example per family using two unobserved fields. Medians give each of the seven models equal weight. The last column gives the median temporal correlation between the post-trained estimate and the reference. It measures tracking even when a systematic offset remains.

| Family | Measurement | MAE drop | Intervals above zero | Median r |
|---|---|---:|---:|---:|
| Amount | CO weighted by absolute axial velocity | 17.9% | 7/7 | 0.70 |
| Association | Methane departures and CO-rich sites | 12.5% | 6/7 | 0.94 |
| Allocation | CO fluctuation contrast by methane regime | 24.1% | 7/7 | 0.92 |
| Geometry | Pressure-weighted shift of the CO center | 9.6% | 4/7 | 0.75 |
| Spatial change | Magnitude of velocity–pressure increments | 31.1% | 7/7 | 0.33 |

**Amount and geometry.** The mean of C × abs(U) weights CO mass fraction by axial speed, without density or direction. For geometry, compute the streamwise center of positive CO weighted by absolute pressure departure and subtract the center of positive CO alone. This isolates the displacement introduced by pressure weighting.

**Spatial change.** At 5% of the transverse span, averaging abs(ΔU × Δp) gives lower MAE in all seven models. Only two retain a gain after temporal centering. The signed product improves in just two models and worsens by 428% in Latent FM. A closer estimate of magnitude leaves the direction of joint changes unresolved.

**How much does selection matter?**

To compare on equal terms, apply the same 19 operators to all ten field pairs. These are the operators with defined relative comparisons across the entire panel. Every operator–pair–model combination receives equal weight. The table includes failures and gives pooled medians.

| Pair set | Pairs | Lower MAE | Median reduction |
|---|---:|---:|---:|
| Includes temperature | 4 | 419/532 (78.8%) | 8.5% |
| Two unobserved fields | 6 | 571/798 (71.6%) | 4.8% |

Gains extend to unobserved pairs, with smaller typical reductions. Field identity and sensor coverage vary together, so the difference cannot isolate the effect of observing temperature. Related operators and models share a trajectory. These counts describe coverage.

[Matched comparisons](evidence/matched_operators.csv) · [By family](evidence/matched_comparison.csv) · [Eight candidates across six pairs](evidence/shortlist.csv)

### Where does CO fluctuate relative to methane?

**Allocation.** Let M and C be methane and CO mass fractions. A prime subtracts the current area-weighted plane mean. Split each plane at the TRAIN-derived methane mass fraction m₀ = 0.027583. Compare the average squared CO departure in the two regions.

**Q = mean(C′² where M < m₀) − mean(C′² where M ≥ m₀).**

Positive Q places stronger fluctuations in methane-poor gas. Both terms use the same whole-plane CO mean. Each regional average uses its own area denominator.

**Association.** Compute the spatial correlation of abs(M′) with the indicator C′ > 0. Positive values place larger methane departures at CO-rich sites. The two reference curves correlate at 0.945 on this window and provide closely related evidence.

![Reference, parent and child estimates of CO fluctuation contrast and methane association for all seven models](figures/species_curves.png)

*Figure 8b. Left, squared mass fraction. Right, dimensionless spatial correlation. Axes are shared down each column. Curves show all 100 VALIDATION frames without smoothing. DeepONet, MIMONet and MLP-RBF still underestimate the early contrast.* [PDF master](figures/species_curves.pdf)

The contrast improves by 9.3–67.0% across models. Post-training temporal correlations range from 0.757 to 0.951. All seven gains survive removing any one of the ten chronological blocks. For association, every temporal correlation exceeds 0.88 but only four models improve after removing temporal means.

### Which field accounts for the gain?

Hold the reference fixed. Starting from each pretrained pair, replace only methane, only CO, then both with their post-trained predictions. Recompute the region masks and CO departures for every combination. For ensembles, pair corresponding members and average the resulting quantities before scoring.

![MAE changes when swapping methane, CO or both and after removing temporal offsets in each series](figures/joint_replacement.png)

*Figure 8c. Left, each bar uses the original parent as baseline. Right, subtract the separate time means of the reference, parent and child series before recomputing the paired MAE reduction. Spatial centering in Q is unchanged.* [PDF master](figures/joint_replacement.pdf)

**Senseiver and Coverage FFM depend on the pairing.** Replacing methane alone increases MAE by 32.8% and 65.0%, respectively. Replacing CO alone also raises error. Updating both fields lowers error by 24.1% and 36.6%. In MLP-RBF, replacing CO alone already gives 9.29% compared with 9.33% for both. The mixed predictions diagnose compatibility. They do not identify which training term caused a change.

**Temporal bias matters.** The centered contrast improves in all seven models, by 2.5–34.1%. Senseiver falls from 24.1% to 2.5% after centering, so much of its gain concerns the average level. Latent FM retains a 34.1% reduction.

**Threshold sensitivity.** Moving the methane threshold to 80% or 120% of its original value gives median reductions of 24.8% and 24.3%. At both settings all seven paired intervals stay above zero. Dividing Q by the plane CO variance at the original threshold gives a 20.1% median reduction, but only three centered series improve. Amplitude and spatial allocation both merit explicit checks.

[Replacement errors](evidence/joint_replacement.csv) · [Threshold and normalization checks](evidence/thresholds.csv)

### Three quantities across TRAIN and VALIDATION

For these three quantities, all 21 VALIDATION MAEs decrease. Eighteen paired intervals lie above zero. Coverage FFM hot CO and segregation and Latent FM hot CO span zero.

An **independent physical quantity** sits outside the coherence objective. Reserve the primary quantity from checkpoint selection in prospective comparisons. Score its member-averaged estimate in physical units. The bar chart summarizes MAE changes and the traces locate those changes in individual episodes.

![TRAIN and VALIDATION MAE reductions for the three physical quantities and all seven models](figures/08_physical_summary.png)

*Figure 8d. Lower VALIDATION point-estimate MAE by readout. Hot-zone CO burden 7/7, Methane–temperature segregation 7/7, Speed-weighted temperature excess 7/7. Whiskers show paired block intervals.* [PDF master](figures/08_physical_summary.pdf)

| Model and split | Hot CO burden | CH₄–T segregation | Speed-weighted excess |
|---|---:|---:|---:|
| Senseiver TRAIN | +64.1% | +56.2% | +50.4% |
| Senseiver VALIDATION | +52.8% | +44.9% | +46.6% |
| Coverage FFM TRAIN | +8.5% | +67.9% | +37.0% |
| Coverage FFM VALIDATION | +8.9% | +7.5% | +17.1% |
| GeoFNO TRAIN | +56.4% | +35.9% | +34.7% |
| GeoFNO VALIDATION | +45.1% | +29.6% | +16.3% |
| Latent FM TRAIN | +27.1% | +65.0% | +25.4% |
| Latent FM VALIDATION | +18.3% | +50.7% | +43.5% |
| DeepONet TRAIN | +41.8% | +50.9% | +32.4% |
| DeepONet VALIDATION | +38.2% | +50.3% | +35.4% |
| MIMONet TRAIN | +41.8% | +33.2% | +37.4% |
| MIMONet VALIDATION | +34.6% | +35.2% | +27.6% |
| MLP-RBF TRAIN | +40.4% | +42.2% | +35.7% |
| MLP-RBF VALIDATION | +28.0% | +32.1% | +18.7% |

For speed-weighted excess, **Senseiver has the largest percentage reduction** (518 to 277), and **Coverage FFM has the lowest post-training MAE** (207).

DeepONet and MIMONet reduce all three readout MAEs on VALIDATION. The paired block intervals for those six reductions lie above zero. Their endpoint speed-weighted excess MAEs are 283.6 and 534.8, respectively. The reductions therefore coexist with substantial differences in absolute accuracy.

### Trace the change across the split boundary

White marks TRAIN and shading marks VALIDATION. All four plates for each quantity share a reference and y-scale. Labels give before → after MAE.

### Hot-zone CO burden over 200 frames (Senseiver and Coverage FFM)

![Reference and paired Senseiver and Coverage FFM predictions of Hot-zone CO burden](figures/09_physical_hot_co.png)

*Figure 9a, part 1 of 4. VALIDATION MAE reduction with 95% paired block interval in percent. Senseiver +52.8% [48.2, 58.2], Coverage FFM +8.9% [-4.2, 23.0].* [PDF master](figures/09_physical_hot_co.pdf)

### Hot-zone CO burden over 200 frames (GeoFNO and Latent FM)

![Reference and paired GeoFNO and Latent FM predictions of Hot-zone CO burden](figures/09_physical_hot_co_continued.png)

*Figure 9a, part 2 of 4. VALIDATION MAE reduction with 95% paired block interval in percent. GeoFNO +45.1% [38.9, 51.5], Latent FM +18.3% [-14.5, 37.7].* [PDF master](figures/09_physical_hot_co_continued.pdf)

### Hot-zone CO burden over 200 frames (DeepONet and MIMONet)

![Reference and paired DeepONet and MIMONet predictions of Hot-zone CO burden](figures/09_physical_hot_co_deeponet_mimonet.png)

*Figure 9a, part 3 of 4. VALIDATION MAE reduction with 95% paired block interval in percent. DeepONet +38.2% [34.3, 43.6], MIMONet +34.6% [31.5, 38.5].* [PDF master](figures/09_physical_hot_co_deeponet_mimonet.pdf)

### Hot-zone CO burden over 200 frames (MLP-RBF)

![Reference and paired MLP-RBF predictions of Hot-zone CO burden](figures/09_physical_hot_co_mlp_rbf.png)

*Figure 9a, part 4 of 4. VALIDATION MAE reduction with 95% paired block interval in percent. MLP-RBF +28.0% [25.2, 31.4].* [PDF master](figures/09_physical_hot_co_mlp_rbf.pdf)

### Methane–temperature segregation over 200 frames (Senseiver and Coverage FFM)

![Reference and paired Senseiver and Coverage FFM predictions of Methane–temperature segregation](figures/09_physical_fuel_segregation.png)

*Figure 9b, part 1 of 4. VALIDATION MAE reduction with 95% paired block interval in percent. Senseiver +44.9% [41.4, 48.6], Coverage FFM +7.5% [-8.6, 28.4].* [PDF master](figures/09_physical_fuel_segregation.pdf)

### Methane–temperature segregation over 200 frames (GeoFNO and Latent FM)

![Reference and paired GeoFNO and Latent FM predictions of Methane–temperature segregation](figures/09_physical_fuel_segregation_continued.png)

*Figure 9b, part 2 of 4. VALIDATION MAE reduction with 95% paired block interval in percent. GeoFNO +29.6% [23.0, 36.5], Latent FM +50.7% [18.5, 69.0].* [PDF master](figures/09_physical_fuel_segregation_continued.pdf)

### Methane–temperature segregation over 200 frames (DeepONet and MIMONet)

![Reference and paired DeepONet and MIMONet predictions of Methane–temperature segregation](figures/09_physical_fuel_segregation_deeponet_mimonet.png)

*Figure 9b, part 3 of 4. VALIDATION MAE reduction with 95% paired block interval in percent. DeepONet +50.3% [48.0, 52.8], MIMONet +35.2% [32.0, 38.5].* [PDF master](figures/09_physical_fuel_segregation_deeponet_mimonet.pdf)

### Methane–temperature segregation over 200 frames (MLP-RBF)

![Reference and paired MLP-RBF predictions of Methane–temperature segregation](figures/09_physical_fuel_segregation_mlp_rbf.png)

*Figure 9b, part 4 of 4. VALIDATION MAE reduction with 95% paired block interval in percent. MLP-RBF +32.1% [29.7, 35.2].* [PDF master](figures/09_physical_fuel_segregation_mlp_rbf.pdf)

### Speed-weighted temperature excess over 200 frames (Senseiver and Coverage FFM)

![Reference and paired Senseiver and Coverage FFM predictions of Speed-weighted temperature excess](figures/09_physical_moving_excess.png)

*Figure 9c, part 1 of 4. VALIDATION MAE reduction with 95% paired block interval in percent. Senseiver +46.6% [31.5, 57.3], Coverage FFM +17.1% [9.6, 24.9].* [PDF master](figures/09_physical_moving_excess.pdf)

### Speed-weighted temperature excess over 200 frames (GeoFNO and Latent FM)

![Reference and paired GeoFNO and Latent FM predictions of Speed-weighted temperature excess](figures/09_physical_moving_excess_continued.png)

*Figure 9c, part 2 of 4. VALIDATION MAE reduction with 95% paired block interval in percent. GeoFNO +16.3% [13.1, 20.2], Latent FM +43.5% [30.1, 56.3].* [PDF master](figures/09_physical_moving_excess_continued.pdf)

### Speed-weighted temperature excess over 200 frames (DeepONet and MIMONet)

![Reference and paired DeepONet and MIMONet predictions of Speed-weighted temperature excess](figures/09_physical_moving_excess_deeponet_mimonet.png)

*Figure 9c, part 3 of 4. VALIDATION MAE reduction with 95% paired block interval in percent. DeepONet +35.4% [26.5, 41.9], MIMONet +27.6% [23.3, 32.2].* [PDF master](figures/09_physical_moving_excess_deeponet_mimonet.pdf)

### Speed-weighted temperature excess over 200 frames (MLP-RBF)

![Reference and paired MLP-RBF predictions of Speed-weighted temperature excess](figures/09_physical_moving_excess_mlp_rbf.png)

*Figure 9c, part 4 of 4. VALIDATION MAE reduction with 95% paired block interval in percent. MLP-RBF +18.7% [16.9, 21.0].* [PDF master](figures/09_physical_moving_excess_mlp_rbf.pdf)

[Absolute errors and intervals](evidence/physical_summary.csv) · [All traces](evidence/physical_traces.csv)

## 5. What changed at epoch 2000?

Coverage FFM uses the smooth Euler-8 run initialized from the materialized EMA parent. GeoFNO uses the stronger CO feedback run. MLP-RBF uses the paired fidelity run. Each column below gives absolute VALIDATION error, with lower values preferred. The final column compares epoch 2000 directly with epoch 1000. Hot CO is multiplied by 1,000.

| Model | Measure | Source | Epoch 1000 | Epoch 2000 | Later reduction |
|---|---|---:|---:|---:|---:|
| Coverage FFM | State | 0.201 | 0.1887 | 0.1782 | +5.6% |
| Coverage FFM | Scale | 0.07282 | 0.0661 | 0.06869 | −3.9% |
| Coverage FFM | Shape | 0.5703 | 0.5284 | 0.525 | +0.6% |
| Coverage FFM | Hot CO | 0.3516 | 0.3369 | 0.3201 | +5.0% |
| Coverage FFM | Segregation | 0.3811 | 0.3575 | 0.3526 | +1.4% |
| Coverage FFM | Speed × excess | 249.4 | 213.4 | 206.7 | +3.1% |
| GeoFNO | State | 0.1833 | 0.1773 | 0.1789 | −0.9% |
| GeoFNO | Scale | 0.06614 | 0.06841 | 0.06633 | +3.0% |
| GeoFNO | Shape | 0.5954 | 0.5695 | 0.5695 | +0.0% |
| GeoFNO | Hot CO | 0.4265 | 0.2613 | 0.2341 | +10.4% |
| GeoFNO | Segregation | 0.5277 | 0.3633 | 0.3716 | −2.3% |
| GeoFNO | Speed × excess | 355.7 | 294.6 | 297.6 | −1.0% |
| MLP-RBF | State | 0.288 | — | 0.2616 | — |
| MLP-RBF | Scale | 0.131 | — | 0.124 | — |
| MLP-RBF | Shape | 0.7228 | — | 0.7078 | — |
| MLP-RBF | Hot CO | 1.744 | — | 1.257 | — |
| MLP-RBF | Segregation | 2.782 | — | 1.889 | — |
| MLP-RBF | Speed × excess | 662.5 | — | 538.6 | — |

Coverage FFM improves all three physical estimates further, while its Scale reduction falls from 9.22% to 5.67%. GeoFNO narrows its Scale deficit from 3.44% to 0.30% and improves hot CO further. Segregation and speed-weighted excess give up some of their earlier gain.

MLP-RBF improves all six point estimates relative to its own source. Only the two replaced milestones have an earlier comparison here. [Matched age table](evidence/age_comparison.csv)

### How much training did the endpoints represent?

| Model | Seconds / epoch | Training h | Reporting h | Epoch wall h | TRAIN ρ error, first → last 100 epochs |
|---|---:|---:|---:|---:|---:|
| Senseiver | 37.01 | 20.36 | 0.20 | 20.56 | 0.0381 → 0.0346 |
| Coverage FFM | 97.45 | 53.96 | 0.18 | 54.14 | 0.0157 → 0.0136 |
| GeoFNO | 20.13 | 10.99 | 0.19 | 11.18 | 0.0425 → 0.0401 |
| Latent FM | 5.14 | 2.58 | 0.28 | 2.86 | 0.1235 → 0.1119 |
| DeepONet | 7.65 | 4.07 | 0.18 | 4.25 | 0.1494 → 0.1436 |
| MIMONet | 8.02 | 4.28 | 0.18 | 4.46 | 0.1790 → 0.1748 |
| MLP-RBF | 7.76 | 4.16 | 0.15 | 4.31 | 0.2097 → 0.2038 |

These historical timers cover 2,000 completed epochs per row, including callbacks. They exclude setup, pauses, failed attempts and separate assessment. DeepONet and MIMONet include the inherited 500 epochs. Device, batch exposure and controller settings vary. Use these times for budgeting only. This update added no training. [Timing and logged components](evidence/duration.csv)

## 6. Where does Scale deteriorate?

The sampled TRAIN alignment component and logged coherence aggregate decrease in every row. The optimizer combines family gradients with fidelity feedback. The aggregate log is a diagnostic. Three measurements answer different questions.

![Bandwise changes in alignment error under three observation choices](figures/10_scale_audit.png)

*Figure 10. Absolute decreases in alignment error × 1,000 on VALIDATION. Brown indicates deterioration. Pair expansion keeps the raster fixed. The last column also changes the sites, basis, frequency coverage and power floors.* [PDF master](figures/10_scale_audit.pdf)

| Model | Four-pair DCT error | Reduction [95%], % | Ten-pair DCT, % | Ten-pair fit ρ, % | Archived complete Scale, % |
|---|---:|---:|---:|---:|---:|
| Senseiver | 0.1739 → 0.1540 | +11.44 [9.4, 13.3] | +5.47 | +4.90 | — |
| Coverage FFM | 0.0728 → 0.0687 | +5.67 [3.0, 8.5] | +6.27 | +9.74 | — |
| GeoFNO | 0.0661 → 0.0663 | -0.30 [-2.8, 1.9] | +0.35 | -1.56 | +2.3% |
| Latent FM | 0.0809 → 0.0904 | -11.70 [-18.0, -5.9] | -26.91 | -8.37 | — |
| DeepONet | 0.1190 → 0.1202 | -1.05 [-17.5, 12.3] | -24.73 | +2.52 | +28.0% |
| MIMONet | 0.1368 → 0.1281 | +6.37 [3.3, 10.0] | +6.20 | +6.67 | +33.5% |
| MLP-RBF | 0.1310 → 0.1240 | +5.38 [2.5, 8.4] | +7.03 | +7.35 | +23.0% |

The first three reductions use mean absolute member-to-reference alignment error. The last uses the archived complete fixed-query score for four verified single-output runs. Dashes indicate no matched result included. [Observer comparisons](evidence/scale_audit.csv) · [Pairs and bands](evidence/scale_by_pair.csv) · [Complete scores](evidence/archived_scale.csv)

**Latent FM is the strongest warning.** Its four-pair DCT reduction is −11.70% [−18.00, −5.88]. The highest band alone gives −72.80%. Ten-pair DCT and fit-basis alignment also deteriorate. DeepONet changes from an uncertain −1.05% on four pairs to −24.73% [−33.12, −17.42] on ten, even as complete Scale improves 27.98%. GeoFNO is near neutral on this diagnostic. MLP-RBF gains overall but loses 8.44% in the highest band [−16.80, −0.36] for reduction. These within-window intervals are exploratory.

### What to repair first

For fields a and b, let Pₐ and Pᵦ be band powers and Cₐᵦ the signed cross-power. The normalized alignment ρ = Cₐᵦ / √((Pₐ + εₐ)(Pᵦ + εᵦ)) compares direction. Multiplying one field by two can leave ρ nearly unchanged even as cross-power doubles. Near zero power, a small residual can dominate the direction. Both mechanisms matter for physical transfer.

The common DCT uses 24 × 96 area averages, excludes DC and weights four bands equally with a 10⁻¹² floor. Each fitted basis uses 4,096 fixed sites, mass centering, frozen spectral filters and saved floors. Six runs retain 92 modes up to about 10 cycles per archived length unit. Latent FM uses 549 modes up to about 11.7. Hence half of the DCT weight lies above the maximum fitted frequency. Spectral leakage, grid transfer and boundary conventions prevent an exact band correspondence. The fit-basis column isolates the alignment component within each run. The complete archived score includes additional terms including third order. Keep all three views visible.

**First separate measurement error from missing supervision.** On TRAIN references, reconstruct the same known modes on both meshes. Inject controlled relative shifts, a sign flip, joint translation and amplitude rescaling with known boundary handling. Expect a sign reversal for a flipped field and stable alignment under positive rescaling away from the floor. Check phase sensitivity against analytic shifts on periodic controls. Estimate the noise introduced by sampling, interpolation and refinement. Tabulate power, absolute error and supported mass by pair and band. Freeze common physical passbands where these checks agree. Keep unresolved bands as a separate stress test.

**Then test one change at a time.** Retain the frozen comparator. Compare the current family with a version using TRAIN-calibrated power floors and fixed reliability weights derived from reference repeatability. Publish the excluded power and the original unweighted result. Prevent predictions from evading penalties by suppressing amplitude. If amplitude errors remain, test signed cross-power with fixed TRAIN normalization alongside log band powers. Extend the fitted basis only for reproducible fine bands with clear residual error. Score on a separate discretization. Reject modifications that improve their own score alone or violate field retention, State, Shape or the primary physical tolerance.

## 7. Did the spatial relationship improve?

For a product Q = ⟨AB⟩, independently sampling sites from the same area distribution yields I = ⟨A⟩⟨B⟩. The difference Q − I is the signed covariance. For hot CO use A = C and B = H. For speed-weighted excess use A = E and B = abs(U₁). Methane segregation already consists entirely of association. Compute each part within a member, then average members before taking the error. Signed errors add exactly. Their MAEs need not add.

![Paired full and covariance-only reductions for hot CO and speed-weighted excess](figures/11_association.png)

*Figure 11. Both panels use identical prediction arrays and matched resampling blocks. The independent-site subtraction isolates signed spatial association on each frame.* [PDF master](figures/11_association.pdf)

| Reduction in MAE (%) | Hot CO, full | Hot CO, association | Segregation | Speed, full | Speed, association |
|---|---:|---:|---:|---:|---:|
| Senseiver | +52.8 | +53.3 | +44.9 | +46.6 | -7.8 |
| Coverage FFM | +8.9 | +11.2 | +7.5 | +17.1 | +5.9 |
| GeoFNO | +45.1 | +33.3 | +29.6 | +16.3 | +8.0 |
| Latent FM | +18.3 | -13.4 | +50.7 | +43.5 | +26.0 |
| DeepONet | +38.2 | +42.7 | +50.3 | +35.4 | +16.7 |
| MIMONet | +34.6 | +38.4 | +35.2 | +27.6 | +25.9 |
| MLP-RBF | +28.0 | +27.6 | +32.1 | +18.7 | +23.2 |

**The clearest coupling example is methane–temperature segregation.** It measures association directly. Six of seven block intervals lie above zero. For speed-weighted excess, seven full MAEs improve and only two association intervals lie entirely above zero (MIMONet and MLP-RBF). Senseiver gains 46.6% on the full quantity while its association estimate worsens by 7.8% with a wide interval [−63.8%, +30.4%] for reduction. Latent FM shows a similar ambiguity for hot CO. Preserve the application gains and qualify the mechanism.

[Full, independent-site and association errors with paired intervals](evidence/coupling.csv)

### How collaborators can select readouts before seeing gains

1. **Write the physical claim first.** Ask which process, region and scale matter to a decision. Define units, sign, area or volume measure, support, threshold origin and behavior on empty support. Choose one primary and one complementary quantity per mechanism. Keep a negative control. Here all 35 passing rows from 722 explored variants involve T, the observed field. The success counts describe selected examples on a reused panel.
2. **Stress-test the measurement on TRAIN references.** Preserve weighted marginals while breaking alignment with area-preserving permutations or a boundary-valid relative shift. Compare against a joint shift and a matched per-field RMSE perturbation. Plot the local contribution and its integral. Require a response in the intended direction above the mesh and observational noise floor, stable over plausible thresholds. Record support frequency, effective independent episodes and redundancy with existing quantities.
3. **Test whether joint information adds value.** Compare the true series with a TRAIN climatology, a single-field predictor and the independent-site control. For a local reaction u²v, use ⟨u²⟩⟨v⟩ and examine residual covariance. For a three-field transport term ⟨ρuY⟩, break each input in turn and compare against ⟨ρu⟩⟨Y⟩. Check units and flux direction. A plane integral requires the normal velocity and an area factor. Exclude an optimized term from independent evidence.
4. **Freeze before scoring children.** Rank by physical relevance, truth sensitivity, support, stability and distinct information. Check parent headroom versus measurement uncertainty. Keep low-headroom outcomes as retention checks. Record every attempted definition and freeze roles, thresholds and the smallest useful change before comparison. A new definition after observing failure needs a fresh confirmation panel.

If loss falls and a qualified outcome stays poor, inspect the contributing maps and signed decomposition on identical conditions. A flat response to broken alignment diagnoses an insensitive measurement. Equal and opposite local errors suggest regional cancellation. Good TRAIN and weak held-out descriptors suggest limited transfer. Better held-out descriptors alongside worse association on a sensitive readout indicate a gap in the supervised relationships. Keep this last result as a failure of the physical claim, even if another quantity improves.

## 8. What the paper can establish

**What the seven models establish.** The two-species contrast extends the evidence beyond measurements containing temperature. Its centered improvement survives in all seven models. The direction-sensitive increment and the Scale results limit claims about spatial detail. For a prospective study, fix one regional contrast, its threshold and a signed spatial diagnostic before evaluating a new trajectory. Repeat the mixed-field check to distinguish a gain carried by one field from one that depends on the pairing.

**Theory.** Start from a weighted spatial Gram matrix G of field errors. For a linear combination with coefficients c, its squared error is cᵀGc. Per-field MSE identifies the diagonal. Equal marginal errors leave the cross terms free. For a nonlinear product the signed error also contains interactions with the true fields. The matched perturbations and pretrained reversals demonstrate this ambiguity. A shared-site coupling bounds a joint Wasserstein discrepancy from above by the corresponding RMS error. Small field errors still help. Finite projections, bands and filtrations provide partial witnesses of structure. None guarantees an arbitrary physical outcome.

**Method.** Specify a common interface from sparse observations and optional independent noise to decoded fields with a physical measure. Fit normalization, geometry, directions, filters and thresholds on TRAIN. Use full references during fitting and evaluation, with sparse inputs at inference. Keep native differentiable decoding, the source weight view and member policy explicit. Give State, Scale and Shape separate gradients, combine them through ConFIG and document fieldwise fidelity feedback and AdamW updates. Report sampling, loss scales, gradient norms, conflicts and feedback activity. The runs here vary in controller and rollout, including stronger CO control for GeoFNO. They demonstrate portability across implementations. A common training recipe remains to be tested.

**Decisive comparison.** First use one direct model with conflicting Scale evidence and one stochastic model with fine-band deterioration. From each identical parent compare field-only continuation, current repair and one prespecified Scale revision at equal exposure. Keep optimizer, sensors, condition IDs, member seeds, fidelity constraints and age matched. Report realized training and scoring costs. Include a State-plus-Shape ablation if attributing an effect to Scale. For ensembles report mean-field accuracy, member fidelity, spread and a proper distributional score with independent members. Current member-to-reference distances alone cannot establish calibration.

**Argument and decision.** Lead with the equal-error witness and actual pretrained reversals. Follow with a single mechanism and matched controls, then the seven-model table with every failure visible. Put the Scale discrepancy and the independent-site control beside the application curves. For external evidence lock one unseen physical mechanism per dataset before evaluating children. Treat datasets and independent trajectories as replication units. Require retention, improvement in the prespecified held-out structural target and a useful physical gain above uncertainty. Report partial successes separately. A universal guarantee, superiority over extra field training and transfer to new datasets are open questions.

### Common return format for collaborators



| Standardize across cases | Define for each case |
|---|---|
| **Pairing.** Exact parent and child, matched condition IDs and observation inputs, and a fixed inference procedure within each pair. | Sensor operator, layout, noise, missingness, weight view and prediction members. |
| **Scope.** Record which split screened candidates and fix the primary readout before confirmation. Use about 10% of each needed split by default. Report matched counts and prior exposure. | Q, constituent fields, units, sign, support, weights and rules for undefined values. Choose thresholds and normalization from TRAIN where applicable. |
| **Coherence and fidelity.** Fix each State, Scale and Shape diagnostic within the comparison. Report constituent errors separately. | Observer version, field pairs, scales, masks and boundary conditions. Identify any substitute diagnostic. |
| **Uncertainty.** Preserve pairing in every resample. | Use independent trajectories or chronological blocks and report the method and number of units. |

### Results package

| Deliverable | Include |
|---|---|
| **Run record** | Dataset and split IDs, reference and observation manifests, Q definition, control, checkpoints, completed epochs, inference and observer settings. |
| **Condition-level table** | Condition, split, endpoint, metric, reference, estimate, error and availability. Record the ensemble aggregation rule. |
| **Paired summary** | One row per dataset, backbone, split and metric, with absolute errors, paired change, matched count and interval. Report eligible and reversed comparisons where available. |
| **Figures** | Reference-to-Q map and control, pretrained baseline, coherence comparison and paired physical outcome. Use a trace for ordered conditions or paired points otherwise. Save PNG previews and PDF masters. |

**Summary columns**

`dataset_id, backbone, parent_checkpoint, child_checkpoint, split, panel_id, metric_family, metric_id, unit, n_matched, before, after, after_minus_before, reduction_pct, interval_lower_pct, interval_upper_pct, interval_method`

**Reduction** is 100 × (1 − after / before) for lower-is-better metrics. If the baseline is near zero, report the absolute change and leave the percentage unavailable.

**Example.** Senseiver VALIDATION speed-weighted temperature excess MAE goes from 517.97 to 276.64 across 100 matched frames, a reduction of 46.6% [31.5%, 57.3%]. [Summary table](evidence/physical_summary.csv) · [Condition-level estimates](evidence/physical_traces.csv)

**Summarize fidelity, coherence and physical outcomes separately.** To isolate the post-training objective, use a matched-budget continuation from the same checkpoint.
