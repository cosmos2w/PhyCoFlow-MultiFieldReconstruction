# Measurement and artifact index

This working edition uses only the TRAIN and VALIDATION panels. The TRAIN window contains frames 7900–7999, 1.25% of the TRAIN split. VALIDATION contains frames 8000–8099, 10% of the split. Both are consecutive windows around the boundary, chosen in the earlier compact report. Each frame has 256 observed temperatures at matched sites; the model does not receive methane, CO, velocity or pressure observations. Senseiver, Latent FM, DeepONet and MIMONet retain their original matched measurements. The smooth Euler-8 Coverage FFM and GeoFNO SOURCE banks are unchanged. We regenerated only their epoch-2000 descendants. MLP-RBF uses one direct, unclamped prediction from each of its live epoch-5000 SOURCE and epoch-2000 child. FFM uses four common draws per state with the original split-specific seeds. Reference fields and exact sensor IDs were checked against the archived panels.

## Geometry and quantities

The native domain contains 40,300 nodes on a 100 × 403 rectilinear grid with unequal spacing. Plane integration uses normalized native trapezoidal masses. Reference and forecast use their own temperature masks and spatial means. The 2068.4599609375 temperature cut is frozen. Negative predicted CO excursions are preserved in the burden. The joint-cohort atlas shows the ensemble mean fields, in decoded units, and uses mean-member readouts as specified in the report. Relative L2 in the controlled panels uses the equal-site norm of the reference standardized field as its denominator. The atlas labels use decoded units for RMSE and the native area mask. Pressure displays use one fixed 100–132 scale in thousands of decoded units, with colorbar extensions when the scale clips values.

## Exploratory candidate screen

Figure 1b reproduces the MAE chart from `UpdatePlans/_Reports/Senseiver_Coupled_Structures/report.md`, based on Senseiver epochs 4930 and 2000 on VALIDATION frames 8000–8099. The source chart is `figures/mae.{png,pdf}` in that report bundle. The local candidate CSV copies `assessment/physical/validation_summary.csv` under the case-owned Senseiver campaign `cases/turbulent_combustion/runs/senseiver_coupled_structures/`. The `pre` and `post` columns are MAEs in native readout units, `drop/lo/hi` are percentage reduction and paired 95% bounds, `wins` counts smaller absolute frame errors, `r0/r1` are correlations with the reference before and after, and `norm` is post MAE divided by reference IQR.

## Cross-field construction audit

[All 35 historical passes](screen_catalog.csv) · [All Senseiver effects](family_summary.csv) · [Matched traces](family_traces.csv)

The historical row ID is stage number followed by zero-based CSV row. The canonical ID merges duplicate algebra, including opposite signs. Original signals were checked over 100 frames and three states for each merge. Signed and positive-clipped CO are kept separate. The overlap of related reference traces can further reduce independent evidence. The screen flag tests a 40% MAE decrease, 85 improved frames, post correlation ≥ 0.75 and post MAE ≤ 0.65 reference IQR. It does not check redundancy. MAE uses native units and the original ten-block paired resampling protocol.

In the catalog, amount entries imply the full-plane mean of the displayed product. Other means and covariances also use normalized native mass. M, C, T, U and p denote methane and CO mass fractions, temperature, axial velocity and pressure. A prime subtracts the current plane mean. C+ denotes positive CO. H = 1[T > 2068.4599609375], E = max(T − 2068.4599609375, 0), B = 1[U < 0], R = 1[C > mean(C)], L = 1[M < F/2], D = 1 − clip(M/F, 0, 1). F = 0.0551659986376762 is the median of area-weighted 95th percentiles on TRAIN frames 0, 10, …, 7990. Center and sd are the coordinate mean and standard deviation under weights proportional to the specified map times native mass.

The 25, 50 and 100 suffixes indicate transverse offsets in thousandths of the coordinate span. Use linear interpolation at the displaced point, retain only native starting sites with the displaced point inside the domain and renormalize their original masses. The 50 row is the main comparison. For the three extensions in the final rows of the table, the added factor is L, max(−p′,0) or B respectively. The control multiplies the mean of the other contribution by the mean added factor. The residual subtracts that control. The three historical conditional and masked contrasts use the controls in Figure 1c. The word lean in file keys denotes the methane cut only. No equivalence ratio is inferred. All ratios here had positive denominators. On a new dataset mark undefined ratios missing and report matched coverage.

This analysis uses the original Senseiver SOURCE and child, each with one decoded prediction. Code and checks are under `cases/turbulent_combustion/runs/02_Posttrained/_Campaigns/Premise_Readout_Families/operations`. Stages 1–5 are archived in `cases/turbulent_combustion/runs/senseiver_coupled_structures/assessment/physical`. The 722 historical rows exclude the new extensions and their controls. The original three readouts remain the seven-model comparison.

## Controlled degradation protocol

The control frame is selected from reference hot CO burden alone, the lower median of 100 matched VALIDATION frames. All modes start from the same normalized reference. Correlated noise smooths seeded independent normal field values on the index grid. Convolution takes the difference between a Gaussian-smoothed field and the original. Phase rotation takes the real inverse FFT after changing phase in a fixed middle band. Warp displaces index coordinates sinusoidally and evaluates the field by linear interpolation. Shared settings keep the respective random seed or transform parameters common. Field-specific settings change them by field index. Each residual is set to zero at the observed T nodes before being scaled. Every standardized field has equal-site MSE 0.0004 in every candidate and the code asserts exact equality of all observed temperatures. The residual plates show signed decoded constituent fields. Each colorbar is symmetric-log, with one common scale for both recipes and all four operations within the field. Limits use the pooled 99.5th percentile of absolute residuals and the linear central interval is ±2.2% of that limit. Clipping only affects display.

## Common SSS observer

The code converts decoded fields back to the frozen TRAIN-standardized units, then area-averages them into 24 × 96 equal-width physical bins. All bins have nonzero native mass. The four selected pairs are CH₄–T, CO–T, T–U₁ and T–p. These pairs, both joint directions and all bands are scored in every condition. This observer provides a shared downsampled diagnostic for the working synthesis. The original manuscript uses a separate, fuller family specification.

- State projects onto (a + b) / √2 and (a − b) / √2. It uses area weights on the bins and evaluates 100 quantiles from 0.005 through 0.995. The per-pair score is the RMS difference averaged over those two projections and quantiles.
- Scale uses orthonormal two-dimensional discrete cosine coefficients of area-averaged fields. Index (kₓ, kᵧ) maps to frequency sqrt((kₓ / (2 Lₓ))² + (kᵧ / (2 Lᵧ))²) in inverse archived coordinate units. DC is omitted. Bands have edges 0, 4, 12, 40 and infinity. Alignment is the coefficient inner product divided by the geometric mean of band powers, with a 10⁻¹² power floor. The score is mean absolute alignment error across the bands.
- Shape computes persistence of max(a, b) on the same rectangular cubical raster. Its joint sublevel set is the intersection of the two sublevel sets. H0 and H1 distances are computed in TRAIN-standardized threshold units with GUDHI using bottleneck tolerance 0.001. Both dimensions carry equal weight. Snapshot component curves show H0 counts at thresholds from −2.5 to 2.5; the underlying diagrams use the complete filtration.

One score per frame and family averages member-to-reference distances and pair distances. This statistic weights each pair equally. It does not include a member-to-member separation term. The snapshot uses the previously selected frame 8024 for all rows. The Senseiver history scores the same VALIDATION frames at each archived checkpoint after comparing sensor indices and standardized reference fields.

## Aggregation and uncertainty

Application curves average each member's scalar readout. MAE is the arithmetic mean of absolute scalar errors over frames. Field-fidelity RMSE pools decoded, native-area squared errors over members and frames before taking a square root. For the pretrained comparison alone, the field MSE estimand is the area-weighted error of the mean predicted field. A pooled reversal requires both pooled constituent MSEs to be smaller and the physical readout MAE to be larger. The per-frame version applies these inequalities within each frame.

Positive numbers in the change charts are 100 × (1 − after / before). The 95% paired ranges use 10,000 resamples of ten consecutive blocks per split, with replacement and seed 20261210. These describe sensitivity within a fixed trajectory. Earlier metric selection used this VALIDATION window, and these ranges do not adjust for selection or multiplicity. No estimate combines the two splits into one headline score.

## Checkpoint and artifact identities

The case-owned work directory is `cases/turbulent_combustion/runs/02_Posttrained/_Campaigns/Premise_Seven_Model_Epoch2000/`. Its operations directory records the plotting and measurement code. Assessment preserves the intermediate scores, and the published tables below preserve every number cited in the text. DeepONet and MIMONet retain the earlier Premise_Six_Model_Synthesis native banks. The other historical TRAIN source banks are in `cases/turbulent_combustion/runs/coupled_split_boundary_backbones/assessment/`. Original FFM, GeoFNO and Latent FM banks use `cases/turbulent_combustion/runs/coupled_consequences_three_backbones/assessment/` for VALIDATION. Senseiver uses the Round 12 SOURCE and epoch-2000 native banks, and the prior split-boundary CPU archive for TRAIN.

| Model | Pretrained SHA-256 | Post-training SHA-256 |
|---|---|---|
| Senseiver | `d587a1a8d087fa0f45a09e0f6392520ffae8b5b12dacb19f7c2c3d747a3307da` | `08499524b4df7464bf3115045821ca253417f8cb95942775bd4d4dc6af146969` |
| FFM | `aa2b2c2d6e96987c509ef124c02d38b6a5baffbd87af1775c07a32e8475e3bd3` | `1eb1129a55d9a4ce013207c5674760ffaefe5684b32d44405d1505a739cbb3b3` |
| GeoFNO | `3e50b1e36cdba0ef2085c325e1cf481e47d308261a9d57fa2ac3572f486f907c` | `e6ad765af03bcbcdd44aaf57224ef5e0980a404728ff9a424b31293c9e886ecb` |
| Latent FM | `7af412ad890804fe2c741c29342d6fc57c86741bef650b068047d504a7236aec` | `f1e71539590338a23ab7faf129b756e9ac7c66ae8d74412c67ae629e096ecbcf` |
| DeepONet | `d1a275b33f7ff9b5f56e5c9e5a955a4dceaff7dd538ab41427ab1a4d476a4b2a` | `fd5ea2ddd9a39e222ac13175044dad0c70c7d7a9850e39b3f810e1e0b9e99dc9` |
| MIMONet | `71eaa51930dab049f89b2f9c77cb45eaaa23a3db27462b4b81a52b9a59656f2c` | `78dc4b01cead15a2b6995b9b3fcd3a46641b2f9d80a28e9769916ef4755b36d0` |
| MLP RBF | `30b1e59d96d26a0928dff04b28b109bb2e9bb8a1c549b1f41b8a50b920b47c9b` | `b6d1f9ea7f046d77ec89639c5e7c032508b3c816648c51f2a5064b8e592b2652` |

The superseded epoch-1000 checkpoints have SHA-256 hashes `ef5da09a9baae2b5626006d110baf145a8a353afad89945bde75c6e75c7d310c` (Coverage FFM) and `9b6714e59ad566eb54bc68bcc8efcabc11d39a9e65255c6011722535c5642b02` (GeoFNO). The same parents and split windows supply the age comparison. The archived complete Scale column adds the stored third-order term where present. Source values derived from an archived percent change use before = after / (1 − reduction / 100).

### Data tables

| Evidence | File |
|---|---|
| Archived fixed-query complete Scale for four verified children | [CSV](archived_scale.csv) |
| Matched DCT and training-basis alignment results, including all ten field pairs | [CSV](scale_audit.csv) |
| Signed changes of absolute alignment error by pair and frequency band | [CSV](scale_by_pair.csv) |
| Training time covered by retained epoch records | [CSV](duration.csv) |
| Matched comparisons at epochs 1000 and 2000 | [CSV](age_comparison.csv) |
| Per-model separation of the joint contribution and independent-site control | [CSV](coupling.csv) |
| Checkpoint identities for the seven fixed-model rows | [CSV](pretrained_identity.csv) |
| Paired framewise predictions and constituent-field MSE | [CSV](pretrained_readouts.csv) |
| Examples with strictly lower MSE in both fields and worse readout error | [CSV](pretrained_reversals.csv) |
| Counts of eligible comparisons and reversals | [CSV](pretrained_reversal_counts.csv) |
| Seven plotted Senseiver readouts with MAEs, block intervals and screening scores | [CSV](senseiver_candidate_screen.csv) |
| Per-field error budgets and changes in all three quantities | [CSV](controlled_degradation.csv) |
| Shared signed display range and linear central interval for each constituent | [CSV](control_display_scales.csv) |
| Shared pressure limits and per-row display clipping fraction | [CSV](pressure_display_scale.csv) |
| Absolute State, Scale and Shape scores with paired intervals | [CSV](coherence_summary.csv) |
| Memberwise scores for each pair, frame and checkpoint | [CSV](coherence_member_pair_scores.csv) |
| Projected quantile, band alignment and component-count curves | [CSV](coherence_snapshot.csv) |
| Senseiver framewise scores at the five archived ages | [CSV](senseiver_coherence_history.csv) |
| Native pooled member RMSE before and after | [CSV](field_fidelity.csv) |
| Split-boundary readout estimates, matched by frame | [CSV](physical_traces.csv) |
| Absolute and relative readout effects with paired intervals | [CSV](physical_summary.csv) |

[Bundle data and source hashes](manifest.csv)

## Seven-model panel

[Panel definitions](panel_definitions.csv) give chart order and provenance. [Panel summary](panel_summary.csv) gives the median reduction, smallest gain, direction counts and tracking diagnostics across the same seven models for every row. Selection used the VALIDATION trajectory. The evidence combines single-model and multi-model screening, so model counts describe consistency on shared data. [Paired results](panel_effects.csv) contain 161 records. [Traces](panel_traces.csv) contain 16,100 scalar estimates keyed by measurement, model and frame. The CO fluctuation contrast uses methane-poor minus methane-rich throughout the panel, regardless of the internal key.

Pre and post are time-series MAEs. Reduction is 100 × (1 − post / pre). The lo and hi columns are paired 95% percentile endpoints from 10,000 resamples of ten consecutive ten-frame blocks. Better counts frames with smaller error. Stable requires improvement after omitting each block in turn. Temporal Pearson correlations compare each estimate with the reference. Centered gain removes each time series’ own mean first. The intervals are descriptive and unadjusted for screening or multiple comparisons.

[Mixed-field replacements](joint_replacement.csv) hold one species at the parent and take the other from the child. The last column subtracts both single-field gains from the joint gain in percentage points. [Threshold sensitivity](thresholds.csv) multiplies 0.0551659986376762 by cut. Normalized divides the contrast by whole-plane CO variance. The standard cut is 0.5.

[Eight candidates](shortlist.csv) and [model effects](shortlist_effects.csv) cover all six unobserved pairs. Five enter the main chart. Wins and clear count positive reductions and positive lower endpoints. The exploratory benchmark requires seven gains, five or more positive lower endpoints, median gain at least 10% and all temporal correlations at least 0.75. Selection uses this same validation panel.

[Matched operators](matched_operators.csv) and [family totals](matched_comparison.csv) restrict the comparison to 19 operators defined on all ten field pairs. An ordered pair uses its first and second fields as listed. All spatial means use normalized native area weights. High means above the current spatial mean. Departures subtract that mean. For a pair, compute the following quantities.

- Amount uses the mean product of absolute departures.
- Association uses covariance, correlation, covariance of absolute departures and covariance of high indicators.
- Allocation uses each field’s conditional mean and share of squared departures in the other field’s high region.
- Geometry uses the product of absolute departures as weight for the center and standard deviation on both axes.
- Spatial change uses a 5% displacement on each axis, linear interpolation and valid origins. Average the signed increment product, the product divided by both RMS increments and the absolute product.

[Model synthesis](model_synthesis.csv) joins the 23-row counts and medians with VALIDATION coherence reductions and the largest signed field RMSE change. Positive RMSE change indicates deterioration.
