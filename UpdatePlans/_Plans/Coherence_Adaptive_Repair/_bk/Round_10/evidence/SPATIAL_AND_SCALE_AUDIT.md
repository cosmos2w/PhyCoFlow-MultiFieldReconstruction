# Round 10 SpatialShape and Scale audit

Recommend one new spatial recipe: **retain the full PH component, add a smaller TRAIN-calibrated location component, and introduce that component over the same 100-epoch clock as the proposed progressive field-budget release**. Compare it with the otherwise identical progressive PH-only recipe. Preserve the existing location feature map, fair scores, complete Scale observable, member-MSE constraint, fresh parameter-space ConFIG and accelerated executor. This is a correction to a particular mixture and its introduction, not evidence that location-aware coherence is intrinsically ineffective.

This is a planning audit at source commit `ded38d3263e532c8ad4dbbdf1667ef9b24b7c3dc`, dated 2026-11-28. It reads source, completed reports and saved numerical summaries. No model inference, dataset scoring, training, GPU inspection or run monitoring was performed. The numerical window summaries below are arithmetic reductions of the existing Round 9 readout.

## 1. What has and has not been rejected

The [Round 8 report](../../../../../_Reports/Coherence_Adaptive_Repair/_bk/Round_8/report.md) closed two 100-epoch children but retained the positional observer as an engineering option. Round 9 subsequently supplied the missing longer learning comparison: both SpatialShape recipes reached 500 epochs. Their PH scores improved further between epochs 200 and 500, while CO and T eventually exceeded the original 1.10 field-risk point limits. Therefore the current half-sum recipe has adequate evidence against adoption at 500; the broader spatial idea has not received a coefficient-controlled or gradual-introduction test. The [Round 9 final report](../../../../../_Reports/Coherence_Adaptive_Repair/_bk/Round_9/ROUND9_REPORT.md) correctly prefers the PH-focused BaseShape recipe under its declared field and morphology priorities.

| Matched VALIDATION100/J4 result at age 500 | SOURCE | Progressive BaseShape | Progressive SpatialShape |
|---|---:|---:|---:|
| PH attraction / positive separation / fair score | 3.6315 / 0.8744 / 2.7571 | 3.3747 / 0.9568 / 2.4179 | 3.3761 / 0.9414 / 2.4347 |
| Location fair score, divided by frozen TRAIN unit | 11.1061 | 11.5554 | 11.3805 |
| Complete Scale attraction / positive separation / fair score | 2.6972 / 0.4948 / 2.2023 | 2.6547 / 0.3083 / 2.3464 | 2.6319 / 0.3030 / 2.3289 |
| State fair score | 0.3604 | 0.3748 | 0.3674 |
| CO / T member-MSE ratios to matched SOURCE | 1 / 1 | 1.0794 / 1.0832 | 1.1024 / 1.1082 |

These are point estimates in distinct observer units. The spatial package has somewhat better position and Scale point values than progressive BaseShape, but worse PH and field retention; it does not establish a consistent SOURCE-relative location gain. The static contrast also lacks a consistent positional advantage. The final report's fixed temporal-block sensitivity weakens several treatment contrasts, and the same VALIDATION panel has repeatedly supported development and selection. It is not independent confirmation.

The saved `AllShape_Epoch500_Review_v1/JOINT_REVIEW.md` records a useful positive result that a short-run dismissal would miss: PH fair score changes from epoch 200 to 500 by approximately -0.0425 for static SpatialShape and -0.0372 for progressive SpatialShape, with negative paired-frame intervals. The corresponding field cost prevents adoption. This supports one bounded revised recipe; it does not support extending the unchanged recipe indefinitely.

## 2. The active computation, including normalization

The active path is [query_runtime.py](../../../../../../src/phycoflow_reconstruction/coherence/query_runtime.py), [shape_compute.py](../../../../../../src/phycoflow_reconstruction/coherence/shape_compute.py) and [positional_shape.py](../../../../../../src/phycoflow_reconstruction/coherence/positional_shape.py). Legacy `topology/spatial_objective.py` and `spatial_persistence.py` are different implementations and must not be used to describe the Round 8–9 observer.

`query_runtime._shape_grid` applies the existing unit/field transform, fixed rasterization and Gaussian smoothing. `LazyPooledShape._filtration_bank` creates signed self filtrations and the existing max-of-two-field mutual filtrations. Both PH and location consume these same scalar filtrations. The mutual observation retains its coupled-field motivation; replacing it by independent single-field regional losses would change that question.

For a fixed represented distance d and independent conditional members, the implemented fair score is

\[
A_d=J^{-1}\sum_j d(X_j,Z),\qquad
R_d=[J(J-1)]^{-1}\sum_{j<\ell}d(X_j,X_\ell),\qquad S_d=A_d-R_d.
\]

For J2, R is half the single unordered pair distance. Every live member differentiates through both A and R. J1 is a paired-distance mode. Do not change the separation coefficient or member denominator to make a curve look better.

PH uses lower-star cubical diagrams, existing finite-angle sliced diagram distances, fixed raster normalization, frozen TRAIN/SOURCE leaf scales, 0.9 finite plus 0.1 essential contributions, and the retained homology/query weights. Its gradient flows through live critical values with combinatorial pairings fixed locally; ties are nonsmooth. PH is insensitive to some spatial rearrangements that preserve the relevant filtrations' persistence diagrams. That is a reason to add a spatial observation, not to remove the PH component that already improves.

Location is a fixed vector of smooth regional excursion occupancies. For filtration category q, window k and threshold t,

\[
F_{qkt}(f)=\sum_i w_{ki}\,\sigma[(\tau_{qt}-f_{qi})/T_q],\qquad
d_{\rm loc}(x,y)=\|F(x)-F(y)\|_2/\sqrt{KT}.
\]

The eight physical-mass-weighted windows have four-by-two centers and fixed widths 0.22/0.39 in normalized physical axis coordinates. Their masses sum to one individually. Three thresholds per category come from TRAIN reference quantiles 0.2/0.5/0.8; temperature is `max(0.1, (q90-q10)/4)`. Categories pool field identities within each self sign or mutual sign/line category. This provides a common fixed observation; it does not guarantee equal sensitivity for every field or pair.

The location unit is the query-weighted mean SOURCE-to-reference location distance on the TRAIN fitting panel, approximately 0.0063870914. It is not a parameter-gradient normalizer, a variance target or a held-out standard error. PH leaf scales and the location unit are calibrated differently. Normalizing their score values does not make their parameter gradients equally influential. In particular, large normalized held-out location values do not by themselves prove saturation, an invalid unit or a requirement to re-fit on VALIDATION.

The implemented SpatialShape family is exactly

\[
S_{\rm historical\ spatial}=\tfrac12 S_{\rm PH}+\tfrac12 S_{\rm loc}/u_{\rm loc}.
\]

It halves the PH coefficient. The external physical self/mutual and common-prefit coefficients are then applied by the adapter. This is a package contrast, not a pure addition of location at unchanged PH strength. Component records already include these scientific coefficients; do not apply them a second time when reconstructing the family.

## 3. Useful gradients exist; their influence is the open question

For one regional feature, the exact filtration derivative is

\[
\frac{\partial F_{qkt}}{\partial f_{qi}}
=-\frac{w_{ki}}{T_q}\sigma(a_i)[1-\sigma(a_i)],\qquad
\left|\partial F/\partial f_{qi}\right|\le w_{ki}/(4T_q).
\]

This is a live smooth route over window support. It can become small in saturated excursions; the distance has a zero selected subgradient at an exact feature match, and attraction/separation gradients can partially cancel. Those facts do not establish that saturation or cancellation caused Round 9's outcome. Existing positional tests already check a translated smooth feature with a correctly signed nonzero displacement derivative, mask invariance, periodic seams, finite extreme-input gradients and compiled/direct scoring agreement. Reuse those tests and the prior sensitivity evidence; do not create a broad new synthetic qualification programme.

Round 8's one real SOURCE/TRAIN J3 B2 action reports a PH-only row norm of 56.4608. In the historical SpatialShape row, the PH contribution is 28.2304 and the location contribution 83.5271; their vector sum has norm 95.8262. The location-to-PH contribution ratio is about 2.96, although the scalar formula gives them equal coefficients. This demonstrates that scalar-unit calibration need not balance gradients. It does not establish that location dominates throughout B64 learning or explains its held-out field trade-off. The clipping factor and combined ConFIG direction also change.

Fresh ConFIG first constructs three family parameter rows. Normalizing the complete Shape row removes a common positive scalar from its unit direction, whereas changing an internal PH/location coefficient rotates that direction. ConFIG's chosen magnitude and the field-gradient composition still depend on row norms. Keeping the PH coefficient equal to one therefore preserves its explicit coefficient, **not its absolute influence after Shape normalization, ConFIG, clipping or AdamW**. The benefit hypothesis is a conservative rotation of the Shape row and a gradual introduction of that rotation. Consequently, a warmup multiplier on the whole Shape family is not the intended PH-to-spatial continuation. Apply the schedule to location **inside** the Shape row and retain the existing three-family aggregation.

The saved Round 8 action journals show favorable fresh/composed/clipped family products on all 1,200 actions per arm and favorable actual-Adam first-order products on at least 1,199. The Round 9 finite-action diagnosis also found favorable own-draw changes and more limited transfer to independent draws. A new optimizer or claimed widespread direction reversal is not justified by this evidence.

## 4. TRAIN progress and held-out progress are different evidence

The following are epoch-window means of saved **changing-draw TRAIN** component contributions for progressive SpatialShape. They include the historical half weights, existing self/mutual coefficients and sampled query law. They are not directly comparable with the unhalved fixed T256/J4 checkpoint scores above.

| Reporting epochs | PH A / R / S contribution | Location A / R / S contribution | Complete online Scale family scalar |
|---|---:|---:|---:|
| 1–10 | 1.049061 / 0.393707 / 0.655354 | 0.890847 / 0.519383 / 0.371464 | 0.252373 |
| 51–100 | 0.991414 / 0.411027 / 0.580388 | 0.867514 / 0.452574 / 0.414940 | 0.256751 |
| 251–300 | 0.988316 / 0.422629 / 0.565686 | 0.832539 / 0.433591 / 0.398948 | 0.246549 |
| 451–500 | 0.982019 / 0.422901 / 0.559119 | 0.800611 / 0.409958 / 0.390653 | 0.238956 |

Location attraction falls, but early separation falls faster. Its fair contribution improves after the warmup window without returning below the first ten epochs' mean. PH separation instead rises. Both static SpatialShape and progressive SpatialShape have lower late online Scale values, while complete held-out Scale remains adverse. Thus the evidence supports a mixed mean/spread and transfer question, not a single blanket collapse account. Static children have no PH/location component journal for inherited epochs 1–100; do not invent those records.

A fixed TRAIN coherence assessment is needed only if Round 10 intends to diagnose transfer. Existing TRAIN64 probes evaluate fields under original random padded T192–384 observations; they do not supply a fixed TRAIN State/Scale/Shape counterpart to VALIDATION100/T256. A new diagnosis should use the already declared approximately-10% TRAIN800 IDs, matched SOURCE/child members, the same fixed observation law and common observers, and once-generated saved predictions. Keep that explicitly diagnostic; routine held-out model selection remains VALIDATION100. Do not add a new full-population evaluation.

## 5. Scale arithmetic and the member-MSE tension

Round 9 terminal Scale deteriorates because attraction improvement does not offset lost positive separation. For progressive SpatialShape, relative to SOURCE, approximately ΔA=-0.0653 and ΔR=-0.1918 give ΔS=+0.1266. This arithmetic is not evidence that the fair-score formula is defective. Complete Scale retains the existing raw-block factors: signed 2, joint 0.3208756, log-power self 0.5, rho 0.8190801 and third order 0.5. Scalar block units, gradient influence and transfer need separate interpretations.

The exact field-risk identity is

\[
M_{\rm member}=M_{\rm mean,J}+\frac{J-1}{J}V_{\rm unbiased}.
\]

Member-MSE feedback can reduce risk by reducing spread, while some fair scores benefit from descriptor separation. This is a plausible tension. It is not a reason to remove member-MSE protection: lower spread may also accompany genuinely better predictions, and descriptor separation is not equivalent to pixel variance. PH separation increases in these same trajectories. Retain A, R and S, mean-output error and member variance as separate records.

Do not modify Scale definitions, boost its whole-family scalar weight, weaken fair separation, add a SOURCE-spread floor or replace member MSE by the old signed risk in the main comparison. Whole-family reweighting is also an unreliable way to buy a new ConFIG direction. If the revised spatial recipe still improves only PH while State/Scale remain adverse, retain the PH-only recipe or close the broader route under the declared decision priorities.

## 6. One proposed spatial recipe

Let e be cumulative reporting age from SOURCE and let the common field-release clock be H=100 epochs. Use the same smoothstep in both recipes,

\[
r(e)=3v^2-2v^3,\qquad v=\min(1,\max(0,e/H)).
\]

The two scientific Shape rows are `Progressive100_BaseShape`: S_PH, and `Progressive100_PH_Preserving_SpatialShape`:

\[
S_{\rm Shape}(e)=S_{\rm PH}+\alpha r(e)S_{\rm loc}/u_{\rm loc}.
\]

Keep the existing 50-epoch model-LR warmup unchanged. Reusing H avoids a second delay/duration choice. At age zero the spatial row equals PH; by age 100 the location coefficient is fixed. This design tests a PH-anchored spatial package under common progressive field control. It cannot separately attribute any gain to the coefficient versus its ramp; that finer causal attribution is unnecessary for selecting one useful recipe.

Before new VALIDATION access, freeze one scalar using the existing TRAIN800 panel and the actual training observation/member/query law. With B64/J2, use 13 condition batches, including the final 32 conditions, shared endpoint computation and two parameter VJPs per batch: g_PH and g_location for the **unhalved**, otherwise fully weighted PH and location/TRAIN-unit scores. Record per-batch norms, cosines, sample weights and all finite/zero counts. There are 26 parameter VJPs and no optimizer or PI updates. Set

\[
G_{\rm PH}=\frac{\sum_b n_b\|g_{{\rm PH},b}\|_2}{\sum_b n_b},\qquad
G_{\rm location}=\frac{\sum_b n_b\|g_{{\rm location},b}\|_2}{\sum_b n_b},\qquad
\alpha=\min(1,0.25G_{\rm PH}/G_{\rm location}).
\]

Here n_b is the actual condition count: 64 for twelve batches and 32 for the final batch. These are condition-count-weighted means of batch parameter-gradient norms, consistent with the inherited calibration convention; they are not norms of an averaged gradient. Retain the batch norm distribution, ratios where defined, cosines and finite/zero counts. The positive target 0.25 is a declared conservative initial dose, not a fitted optimum, a per-batch cap or a guarantee of enduring gradient balance. The cap avoids amplifying a weak location component above its existing normalized unit. Handle zero/nonfinite component gradients explicitly rather than silently flooring them into an arbitrary coefficient. A collapsed calibration should trigger a bounded gradient diagnosis, not a long run with effectively absent location. The single B2 fixture would imply alpha around 0.0845; **do not adopt that number without the declared calibration**.

Freeze alpha, all location windows/thresholds/temperatures, PH scales, query laws and common prefit coefficients. Do not adapt alpha from held-out scores or continually re-normalize live gradients. For independent conditional J>=2 members, fixed negative-type PH/location observer distances and finite required first moments, the fair A-R estimators retain their represented-law propriety under nonnegative deterministic epoch weights. The location weight is zero at the start and positive thereafter; it is fixed independently of the held-out outcomes at every epoch. This is a nonstationary training objective, not strict recovery of the full physical field law or a convergence guarantee. The observers are noninjective, and ConFIG itself still has no scalar objective.

The required implementation seam is small: optional explicit PH/location coefficients and an epoch-resolved location schedule in `LazyPooledShape.score` and `score_compiled`, consistently represented by `query_runtime` and component records. Preserve the historical half-sum when the new option is absent. Save the schedule definition and its cumulative epoch cursor; a resume must reproduce it without refitting alpha, rewriting old journals or relying on JSON object order. This audit proposes those changes; it does not implement them.

## 7. Bounded diagnosis and adequate learning evidence

Use SOURCE calibration plus one predeclared actual-action shadow at SOURCE and one retained early state only if needed to check composition. Compare PH-only, the historical half-sum and the new full-location coefficient on identical tensors/state; these are reset shadows, not additional learning arms. Observe component-gradient norms/cosines and actual finite A/R/S and field changes. One small physically interpreted shift, amplitude and centered-spread perturbation can distinguish feature sensitivity from fair-score cancellation; it cannot diagnose a population failure. Do not repeat the prior controller, support or resume qualifications except at the changed coefficient/schedule seam.

At the existing 100-epoch learning review, inspect the location-to-PH parameter-gradient ratio and cosine on the predeclared diagnostic sample; never recalibrate. Record the same information at the planned endpoint only if it resolves the component-influence question. Use the existing factored parameter route for these bounded diagnostics, not extra component backward passes in every training action. All ordinary component A/R/S histories remain detached and refresh their plots from saved records every ten completed epochs.

The age-100 review cannot reject a spatial efficacy hypothesis solely because the just-completed ramp has not yet improved held-out location. Train the two matched SOURCE recipes to at least the planned age-500 endpoint unless a concrete numerical/scientific invalidity appears. This gives 400 epochs at full spatial weight. A conditional extension to age 1,000 is useful only when the late held-out position/PH trajectory is still improving toward the declared joint objective, field margins remain viable, and the round's explicit remaining cost permits it. Do not extend unchanged adverse plateaus merely to reach a round number; do not close a useful continuing trajectory solely at epoch 100.

Use the common fixed VALIDATION100/J4 development panel, unchanged final 1.10 member-MSE point limits and independently recorded PH and location scores. Generate once at each authorized assessment and reuse the saved outputs for State, complete Scale, tasks and figures. Keep TEST locked. A useful spatial nomination must add a predeclared worthwhile **location fair-score** benefit over the same-age progressive PH-only comparator, retain PH improvement and field limits, and disclose State/Scale and task costs. Lower attraction alone or the historical half-sum is insufficient. If no such trade-off is obtained, retain the PH-only recipe and close this mixture; do not conclude all spatial PH is impossible. Formal operational SOURCE replacement still requires the broader declared SSS/task criteria, not this morphological nomination alone.

A second independent training seed is more informative than a menu of new windows, temperatures or coefficient grids once one recipe is nominated. The primary matrix should stay at these two substantive recipes; the controller audit owns their common field-release choice and the main workplan owns total GPU/evaluation budgets, physical GPU 0/1 assignments, and named Luna monitoring under the [repository policy](../../../../../../AGENTS.md).

## 8. Primary literature and official implementation checks

The sources below support specific design boundaries. None proves that the proposed 100-epoch ramp or 0.25 gradient ratio will improve this model.

| Source and official code | Inspectable contribution | Decision for this round |
|---|---|---|
| Pic, Dombry, Naveau and Taillardat, [Proper scoring rules for multivariate probabilistic forecasts based on aggregation and transformation](https://ascmo.copernicus.org/articles/11/23/2025/index.html), 2025, Propositions 1–2 and regional-threshold examples | Fixed transformations followed by proper scores, and nonnegative fixed weighted sums, preserve propriety; noninjective features limit discrimination. | The existing regional excursion map is defensible as a represented observable. Fit transforms/units on TRAIN and preserve their identity; do not claim full-field distribution identification. |
| Pacchiardi et al., [Probabilistic Forecasting with Generative Networks via Scoring Rule Minimization](https://jmlr.org/papers/v25/23-0038.html), JMLR 2024, Sections 3.2.2–3.2.3 and Appendix C; [official scoring implementation](https://github.com/LoryPack/GenerativeNetworksScoringRulesProbabilisticForecasting/blob/6f28942f6a703c2b52501d01258ca2708539f209/src/scoring_rules.py#L500) | Patched scoring rules aggregate proper local scores; patches miss long-range dependence. The implementation computes unbiased member-pair energy scores and includes mask-based and unfolded-patch routes. | Supports adding local information while retaining global PH/Scale observations and fair A-R arithmetic. A new raw patch-energy loss is a fallback design for a demonstrated window blind spot, not an extra Round 10 arm. |
| Stucki et al., [Topologically faithful image segmentation via induced matching of persistence barcodes](https://arxiv.org/abs/2211.15272); [official Betti-matching repository](https://github.com/nstucki/Betti-matching/tree/3e7eca26ff54fbf77e7caa5be2ac2c24d5ef388c), including `BettiMatching.py`, `loss_functions.py` and `train.py` | Induced matching through a comparison image supplies spatial correspondence of topological features. The training code supports pretrained starts and combines topology with segmentation losses. | Establishes that PH matching can need location information. Its deterministic segmentation loss is not automatically a negative-type distance for a conditional fair score; it would require a new scientific and computational qualification. Defer it. |
| Wen et al., [Topology-Preserving Image Segmentation with Spatial-Aware Persistent Feature Matching](https://arxiv.org/abs/2412.02076), ICCV Workshops 2025; [official SATLoss matching implementation](https://github.com/JRC-VPLab/SATLoss/blob/3a7909b0c6117dd074e0dbaaf435c7f93d6685cc/utils/PDMatching.py#L35) and [training code](https://github.com/JRC-VPLab/SATLoss/blob/3a7909b0c6117dd074e0dbaaf435c7f93d6685cc/train.py#L30) | The official implementation multiplies persistence-distance costs by a clamped distance between creator coordinates and trains with BCE plus weighted topology. It differs from the local repository's additive/multiplicative L1 assignment experiment. | Supports spatially informed matching as a research direction. Discrete creator coordinates and matching changes do not supply a smooth translation gradient by themselves; the active soft-window feature already supplies a cheaper live gradient. Do not transplant the objective or its weights. |
| Haft-Javaherian et al., [A Topological Encoding CNN for Segmentation of 3D Multiphoton Images of Brain Vasculature Using Persistent Homology](https://openaccess.thecvf.com/content_CVPRW_2020/papers/w57/Haft-Javaherian_A_Topological_Encoding_Convolutional_Neural_Network_for_Segmentation_of_3D_CVPRW_2020_paper.pdf), CVPR Workshops 2020, Section 3; [official DeepVess repository](https://github.com/mhaft/DeepVess) | The paper explicitly uses cross-entropy for initial optimization warmup before the combined structural objective dominates; the repository identifies its `topological loss` directory. | A precedent for staged structural influence, not a transferable recipe or permission to add native data loss. The proposed ramp is a local hypothesis grounded in this pretrained model's evidence. |

Public repository identity was checked through the GitHub connector on 2026-11-28. Pinned commits above are SATLoss `3a7909b0c6117dd074e0dbaaf435c7f93d6685cc`, generative scoring rules `6f28942f6a703c2b52501d01258ca2708539f209`, and Betti matching `3e7eca26ff54fbf77e7caa5be2ac2c24d5ef388c`. DeepVess is used only for the author-maintained code route and paper identity, not a claimed code-level reproduction of its warmup. No external code was installed or executed.

## 9. Local evidence identities

Repository-relative source locations are `shape_compute.py` lines 175–236, 318–398 and 447–524; `positional_shape.py` lines 75–105, 148–180 and 207–254; `query_runtime.py` lines 35–44 and 229–354; `families/topology/persistence.py` lines 125–236; and `training/fidelity_budget.py` lines 485–710. These are reading pointers at the pinned source, not proposed line numbers after implementation.

| Read artifact | SHA256 |
|---|---|
| `src/phycoflow_reconstruction/coherence/shape_compute.py` | `16f6e1fb99b0da3d94114585181774e20eea85cdf2b0e76232db2fbc18e6892a` |
| `src/phycoflow_reconstruction/coherence/positional_shape.py` | `0dad9f7bddb70075a5836fbbc4a723d5c125d75b5b1f87e275e947dd8585e519` |
| `src/phycoflow_reconstruction/coherence/query_runtime.py` | `0ea504771501bc1cd5401cd3d7eb9cbd9efa05829fdd9acd81b9a3890d0e043b` |
| `UpdatePlans/_Reports/Coherence_Adaptive_Repair/Round_8/report.md` | `4fe11c4c5d28e84a46476ce228b79b939e859afa126bdec56841b00a6cdf0cfe` |
| `UpdatePlans/_Reports/Coherence_Adaptive_Repair/Round_9/ROUND9_REPORT.md` | `205bcfe8d0d63d686858074cd96b5c3d4b62e1762d580c5c18d68bdad733d5f3` |
| `UpdatePlans/_Plans/Coherence_Adaptive_Repair/_bk/Round_9/PHYCOFLOW_ROUND9_WORKPLAN.md` | `84f8b80db1f1c9d22897065b0dde4a1b90699428b8b43e803be9116d23dfc8f4` |
| `cases/turbulent_combustion/runs/coherence_adaptive_repair/round_9/assessment/AllShape_Epoch500_Review_v1/JOINT_REVIEW.md` | `b391a14f0d54e5f7a9daff4802b2991b583b4a3243758e98f510015acc69493d` |
| Same assessment directory, `readout.json` | `86339f545bf10199f613d66d223f05e83105c359cc638a36993144225e0cf56b` |

The cached assessment is DATA2-owned through the stable case alias. Its `histories/*/raw_epochs` maps supplied the window means; entries with absent component journals were left absent. The location artifact in the inspected SpatialShape config is `round_8/artifacts/SpatialShape_TRAIN800_v1/spatial_shape_observer.pt`, SHA256 `6f81c93fc587ffb82ffc2f01407d7272980ac9f3667174759693de3ba0d58924`. The report and existing tests were read as evidence; no test suite was rerun for this planning-only audit.
