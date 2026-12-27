# Scalable Anchored Coherence

The recommended constrained profile uses a **3% member-MSE TRAIN feedback target with epoch-calibrated PI feedback** and a separate **5% pooled-member RMSE held-out allowance**. The profile pairs the frozen SOURCE with the live batch and smoothly releases its internal control allowance to +2.25% over 250 reporting epochs. A deterministic model uses one genuine prediction with separation R=0 and score S=A. A generative model uses its declared independent conditional members. SSS geometry stays fixed while fidelity feedback can include a declared rotating complement. Fit reference risks and training calibration for each source model; compare source and child through the same frozen assessment observer.

Use this profile to refine a pretrained source with three complementary views of a multi-field state. **State** measures physical occupation of field values, **Scale** measures changes over physical displacements, and **Shape** measures excursion-set topology. The profile shares sampled field/pair work, fits representations on TRAIN, and supports either recorded online first-ten-epoch calibration or a prefit frozen coefficient artifact. Your case supplies the physical settings; the shared package owns the computation and lifecycle.

For new constrained work use [regional_increment_sss.yaml](../configs/defaults/regional_increment_sss.yaml). It adds [increment Scale](Increment_Scale.md) and [full spatial observations](SSS_Spatial_Support.md) to the [field-constrained PI settings](../configs/defaults/field_constrained_sss.yaml). Existing saved profiles keep their original objective on resume.

Assess raw post-trained outputs by default. Optional output blending is a separate policy with its own fitting, fidelity and execution-cost implications; it is not required to launch or evaluate constrained post-training.

## What to supply for a new case

| Case choice | What it controls |
|---|---|
| Completed SOURCE and checkpoint identity | Immutable starting model, its normalizer, solver and observation contract |
| Ordered fields and units | Every marginal, pair index, field floor and fitted tensor |
| Physical masses and coordinates | Occupation probability, increment quadrature and field-risk units |
| Geometry, masks and boundaries | Valid increment edges, Shape raster and persistence domain |
| TRAIN fitting sample IDs and seed | Reproducible scales, direction selection and pooled Shape calibration |
| Positive task-unit floors and priorities | Weak-field behavior and relative scientific priorities |
| Fidelity allowance and selection rule | Acceptable per-field reconstruction change and checkpoint choice |
| Training horizon and draw budget | Optimizer exposure and number of independent conditional reconstructions |
| Output policy | Raw child by default; qualify a blend separately when that is the intended output policy |

Use approximately 10% of samples for matched evaluation by default; keep sample IDs and reconstruction draws identical across the compared models. Training horizons are stated in epochs. A short startup check verifies execution; it does not qualify a learned improvement.

## Compose the profile

From `cases/<case>/configs/posttrain/`, compose your ordinary case profile and the shared fragment:

```yaml
defaults:
  - _common.yaml
  - ../../../../configs/defaults/regional_increment_sss.yaml
source_run: null
# For a full nonperiodic rectilinear snapshot grid:
dataset: {physical_measure: native_rectilinear_area}
optimization:
  multitask:
    fidelity_budget:
      selected_point_count: native
coherence:
  prefit: {point_count: native}
  scalable_anchored_coherence:
    # Example only. Choose displacements in raw case units.
    increment_position: {bins: [2, 2], locality: 1.0}
    increment_displacements: [[1.0, 0.0], [0.0, 1.0]]
    spatial_fraction: 1.0
```

Supply the completed SOURCE at launch using the standard [post-training commands](../README.md#4-field-constrained-sss-post-training). The SOURCE supplies the model and dataset contract. Verify native ordering, coordinate units, valid origins at each lag and the Shape grid for the case. The automatic trainer supports static unmasked 2D rectilinear geometry with open boundaries or uniform doubly periodic axes. Other domains need a validated [geometry provider](SSS_Spatial_Support.md#geometry-contracts). Declare the verified grid shape and keep both counts at `native`. Use a case base fragment with no legacy `compute_budget.point_count`. Keep TRAIN condition redraw, prefit and field-risk quadrature independent of spatial SSS coverage.

## The recommended computation

| View | Full reference | Scalable profile |
|---|---|---|
| State | Fixed larger mixed-direction bank and every field marginal | Freeze up to eight hard/diverse directions from TRAIN/SOURCE; retain every marginal |
| Scale | All Self and Mutual increment curves | Sample field IDs and pairs, retaining every lag and every supported origin by default |
| Shape | Complete fixed-transform query observer | Shared sampled field/pair IDs, selected signs/lines only, separately versioned pooled TRAIN calibration |
| Internal coefficients | Explicit fixed coefficients | Online first-ten-epoch fitting or a saved prefit artifact; preserve the chosen lifecycle |

The full reference is useful for qualification. Changing from per-query to pooled Shape scales changes the finite observer, so its raw score is not numerically interchangeable with the earlier complete observer. Assess both models through the same frozen observer when comparing outcomes.

### State

The occupation law is the pushforward of normalized physical masses through the field values. Weighted one-dimensional transport uses the exact merged empirical CDF breakpoints. The common State distance combines all marginal channels and fixed mixed projections in one Hilbert norm; conditional scoring uses the same distance for attraction to the reference and separation between independent members.

Direction fitting removes sign-equivalent duplicates, selects four angularly diverse directions and then up to four hard directions with a diversity penalty. Hardness is measured on fixed matched TRAIN/SOURCE reconstructions. Selection, normalization and weights freeze before learning. For one field, the mixed channel is absent. The exact endpoint embedding is reused across pairs; no quantile-grid approximation is introduced by this cache.

### Scale

Self and Mutual use one physical difference operator and a fixed regional partition at $\alpha=1$. The Euclidean norm spans all lags and regions for one query. The diagonal of its mass-weighted increment product gives single-field energy. The off-diagonal records signed co-variation. Score each member’s curve using frozen TRAIN units, then combine Self and Mutual into one Scale gradient. See [definition and scoring](Increment_Scale.md). The four earlier spectral components remain available for historical replay and separate diagnostics.

### Shape

The field transform, raster and normalization freeze on TRAIN. Unary signs are positive/negative; mutual queries use four sign combinations and three fixed positive lines. H0/H1 finite diagrams and essential births remain separate. Pooled scales distinguish self/mutual, sign, line, homology dimension and finite/essential categories. Positive floors support near-zero discrepancies without using prediction-dependent denominators.

Scale and Shape share the sampled outer field/pair IDs. Shape constructs only selected signs/lines, with their declared inner probabilities. A finite query budget provides all-pair support rather than exhaustive visitation. Physical cell-overlap, interpolation, smoothing, masks and periodicity belong to the observer's definition. A reduced raster measures topology on that raster.

## Measures and sampling

[`coherence/measures.py`](../src/phycoflow_reconstruction/coherence/measures.py) supplies explicit physical measures and exact fingerprints. [`data/physical_measure.py`](../src/phycoflow_reconstruction/data/physical_measure.py) carries them as auxiliary metadata through sample/query selection, independently of model inputs. For a rectilinear grid, choose the declared native nodal measure; for other domains provide explicit masses and their geometry/units receipt.

Occupation distances normalize their endpoint masses into probability measures. A sparse self-normalized occupation measure is a ratio approximation to the native occupation law. Linear field-risk integration has a different sampling contract: use the native normalized masses and the actual inclusion/proposal correction. Renormalizing the randomly selected mass changes that estimator. Do not infer a physical measure from point density or a mask without a case declaration.

## Fitting, updates and resume

Native prefit reconstructs complete fields in condition microbatches for both point and grid sources. State ranks directions with full physical mass. Shape projects the native fields once per condition onto the same raster as the online observer. The native incremental profile skips spectral fitting. The actual source still needs native-law adapter/capacity qualification; a generic fragment does not certify its learning or affordability. See [support and downsampling](Posttraining_Data_and_Artifacts.md).

Fit geometry, field units, direction selection and pooled Shape scales only from the declared TRAIN data and completed SOURCE. Artifacts bind sample IDs, field order, normalizer, physical/query support, SOURCE checkpoint, configuration and definition versions. Loading a stale artifact fails before training. Fitting uses isolated random streams and does not advance the ordinary training batches or optimizer.

Each update shares observation-conditioned reconstructions across all three families. Generative models supply independent latent/prior realizations; deterministic models use one real prediction and an explicitly paired score. Dense targets enter the objective after reconstruction. The new field-constrained fragment sets a 3% SOURCE-relative allowance for each field's TRAIN physical-measure MSE; choose the allowance deliberately for your task. All accepted updates pass through the existing shared optimizer lifecycle.

The Lagrangian policy applies online TRAIN fidelity feedback. Per-field risk can exceed the allowance on individual updates or held-out panels; adoption therefore uses a separate matched evaluation guard for the raw or TRAIN-qualified anchored output.

Set that allowance with `optimization.multitask.fidelity_budget.relative_increase: 0.03` and `absolute_allowance: 0.0`; the shared profile selects `metric: physical_member_mse_model_units`. This gives a final TRAIN bound of 1.03 times each field's frozen matching TRAIN SOURCE member-MSE. It is not a ConFIG hyperparameter. ConFIG combines State/Scale/Shape gradients; the external controller supplies the field-risk contribution. PI parameters set feedback gains and smoothing, while an explicitly configured `external_policy.lagrangian.control_schedule: epoch_smoothstep` and `control_release_epochs` set the allowance-release duration. The new fragment supplies transferred PI gain/filter/response settings and derives an omitted update clock from the reporting epoch. The current constrained profile enables 250 reporting epochs of release with a 0.75 control allowance fraction. Tune those settings and the learning rate on matched panels for the target dataset. The PI response horizon is independent of the total training horizon. Read the [complete parameter and population distinctions](Fidelity_Budget_Posttraining.md#allowance-pi-response-and-config-have-different-roles); legacy endpoint-MSE/5% examples use a different declared route.

In the optional online calibration mode, during the first 10 epochs parameter-gradient probes use the already computed reconstruction graph of the first ordinary training batch at epochs 1, 3, 6, 8 and 10. The journal records its sample IDs and query identity. This keeps the ordinary training stream intact; the fixed campaign calibration batch stays in the research record. The trainable calibration covers State marginal/mixed and Shape self/mutual. Increment Scale has fixed physical units and bypasses this calibration. Each fair block keeps attraction and member separation together. Within a family, EMA-smoothed norms produce median-relative positive coefficients clipped to `[0.5, 2]`; unresolved near-zero blocks remain at one. State coefficients belong inside its common square root for every pair. These are internal coefficients; whole-family weights do not have the same effect under ConFIG.

Sampler observations, controller state and calibration advance only with successful optimizer updates. A checkpoint saves their cursor and random states with model/optimizer/EMA state. An unchanged resume recovers those values; a changed definition or fitted identity starts a new child run.

Run-owned `logs/` contains complete histories and curve PNG/PDF files. Curves refresh at first available history, every 10 completed epochs, validation, pause and completion. Readers accept legacy `metrics/` histories. Recovery preserves an immutable digest-named copy before removing records beyond the checkpoint. ConFIG family values, sampled TRAIN diagnostics, held-out metrics and actual optimizer-step diagnostics are labeled separately.

History figures give each family and raw component its own scale. Recorded values remain visible beneath an explicitly labeled centered-median trend; modest changes use padded linear axes, while genuinely wide positive ranges use logarithmic axes. The epoch-10 calibration freeze is marked where applicable. These views describe the recorded training batches; they do not replace a fixed held-out comparison.

### Reading loss_history.png

For the external-policy physical member-MSE route, the left panel titled **Sampled TRAIN paired-endpoint data diagnostic** plots the saved `data_loss`: the arithmetic mean of the per-field physical member-MSE risks, followed by the mean across accepted updates in each reporting epoch. These are endpoint reconstruction errors in normalized model-field units squared, evaluated before the optimizer action on changing sampled TRAIN conditions, observations and independent members. They are not the model's native bridge/velocity training objective, a SOURCE-normalized ratio, an ensemble-mean reconstruction MSE, or a VALIDATION metric. Other training routes can assign different meanings to `data_loss`; consult the run's saved recording definitions and configuration.

The light line contains recorded epoch values; a darker smoothed line uses the window stated in the legend. For example, 19 observations means 19 recorded epoch values, not 19 model evaluations. Calibration-freeze and progressive-budget markers belong to different schedules and must be read from the run's recording definitions.

The 3% TRAIN MSE guard applies to each field's risk divided by its matching source risk. The left-panel scalar is neither that ratio nor the per-field maximum, and its first epoch is not a substitute for the frozen source reference. A moderate rise can accompany improved coherence because the method permits some fidelity cost, but a cross-field average cannot establish that every field stays inside its allowance. Inspect fieldwise sampled TRAIN risks/violations and multipliers for control behavior, and matched held-out field/coherence results for checkpoint quality. Their populations and source denominators remain distinct. Historical configurations can carry a different allowance; read the saved value rather than applying a new profile retroactively.

The right panel, **Coherence reporting sum**, is the logged family-weighted coherence diagnostic. Under three-family ConFIG it is not a single scalar objective whose gradient equals the optimizer direction. The two panels have independent y axes; their heights cannot be added or interpreted as relative gradient influence. Curves summarize already recorded training and add no inference.

## Optional SOURCE-output anchoring

[`coherence/physical_risk.py`](../src/phycoflow_reconstruction/coherence/physical_risk.py) supplies linear physical-field MSE and the exact blend-risk quadratic on a declared matched support. It separates full quadrature, without-replacement inclusion correction and with-replacement proposal correction.

The public interface is [`blend_matched_outputs`](../src/phycoflow_reconstruction/evaluation/source_anchor.py). It composes already computed outputs as

```text
anchored = (1 - alpha) * source + alpha * child
```

Your case qualifies `alpha` on TRAIN, freezes it, and assesses the fixed choice on matched held-out samples. Supply both checkpoint hashes and matched identities for ordered samples, observations, field order, latent/prior state, solver, normalizer, query support and clamping. The qualification record includes the measured cost of SOURCE and child inference. Evaluating both models is part of the method's inference cost; the interface does not hide either execution inside a base model.

A convex blend preserves hard sensor values when both endpoints obey the same hard clamp. It does not guarantee arbitrary nonlinear physical constraints. Evaluate per-field fidelity and all three coherence views on the blended output. Retain SOURCE if a case's qualified policy provides no worthwhile benefit.

## Matched evaluation

For the increment profile, use the [native increment panel](Increment_Scale_Postprocessing.md) from cached predictions and physical stencils. Compare the same valid origins, TRAIN units and field queries. Evaluate State and Shape with the same native masses and projection lattice on both sides.

For earlier spectral runs use `FrozenCoherenceObserver` from `phycoflow_reconstruction.evaluation.frozen_coherence` for a common comparison on saved outputs. Its constructor fixes the TRAIN artifact identity, fitted families, reference tensor, ordered sample IDs, coordinates, endpoint masses and a uniform shared query pack. Use one common positive coefficient set across every compared model; the default is unit coefficients. `.score(members)` accepts `[J, B, N, C]` tensors, with one deterministic member or the declared independent conditional members, and returns per-sample scores plus definition and observer-receipt identities. It performs no inference, fitting or training-state updates. This Python interface lets a case own its evaluation coverage and coupling.

For the independent scalable scores, `evaluation.batch_size` limits inference and scoring memory without reducing the selected sample panel. Keep its value and sample order identical across compared models: the receipt records each batch's draw seed and the fixed common observer-query seed. Scores and per-condition errors are pooled by sample count; observed/unobserved entry errors use their actual entry counts, including a shorter final batch. This setting is separate from `evaluation.group_size`, which defines ensembles for the existing covariance workflows.

## Implementation map

| Contract | Shared module |
|---|---|
| State geometry and conditional scoring | `coherence/families/global_distribution/`, `coherence/state_compute.py` |
| Physical support and epoch plans | `coherence/spatial_support.py`, `training/spatial_observation.py` |
| Increment Scale | `coherence/increment_scale.py`, `training/increment_observer.py`, `evaluation/increment_panel.py` |
| Historical signed Scale and connected-piece means | `coherence/families/multiscale_spectrum/`, `coherence/scale_compute.py` |
| Formal and pooled Shape | `coherence/families/topology/`, `coherence/shape_compute.py` |
| Shared implicit populations | `coherence/query_sampling.py`, `coherence/query_runtime.py` |
| Parameter-gradient calibration | `training/internal_calibration.py` |
| TRAIN fitting and identity validation | `training/scalable_fitting.py`, `training/scalable_prefit.py` |
| Frozen matched assessment | `evaluation/frozen_coherence.py` |
| Ordinary post-training lifecycle | `training/post_training.py` |
| Recoverable recording and actual-step diagnostics | `training/journals.py`, `training/update_diagnostics.py` |
| Output anchoring | `evaluation/source_anchor.py` |

Baseline model architectures and parameter keys are unchanged. Load existing model checkpoints with their original resolved configuration, normalizer and EMA contract. Legacy experimental optimizer resumes that bind implementation hashes require their recorded implementation. Training continuation additionally needs the corresponding optimizer, controller, fitted-family and random state; a legacy run does not acquire the new scalable definition by resuming it with a new fragment.
