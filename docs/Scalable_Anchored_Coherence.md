# Scalable Anchored Coherence

**Current release contract, Round 13.** Round 12 uses the 3% member-MSE TRAIN controller and separately assesses 5% pooled-member RMSE per field. Historical 10% and signed-risk examples below retain their original meaning. Genuine J1 uses the same distance with R=0 and S=A; stochastic spread estimates are unavailable. SSS geometry stays fixed while fidelity includes its declared rotating complement. SOURCE-dependent coefficients are fitted per architecture; primary assessment retains the common FFM-derived frozen observer. The R11 accepted epoch-1500 result is a scoped PH improvement with visible State/Scale and task costs. See the [dated endpoint contract amendment](Coherence_Endpoint_Contracts.md#current-contract-amendment-2-december-2026) for exact arithmetic and preserved historical boundaries.

Use this profile to refine your trained SOURCE with three complementary views of a multi-field state. **State** measures physical occupation of field values, **Scale** measures signed organization across spatial bands, and **Shape** measures excursion-set topology. The profile shares sampled field/pair work, fits representations on TRAIN, and supports either the recorded online first-ten-epoch calibration or a prefit frozen coefficient artifact (as used in R11/R12). Your case supplies the scientific settings; the shared package owns the computation and lifecycle.

For new constrained work use [`field_constrained_sss.yaml`](../configs/defaults/field_constrained_sss.yaml), which composes the C8-derived [`scalable_anchored_coherence.yaml`](../configs/defaults/scalable_anchored_coherence.yaml) with the 3% member-MSE target and portable factored executor. The underlying older fragment retains its 10% historical default. Existing configurations continue to select their original objectives. The mathematical definitions and legacy formulas are in [`ModelExplain.md`](../ModelExplain.md#7-data-driven-coherence-model).

R12 selected raw epoch 2000 FFM and Senseiver outputs for scoped PH/event research; an anchored blend is optional, not a launch or deployment prerequisite. See [R12](../UpdatePlans/_Reports/Coherence_Adaptive_Repair/_bk/Round_12/report.md).

## What to supply for a new case

| Case choice | What it controls |
|---|---|
| Completed SOURCE and checkpoint identity | Immutable starting model, its normalizer, solver and observation contract |
| Ordered fields and units | Every marginal, pair index, field floor and fitted tensor |
| Physical masses and coordinates | Occupation probability, spectral integration and field-risk units |
| Geometry, masks and boundaries | Connected pieces, retained modes, Shape raster and persistence domain |
| TRAIN fitting sample IDs and seed | Reproducible scales, direction selection and pooled Shape calibration |
| Positive task-unit floors and priorities | Weak-field behavior and relative scientific priorities |
| Fidelity allowance and selection rule | Acceptable per-field reconstruction change and checkpoint choice |
| Training horizon and draw budget | Optimizer exposure and number of independent conditional reconstructions |
| Output policy | Raw child by default for the current study; qualify a blend separately only when that is the declared question |

Use approximately 10% of samples for matched evaluation by default; keep sample IDs and reconstruction draws identical across the compared models. Training horizons are stated in epochs. A short startup check verifies execution; it does not qualify a learned improvement.

## Compose the profile

From `cases/<case>/configs/posttrain/`, compose your ordinary case profile and the shared fragment:

```yaml
defaults:
  - _common.yaml
  - ../../../../configs/defaults/field_constrained_sss.yaml
source_run: null
# For a full nonperiodic rectilinear snapshot grid:
dataset: {physical_measure: native_rectilinear_area}
```

Supply the completed SOURCE at launch using the standard [post-training commands](../README.md#4-configure-constrained-post-training). A new profile inherits the SOURCE model and dataset contract; choose its physical coordinate scaling, spectral bands, Shape raster and fidelity allowance in the case file. The shared settings use 32 State candidates, two Scale bands, joint weight 0.25, unit self/rho priorities, a `1e-4` model-unit Scale floor, and a `32 × 32` Shape raster with 32 diagram projections. These are exposed starting settings; fit/qualify the case's units and resolution before a substantive run. The anchoring coefficient is deliberately absent from this fragment.

## The recommended computation

| View | Full reference | Scalable profile |
|---|---|---|
| State | Fixed larger mixed-direction bank and every field marginal | Freeze up to eight hard/diverse directions from TRAIN/SOURCE; retain every marginal |
| Scale | Complete additive field/pair population | Importance-correct sampled signed and rho leaves; retain complete joint, piece means and log-power-self anchors |
| Shape | Complete fixed-transform query observer | Shared sampled field/pair IDs, selected signs/lines only, separately versioned pooled TRAIN calibration |
| Internal coefficients | Explicit fixed coefficients | Online first-ten-epoch fitting or a saved prefit artifact; preserve the chosen lifecycle |

The full reference is useful for qualification. Changing from per-query to pooled Shape scales changes the finite observer, so its raw score is not numerically interchangeable with the earlier complete observer. Assess both models through the same frozen observer when comparing outcomes.

### State

The occupation law is the pushforward of normalized physical masses through the field values. Weighted one-dimensional transport uses the exact merged empirical CDF breakpoints. The common State distance combines all marginal channels and fixed mixed projections in one Hilbert norm; conditional scoring uses the same distance for attraction to the reference and separation between independent members.

Direction fitting removes sign-equivalent duplicates, selects four angularly diverse directions and then up to four hard directions with a diversity penalty. Hardness is measured on fixed matched TRAIN/SOURCE reconstructions. Selection, normalization and weights freeze before learning. For one field, the mixed channel is absent. The exact endpoint embedding is reused across pairs; no quantile-grid approximation is introduced by this cache.

### Scale

The spatial representation contains signed band fluctuations and mass-weighted means on every connected piece. The complete joint score includes both in one vector. Full log-power-self and pairwise signed rho add complementary information. Their improvement cannot replace signed/joint preservation.

Only additive signed projections and rho terms are sampled. For an implicit population of size `P`, `K` draws, proposal probability `p_i` and coalesced multiplicity `n_i`, each observed leaf has population-mean coefficient `n_i / (K * P * p_i)`. The sampler uses a positive uniform mixture, so every pair retains support. A uniform-only mode provides a reference. Full anchors and model inference still depend on field count and spatial resolution.

### Shape

The field transform, raster and normalization freeze on TRAIN. Unary signs are positive/negative; mutual queries use four sign combinations and three fixed positive lines. H0/H1 finite diagrams and essential births remain separate. Pooled scales distinguish self/mutual, sign, line, homology dimension and finite/essential categories. Positive floors support near-zero discrepancies without using prediction-dependent denominators.

Scale and Shape share the sampled outer field/pair IDs. Shape constructs only selected signs/lines, with their declared inner probabilities. A finite query budget provides all-pair support rather than exhaustive visitation. Physical cell-overlap, interpolation, smoothing, masks and periodicity belong to the observer's definition. A reduced raster measures topology on that raster.

## Measures and sampling

[`coherence/measures.py`](../src/phycoflow_reconstruction/coherence/measures.py) supplies explicit physical measures and exact fingerprints. [`data/physical_measure.py`](../src/phycoflow_reconstruction/data/physical_measure.py) carries them as auxiliary metadata through sample/query selection, independently of model inputs. For a rectilinear grid, choose the declared native nodal measure; for other domains provide explicit masses and their geometry/units receipt.

Occupation distances normalize their endpoint masses into probability measures. A sparse self-normalized occupation measure is a ratio approximation to the native occupation law. Linear field-risk integration has a different sampling contract: use the native normalized masses and the actual inclusion/proposal correction. Renormalizing the randomly selected mass changes that estimator. Do not infer a physical measure from point density or a mask without a case declaration.

## Fitting, updates and resume

The generic prefit handles structured-grid sources by reconstructing the full native field in bounded microbatches and then gathering score nodes; point-query sources follow their own path. The actual source still needs native-law adapter/capacity qualification; a generic fragment does not certify its learning or affordability. R13 tests weighted geometry and both J1/JN primitives, while the optional actual DiffusionPDE qualification is recorded separately. See [support and downsampling](Posttraining_Data_and_Artifacts.md).

Fit geometry, field units, direction selection and pooled Shape scales only from the declared TRAIN data and completed SOURCE. Artifacts bind sample IDs, field order, normalizer, physical/query support, SOURCE checkpoint, configuration and definition versions. Loading a stale artifact fails before training. Fitting uses isolated random streams and does not advance the ordinary training batches or optimizer.

Each update shares observation-conditioned reconstructions across all three families. Generative models supply independent latent/prior realizations; deterministic models use one real prediction and an explicitly paired score. Dense targets enter the objective after reconstruction. The new field-constrained fragment sets a 3% SOURCE-relative allowance for each field's TRAIN physical-measure MSE; choose the allowance deliberately for your task. All accepted updates pass through the existing shared optimizer lifecycle.

The Lagrangian policy applies online TRAIN fidelity feedback. Per-field risk can exceed the allowance on individual updates or held-out panels; adoption therefore uses a separate matched evaluation guard for the raw or TRAIN-qualified anchored output.

Set that allowance with `optimization.multitask.fidelity_budget.relative_increase: 0.03` and `absolute_allowance: 0.0`; the shared profile selects `metric: physical_member_mse_model_units`. This gives a final TRAIN bound of 1.03 times each field's frozen matching TRAIN SOURCE member-MSE. It is not a ConFIG hyperparameter. ConFIG combines State/Scale/Shape gradients; the external controller supplies the field-risk contribution. PI parameters set feedback gains and smoothing, while an explicitly configured `external_policy.lagrangian.control_schedule: epoch_smoothstep` and `control_release_epochs` set the allowance-release duration. The new fragment supplies transferred PI gain/filter/response settings and derives an omitted update clock from the reporting epoch. It does not automatically enable progressive release. The PI response horizon is independent of the total training horizon. Read the [complete parameter and population distinctions](Fidelity_Budget_Posttraining.md#allowance-pi-response-and-config-have-different-roles); legacy endpoint-MSE/5% examples use a different declared route.

In the optional online calibration mode, during the first 10 epochs parameter-gradient probes use the already computed reconstruction graph of the first ordinary training batch at epochs 1, 3, 6, 8 and 10. The journal records its sample IDs and query identity. This keeps the ordinary training stream intact; the fixed campaign calibration batch stays in the research record. The semantic blocks are State marginal/mixed, Scale signed/joint/log-power-self/rho, and Shape self/mutual. Each fair block keeps attraction and member separation together. Within a family, EMA-smoothed norms produce median-relative positive coefficients clipped to `[0.5, 2]`; unresolved near-zero blocks remain at one. State coefficients belong inside its common square root for every pair. These are internal coefficients; whole-family weights do not have the same effect under ConFIG.

Sampler observations, controller state and calibration advance only with successful optimizer updates. A checkpoint saves their cursor and random states with model/optimizer/EMA state. An unchanged resume recovers those values; a changed definition or fitted identity starts a new child run.

Run-owned `logs/` contains complete histories and curve PNG/PDF files. Curves refresh at first available history, every 10 completed epochs, validation, pause and completion. Readers accept legacy `metrics/` histories. Recovery preserves an immutable digest-named copy before removing records beyond the checkpoint. ConFIG family values, sampled TRAIN diagnostics, held-out metrics and actual optimizer-step diagnostics are labeled separately.

History figures give each family and raw component its own scale. Recorded values remain visible beneath an explicitly labeled centered-median trend; modest changes use padded linear axes, while genuinely wide positive ranges use logarithmic axes. The epoch-10 calibration freeze is marked where applicable. These views describe the recorded training batches; they do not replace a fixed held-out comparison.

### Reading loss_history.png

For the external-policy physical member-MSE route used in Round 10, the left panel titled **Sampled TRAIN paired-endpoint data diagnostic** plots the saved `data_loss`: the arithmetic mean of the per-field physical member-MSE risks, followed by the mean across accepted updates in each reporting epoch. These are endpoint reconstruction errors in normalized model-field units squared, evaluated before the optimizer action on changing sampled TRAIN conditions, observations and independent members. They are not the model's native bridge/velocity training objective, a SOURCE-normalized ratio, an ensemble-mean reconstruction MSE, or a VALIDATION metric. Other training routes can assign different meanings to `data_loss`; consult the run's saved recording definitions and configuration.

In the Round 10 Spatial example, each action uses B64/J2, random T192–384 observations and the Q4096 plus rotating C512 risk quadrature; each reporting epoch averages 12 accepted actions and the scalar averages CH4/CO/T/U1/p equally after their model normalization. The light line contains the recorded epoch values; the darker line is a centered median with the window stated in the legend (19 observations means 19 recorded epoch values, not 19 model evaluations). A displayed calibration-freeze marker belongs to the recorded family calibration; it is not the 100-epoch fidelity-release endpoint.

In that historical Round 10 example, the 10% MSE guard applies to each field's risk divided by that field's matching SOURCE risk. The left-panel scalar is neither that ratio nor the per-field maximum, and its first epoch is not a substitute for the frozen SOURCE reference. A moderate rise can accompany improved coherence because the method permits some fidelity cost, but the cross-field average cannot establish that every field stays inside 1.10. Inspect fieldwise sampled TRAIN risks/violations and multipliers for control behavior, and matched fixed TRAIN and VALIDATION assessments for checkpoint quality. Their populations and SOURCE denominators remain distinct.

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

Use `FrozenCoherenceObserver` from `phycoflow_reconstruction.evaluation.frozen_coherence` for a common comparison on saved outputs. Its constructor fixes the TRAIN artifact identity, fitted families, reference tensor, ordered sample IDs, coordinates, endpoint masses and a uniform shared query pack. Use one common positive coefficient set across every compared model; the default is unit coefficients. `.score(members)` accepts `[J, B, N, C]` tensors, with one deterministic member or the declared independent conditional members, and returns per-sample scores plus definition and observer-receipt identities. It performs no inference, fitting or training-state updates. This Python interface lets a case own its evaluation coverage and coupling.

For the independent scalable scores, `evaluation.batch_size` limits inference and scoring memory without reducing the selected sample panel. Keep its value and sample order identical across compared models: the receipt records each batch's draw seed and the fixed common observer-query seed. Scores and per-condition errors are pooled by sample count; observed/unobserved entry errors use their actual entry counts, including a shorter final batch. This setting is separate from `evaluation.group_size`, which defines ensembles for the existing covariance workflows.

## Measured research example

The frozen research tag `coherence-research-20261112` retains the complete Round 8 campaign. Two matched 1,000-epoch arms compared the full computation with the scalable candidate on one turbulent-combustion dataset. Each used two independent draws and shared a counted 10-epoch warmup. The complete campaign used 23.51 occupied GPU-hours.

The scalable candidate used 3.49% less amortized GPU time than the full arm. Both TRAIN and assessment quality-preservation checks passed; the predeclared assessment requirement for a material additional raw quality gain did not pass. The 3.49% time saving missed that study's 10% materiality gate, and its additional raw-quality requirement also failed. That historical decision retained the scalable tooling as opt-in while adopting only the qualified frozen C8 blend. The current portable-profile recommendation incorporates later evidence and does not rewrite that verdict.

For the TRAIN-qualified `alpha=0.5` blend, the measured assessment changes relative to SOURCE were:

| Arm | State improvement | Scale improvement | Shape improvement | Largest field-MSE increase |
|---|---:|---:|---:|---:|
| Full computation | 1.24% | 1.01% | 6.95% | 0.89% |
| Scalable computation | 1.78% | 1.27% | 7.23% | 0.79% |

The assessment used matched approximately 10% condition samples and a fixed common observer; Shape used a physical-overlap `32 × 128` raster. The comparison is one seed on one dataset. The example's coefficient, grid and tolerances remain case choices. Measured two-model blend latency was about 0.30 seconds per matched request versus 0.15 seconds for SOURCE alone; use measured costs on your own model and hardware.

## Implementation map

| Contract | Shared module |
|---|---|
| State geometry and conditional scoring | `coherence/families/global_distribution/`, `coherence/state_compute.py` |
| Signed Scale and connected-piece means | `coherence/families/multiscale_spectrum/`, `coherence/scale_compute.py` |
| Formal and pooled Shape | `coherence/families/topology/`, `coherence/shape_compute.py` |
| Shared implicit populations | `coherence/query_sampling.py`, `coherence/query_runtime.py` |
| Parameter-gradient calibration | `training/internal_calibration.py` |
| TRAIN fitting and identity validation | `training/scalable_fitting.py`, `training/scalable_prefit.py` |
| Frozen matched assessment | `evaluation/frozen_coherence.py` |
| Ordinary post-training lifecycle | `training/post_training.py` |
| Recoverable recording and actual-step diagnostics | `training/journals.py`, `training/update_diagnostics.py` |
| Output anchoring | `evaluation/source_anchor.py` |

Baseline model architectures and parameter keys are unchanged. Load existing model checkpoints with their original resolved configuration, normalizer and EMA contract. Legacy experimental optimizer resumes that bind implementation hashes require their recorded implementation. Training continuation additionally needs the corresponding optimizer, controller, fitted-family and random state; a legacy run does not acquire the new scalable definition by resuming it with a new fragment.
