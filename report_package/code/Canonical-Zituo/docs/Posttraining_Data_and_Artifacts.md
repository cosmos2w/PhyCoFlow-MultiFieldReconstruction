# Post-training data, support and artifact contracts

Use this guide with the [portable profile](../configs/defaults/field_constrained_sss.yaml), [mathematical interface](../ModelExplain.md) and [experiment artifact policy](Experiment_Artifacts.md). It separates configuration controls that are often all called “downsampling” even though they change different scientific objects.

## Resolution and sampling recommendations

| Control | What it changes | Recommendation for a new case |
|---|---|---|
| Dataset `time_stride` | Available time/condition records before training/split use | Start at 1 where applicable; use a larger stride only with a declared temporal/split rationale, avoiding leakage across adjacent trajectories |
| Sensor `spatial_downsample_ratio`, `temporal_downsample_ratio` | Available observation pattern for the corresponding sensor protocol | Follow the measurement task; this is not a free training-speed knob and is not the native output resolution |
| `coherence.compute_budget.point_count` and selected-query policy | Spatial support used by the finite SSS observer | Choose support that resolves intended field relations; fixed shared support is saved geometry, not newly sampled nodes every epoch |
| Fidelity complement | Additional sampled native sites for field-risk feedback | Retain actual inclusion/proposal weights and physical mass; a rotating complement improves coverage without changing the fixed SSS basis |
| `topology.geometry.grid_shape` | Shape raster and the structures it can resolve | Preserve physical aspect ratio and relevant feature widths; compare a coarse/finer raster on declared TRAIN examples before freezing |
| `filtration.smoothing_sigma` | Excursion geometry itself | Treat smoothing as an observable definition, not an invisible numerical speed fix |
| Evaluation condition fraction | Number of dataset samples assessed | Approximately 10% matched sample IDs per required split; this does not mean 10% spatial nodes |
| Model query/rollout/microbatch controls | Model execution or source output law | Distinguish exact execution changes from solver/member/support approximations and record actual exposure |

There is no universal recommended spatial downsample factor for N-field data. Start with the original native field/geometry and physical measure. Adjust only after identifying the smallest meaningful feature and the cost of the actual model. The combustion example's fixed 4096 SSS points, rotating 512-site field complement and 32×128 Shape raster are **case choices**, not library-wide requirements.

Fixed support is necessary for the saved basis, geometric transforms and common observer in the current workflow. The condition IDs and observation/member randomness can change each update while these spatial indices remain fixed. Rotating field feedback samples the complement of that support; it is not redundant with changing conditions. A new all-spatial resampling scheme would need a different geometry/estimator contract.

Structured models such as native-grid DiffusionPDE reconstruct the complete field before scoring selected points. Reducing point_count therefore does not eliminate its U-Net graph. `model.train_microbatch_size` applies to the native EDM base loss, not automatically to differentiable post-training rollout. Exact checkpointing is a memory/recomputation tradeoff; changing batch size requires consistent optimizer/coherence caps and recorded epoch exposure, and is not an algorithmic acceleration claim.

## Physical measure and geometry

State uses normalized spatial mass, so uniform node counts on a nonuniform mesh are a different occupation law. Field MSE integrates the native physical measure with explicit mask and units. The selected-plus-complement estimator uses sampling corrections; renormalizing each random selected mass can change its target. Preserve field-specific masks and field order throughout fitting, training and plotting.

Scale stores its mass matrix/basis, retained modes, connected pieces, boundaries and field-unit floors. The audited FEM construction supports its 1D/2D cases; the graph fallback can operate in higher coordinate dimension but describes graph scales, not automatically physical wavelengths.

Shape's audited kernel is 2D cubical H0/H1. Native masked geometry supports a declared nonperiodic fixed mask; periodic masked geometry is unsupported. `physical_cell_overlap_v1` averages by physical cell overlap and is distinct from count-based legacy antialiasing. Unstructured IDW rasterization fills the declared rectangle; it does not infer holes, mesh connectivity or a physically valid interpolation across a gap. Supply a supported domain/mask strategy or explicitly limit the claim to the raster observable. Full-field/mass risk and raster topology need not share the same support.

## Training and evaluation risk

For every field, TRAIN compares its physically weighted **member** MSE with its own immutable SOURCE reference. The release profile sets the relative allowance to 0.03. A conditional ensemble uses independent members; a deterministic model uses one actual output. Native velocity/noise/regression loss is not replayed.

The separate evaluation rule pools squared errors over matched conditions, members and declared physical nodes before taking the square root. A 5% pooled-member RMSE point allowance is a member-MSE ratio of 1.1025. It does not mean averaging each sample's relative RMSE, and it is not the TRAIN 1.03 target. Report decoded field units, SOURCE denominator and absolute errors; when SOURCE risk is zero, show absolute differences and mark ratios unavailable.

A common affine field rescaling cancels in a ratio only when both risks use the same support, weighting and units. It does not equate TRAIN and VALIDATION populations or sampled and native risks. PI offers stochastic feedback, not per-case hard feasibility. For generators also report ensemble-mean error and member spread; a reduction in paired member risk can be caused by reduced diversity.

## Run and campaign ownership

The trainer retains its established per-run structure; R13 does not rename historical logs or change checkpoint layout. A campaign index groups these runs and their supporting material:

```text
campaign/
  INDEX.md                 one navigation/source/decision record
  configs/                 intended and resolved launch definitions
  sources/                 immutable source identities and permitted snapshots
  operations/              launch, ownership, failure and cost receipts
  runs/<descriptive-name>/<immutable-attempt>/
    resolved_config.yaml
    checkpoints/           recovery/selected/terminal states
    logs/                  complete histories and curve PNG/PDF files
  assessment/              matched predictions and reusable metric artifacts
  reports/                 raw renders and report-building material
  cache/                   reproducible expensive intermediates
  _bk/                     explicitly superseded campaign material
```

This schematic describes ownership, not a required migration of every existing trainer subdirectory. New generated payloads use the existing DATA2 project root and a stable case-owned alias on this host. Check target/capacity before launch; do not silently fall back to home storage. Active runs and unique historical evidence remain in place. See [the full lifecycle](Experiment_Artifacts.md).

Saved recording definitions specify ordered columns, types, units, meanings and loss-accumulation order. The checkpoint restores state; those saved definitions govern appending. JSON key order is not scientific meaning. Ordinary resume, runtime GPU portability and authorized horizon extensions do not rewrite old records. State/recording changes require a real fresh-process save→saved-config reload→resume→append comparison with uninterrupted execution.

Write initial loss curves as soon as history exists, then every 10 completed epochs and at learning reviews, pauses and completion. The legacy `runtime.plot_every_steps` is an epoch interval and stays 10. Refresh from recorded history without extra inference. Automatic plotting does not authorize frequent conversational monitoring; long-running monitoring follows [AGENTS.md](../AGENTS.md) and the Luna sparse-check policy.

## Cached assessment and portable publication

Generate one prediction cache per checkpoint/panel/member manifest, then reuse it for field errors, frozen SSS, scientific tasks and figures. Cache SOURCE/reference transforms. Add TRAIN model evaluation only to answer a fitting question; default routine held-out work to the declared VALIDATION panel and keep TEST separate. Forecast generation, input/output, CPU persistence scoring and queue tail, not only GPU forward time.

Keep raw predictions/checkpoints/receipts in the campaign. Keep local report bundles and selected PNG/PDF assets under `UpdatePlans/_Reports/`. Each bundle identifies raw payloads through a compact evidence index. Remote readers can find the four shared chapters and their supporting material in the [manuscript index](../UpdatePlans/Coherence_Manuscript_Foundation/00_Overall/README.md). Completed reading copies move to the collection's `_bk` with a relocation record; original scientific decisions and hash-bound raw paths stay preserved.

[Before/after visualization](Coherence_Visualization.md) renders saved fields and observer descriptors without fresh inference. Show State joint occupation/projections, Scale signed/power organization and Shape diagrams/structures where cached, alongside full A/R/S. Use the same physical coordinates, masks and value limits for comparisons and annotate each plotted field's error from exactly those displayed tensors.
