# Post-training data, support and artifact contracts

Use this guide with the [portable profile](../configs/defaults/regional_increment_sss.yaml), [mathematical interface](../ModelExplain.md) and [experiment artifact policy](Experiment_Artifacts.md). It separates configuration controls that are often all called “downsampling” even though they change different scientific objects.

## Resolution and sampling recommendations

| Control | What it changes | Recommendation for a new case |
|---|---|---|
| Dataset `time_stride` | Available time/condition records before training/split use | Start at 1 where applicable; use a larger stride only with a declared temporal/split rationale, avoiding leakage across adjacent trajectories |
| Sensor `spatial_downsample_ratio`, `temporal_downsample_ratio` | Available observation pattern for the corresponding sensor protocol | Follow the measurement task; this is not a free training-speed knob and is not the native output resolution |
| `optimization.train_fraction` with `random_epoch_subset` | TRAIN frames in one epoch | Redraw about 10% without replacement within each epoch |
| `coherence.scalable_anchored_coherence.spatial_fraction` | Spatial quadrature of all three families | Use the full domain by default. A fraction below one rotates sites and supported edges each epoch |
| `coherence.scalable_anchored_coherence.increment_position` | Physical regions for both query types | Keep `locality: 1.0`. Set `bins` in raw coordinate order. Regions group origins and leave all supported edges available |
| `coherence.prefit.point_count` | Frozen TRAIN fitting support | Use `native` to fit on the online physical projection. An integer opts into legacy fitting |
| `optimization.multitask.fidelity_budget.selected_point_count` | Selected field-risk support | Use `native` for the complete integral. Reserve space for a rotating complement only when sampling |
| Fidelity complement | Additional sampled native sites for field-risk feedback | Retain actual inclusion/proposal weights and physical mass; a rotating complement improves coverage without changing the fixed SSS basis |
| `topology.geometry.grid_shape` | Shape raster and the structures it can resolve | Preserve physical aspect ratio and relevant feature widths; compare a coarse/finer raster on declared TRAIN examples before freezing |
| `filtration.smoothing_sigma` | Excursion geometry itself | Treat smoothing as an observable definition, not an invisible numerical speed fix |
| Evaluation condition fraction | Number of dataset samples assessed | Approximately 10% matched sample IDs per required split; this does not mean 10% spatial nodes |
| Model query/rollout/microbatch controls | Model execution or source output law | Distinguish exact execution changes from solver/member/support approximations and record actual exposure |

Use the [full spatial domain](SSS_Spatial_Support.md) for point-query and grid-output models. The combustion example measures all 40,300 sites, all supported increments, and Shape on a fixed $32 \times 128$ grid. The combustion template inherits native prefit and native field risk from the regional profile. The earlier point-model runs used 4,096 prefit and field sites plus 512 extra field sites. Their fitted units cannot be carried into a native prefit. If the selected sites cover the domain, omit the complement and its reference law. Historical profiles can bind SSS itself to fixed sites.

State partitions large batches by condition, retaining all members and exact CDF intervals within each condition. Activation checkpointing trades recomputation for peak memory. If a model still exceeds available memory, lower the optimizer and coherence batch caps together and preserve the intended frame count per epoch.

## Physical measure and geometry

For static masked or curvilinear planes follow the [Full-domain SSS example](Structured_Domain_SSS.md). Declare actual control areas for cell centers, retain the valid native topology and check physical displacements against barrier and region coverage. A new mask or coordinate map requires a matching frozen operator and TRAIN prefit.

For a pretrained model with an unchanged historical dataset, follow the [geometry-file workflow](Structured_Domain_SSS.md#workflow-2-reuse-a-pretrained-source). Set `dataset.physical_measure.geometry_path` relative to the case and omit the inherited `dataset.path`. Retain the geometry file with the original archive. Inspect `prefit_storage_estimate` before starting a new child. A fresh post-training run rebuilds its observer and SOURCE references while reusing the original model and normalizer.

For new increment runs `run_manifest.json` records `increment_sha256` alongside the State and Shape file hashes and native `scalable_coherence.pt` identity. This is the existing digest of the TRAIN binding and fitted scales in `increment_scale.pt`. Checkpoint `scalable_runtime.increment_sha256` must agree. A self-consistent replacement calibrated on another TRAIN panel fails even with identical geometry. Independent loading checks the run binding, artifact digest, physical support and the original field archive fingerprint. The existing fingerprint uses file size and boundary bytes. It cannot detect every internal edit to a large archive, so retain the original immutable dataset. Only original unmarked v1 artifacts may lack the manifest key. The loader cross-checks a retained legacy last checkpoint when available. Observer-only legacy bundles retain their original internal and support checks but cannot independently attest the historical run calibration. Never update historical manifests to simulate a new run.

State uses normalized spatial mass, so uniform node counts on a nonuniform mesh are a different occupation law. Field MSE integrates the native physical measure with explicit mask and units. The selected-plus-complement estimator uses sampling corrections; renormalizing each random selected mass can change its target. Preserve field-specific masks and field order throughout fitting, training and plotting.

Increment Scale binds physical displacements, valid origins, endpoint stencils, weights and TRAIN scales. Historical spectral Scale stores its mass matrix, basis, retained modes, connected pieces, boundaries and field-unit floors. The audited FEM construction supports its 1D/2D cases; the graph fallback can operate in higher coordinate dimension but describes graph scales, not automatically physical wavelengths.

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
