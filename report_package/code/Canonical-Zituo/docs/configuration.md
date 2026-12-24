# Configuration

Configuration is a composition layer around the shared contracts. It should make a run reproducible without copying generic model definitions into every case.

## Ownership

Use these locations for new settings:

| Concern | Canonical location | Examples |
|---|---|---|
| Shared runtime policy | `configs/defaults/` | device, workers, deterministic seed |
| Shared optimization policy | `configs/defaults/base_training.yaml` | optimizer, clipping, batch defaults |
| Evaluation/checkpoint policy | `configs/defaults/` | validation loss, reconstruction, checkpoint cadence |
| Generic architecture | `configs/models/` | width, depth, backbone, sampler |
| Dataset contract | `cases/<case>/configs/dataset.yaml` | payload, fields, splits, normalization |
| Sensors | `cases/<case>/configs/sensors/` | fields, counts, sampling seed |
| Coherence/physics | case `coherence/`, `posttrain/`, `direct_physics/` | scientific weights and geometry |
| Local experiments | `cases/<case>/configs/_experiments/` | untracked temporary overrides |

Do not create coworker-named source directories or duplicate a generic model definition under multiple cases. A case may retain a thin `configs/base/<model>.yaml` launch profile for discoverability, but it should compose shared defaults, the case dataset/sensor contract, and one shared model fragment before adding small case-specific overrides.

## Composition example

The exact relative path can vary with a case layout, but the ownership should look like this:

```yaml
defaults:
  - ../../../../configs/defaults/base_training.yaml
  - ../dataset.yaml
  - ../sensors/u_only_random_variable.yaml
  - ../../../../configs/models/coordinate_mlp.yaml

case: brusselator
stage: base_training
optimization:
  batch_size: 4
output:
  experiment_name: coordinate_mlp
```

Defaults are merged in order and the current file wins. CLI overrides use dotted keys with YAML values:

```bash
python run.py train-base \
  --config configs/base/coordinate_mlp.yaml \
  --override runtime.device=cpu \
  --override optimization.batch_size=2
```

Post-training configs should inherit the source run's dataset/model/ observation contract where supported. The child config owns only its objective, rollout, trainable scope, reference policy, and output lineage.

## Voronoi-CNN on a new case

Use a two-dimensional snapshot dataset whose reader returns points in native grid order.
The dataset supplies the shape, output field order and TRAIN normalization. The sensor
file supplies the observed fields and point counts. Fixed and variable counts both work.
Keep `model.query_points`, `evaluation.query_points` and `evaluation.preview.query_points`
unset or null so every sample retains its complete spatial grid.

For a new case that follows the repository layout, place this profile in
`cases/<case>/configs/base/voronoi_cnn.yaml` and substitute the registered case name and
its sensor fragment. Set the batch size for the native grid and available memory. This
example uses the shared epoch and plotting defaults.

```yaml
defaults:
  - ../../../../configs/defaults/base_training.yaml
  - ../dataset.yaml
  - ../sensors/point_observations.yaml
  - ../../../../configs/models/voronoi_cnn.yaml

case: your_case
optimization:
  batch_size: 2
runtime:
  ordered_base_recording: true
evaluation:
  query_points: null
  preview:
    query_points: null
output:
  experiment_name: Voronoi_CNN_Sparse_Points
```

The architecture fragment provides `hidden_channels: 48` and `layers: 7`. Keep these
for the reference CNN or record any deliberate changes in the case profile. For held-out
assessment set the VALIDATION sample count to about 10% of that split and reuse the
same sample and sensor manifests across models. The
[combustion profile](../cases/turbulent_combustion/configs/base/voronoi_cnn.yaml) is a runnable example.

Run `validate` and `train-base` through the case's usual `run.py`, choosing the device
with `--override runtime.device=...`. To resume, pass
`--config <run-dir>/resolved_config.yaml --resume <run-dir>` to `train-base`. The
ordered recording profile retains the training MSE definition, its accumulation order,
and the consumed sampling state across a restart, including within an epoch.

### Optional MLP embedding for Voronoi-CNN

Omitting `model.embedding` selects `voronoi`. To train an alternative with the same
CNN decoder, add these settings to the case profile and use a new experiment name.

```yaml
model:
  embedding: mlp
  embedding_sensor_capacity: 256
  embedding_hidden_dim: 128
```

Set `embedding_sensor_capacity` to at least the sum of the maximum measurement
counts across observed fields, using `count_max` for ranges. For example, a single
field with 192–384 measurements needs a capacity of at least 384. Capacity is
also checked at reconstruction, including when replaying external sensor
manifests. `embedding_hidden_dim` defaults to 128 and the second hidden layer
has twice that width. Coarse grid sizes are inferred from the native data shape.
Coordinates, field identity and a validity flag let the option use the same
point measurements even when the number or location of sensors varies.

Start a fresh MLP run from the [combustion profile](../cases/turbulent_combustion/configs/base/voronoi_cnn_mlp_embedding.yaml),
which inherits the exact split, 256-point sensor law, optimizer, and preview
settings of the original profile. Resume each architecture using its own saved
configuration and checkpoint. [Architecture and RecFNO comparison](models.md#optional-mlp-embedding).

## Coherence post-training multitask methods

Data-driven coherence post-training can opt into the explicit `optimization.multitask` namespace. The native-retention interface described in this section either composes A/B/T into one coherence surrogate or keeps the calibrated family losses as separate tasks; its outer aggregator combines those tasks with native data-retention loss. The recommended [field-constrained SSS profile](../configs/defaults/field_constrained_sss.yaml) instead selects internal family ConFIG and per-field physical-member-MSE/PI feedback, without native-loss replay; see [external fidelity policies](#source-relative-external-fidelity-policies). Objective coefficients remain under `objectives`, while family weights and descriptor definitions stay under `coherence`.

Both interface blocks may be omitted or left empty; their defaults are `fixed_sum` and `sum`. Each block has a `method` selector and may include only the selected method's nested settings. `family_scalarization.method: none` passes calibrated A/B/T losses as separate ordered tasks, enabling the outer aggregator to process RF, A, B, and T individually. It changes task grouping only: descriptor normalization and topology `essential_weight` remain part of the scientific definition. Parameters default to STCH `mu: 0.1`, DWA `temperature: 2.0`, and CAGrad `c: 0.5`; those are implementation defaults, not selected scientific optima. The validator rejects inactive method maps and extra keys, including redundant `weights` declarations.

```yaml
objectives:
  data_retention: {enabled: true, weight: 0.1}
  coherence: {enabled: true, weight: 1.0}

optimization:
  multitask:
    family_scalarization:
      method: stch
      stch: {mu: 0.1}
    outer_aggregation:
      method: torchjd_config
```

The family method forms are `{method: none}`, `{method: fixed_sum}`, `{method: stch, stch: {mu: 0.1}}`, or `{method: dwa, dwa: {temperature: 2.0}}`; pair one with `outer_aggregation: {method: sum}`, `{method: torchjd_config}`, `{method: upgrad}`, or `{method: cagrad, cagrad: {c: 0.5}}`. STCH, DWA, and CAGrad parameter maps are optional when their method is selected and use the defaults above. Do not add objective or family weights under `optimization.multitask`.

For example, select DWA and CAGrad from a composed config with dotted overrides:

```bash
python cases/turbulent_combustion/run.py validate \
  --config configs/posttrain/abc_sliced_persistence.yaml \
  --override source_run=/path/to/source-run \
  --override optimization.multitask.family_scalarization.method=dwa \
  --override optimization.multitask.family_scalarization.dwa.temperature=2.0 \
  --override optimization.multitask.outer_aggregation.method=cagrad \
  --override optimization.multitask.outer_aggregation.cagrad.c=0.5
```

When `optimization.multitask` is present, the named outer aggregator receives the active task gradients. A zero top-level coefficient disables its objective tasks; if one task remains, its gradient is applied directly and telemetry records `modular_single_objective`. An active task with a genuinely zero gradient stays in the matrix. Invalid multi-task directions fail without fallback. Historical `optimization.gradient_balance: config`, `config_missing_behavior`, and `config_*_grad_scale` fields may arrive from inherited profiles and are ignored by this route; they retain their old behavior when `multitask` is absent. In particular, the legacy conditional ConFIG path is not the same algorithm as `torchjd_config`. Do not combine `multitask` with `component_constrained`, `topology_regularized`, or `component_constraints`; physics-only post-training does not accept this namespace.

## SOURCE-relative external fidelity policies

`optimization.multitask.external_policy` selects `lagrangian`, `rectify`, or `extended_log_barrier` and composes coherence gradients with per-field risk feedback calibrated from the original SOURCE on matching TRAIN data. The recommended [field-constrained SSS profile](../configs/defaults/field_constrained_sss.yaml) explicitly selects Lagrangian/epoch-calibrated PI feedback, `physical_member_mse_model_units` and `relative_increase: 0.03`. PI is part of that profile, while progressive allowance release remains optional. Use the [SSS guide](Scalable_Anchored_Coherence.md) and [README launch example](../README.md#4-field-constrained-sss-post-training) for this route. [Posttraining strategies](Posttraining_Strategies.md) also retains the distinct endpoint-MSE/plain-dual workflow; measured historical outcomes are in [Posttraining results](Posttraining_Results.md).

An external policy requires `vector_reduction: sum`, `objective_scale: source_mean`, `objectives.data_retention` disabled with weight zero, `objectives.coherence` enabled with weight one, and `trainable.scope: full_model`. It cannot be combined with endpoint/source-anchor objectives, component constraints, non-default legacy `gradient_balance`, non-null `outer_aggregation`, coherence warm-up/interval rescaling, recurring family-gradient diagnostics, or unsupported checkpoint selection. For the scalar-policy route, choose `family_scalarization` from `none`, `fixed_sum`, `stch`, or `dwa`; the selected family scalarizer must not include inactive method settings.

The internal three-family ConFIG composition uses `coherence_aggregation: {method: torchjd_config}` with explicit `family_scalarization: {method: none}`, a null or omitted `outer_aggregation`, one external policy, and global distribution, topology and exactly one Scale family enabled. Current SSS uses `multiscale_spectrum`; legacy A/B/T profiles use `cross_spectrum`. It combines the three family gradients with the constraint direction and reports the family sum separately; that sum is not the scalar objective optimized by ConFIG. The current validator rejects other `coherence_aggregation` methods, family scalarization with this selector, or an external policy with an active outer aggregator. Invalid directions stop without weighted-sum fallback.

The current SSS profile controls physical member-MSE per normalized field with a 3% TRAIN allowance and zero absolute allowance. Its separate held-out point allowance is 5% pooled-member RMSE, equivalent to a member-MSE ratio of 1.1025 on the same support. The generic legacy endpoint-MSE route retains its own five-percent MSE default; composing the older scalable fragment alone retains its 10% member-MSE setting. The denominator floor scales violations without relaxing any bound. TRAIN SOURCE calibration and each validation SOURCE reference are separate quantities. A training-time constraint does not certify each held-out sample.

## Post-training epoch sampling

For new post-training configurations, `optimization.sampling: random_epoch_subset` with `train_fraction: 0.10` and `steps_per_epoch: 12` draws a fresh uniform subset of TRAIN every epoch. A frame appears at most once in that epoch and can reappear in later epochs. The trainer draws the ceiling of TRAIN size times the fraction and divides it over the declared number of updates. Batch sizes differ by at most one and must fit under `optimization.batch_size`. Match the coherence batch cap to that setting. If the split is too small for twelve nonempty batches, reduce the update count. If the model exceeds memory, reduce both caps and increase the number of updates as needed to keep the intended frame count.

The combustion template uses a cap of 67 for training and coherence, with eight batches of 67 and four of 66 for its 8,000-frame TRAIN split. The manifest records the exact batch sizes and the checkpoints record completed frame visits. The saved seed and update position reproduce the epoch's subset on resume. Use the saved configuration for an existing run. Historical `full_pass` profiles continue a shuffled stream across reporting boundaries, and `independent_batches` draws a separate batch for each update.

## Training validation and checkpoints

Many modern training profiles enable `evaluation.preview.enabled: true`, which runs a fixed, seeded validation objective at `loss_every_epochs` and plots it beside the training curves in `loss_history.png`; it does not run the generative reconstruction loop. Training and validation loss panels always use a logarithmic y-axis. Panels containing zero or negative objectives use a labeled symmetric logarithmic axis so that those observations remain visible. Some post-training profiles, including SOURCE-relative external-policy profiles, disable preview and use the configured fixed-panel validation checkpoint evaluator instead. Check the stage's checkpoint-selection metric and validator rules; preview is not required by every supported post-training path. Qualitative reconstruction figures and payloads run independently at `reconstruct_every_epochs` when enabled.

Every fresh validation loss is compared with the run's best value and may replace `checkpoints/best.pt`. The rolling resumable `checkpoints/last.pt` is refreshed at `checkpointing.every_epochs`, while `checkpointing.epochs` adds immutable requested epoch files. There is no redundant `latest.pt` alias.

## Validation rules

Before opening a PR, discover every tracked YAML under `configs/`, `cases/*/configs/`, and `benchmarks/` and validate it with the shared loader. Check that defaults resolve from canonical paths, all referenced dataset and sensor files exist (or are deliberately local payloads), and stage-specific requirements are enforced. A latent Stage-2 template may intentionally fail until `model.stage1_checkpoint` is supplied; this exception must be clear in its documentation and tests.

Do not use descriptive schema files as a second, dead runtime authority. The retained snapshots are explicitly labeled in [`docs/reference/config_schema/`](reference/config_schema/); executable validation lives in `phycoflow_reconstruction.config.validate` plus its contract tests.

## Compatibility-sensitive values

Treat these as serialized or scientific interfaces: model `name`, backbone identity, parameter prefixes, field order, normalization method/statistics, sensor protocol seed/count semantics, checkpoint selection, EMA policy, and coherence/physics definitions. GL-RBF/CQ aliases remain accepted by the builder; a cleanup must not silently rename them or change defaults.
