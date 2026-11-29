# PhyCoFlow Multi-Field Reconstruction

Research navigation: [plans and reports](UpdatePlans/README.md), [Round 5 final report](UpdatePlans/_Reports/Coherence_Adaptive_Repair/Round_5/report.md), [storage map](docs/Storage_Map.md), and [artifact rules](docs/Experiment_Artifacts.md). Closed rounds are collected under `_bk`; use the report library for Markdown reading.

> **UPDATE — State, Scale and Shape for your own data:** The new **Scalable Anchored Coherence** profile adds physical-measure State distances, signed multiscale fields with complete joint anchors, and fixed-transform persistence. It shares sampled field/pair queries between Scale and Shape, freezes informative State directions from TRAIN/SOURCE, and calibrates internal gradient strengths during the first 10 epochs. See [the profile guide](docs/Scalable_Anchored_Coherence.md) and [the mathematical definitions](ModelExplain.md#7-data-driven-coherence-model).

> <strong style="color: #d1242f;">🔴 Recommended new profile: Scalable Anchored Coherence, with dense SOURCE-relative Lagrangian fidelity and three-family ConFIG.</strong> Start from [the shared fragment](configs/defaults/scalable_anchored_coherence.yaml); supply your case's fields, geometry, physical measure, units and completed SOURCE. Existing profiles retain their definitions and behavior.

> **Have a dataset and a trained SOURCE?** Follow [the recommended profile](#611-start-with-the-recommended-profile), then [validate and launch](#63-validate-launch-and-resume-on-your-data). `post-train` automatically fits the coherence representations on TRAIN before its first optimizer update; no separate fit script is needed. You supply the physical measure, geometry, task floors and fidelity allowance.

> **Development and reference status:** The model choices in [§5.2](#52-select-a-model) describe available interfaces and reference configurations; they do not establish an accuracy ranking or efficacy on your dataset. The new `fast_lagrangian`, `lpc_ordered`, and `execution_strategy` methods remain [experimental development/testing routes](docs/posttraining/FAST_LAGRANGIAN_LPC_USER_GUIDE.md). DiffusionPDE source training uses conditional EDM by default.

> **Existing checkpoints:** Base and post-trained models retain their loading contract with their original resolved model configuration, normalization and dataset contract, including saved EMA state where required. Legacy DiffusionPDE weights cannot be upgraded into EDM weights; retrain for the EDM profile. Loading a model for evaluation does not guarantee exact training continuation: resume also verifies optimizer/controller state and, for the new opt-in methods, implementation bindings.

PhyCoFlow reconstructs complete physical states from sparse, multi-field measurements. The primary research workflow studies whether data-driven physical-coherence post-training improves the coherence of a reconstructed state while preserving the immutable source checkpoint and the supervised data contract.

Start with [coherence post-training](#6-coherence-post-training) to configure a method for your own data, supply your trained SOURCE, and launch or resume a child run. The [strategy guide](docs/Posttraining_Strategies.md) provides detailed compatibility rules and worked examples; the [topology reference](src/phycoflow_reconstruction/coherence/families/topology/README.md) covers native-grid topology workflows.

The cross-spectrum `self_spectrum` term remains opt-in because its raw-power calculation can be unstable. Topology includes several research strategies; the active-emulsion recipe uses native periodic `cubical_persistence`. Its execution and training updates have been verified; scientific efficacy depends on the selected checkpoint and held-out evaluation.

The standard lifecycle is:

```text
dataset contract → case + sensors → shared model → base checkpoint
                                               ↓
                              coherence post-training → evaluation
```

Physics-informed training and historical compatibility routes are available, but remain explicit alternatives to this primary workflow.

## 0. Table of contents

- [1. Start here](#1-start-here)
  - [1.1 First successful local run](#11-first-successful-local-run)
  - [1.2 Which command should I use?](#12-which-command-should-i-use)
- [2. Repository architecture](#2-repository-architecture)
- [3. Dataset contract](#3-dataset-contract)
- [4. Use an existing case or build a new one](#4-use-an-existing-case-or-build-a-new-one)
  - [4.1 Use an existing case](#41-use-an-existing-case)
  - [4.2 Build a new case](#42-build-a-new-case)
- [5. Prepare a config, select a model, and pre-train](#5-prepare-a-config-select-a-model-and-pre-train)
  - [5.1 Understand config composition](#51-understand-config-composition)
  - [5.2 Select a model](#52-select-a-model)
  - [5.3 Validate, smoke-test, train, and resume](#53-validate-smoke-test-train-and-resume)
  - [5.4 Model-specific examples](#54-model-specific-examples)
- [6. Coherence post-training](#6-coherence-post-training)
  - [6.1 Prepare a portable configuration](#61-prepare-a-portable-configuration)
    - [6.1.1 Start with the recommended profile](#611-start-with-the-recommended-profile)
    - [6.1.2 What the trainer fits automatically](#612-what-the-trainer-fits-automatically)
    - [6.1.3 Configure alternative family profiles](#613-configure-alternative-family-profiles)
  - [6.2 Choose scalarization, gradient balancing and fidelity feedback](#62-choose-scalarization-gradient-balancing-and-fidelity-feedback)
  - [6.3 Validate, launch and resume on your data](#63-validate-launch-and-resume-on-your-data)
  - [6.4 Physics post-training and direct training](#64-physics-post-training-and-direct-training)
- [7. Evaluation and local outputs](#7-evaluation-and-local-outputs)
  - [Quick commands for a saved A+B+C run](#quick-commands-for-a-saved-abc-run)
  - [7.1 Single-snapshot reconstruction figure](#71-single-snapshot-reconstruction-figure)
  - [7.2 Multi-snapshot reconstruction statistics](#72-multi-snapshot-reconstruction-statistics)
  - [7.3 Multi-snapshot physical-coherence statistics](#73-multi-snapshot-physical-coherence-statistics)
    - [7.3.1 Global-distribution coherence](#731-global-distribution-coherence)
    - [7.3.2 Cross-spectrum coherence](#732-cross-spectrum-coherence)
    - [7.3.3 Topology coherence](#733-topology-coherence)
- [8. Benchmarks and reproducibility](#8-benchmarks-and-reproducibility)
- [9. Contributing](#9-contributing)
  - [9.1 Find the right code boundary](#91-find-the-right-code-boundary)
  - [9.2 Make and verify a change](#92-make-and-verify-a-change)

## 1. Start here

Run every command in this README from the repository root unless a section says otherwise. Install the shared package in a virtual environment or conda environment:

```bash
conda env create -f environment.yml
conda activate phycoflow_reconstruction
python -m pip install -e '.[dev]'
```

The optional `multitask` extra provides TorchJD ConFIG, UPGrad and CAGrad; `posttrain_constraints` provides Cooper for Lagrangian fidelity feedback. For these methods and saved-run figures, install:

```bash
python -m pip install -e '.[dev,multitask,posttrain_constraints,topology,plot]'
```

`topology` adds GUDHI when using persistence losses; `keops` is needed only for source models configured with that neighbor backend. `plot` supports saved-run figures. The separate `posttrain` extra provides the older `conflictfree` ConFIG route; it is not a substitute for `multitask`. `operator` supplies GeoFNO/FNO backbones, and `legacy` supports the optional Demo50 neighbor-search path. Install the extras required by your selected source model and strategy.

### 1.1 First successful local run

Datasets are intentionally local and are normally not committed. Link a payload into the canonical catalog without copying it, then validate it:

```bash
python scripts/data/link_dataset.py \
  --case brusselator \
  --source /absolute/path/to/brusselator.h5

python scripts/data/validate_dataset.py datasets/brusselator/brusselator.h5
python cases/brusselator/run.py validate \
  --config configs/base/coordinate_mlp.yaml
```

Launch a one-step CPU smoke run before spending time on a full experiment:

```bash
python cases/brusselator/run.py train-base \
  --config configs/base/coordinate_mlp.yaml \
  --override runtime.device=cpu \
  --max-steps 1
```

Remove `--max-steps 1` for a real run. Outputs are written under `cases/brusselator/runs/<experiment_name>/<run-id>/`; this directory is intentionally ignored by Git. On this host, new campaigns use the case path as a stable logical alias for generated payloads on DATA2; see [experiment artifact organization](docs/Experiment_Artifacts.md) before creating a campaign.

### 1.2 Which command should I use?

Every case exposes the same thin command-line interface through `cases/<case>/run.py`:

| Goal | Command | Main input |
|---|---|---|
| Check a composed config and local dataset | `validate` | `--config <yaml>` |
| Freeze sensor locations for matched comparisons | `build-manifest` | config, split, output path |
| Pre-train/base-train a reconstruction model | `train-base` | base config |
| Refine an immutable trained model | `post-train` | post-training config plus `source_run` |
| Train a direct physics-informed model | `train-direct` | direct-physics config |
| Produce numerical metrics for a run | `evaluate-run` | run directory and checkpoint |
| Rebuild training/coherence history figures | `render-history` | run directory |
| Produce snapshot, set, and coherence figures | `visualize-run` | run directory and visualization options |
| Refresh explanatory figures from saved set metrics | `render-coherence-explanatory` | run directory, split, checkpoint |

Use `python cases/<case>/run.py <command> --help` for the exact options supported by the checked-out code. A practical end-to-end path is:

```text
link + validate dataset
        ↓
validate base config → train-base → evaluate-run / visualize-run
                                      ↓
                 validate post config → post-train → compare / visualize
```

## 2. Repository architecture

The reusable implementation is under `src/phycoflow_reconstruction/`:

- `contracts.py` defines dataset, observation, reconstruction, loss, capability, coherence, and physics boundaries;
- `data/` handles payload adapters, normalization, splits, manifests, and sensor protocols;
- `models/` contains deterministic, generative, operator, flow, and isolated historical-compatibility adapters;
- `coherence/` contains reference banks, family composition, observation consistency, and the State, signed multiscale Scale, legacy cross-spectrum, and Shape families;
- `training/` owns base training, coherence/physics post-training, direct physics, checkpoints, rollout, previews, and monitoring;
- `evaluation/`, `physics/`, `config/`, and `cli.py` provide shared evaluation, case-independent physics interfaces, config composition, and command routing.

The point-cloud flow package keeps the low-level tensor core separate from the project adapter:

```text
models/flows/pointcloud/core/       model math, geometry, attention, priors,
                                   tensor training/reconstruction primitives
models/flows/pointcloud/runtime/   builder, EMA, checkpoint and tensor runtime
models/flows/pointcloud/adapters/  project contracts, lifecycle, registry glue
```

See [docs/architecture.md](docs/architecture.md) for dependency direction and [docs/models.md](docs/models.md) for model capabilities and stages.

Each `cases/<case>/` directory owns only scientific meaning and launch profiles: field metadata, physical diagnostics/providers, dataset selection, sensor protocols, coherence/physics settings, and a thin `run.py`. Generic models and trainers never import a named case.

Generic model fragments live once in `configs/models/`; shared runtime, optimization, evaluation, and checkpoint defaults live in `configs/defaults/`. Case launch profiles compose those fragments and carry only scientifically meaningful overrides. Configuration ownership and composition rules are described in [docs/configuration.md](docs/configuration.md).

## 3. Dataset contract

`datasets/` is a local catalog, not a place to commit normal payloads. Track the schema and reproducibility instructions, while keeping HDF5/PT/NumPy payloads, links, and derived caches local. The canonical contract requires a dense field state, coordinates, time/condition metadata, field order, logical shape, and declared train/validation/test split semantics. See:

- [datasets/README.md](datasets/README.md) for the catalog;
- [datasets/SCHEMA.md](datasets/SCHEMA.md) for the accepted HDF5/PT structure;
- [docs/reproducibility.md](docs/reproducibility.md) for normalization, lineage, and release rules.

Validate an individual payload or all known catalog entries:

```bash
python scripts/data/validate_dataset.py datasets/brusselator/brusselator.h5
python scripts/data/validate_dataset.py --all
```

Missing optional local payloads are reported by validation; they are never fabricated by the repository.

## 4. Use an existing case or build a new one

### 4.1 Use an existing case

The maintained case workspaces are under `cases/`. Start by reading `cases/<case>/README.md`, then inspect its `configs/dataset.yaml`, sensor profiles, and base launch profiles. From the repository root:

```bash
python cases/brusselator/run.py validate \
  --config configs/base/coordinate_mlp.yaml
```

Paths passed to a case launcher are resolved relative to that case directory. Therefore `--config configs/base/coordinate_mlp.yaml` means `cases/brusselator/configs/base/coordinate_mlp.yaml`, while commands in `scripts/` normally receive repository-relative paths.

Sensor definitions live under `cases/<case>/configs/sensors/`. Random sensor profiles are appropriate for training; use a fixed manifest when runs must see exactly the same locations:

```bash
python cases/brusselator/run.py build-manifest \
  --config configs/base/coordinate_mlp.yaml \
  --split validation \
  --max-samples 8 \
  --output manifests/validation_sensors.json
```

Manifests are local/generated and should not be committed except for a small, immutable benchmark fixture explicitly covered by a test and reproduction protocol.

### 4.2 Build a new case

Use `cases/brusselator/` as the clearest complete example. A new `cases/<new_case>/` should contain scientific meaning and launch profiles, not copies of shared trainers or models:

1. Add `case.py` and register one `CaseSpec` with the case name, ordered field names and units, reconstruction unit, mesh type, logical grid shape, and optional physics/diagnostics factories.
2. Add a thin `run.py` that places the repository `src/` directory on `sys.path`, imports the case registration, and calls `run_case_cli("<new_case>", Path(__file__).resolve().parent)`.
3. Document the local payload under `datasets/<new_case>/README.md`, add it to the table in `datasets/README.md`, and create `cases/<new_case>/configs/dataset.yaml` with paths, field order, split policy, and normalization source.
4. Add sensor profiles under `configs/sensors/`. Make field names and counts match the dataset contract exactly.
5. Add discoverable base launch profiles under `configs/base/`. Each profile should compose shared defaults, the case dataset, one sensor profile, and one shared model fragment.
6. Add `diagnostics.py` only for case-specific physical metrics. Add `physics.py` only when the case exposes a differentiable `PhysicsProvider` for direct or physics post-training.
7. Add a short case README explaining the physics, fields, expected payload, supported models, sensors, and known limitations.
8. Validate the dataset and every new config, run a one-step CPU smoke, and add contract tests for registration, shapes, field order, splitting, and any physics/diagnostic boundary.

Generic implementation always belongs under `src/phycoflow_reconstruction/`. If code would be useful to two cases, move it into the shared package instead of copying it between case directories.

## 5. Prepare a config, select a model, and pre-train

### 5.1 Understand config composition

Config files use an ordered `defaults` list. Files are merged from top to bottom, and the leaf file wins. A normal base profile has four layers:

```yaml
# cases/<case>/configs/base/<model>.yaml
defaults:
  - ../../../../configs/defaults/base_training.yaml
  - ../dataset.yaml
  - ../sensors/<sensor_profile>.yaml
  - ../../../../configs/models/<model>.yaml

case: <case>
optimization: {batch_size: 4, epochs: 1000}
runtime: {device: cuda:0, seed: 42}
output: {experiment_name: <case>_<model>_base}
```

Keep each setting with its owner:

| Setting | Put it here |
|---|---|
| Generic architecture and model name | `configs/models/` |
| Shared training, runtime, evaluation, checkpoint defaults | `configs/defaults/` |
| Payload, fields, splits, normalization | `cases/<case>/configs/dataset.yaml` |
| Sensor fields, counts, protocol, seed | `cases/<case>/configs/sensors/` |
| Small case/model launch overrides | `cases/<case>/configs/base/` |
| Temporary local experiments | `cases/<case>/configs/_experiments/` (untracked) |
| Coherence or physics hypothesis | case `coherence/`, `posttrain/`, or `direct_physics/` |

Use repeated dotted CLI overrides for machine- or run-specific values instead of editing a tracked scientific config:

```bash
python cases/<case>/run.py validate \
  --config configs/base/<model>.yaml \
  --override runtime.device=cuda:1 \
  --override optimization.batch_size=2
```

Do not put an absolute workstation path, a one-off GPU choice, or a coworker's run ID into a reusable tracked profile. See [docs/configuration.md](docs/configuration.md) for composition and compatibility rules.

### 5.2 Select a model

The public registry names and their intended entry points are:

| Model | Use it when | Important note |
|---|---|---|
| `coordinate_mlp`, `mlp_rbf` | A small deterministic point baseline is sufficient | Fastest place to test a new case contract |
| `deeponet`, `senseiver` | Sparse sensor-token reconstruction is needed | Deterministic masked-MSE training |
| `mimonet` | A sparse-input branch--trunk operator is appropriate | Multiplicative branch fusion; see the fixed 256-T turbulent-combustion profile |
| `geofno` | A structured-grid operator is appropriate | Install the `operator` extra |
| `diffusion_pde` | A grid-based generative reconstruction is needed | Complete 2-D targets; U-Net can require substantial GPU memory |
| `latent_fm` | Latent generative flow is desired | Train Stage 1 first; Stage 2 is the reconstruction source |
| `pointcloud_ffm` | Point-cloud rectified flow is desired | FNO backbone may need the `operator` extra |
| `gl_rbf_cq` | Coherence-ready point-cloud flow with cached K/V is needed | Preserve checkpoint/state compatibility contracts |
| `pinn` | Direct equation-based training is required | Use `train-direct`, not `train-base` |

Read [docs/models.md](docs/models.md) before changing a model or selecting one for a formal experiment. Point models consume sparse observation tokens. MIMONet consumes fixed-capacity sensor-value and sensor-location branches plus query coordinates; GeoFNO rasterizes observations and their support mask. Diffusion and flow models retain their native noise/velocity objectives.

### 5.3 Validate, smoke-test, train, and resume

Always validate the fully composed config first:

```bash
python cases/<case>/run.py validate --config configs/base/<model>.yaml
```

Then run a short smoke and the real pre-training/base-training job:

```bash
# Integration smoke only; its checkpoint is not a scientific source run.
python cases/<case>/run.py train-base \
  --config configs/base/<model>.yaml \
  --override runtime.device=cpu \
  --max-steps 1

# Full run.
python cases/<case>/run.py train-base \
  --config configs/base/<model>.yaml
```

To continue an interrupted compatible run, pass its rolling checkpoint explicitly:

```bash
python cases/<case>/run.py train-base \
  --config configs/base/<model>.yaml \
  --resume runs/<experiment>/<run-id>/checkpoints/last.pt
```

Each run stores the resolved config, checkpoints, metrics, provenance, histories, and previews under `cases/<case>/runs/<experiment>/<run-id>/`. Inspect `resolved_config.yaml` before comparing runs: it is the authoritative record of what was actually launched.

### 5.4 Model-specific examples

The MIMONet turbulent-combustion profile instantiates the [released branch--trunk operator](https://zenodo.org/records/21986357) with two ReLU FCN branches: one receives temperature values and validity bits, and the other receives the paired two-dimensional sensor locations and validity bits. Their 256-dimensional outputs multiply elementwise. A query-coordinate trunk supplies a separate 256-term basis for each of the five output fields. This is the local combustion adaptation of the general MIMONet class; the paper's lid-driven-cavity example uses one branch and three outputs. The maintained profile fixes the input at **256 T sensors per training sample**, sorts their slots by canonical point index, uses 4,096 training queries, and configures 5,000 epochs. No other measured field or operating condition enters the branches. The repository trainer uses AdamW at a fixed $10^{-4}$ learning rate with $10^{-6}$ weight decay and clip norm 1:

```bash
python cases/turbulent_combustion/run.py validate \
  --config configs/base/mimonet_5000ep.yaml
python cases/turbulent_combustion/run.py train-base \
  --config configs/base/mimonet_5000ep.yaml \
  --override runtime.device=cuda:0
```

The branch widths are 512 and the trunk width is 256, with three ReLU hidden layers in each FCN. The active two-dimensional coordinates and fixed 256-slot capacity give 2,430,981 trainable parameters. The shared 256-dimensional basis is an architectural choice, not a parameter-count matching target. The intended comparison budget is 256 T values with their locations; check each other run's resolved sensor profile before claiming that budget is matched. See [ModelExplain.md](ModelExplain.md#34-mimonet-operator) for the exact packing and contraction equations.

The maintained template sorts sampled sensors by canonical point index before flattening, so the value and location branches receive the same deterministic order for each selected sensor set. A slot is the sensor's rank within that set, not its absolute grid index. Configs created before `model.sensor_order` retain input order for checkpoint compatibility; with random sensor selection, that gave a position-sensitive FCN random input slots. The earlier random-slot-order experiment was retired after diagnosis. The corrected 256 T sensor run is under `cases/turbulent_combustion/runs/tc_mimonet_point_index_256t_5000ep_gpu0/`.

The local `0_demo_TurbulentCombustion` Cond_T run has a different training contract. It trains with **192--384** T sensors and a 384-slot branch, using exactly 256 only in fixed reconstruction diagnostics. It sorts slots by the stored point index, includes the constant third coordinate, trains on a random 9,000-frame split with Adam and cosine annealing, and averages validation loss over all 1,000 random holdouts. This repository trains on the chronological first 8,000 frames; its training-preview validation curve is one fixed later frame, evaluated every ten epochs. The two loss curves therefore cannot be interpreted as a controlled model comparison. Field normalization is mean/std in both runs, but each uses statistics from its own training split.

The tracked Senseiver example below shows the total training objective and fixed-validation loss over a completed 5,000-epoch turbulent-combustion base run. Each run writes its current `loss_history.png` at the run root.

<img src="docs/assets/reconstruction_examples/senseiver_base_5000ep_loss_history.png" alt="Senseiver 5000-epoch base-run training and validation loss history" width="78%">

DiffusionPDE uses conditional EDM for new SOURCE training. The shared `configs/models/diffusion_pde.yaml` profile selects the conditioned U-Net, weighted clean-field denoising and EMA evaluation. The case profiles set 32-step Heun reconstruction for both evaluation and training previews:

```bash
python cases/<case>/run.py train-base --config configs/base/diffusion_pde.yaml

# Complete turbulent-combustion source profile.
python cases/turbulent_combustion/run.py train-base --config configs/base/diffusion_pde.yaml
```

For your own case, import the shared model profile, use TRAIN mean/std normalization and complete two-dimensional target grids, and set both `evaluation.generation_steps` and `evaluation.preview.generation_steps` to `32`. Keep both query-point budgets `null`. Set batch and `model.train_microbatch_size` to fit your accelerator. See the [DiffusionPDE guide](docs/diffusion_pde_edm.md) for the equations, a complete case template and evaluation commands. Training loss measures denoising; reconstruction quality is measured separately by the preview and fixed validation panel.

Latent flow has an explicit two-stage lifecycle:

```bash
python cases/<case>/run.py train-base --config configs/base/latent_fm_stage1.yaml
python cases/<case>/run.py train-base --config configs/base/latent_fm_stage2.yaml \
  --override model.stage1_checkpoint=runs/<stage1>/<run-id>/checkpoints/best.pt
```

Stage 2 strictly loads and freezes the Stage-1 autoencoder. It is the sparse reconstruction source; Stage 1 is a prerequisite checkpoint only.

## 6. Coherence post-training

Post-training creates a child from your completed **SOURCE** run. Have your case launcher, dataset and SOURCE run directory ready; the directory supplies `resolved_config.yaml` and the chosen file under `checkpoints/`. If you are starting with a new dataset, register its case and data contract in §3–4 and train its SOURCE using §5. If your SOURCE is already trained, start below.

The child inherits the SOURCE's dataset, model, observations and normalization. You configure its coherence geometry, physical measure and training settings. On a fresh child, `post-train` fits and saves the TRAIN representations automatically before the first optimizer update. The SOURCE checkpoint is hashed before and after training and remains unchanged.

### 6.1 Prepare a portable configuration

#### 6.1.1 Start with the recommended profile

Create `cases/<case>/configs/posttrain/scalable_coherence.yaml` using this standalone profile. Replace `<case>` with your registered case name. The shared fragment defines State, Scale and Shape, their sampled computation, family ConFIG and dense SOURCE-relative fidelity feedback. All fields come from your dataset's ordered field list; the single-field case automatically omits mutual terms.

```yaml
# cases/<case>/configs/posttrain/scalable_coherence.yaml
defaults:
  - ../../../../configs/defaults/scalable_anchored_coherence.yaml

stage: post_training
case: <case>
source_run: null                  # supplied at launch
source_checkpoint: last.pt
inherit_base_config: true
source: {kind: native_run, allow_integration_source: false}

# Example for a complete rectilinear snapshot domain.
dataset: {physical_measure: native_rectilinear_area}

# Set these to your intended SOURCE reconstruction protocol.
rollout: {steps: 2, solver: euler}
observation_consistency: {mode: endpoint_smooth, strength: 1.0, sigma: 0.05, schedule_power: 2.0, final_clamp: true, chunk_size: 4096}

optimization:
  epochs: 100
  batch_size: 16
  train_fraction: 0.2
  lr: 5.0e-5
  weight_decay: 1.0e-6
  grad_clip: 1.0
  gradient_balance: weighted_sum
  multitask:
    fidelity_budget: {relative_increase: 0.10}

coherence:
  family_balance: {mode: none}
  compute_budget: {batch_size: 16, point_count: 4096, query_seed: 100045}
  families:
    multiscale_spectrum:
      geometry: {operator: fem_p1, coordinate_scaling: none}
      bands: {count: 2}
      calibration: {field_unit_floor: 0.0001}
    topology:
      geometry: {grid_shape: [32, 32]}

runtime: {seed: 42, device: cuda:0, deterministic: true, num_workers: 0, data_strategy: async_cpu, progress: true}
evaluation: {split: validation, max_samples: 32, query_points: 4096, generation_steps: 2, seed: 2027}
checkpointing: {enabled: true, every_epochs: 10, save_epoch_one: true, selection_metric: reconstruction_mse}
output: {experiment_name: coherence_posttraining}
```

Choose the example's budgets for your data: set `evaluation.max_samples` to approximately 10% of the validation conditions and use matched sample IDs across comparisons. Set `point_count` and `evaluation.query_points` to the same supported spatial query budget, and keep `generation_steps` aligned with the rollout. `train_fraction` controls training exposure, independently of evaluation coverage. Loss curves refresh every 10 completed epochs through the shared fragment.

The accuracy allowance is `optimization.multitask.fidelity_budget.relative_increase`, not a ConFIG hyperparameter. Here `0.10` permits each field's TRAIN physical member-MSE to rise to `1.10 * SOURCE_member_MSE` when `absolute_allowance: 0.0`; it does not mean 10% absolute MSE or a 10% relative-L2 error. The shared profile selects `metric: physical_member_mse_model_units`, which averages independent members' squared reconstruction errors before reducing over fields; it is different from squared error of the ensemble mean. ConFIG combines the State/Scale/Shape gradient directions, while the external Lagrangian controller supplies field-fidelity feedback. PI gains control the response, not the allowed increase. An explicitly configured `external_policy.lagrangian.control_schedule: epoch_smoothstep` with `control_release_epochs: 100` releases the allowance from zero to its final value over 100 reporting epochs, as in Round 10; this schedule and its PI settings are not enabled merely by setting `relative_increase`.

This is soft online TRAIN feedback, not a projection or a guarantee that sampled or VALIDATION risks remain below the limit. VALIDATION uses its own matched SOURCE denominator and a separately declared qualification rule. Read [allowances and PI control](docs/Fidelity_Budget_Posttraining.md#allowance-pi-response-and-config-have-different-roles) and [loss-curve interpretation](docs/Scalable_Anchored_Coherence.md#reading-loss_historypng) before comparing plots or changing controller settings. The later endpoint-MSE/5% examples describe the older route; they do not override this profile's member-MSE/10% settings.

| You provide | The trainer computes |
|---|---|
| SOURCE run and checkpoint, with its dataset/model/observation contract | Strict SOURCE loading and shared reconstruction endpoints |
| Physical integration measure: native nodal area weights for the example, or explicit native weights with a geometry/units receipt | Weighted occupation distances and sampling-corrected field risks |
| Scale coordinate units, geometry, bands and positive field-unit floors | TRAIN spectral representation, scales and connected-piece means |
| Shape raster, boundary/periodicity and interpolation or physical-overlap mapping | Fixed TRAIN transforms and pooled persistence-distance scales |
| Epoch horizon, learning rate, batch/query budgets and per-field fidelity allowance | Internal gradient calibration, query sampling and online fidelity feedback |

The automatic profile operates on snapshot data with compact valid query points and a differentiable SOURCE that accepts selected-query inference; Shape uses a two-dimensional raster. Choose the geometry, boundary conventions and floors in the [profile guide](docs/Scalable_Anchored_Coherence.md) for your domain. With `inherit_base_config: true`, dataset, model and observation settings come from the SOURCE; the child's explicit `dataset.physical_measure` is retained. Fields, units and dataset paths therefore belong in the SOURCE's case contract.

Use this standalone file when moving from an older profile: YAML defaults merge recursively, so an old common file can carry additional families or optimizer settings into the new method. The [alternative profiles below](#613-configure-alternative-family-profiles) and §6.2 describe those choices separately; the shared fragment already supplies the recommended optimizer policy.

#### 6.1.2 What the trainer fits automatically

Run the commands in §6.3 after choosing the case settings above. `validate` checks the resolved configuration and dataset. The first `post-train` creates a child and performs the following sequence:

1. Load the selected SOURCE and TRAIN data. Fit family geometry and reference scales, select informative State directions from matched TRAIN/SOURCE reconstructions, and fit Shape transforms and pooled scales. Scalable prefit uses a reproducible bounded TRAIN sample: up to `min(32, ceil(0.1 * TRAIN conditions))` by default; `coherence.scalable_anchored_coherence.max_samples` changes its cap.
2. Save the fitted representations in the child's `artifacts/` directory, freeze them, and calibrate the SOURCE-relative field-risk reference. These preparation stages perform no optimizer updates.
3. Begin child training. The model adapter automatically selects two independent members and fair scores for generative models, or one prediction and paired distances for deterministic models. Every family shares the same reconstructed members. `target_use: paired_supervised` means each condition has a dense reference; it supports either scoring mode.
4. Probe internal component gradients on the first ordinary training batch at epochs 1, 3, 6, 8 and 10. Freeze those coefficients after epoch 10 and continue training with them. This early-training calibration is separate from the representation fitting completed before training.

No separate fit command or manual fair/paired switch is needed. The profile fits from TRAIN data and the completed SOURCE; validation is used for assessment and checkpoint selection.

| Child output | Purpose |
|---|---|
| `artifacts/global_distribution_family.pt`, `artifacts/multiscale_spectrum_family.pt`, `artifacts/topology_family.pt` | Fitted family definitions, geometry and reference scales |
| `artifacts/scalable_coherence.pt` | Frozen State direction bank, pooled Shape calibration and TRAIN/SOURCE/data identities |
| `artifacts/scalable_fit_cost.json` | Scalable prefit sample count, SOURCE forward count and elapsed time |
| `artifacts/fidelity_budget_reference.json` | Per-field SOURCE risk reference and fidelity-budget settings |
| `logs/history.jsonl`, `logs/scalable_updates.jsonl` and curve PNG/PDF files in `logs/` | Recorded training losses, sampler/calibration journal and loss curves |
| `checkpoints/last.pt` | Recovery model, optimizer, sampler, controller, calibration and random states |

Resume the same child with the same profile and SOURCE to reload its fitted artifacts and continue its saved calibration/training state. Keep the whole child run directory when moving a run. For several pretrained SOURCEs, launch a fresh child for each: every child creates its own fit files binding the SOURCE checkpoint, field order, normalization, TRAIN data and query support.

#### 6.1.3 Configure alternative family profiles

The following templates cover custom family subsets and the established configuration routes. For the recommended three-family method, use §6.1.1 and proceed directly to §6.3. Full-query references and detailed definitions are described in the [Scalable Anchored Coherence guide](docs/Scalable_Anchored_Coherence.md).

Keep reusable family definitions in `cases/<case>/configs/coherence/` and launch profiles in `cases/<case>/configs/posttrain/`. Commit reusable configuration with `source_run: null`; supply your local SOURCE at launch. Choose the fields, field pairs, query geometry and statistical targets appropriate to your own data. The State, Scale and Shape registry names are `global_distribution`, `multiscale_spectrum` and `topology`; legacy `cross_spectrum` remains available. They share reconstruction draws from the same observation batch.

The common file owns the source contract, optimizer, runtime, rollout, evaluation, and shared coherence compute budget. This template starts with native reconstruction loss plus coherence. Replace `<case>` and field placeholders, choose budgets for your data, and add a selector block from §6.2:

```yaml
# cases/<case>/configs/posttrain/_common.yaml
stage: post_training
case: <case>
source_run: null
source_checkpoint: best.pt
inherit_base_config: true
source: {kind: native_run, allow_integration_source: false}

objectives:
  data_retention: {enabled: true, weight: 0.1}
  coherence: {enabled: true, weight: 1.0}

rollout: {steps: 2, solver: euler}
observation_consistency: {mode: endpoint_smooth, strength: 1.0, sigma: 0.05, schedule_power: 2.0, final_clamp: true, chunk_size: 4096}
trainable: {scope: full_model}

optimization: {epochs: 100, batch_size: 16, train_fraction: 0.2, lr: 5.0e-5, weight_decay: 1.0e-6, grad_clip: 1.0, gradient_balance: weighted_sum, config_missing_behavior: error}
runtime: {seed: 42, device: cuda:0, deterministic: true, num_workers: 0, data_strategy: async_cpu, progress: true}
evaluation: {split: validation, max_samples: 32, query_points: 4096, generation_steps: 2, seed: 2027}
checkpointing: {enabled: true, every_epochs: 10, save_epoch_one: true, selection_metric: reconstruction_mse}
posttrain_fidelity: {max_relative_mse_increase: 0.05, behavior: report}

coherence:
  schedule: {start_epoch: 1, every_n_steps: 1, weight_warmup_epochs: 0, interval_rescale: false}
  compute_budget: {batch_size: 16, point_count: 4096, query_policy: fixed_shared, query_seed: 100045}
```

The leaf file owns the scientific hypothesis: enabled families, field names from the inherited dataset contract, component weights, target source, family balancing, and the experiment name. For example:

```yaml
# cases/<case>/configs/posttrain/global_distribution_paired.yaml
defaults: [_common.yaml]

coherence:
  family_balance: {mode: none}
  families:
    global_distribution:
      enabled: true
      weight: 1.0
      target_use: paired_supervised
      units: model_units
      fields: [<field_a>, <field_b>]
      reference_bank: {enabled: false}
      components:
        self: {enabled: true, weight: 1.0}
        mutual: {enabled: true, weight: 1.0, directions: 8, seed: 1234}
        cross: {enabled: true, weight: 1.0, directions: 16, top_fraction: 0.1, seed: 1234, include_axes: true, qmc: true}

output: {experiment_name: <case>_posttrain_global_distribution}
```

For `target_use: paired_supervised`, disable the reference bank and supply each reconstruction's dense target. For `training_reference`, enable the frozen TRAIN reference bank and match its `points_per_sample` to `coherence.compute_budget.point_count`. Cross-spectrum and topology require `query_policy: fixed_shared`; configure spectral field pairs and topology raster/periodicity for your geometry. Cross-spectrum needs coherence batch size ≥2 for `same_frequency` and ≥3 for `cross_frequency`; the optimizer batch must cover that coherence batch. Keep the experimental `self_spectrum` component disabled unless deliberately testing it. See the [family implementations and guides](src/phycoflow_reconstruction/coherence/families) and [topology reference](src/phycoflow_reconstruction/coherence/families/topology/README.md) for full family definitions.

Use `coherence.family_balance.mode: none` for unit family scales, or `initial_grad_norm` for one-time SOURCE gradient calibration. These scales and `coherence.families.<name>.weight` set relative family contributions; they are separate from the scalarization and gradient algorithms below. Adapt rollout settings to the source model's reconstruction contract; the example's two Euler steps are a budget choice, not a requirement for every architecture.

### 6.2 Choose scalarization, gradient balancing and fidelity feedback

The recommended profile in §6.1.1 already selects three-family ConFIG and dense Lagrangian feedback with physical-measure field risks. Use this section when configuring another aggregation or fidelity route; its standalone examples use the established endpoint-MSE metric.

Set `optimization.gradient_balance: weighted_sum` when using the explicit `optimization.multitask` interface. Choose one of the following routes; native reconstruction loss means the source model's own training loss, which can differ across architectures.

| Route | What is optimized | Selectors under `optimization.multitask` |
|---|---|---|
| Hierarchical | Scalarize coherence families, then combine that task with native reconstruction loss | `family_scalarization: {method: fixed_sum}`, `outer_aggregation: {method: sum}` |
| Joint | Treat native reconstruction loss and each enabled coherence family as separate tasks | `family_scalarization: {method: none}`, `outer_aggregation: {method: torchjd_config}` |
| Scalar coherence with endpoint fidelity | Scalarize any supported family subset, then apply SOURCE-relative fidelity feedback; skip native loss computation | `family_scalarization: {method: fixed_sum}`, `outer_aggregation: null`, plus `external_policy` |
| Family ConFIG with endpoint fidelity | Combine all three family gradients with ConFIG, then apply SOURCE-relative fidelity feedback; skip native loss computation | `family_scalarization: {method: none}`, `coherence_aggregation: {method: torchjd_config}`, `outer_aggregation: null`, plus `external_policy` |

For hierarchical or joint routes, keep `objectives.data_retention` enabled with your chosen weight. The following is a complete selector map for hierarchical STCH plus CAGrad; place it under the common profile's `optimization` mapping:

```yaml
multitask:
  family_scalarization: {method: stch, stch: {mu: 0.1}}
  outer_aggregation: {method: cagrad, cagrad: {c: 0.5}}
```

Choose the methods independently from this table. Use only the selected method's parameter map:

| Interface | Supported methods | Optional parameters |
|---|---|---|
| `family_scalarization` | `fixed_sum`, `stch`, `dwa`, `none` | STCH: `stch: {mu: 0.1}`; DWA: `dwa: {temperature: 2.0}` |
| `outer_aggregation` | `sum`, `torchjd_config`, `upgrad`, `cagrad` | CAGrad: `cagrad: {c: 0.5}` |
| `external_policy` | `lagrangian`, `rectify`, `extended_log_barrier` | Lagrangian: `lagrangian: {dual_lr: 0.01, penalty_interval_updates: 1}`; barrier: `extended_log_barrier: {t_initial: 1.0, growth_factor: 1.1, update_interval: 100, t_max: 100.0}` |

`fixed_sum` uses weighted family losses; STCH uses smooth Tchebycheff scalarization; DWA adapts weights from epoch loss histories. `none` leaves families separate for gradient aggregation. `sum` adds weighted task gradients; ConFIG, UPGrad and CAGrad use their respective gradient-combination algorithms. Invalid directions fail explicitly in this interface rather than silently falling back to a sum.

<strong style="color: #d1242f;">🔴 Recommended starting recipe: dense Lagrangian fidelity feedback, with family ConFIG when using all three families.</strong> Add the following settings to your own case profile after defining its coherence families. This replaces native loss replay with per-field endpoint-MSE feedback relative to the original SOURCE on fixed TRAIN calibration batches. It still needs paired dense targets; it is not data-free training.

```yaml
objectives:
  data_retention: {enabled: false, weight: 0.0}
  coherence: {enabled: true, weight: 1.0}
trainable: {scope: full_model}
optimization:
  gradient_balance: weighted_sum
  multitask:
    family_scalarization: {method: none}
    coherence_aggregation: {method: torchjd_config}
    outer_aggregation: null
    external_policy:
      method: lagrangian
      vector_reduction: sum
      objective_scale: source_mean
      lagrangian: {dual_lr: 0.01, penalty_interval_updates: 1}
    fidelity_budget:
      metric: endpoint_mse_model_units
      relative_increase: 0.05
      absolute_allowance: 0.0
      denominator_floor: 1.0e-8
      calibration_batches: 4
      calibration_draws: 2
      calibration_seed: 700103
coherence:
  schedule: {start_epoch: 1, every_n_steps: 1, weight_warmup_epochs: 0, interval_rescale: false}
  family_balance: {mode: none, gradient_diagnostics_every_epochs: 0}
checkpointing: {selection_metric: reconstruction_mse}
```

Here `relative_increase: 0.05` permits a 5% increase in each field's TRAIN endpoint MSE in normalized model units; choose the allowance and calibration budget deliberately. This block requires all three named families enabled. To use a subset, replace `family_scalarization` with `fixed_sum`, `stch` or `dwa` and **remove** `coherence_aggregation`; keep the external policy and null outer aggregator. Optional optimizer LR warm-up uses `optimization.lr_warmup: {enabled: true, start_lr: 5.0e-6, updates: 20}`; choose its starting LR, target `optimization.lr`, update count and total training exposure for your problem. Warm-up uses the global successful-update cursor and resumes from that cursor.

External policies require full-model training, dense coherence from the first update, no coherence-weight warm-up/rescaling or recurring family-gradient diagnostics, and selection by `reconstruction_mse` or `topology_with_fidelity`. They do not compose with native retention, endpoint/source-anchor objectives, component constraints, a non-null outer aggregator or a legacy gradient balancer. Merely setting the native loss weight to zero on the ordinary multitask route removes its gradient contribution but still computes that loss; use an external policy to skip native replay.

For `rectify` or the barrier, replace the entire `external_policy` map and use only that method's parameters. YAML defaults merge recursively: omission does not remove an inherited key, and `coherence_aggregation: null` is invalid. Use an independent profile or replace the full `optimization.multitask` mapping when changing routes, retaining the intended fidelity budget. The [strategy guide](docs/Posttraining_Strategies.md) gives detailed compatibility and override examples; [the fidelity-policy guide](docs/Fidelity_Budget_Posttraining.md) explains the update rules. Omitting `optimization.multitask` preserves legacy behavior.

### 6.3 Validate, launch and resume on your data

Run these commands from the repository root after saving the profile in §6.1.1. Install the post-training extras from §1 first. Replace the values with your case, completed SOURCE and available device. Config paths and relative SOURCE paths resolve against `cases/$CASE_NAME/`. Use the printed absolute child directory for resume and assessment below. Choose `best.pt` or `last.pt` and keep that checkpoint fixed for the child.

```bash
CASE_NAME=your_case
PROFILE=configs/posttrain/scalable_coherence.yaml
SOURCE_RUN=/absolute/path/to/your/completed/base-run
DEVICE=cuda:0

python "cases/$CASE_NAME/run.py" validate \
  --config "$PROFILE" --override source_run="$SOURCE_RUN" \
  --override source_checkpoint=last.pt --override runtime.device="$DEVICE"

python "cases/$CASE_NAME/run.py" post-train \
  --config "$PROFILE" --override source_run="$SOURCE_RUN" \
  --override source_checkpoint=last.pt --override runtime.device="$DEVICE" \
  --override output.experiment_name=posttraining_smoke --max-steps 1

# Start a fresh child for the configured epoch horizon.
python "cases/$CASE_NAME/run.py" post-train \
  --config "$PROFILE" --override source_run="$SOURCE_RUN" \
  --override source_checkpoint=last.pt --override runtime.device="$DEVICE" \
  --override output.experiment_name=coherence_posttraining
```

`validate` checks the composed configuration, inherited contracts and dataset without fitting or training. The smoke command performs the automatic TRAIN fit and then one optimizer update; its preparation cost depends on the SOURCE, data and geometry. The full child performs its own fit and trains for `optimization.epochs`. Save the printed child directory and inspect its `artifacts/`, `logs/` and checkpoints using the output table in §6.1.2.

After completion, `evaluation/before.json` assesses SOURCE and `evaluation/after.json` assesses the final child state on the matched panel, including the scalable observer's family scores and physical field-risk comparisons. Use the same declared support, weight selection and sample identities when comparing children. The profile's fidelity allowance controls online TRAIN feedback; use the held-out family scores and per-field errors to choose an output.

To resume an interrupted child or render its saved history:

```bash
CHILD_RUN=/absolute/path/to/the/printed/child-directory
# Resume only if interrupted; retain the same SOURCE, profile and overrides.
python "cases/$CASE_NAME/run.py" post-train \
  --config "$PROFILE" --override source_run="$SOURCE_RUN" \
  --override source_checkpoint=last.pt --override runtime.device="$DEVICE" \
  --override output.experiment_name=coherence_posttraining --resume "$CHILD_RUN"

# Use the same assessment budgets selected in your profile.
EVAL_SAMPLES=32                    # approximately 10% of validation conditions
QUERY_POINTS=4096
GENERATION_STEPS=2
python "cases/$CASE_NAME/run.py" evaluate-run \
  --run "$CHILD_RUN" --checkpoint best --split validation \
  --max-samples "$EVAL_SAMPLES" --query-points "$QUERY_POINTS" \
  --generation-steps "$GENERATION_STEPS" \
  --device "$DEVICE" --weight-selection live --report-name selected_validation

python "cases/$CASE_NAME/run.py" render-history --run "$CHILD_RUN"
python scripts/posttraining/summarize_runs.py \
  --run "my_method=$CHILD_RUN" \
  --output reports/my_posttraining_summary
```

An unchanged resume reuses the saved TRAIN fit and restores optimizer, policy, calibration, family/RNG/EMA state and warm-up progress. For a different method, budget, SOURCE or scientific definition, create a fresh child; extending a saved horizon is a separate [continuation operation](docs/Posttraining_Strategies.md). `evaluate-run --checkpoint best` reports reconstruction errors for the selected checkpoint; the automatic before/after assessment reports coherence scores for SOURCE and the final child. Use the [frozen-observer interface](docs/Scalable_Anchored_Coherence.md#matched-evaluation) for a common comparison of saved outputs across models, and §7 for additional family-specific views. Keep TEST separate from checkpoint selection.

For optional SOURCE-output anchoring, use the [matched-output interface](docs/Scalable_Anchored_Coherence.md#source-output-anchoring): choose the blend coefficient on TRAIN, freeze it, then assess the blended output on held-out samples. Record the cost of running SOURCE and child. Output blending is a separate assessment/inference step; the post-training command trains the child.

New histories and curve PDF/PNG files are stored under the run's `logs/` directory. Readers also accept older `metrics/` histories. Curves refresh when history first becomes available, every 10 completed epochs, and at validation, pause and completion. Resume restores query and calibration state with the optimizer and archives records beyond the recovered checkpoint.

Histories, checkpoints, datasets and generated reports stay local. Share portable profiles, code and tests, and exchange resolved configurations and checkpoint identities alongside results. A dataset-specific [dense Lagrangian/ConFIG profile](cases/turbulent_combustion/configs/posttrain/fidelity_budget/lagrangian_config_warmup.yaml) and [measured results](docs/Posttraining_Results.md) are available as worked examples; adapt their fields, geometry and budgets rather than copying their experiment settings unchanged.

### 6.4 Physics post-training and direct training

For a physics post-training route, use a case that exposes a differentiable `PhysicsProvider` (currently Brusselator):

```bash
python cases/brusselator/run.py post-train \
  --config configs/posttrain/physics_periodic.yaml \
  --override source_run=runs/<base-experiment>/<run-id>
```

Direct PINN training is a separate route:

```bash
python cases/brusselator/run.py train-direct --config configs/direct_physics/pinn.yaml
```

## 7. Evaluation and local outputs

The [turbulent-combustion figure gallery](cases/turbulent_combustion/diagnostics/README.md)
separates operational training monitors, field reconstruction, quantitative
coherence evaluation, and explanatory coherence views. It records the
comparison scales and provenance needed to interpret the examples below.

Post-processing never retrains the model. Point it at an existing base or post-training run and choose the tool by output:

| Need | Use | Typical output |
|---|---|---|
| Machine-readable reconstruction errors | `evaluate-run` | JSON report with normalized/physical and observed/unobserved metrics |
| One qualitative full-field reconstruction | `visualize-run` | 300-DPI reconstruction PNG plus portable NPZ payload |
| Error distributions over many snapshots | `visualize-run --eval-set ...` | violin/scatter figure, CSV, NPZ, and JSON |
| Supported physical-coherence comparisons | add `--eval-coherence ...` | family-specific figures and numerical artifacts |
| Re-render saved coherence components | `render-history` | `coherence_history.png` |
| Refresh saved cross-spectrum and topology explanations | `render-coherence-explanatory` | pair scores, band errors, diagrams, and numerical provenance |
| Review training objectives, gradients, and checkpoint gates | [A+B+C diagnostic gallery](cases/turbulent_combustion/diagnostics/ExampleVisual/README.md) | four history figures plus frozen numerical evidence |
| Re-render a saved preview without a model | visualization script with `--payload` | PNG from a portable NPZ |

Start with `best` for the checkpoint selected by fixed validation, or choose `last` when the final optimization state is scientifically relevant. Use `--weight-selection configured` unless intentionally diagnosing live rather than configured/EMA weights. Keep the same split, sensor manifest, sample IDs, generation steps, and seeds for a fair comparison.

Evaluate any base or child run with a sensor config or fixed manifest:

```bash
python cases/<case>/run.py evaluate-run \
  --run runs/<experiment>/<run-id> \
  --checkpoint best \
  --sensor-config configs/sensors/u_only_random.yaml \
  --split validation --max-samples 8 \
  --report-name validation
```

The evaluator records normalized/physical errors, observed/unobserved metrics, sample/query/sensor identities, diagnostics, timing, and provenance. Generated checkpoints, manifests, reports, previews, figures, caches, and histories stay under `cases/<case>/runs/` and are ignored by Git.

Rebuild the saved coherence component history at any time without loading the model or dataset:

```bash
python cases/<case>/run.py render-history \
  --run runs/<experiment>/<run-id>
```

The [turbulent-combustion history renderer](cases/turbulent_combustion/diagnostics/ExampleVisual/README.md) also produces separate objective, gradient, and checkpoint-fidelity figures from a chosen cutoff of a run's saved metrics. It reads the active run without changing its training process.

For a completed, quantitative example with matched validation and test reconstruction errors, all three coherence families, checkpoint selection, and standard figures, see the [A+B+C co-post-training report](docs/examples/abc_co_posttraining/README.md). The report records both improvements and regressions relative to its GL-RBF/CQ source checkpoint.

### Quick commands for a saved A+B+C run

From the repository root, set `RUN` to the path **relative to `cases/turbulent_combustion/`**. The run below is a concrete example; use your own run ID and checkpoint when reproducing a different experiment. All generated post-processing files stay inside that run directory:

```bash
RUN=runs/coherence_fix_ABC_sliced_persistence_formal_5000ep_gpu1/20260924T030724Z_4208231c

# 1. Reconstruct one validation snapshot on its physical x/y coordinates.
python cases/turbulent_combustion/run.py visualize-run \
  --run "$RUN" --checkpoint best --split validation --snapshot-index 0

# 2. Compare source and post-training relative L2 distributions on 64 snapshots.
python cases/turbulent_combustion/run.py visualize-run \
  --run "$RUN" --checkpoint best --eval-set validation --eval-samples 64

# 3. Rebuild saved training and coherence histories; no model inference.
python cases/turbulent_combustion/run.py render-history --run "$RUN"

# 4. Evaluate all three coherence families and create their standard figures.
python cases/turbulent_combustion/run.py visualize-run \
  --run "$RUN" --checkpoint best --eval-set validation --eval-samples 64 \
  --eval-coherence global_distribution cross_spectrum topology \
  --cross-spectrum-aggregation training_aligned --extraview-coherence

# Refresh explanatory figures later from the saved set metrics alone.
python cases/turbulent_combustion/run.py render-coherence-explanatory \
  --run "$RUN" --split validation --checkpoint best
```

The snapshot goes to `evaluation/reconstruction_validation_0000_best/`; the set results go to `evaluation/reconstruction_set_validation_best/`, including `relative_l2.csv`, `comparison_report.json`, and `coherence/<family>/`. The 64-snapshot selection makes two complete 32-sample cross-spectrum ensembles for this profile. The coherence command also writes the global-distribution joint PDFs, cross-spectrum pair/band explanations, topology diagrams, and `coherence/explanatory_report.json`. The final refresh command reuses those saved metrics and requires the set evaluation to exist. Run-local outputs are ignored by Git; the [pinned epoch-1440 example gallery](cases/turbulent_combustion/diagnostics/ExampleVisual/README.md) contains versioned figures and metrics for coworkers without local run data.

### 7.1 Single-snapshot reconstruction figure

From the repository root, the simple form is:

```bash
python cases/<case>/run.py visualize-run --run runs/<experiment>/<run-id>
```

With no optional arguments, this loads `best.pt`, selects snapshot `0` relative to the test split, and uses the sparse observation protocol and generation settings in `resolved_config.yaml`. It always reconstructs the complete grid and writes a 300-DPI PNG.

A historical fully explicit Senseiver command is:

```bash
python cases/turbulent_combustion/run.py visualize-run \
  --run runs/tc_senseiver_5000ep/20260828T190145Z_fea0fc25 \
  --checkpoint best \
  --split test \
  --snapshot-index 0 \
  --generation-steps 4 \
  --device cuda:2 \
  --contour-levels 20 \
  --weight-selection configured
```

- `--snapshot-index` is relative to the selected split.
- Omit `--sensor-config` and `--sensor-manifest` to use the observation protocol recorded by the run. Supplying either option overrides or replays that protocol.
- `--contour-levels` controls the filled field and absolute-error contours. Target and reconstruction share one color scale per field, while absolute error starts at zero on its own scale.
- Figure size, spacing, and text scale adapt to the physical-domain aspect ratio and field count.
- A CUDA-memory warning appears before inference when the selected device may be tight; choose a different device with `--device`.

Outputs are stored under `evaluation/reconstruction_<split>_<snapshot>_<checkpoint>/`: `reconstruction.png`, `report.json`, `sensor_manifest.json`, `query_indices.pt`, and the portable plotting payload `reconstruction.npz`.

![A+B+C formal epoch-1440 full-grid reconstruction on a validation snapshot with physical coordinates](cases/turbulent_combustion/diagnostics/ExampleVisual/reconstruction/fullgrid_validation_frame8000.png)

The [pinned plotting payload and provenance](cases/turbulent_combustion/diagnostics/ExampleVisual/README.md) make this epoch-1440 workflow example reproducible without model inference; the [completed-run report](docs/examples/abc_co_posttraining/README.md) gives the selected checkpoint's quantitative results. The Senseiver command above illustrates explicit CLI options.

### 7.2 Multi-snapshot reconstruction statistics

Add `--eval-set` to render each field's physical-space relative $L_2$ distribution as a violin plot overlaid with individual sample points. The quick form is:

```bash
python cases/<case>/run.py visualize-run \
  --run runs/<experiment>/<run-id> --eval-set test
```

A historical fully explicit Senseiver set-evaluation command is:

```bash
python cases/turbulent_combustion/run.py visualize-run \
  --run runs/tc_senseiver_5000ep/20260828T190145Z_fea0fc25 \
  --checkpoint best \
  --eval-set test \
  --eval-samples 200 \
  --generation-steps 4 \
  --device cuda:2 \
  --weight-selection configured
```

`--eval-set` accepts `train`, `validation`, or `test`. The default limit is 200 deterministic, evenly spaced samples across that split; request more with `--eval-samples 500` or the complete split with `--eval-samples all`. Statistical distribution plots use a logarithmic vertical scale by default; select the normal linear scale with `--stat-scale linear`. For snapshot datasets each sample is one snapshot; trajectory datasets are evaluated one trajectory at a time. The model and checkpoint load once while full-grid samples stream individually to bound memory.

Outputs are written under `evaluation/reconstruction_set_<split>_<checkpoint>/` and include the 300-DPI violin/scatter figure, summary report, per-sample CSV, reusable NPZ metrics, and streaming sensor manifest.

When the target is a post-training run, statistical evaluation also evaluates the exact source checkpoint recorded by the run lineage. The base and post-training models use identical split-relative samples, sensor selections, generation settings, seeds, and coherence definitions. Current-run figures keep their standard names, while each base-run figure is written beside its counterpart with a `-base` suffix, for example `relative_l2_violin.png` and `relative_l2_violin-base.png`; corresponding reconstruction and distribution figures share the same vertical limits, while paired cross-spectrum plots use the same canvas and score-axis limits. `comparison_report.json` records both checkpoints, matched-input hashes, shared limits, and artifact paths. Add `--no-base-comparison` only when the extra source-checkpoint evaluation is intentionally unnecessary.

<img src="cases/turbulent_combustion/diagnostics/ExampleVisual/postprocessing/relative_l2_violin.png" alt="A+B+C formal epoch-1440 validation relative L2 distributions from 64 matched snapshots" width="65%">

The [epoch-1440 diagnostic gallery](cases/turbulent_combustion/diagnostics/ExampleVisual/README.md) includes matched 64-snapshot source/A+B+C metrics, a physical-coordinate full-grid reconstruction, and a fixed 4,096-point illustrative view from the same full-grid inference. Use the [completed-run report](docs/examples/abc_co_posttraining/README.md) for the selected checkpoint's validation and test comparison.

### 7.3 Multi-snapshot physical-coherence statistics

Add `--eval-coherence` to the same set evaluation to calculate paired reconstruction-to-ground-truth coherence metrics alongside the default relative-$L_2$ results. For the A+B+C run, request all three configured families:

```bash
python cases/<case>/run.py visualize-run \
  --run runs/<experiment>/<run-id> \
  --eval-set test \
  --eval-coherence global_distribution cross_spectrum topology
```

Use one or several family names when only part of that evaluation is needed. `--eval-coherence` requires `--eval-set`, accepts `global_distribution`, `cross_spectrum`, and `topology`, and writes each family into `evaluation/reconstruction_set_<split>_<checkpoint>/coherence/<family>/` so figures and numerical artifacts remain separated. The topology set view requires a configured cubical-persistence family and the training `fixed_shared` query policy.

For a post-training target, the same command automatically adds a matched `-base` figure beside each standard post-training coherence figure. The base calculation uses the child run's coherence evaluation contract and the same selected samples, sensor observations, inference settings, and plot limits, so corresponding figures are directly comparable. A requested family configured in the post-training run evaluates the coherence quantity used during training; a requested but unconfigured family uses the repository's paired-ground-truth default and should be interpreted as an auxiliary diagnostic. Use `--no-base-comparison` to skip source-checkpoint evaluation.

#### 7.3.1 Global-distribution coherence

The fully explicit global-distribution command for the AB post-training example is:

```bash
python cases/turbulent_combustion/run.py visualize-run \
  --run runs/coherence_fix_AB_balanced/20260829T235221Z_b3b586c4 \
  --checkpoint last \
  --eval-set train \
  --eval-samples 200 \
  --eval-coherence global_distribution \
  --stat-scale log \
  --generation-steps 2 \
  --device cuda:0 \
  --weight-selection configured
```

Global-distribution evaluation is calculated per snapshot and produces separate violin/scatter figures for marginal field distributions, pairwise field distributions, and joint top-tail distributions. Each figure includes its sub-terms, weighted component total, and family total. Use `--stat-scale linear` when a normal vertical scale is preferred; the default is logarithmic. The family directory also contains `metrics.csv`, `metrics.npz`, and `report.json`.

Add `--extraview-coherence` to render a dedicated ground-truth-versus-reconstruction joint-PDF figure for every field pair represented in `pairwise_field_distributions.png`:

```bash
python cases/<case>/run.py visualize-run \
  --run runs/<experiment>/<run-id> \
  --checkpoint last \
  --eval-set test \
  --eval-coherence global_distribution \
  --extraview-coherence
```

The extra views are written under `coherence/global_distribution/global_distribution_extra/`. Each 300-DPI figure compares ground-truth and reconstruction joint densities on shared axes, bins, and density normalization and marks the Jensen–Shannon divergence in bits, where `0` is identical and `1` is maximally separated. The default evaluation pools deterministic spatial samples from all 200 selected snapshots; larger or full-set evaluations automatically reduce points per snapshot to keep memory bounded without dropping snapshots. For post-training runs, standard filenames represent the assigned checkpoint and adjacent `-base` files represent its source checkpoint, with the same samples and visualization scales. CSV, NPZ, and JSON artifacts retain the probability masses, bin edges, sampling contract, and divergence values.

> **Extra-view support:** `--extraview-coherence` adds the optional global-distribution joint-PDF gallery. Cross-spectrum band profiles and topology interpretation panels are produced directly by `--eval-coherence` for their respective families.

The standard set evaluator also adds three explanatory views when their saved inputs exist: `cross_spectrum/cross_pair_scores.png` compares every field pair and labels the post-minus-source score change in percentage points; `cross_spectrum/cross_band_error.png` compares graph-band energy errors against one reference; and `topology/diagrams/<field>.png` shows the representative sample's finite birth–death diagrams with the configured per-panel persistence distance. Band-energy error is a descriptive diagnostic even when that loss term is disabled. PNG, PDF, and SVG are written beside one another. Their numerical provenance is in `coherence/explanatory_report.json`. These views require no additional model inference and are automatically included with the corresponding `--eval-coherence` families.

To add or refresh these views from an **existing** run-local set evaluation without loading a checkpoint, run:

```bash
python cases/turbulent_combustion/run.py render-coherence-explanatory \
  --run runs/<experiment>/<run-id> \
  --split validation --checkpoint best
```

The command reads `evaluation/reconstruction_set_validation_best/coherence/` and writes its figures there. Source and post-training topology diagrams each use their own saved representative raster; their sample IDs are printed on the figures, and `explanatory_report.json` records whether those examples are the same snapshot. Use the set-level distributions and Betti curves for matched-sample aggregate comparisons.

The CO–T example below compares the source `last.pt` checkpoint with the AB post-training `last.pt` checkpoint over the same 200 test snapshots.

<p align="center"><img src="docs/assets/reconstruction_examples/ab_test_last_global_distribution_joint_pdf_CO-T_base.png" alt="Base-source CO-T joint probability density comparison over 200 test snapshots" width="49%"> <img src="docs/assets/reconstruction_examples/ab_test_last_global_distribution_joint_pdf_CO-T_posttraining.png" alt="AB post-training CO-T joint probability density comparison over the same 200 test snapshots" width="49%"></p>

<p align="center"><em>Left: base source. Right: post-training checkpoint. Both figures share samples, bin edges, field axes, and density normalization.</em></p>

The paired statistical example below compares the source `last.pt` checkpoint with the AB post-training `last.pt` checkpoint over the same 200 training snapshots. Both pairwise field-distribution figures use identical samples and logarithmic vertical limits; the standard filename identifies the post-training result and the adjacent `-base` filename identifies its source counterpart.

<p align="center"><img src="docs/assets/reconstruction_examples/ab_train_last_global_distribution_pairwise_base.png" alt="Base-source pairwise field-distribution coherence over 200 training snapshots" width="49%"> <img src="docs/assets/reconstruction_examples/ab_train_last_global_distribution_pairwise_posttraining.png" alt="AB post-training pairwise field-distribution coherence over the same 200 training snapshots" width="49%"></p>

<p align="center"><em>Left: base source. Right: post-training checkpoint. Shared samples and vertical scale make the distributions directly comparable.</em></p>

#### 7.3.2 Cross-spectrum coherence

The fully explicit cross-spectrum command for the same checkpoint is:

```bash
python cases/turbulent_combustion/run.py visualize-run \
  --run runs/coherence_fix_AB_balanced/20260829T235221Z_b3b586c4 \
  --checkpoint last \
  --eval-set train \
  --eval-samples 200 \
  --eval-coherence cross_spectrum \
  --cross-spectrum-aggregation training_aligned \
  --generation-steps 2 \
  --device cuda:0 \
  --weight-selection configured
```

Cross-spectrum evaluation defaults to `--cross-spectrum-aggregation training_aligned`: it reads `coherence.compute_budget.batch_size` from the resolved configuration, divides the selected set into deterministic complete ensembles of that size, applies the same spectral calculations used during post-training to every ensemble, and reports their mean with ±1 standard-deviation whiskers. Incomplete trailing samples are excluded and recorded explicitly; for example, 64 selected snapshots with the formal A+B+C coherence batch size of 32 produce two complete ensembles, while 65 would record one dropped sample. Use `--cross-spectrum-aggregation pooled` only when one all-snapshot diagnostic ensemble is intentionally required.

The horizontal-bar figures report the enabled self-spectrum, same-frequency, and cross-frequency agreement scores, bounded between 0 and 1, where 1 means exact spectral agreement. The renderer chooses a readable score range and shares its limits and canvas size between source and post-training counterparts; `--stat-scale` does not alter these charts. When enabled, self-spectrum bars are one per selected field, whereas the two distinct-field terms report one per configured pair. The additional `spectral_band_profiles.png` shows reference and reconstruction energy fractions by graph-frequency band, which gives the bounded scores a more direct interpretation. Per-ensemble values, averaged raw mean-squared discrepancies, normalized scores, spread statistics, ensemble membership, and dropped sample IDs are retained in `metrics.csv`, `metrics.npz`, and `report.json`. If spectral-band energy is enabled in the run's coherence configuration, its score figure is generated in the same family directory.

The pinned paired example compares the source checkpoint with the A+B+C epoch-1440 checkpoint over two matched 32-snapshot validation ensembles. It shows every configured field pair and both enabled spectral terms on the same bounded score axis.

![Matched source and A+B+C cross-spectrum scores by configured field pair](cases/turbulent_combustion/diagnostics/ExampleVisual/explanatory/cross_pair_scores.png)

The [coherence gallery and pinned metrics](cases/turbulent_combustion/diagnostics/ExampleVisual/README.md) show reference/source/A+B+C band-energy profiles. Standard run-local post-processing also produces the paired percentage-point deviation heatmap.

#### 7.3.3 Topology coherence

For a run configured with the cubical-persistence family, request `--eval-coherence topology` with `--eval-set`. The evaluator replays the run's deterministic `fixed_shared` point selection and configured topology raster, then compares each reconstructed snapshot with its paired dense target. It writes three complementary figures under `coherence/topology/`: `persistence_term_distributions.png` shows the configured sliced-Wasserstein H0/H1 objective components and their component-weighted total; `betti_curves.png` shows exact H0/H1 counts and panel count MAE at reference-defined filtration quantiles; and `configured_grid_topology.png` shows paired median-level geometry, mask disagreement, and the representative persistence distance on the configured raster. The `diagrams/` category shows exact finite H0/H1 birth–death pairs and the configured distance for each enabled self-persistence field. The median-level image is an interpretation aid, not a persistence diagram or a native-grid topology claim. Each figure has PNG, PDF, and SVG forms, with CSV/NPZ/JSON numerical provenance.

The component-weighted topology total is shown before the outer family weight. Its magnitude cannot establish the term's share of the parameter update; use the run's gradient diagnostics for aggregate data/coherence update balance. The set plots evaluate paired references on the recorded reduced raster, so their conclusions are limited to that query and filtration contract. A post-training run gets `-base` source figures on the same set-level samples and plot scales; representative diagram panels can use different saved source and post-training snapshots, identified on each panel. Formal efficacy still requires case-specific, held-out fidelity and topology evidence.

During training, the fixed validation objective and qualitative reconstruction use independent `evaluation.preview.loss_every_epochs` and `reconstruct_every_epochs` cadences. `loss_history.png` includes validation loss. Checkpoint selection follows `checkpointing.selection_metric`: the A+B+C profile selects `best.pt` by validation topology score subject to total and per-field fidelity eligibility, while a `reconstruction_mse` profile selects by validation reconstruction MSE. Periodic recovery writes `last.pt`, plus explicitly requested epoch checkpoints. Re-render a portable preview payload with:

```bash
python scripts/visualization/training_reconstruction_preview.py \
  --payload cases/<case>/runs/<experiment>/<run-id>/evaluation/training_preview/latest_reconstruction.npz
```

Run the complete local model smoke matrix on GPU 0 when available (or pass `--device cpu`):

```bash
python scripts/smoke/models.py --device cuda:0
```

This matrix uses tiny synthetic inputs, one loss/backward/update, and one reconstruction step. It is not a performance benchmark and is not required by cloud CI.

## 8. Benchmarks and reproducibility

`benchmarks/` tracks protocols, canonical configs, source scripts, and only small immutable fixtures or concise validation summaries. Routine telemetry, HTML/JSON/CSV reports, large manifests, plots, and run summaries are generated locally and ignored. Use [benchmarks/README.md](benchmarks/README.md) for the reproduction contract and [docs/provenance.md](docs/provenance.md) for pinned upstream references and compatibility provenance.

The one-step integration workflow is available as:

```bash
bash scripts/smoke/reproduce_brusselator_integration.sh
```

## 9. Contributing

For post-training work, read [the strategy and development guide](docs/Posttraining_Strategies.md) first. Share source/configuration changes and concise protocol documentation; keep checkpoints, payloads, local launch/resume scripts, generated report bundles and one-time diagnostics in their ignored locations.

Start with [CONTRIBUTING.md](CONTRIBUTING.md), [docs/architecture.md](docs/architecture.md), and [docs/configuration.md](docs/configuration.md). A coworker should be able to review a change without receiving a private dataset or run directory.

### 9.1 Find the right code boundary

| Change | Primary location | Also update |
|---|---|---|
| Model math or architecture | `src/phycoflow_reconstruction/models/<family>/` | registry, shared model config, model/contract tests, `docs/models.md` |
| Training, checkpoint, or resume behavior | `src/phycoflow_reconstruction/training/` | lifecycle tests and compatibility notes |
| Coherence family | `src/phycoflow_reconstruction/coherence/families/` | family registry, validation, configs, focused numerical tests, scientific docs |
| Dataset loading or normalization | `src/phycoflow_reconstruction/data/` | schema/catalog docs and dataset tests |
| Evaluation or plots | `src/phycoflow_reconstruction/evaluation/` or `scripts/visualization/` | artifact/report tests and README command examples |
| Case-specific physics or diagnostics | `cases/<case>/` | case README, configs, case tests |
| Generic config behavior | `src/phycoflow_reconstruction/config/` | `configs/defaults/`, validation tests, configuration docs |
| A new case | `cases/<case>/` plus `datasets/<case>/README.md` | registration, configs, contract tests |

Shared modules must not import a named case. Keep `run.py` thin, keep scientific field meaning case-local, and keep reusable logic in the installed package. Preserve model names, state-dict keys, field order, normalization, sensor semantics, EMA behavior, and checkpoint loading unless an explicitly reviewed migration changes that contract.

For new `self_spectrum` or topology methods, use a focused branch and experimental config. Include a minimal reproducer, stability/gradient tests, before/after numerical evidence, and an explanation of when the term is scientifically safe to enable. Do not change its readiness label based only on a successful smoke run.

### 9.2 Make and verify a change

1. Create a focused task branch from an up-to-date `main`.
2. Reproduce the current behavior with the smallest relevant test or config.
3. Change the implementation at its shared contract boundary; avoid unrelated formatting or generated output.
4. Add or update tests that would fail without the change.
5. Validate every affected config and run a one-step smoke for an affected model/case.
6. Run the repository checks below, review `git diff --check`, and inspect the final diff for local paths, payloads, run IDs, and generated artifacts.
7. Commit logical units and open a pull request to `main`. Describe scientific intent, test evidence, and compatibility impact.

For documentation-only edits, check the rendered text, local links and any changed command/config examples. CI keeps the required `cpu-contracts` check and skips Python setup, dependency installation and the CPU suite for documentation-only diffs. Code, configuration, dependency and workflow changes run the full checks; a manual workflow dispatch also runs them.

For implementation changes, run Ruff and focused tests for the affected behavior locally. CI runs the full CPU suite with CPU-only PyTorch and reports the slowest tests. Canonical case configuration validation is included in that suite.

```bash
ruff check src tests scripts cases benchmarks
```

Useful focused checks include:

```bash
# Run the relevant test module (configuration example).
pytest tests/test_config_contracts.py

# Validate a changed launch profile.
python cases/<case>/run.py validate --config configs/<stage>/<profile>.yaml

# Exercise all registered models on small synthetic inputs.
python scripts/smoke/models.py --device cpu

# Check whitespace/conflict-marker mistakes before committing.
git diff --check
```

GPU smoke, long experiments, and formal benchmark regeneration are local acceptance activities rather than mandatory GitHub CI jobs. Report unavailable optional dependencies or hardware as explicit skips; do not weaken a contract test or commit generated outputs merely to make checks pass.
