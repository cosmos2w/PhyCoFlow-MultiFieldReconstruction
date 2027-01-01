# PhyCoFlow Multi-Field Reconstruction

PhyCoFlow reconstructs coupled physical fields from sparse measurements. It provides shared dataset and sensor interfaces, deterministic and generative reconstruction models, and **field-constrained State–Scale–Shape (SSS) post-training**. The post-training question is practical: can the reconstructed state become more physically coherent while preserving acceptable error in every field?

> **Start new post-training runs with [full-domain regional SSS](configs/defaults/regional_increment_sss.yaml).** Supply the case geometry, physical displacements and pretrained source. The default observes the full spatial domain of every reconstructed member while redrawing about 10% of TRAIN frames each epoch. It combines State, Scale and Shape family gradients with ConFIG and supplies per-field member-MSE feedback against the frozen SOURCE on the same training batch. Paired TRAIN references provide supervision; the source model's native regression, flow or diffusion loss is absent from this route.

```text
dataset + field/geometry contract → sensors → base training → pretrained source
                                                                  ↓
                                 field-constrained SSS post-training
                                                                  ↓
                                    matched evaluation → saved figures
```

Start with [installation](#1-install-and-run-a-first-case) for a new checkout, [base training](#3-configure-and-pretrain-a-model) for a new model, or [SSS post-training](#4-field-constrained-sss-post-training) for an existing source. With a trained model, go straight to the [support check and launch commands](#45-check-source-train-and-diagnose-a-rebound). The [visualization gallery](#6-visualization-gallery) walks through one Senseiver example from learning curves to cross-field measurements.

| Guide | Contents |
|---|---|
| [Application study for collaborators](UpdatePlans/Coherence_Manuscript_Foundation/Premise_Visualization_Study/Manuscript_Background/README.md) | The combustion evidence and a protocol for applying the same comparison to another physical system |
| [Manuscript and methods index](UpdatePlans/Coherence_Manuscript_Foundation/00_Overall/README.md) | Original collaborator PDF, revised method editions and four chapters with evidence |
| [Mathematical and implementation reference](ModelExplain.md) | Model objectives, conditional scoring, field risks and code correspondence |
| [Configuration](docs/configuration.md) and [model guide](docs/models.md) | Composition, registered architectures and compatibility |
| [Port SSS to another dataset](docs/SSS_Spatial_Support.md) | Native support, physical displacements, region bins, boundary conditions and preflight checks |
| [SSS profile guide](docs/Scalable_Anchored_Coherence.md) | Frozen representations, fitting, sampling and fidelity feedback |
| [Data and support guide](docs/Posttraining_Data_and_Artifacts.md) | Physical measure, spatial support, raster resolution and recording |
| [Cached comparison guide](docs/Coherence_Visualization.md) | Before/after fields, complete scores and saved descriptor views |

## Contents

1. [Install and run a first case](#1-install-and-run-a-first-case)
2. [Dataset and observation contract](#2-dataset-and-observation-contract)
3. [Configure and pretrain a model](#3-configure-and-pretrain-a-model)
4. [Field-constrained SSS post-training](#4-field-constrained-sss-post-training)
5. [Evaluate and visualize saved models](#5-evaluate-and-visualize-saved-models)
6. [Visualization gallery](#6-visualization-gallery)
7. [Histories, resume and longer training](#7-histories-resume-and-longer-training)
8. [Extend the repository](#8-extend-the-repository)

## 1. Install and run a first case

Run commands from the repository root. The package requires Python 3.10 or newer; the supplied Conda environment uses Python 3.11 and CUDA-enabled PyTorch. Dataset payloads and trained weights are supplied separately.

```bash
conda env create -f environment.yml
conda activate phycoflow_reconstruction
python -m pip install -e '.[dev,multitask,posttrain_constraints,topology,plot]'
```

Choose optional dependencies for the model and method you use:

| Extra | Provides |
|---|---|
| `multitask` | TorchJD ConFIG, UPGrad and CAGrad |
| `posttrain_constraints` | Cooper dependency for constrained post-training |
| `topology` | GUDHI persistence calculations |
| `plot` | Matplotlib figures |
| `operator` | NeuralOperator for supported FNO/GeoFNO backbones |
| `keops` | PyKeOps for models configured with that neighbor backend |
| `posttrain` | Older `conflictfree` ConFIG implementation, separate from TorchJD |
| `dev` | Tests, Ruff and Markdown rendering dependencies |

A CPU environment can instead use an appropriate CPU PyTorch installation followed by the same editable package command. CUDA selection belongs in runtime configuration or an evaluation `--device` argument. The `cuda:0` examples below are replaceable runtime choices.

Link an existing dataset to its catalog location and validate the case:

```bash
python scripts/data/link_dataset.py \
  --case brusselator --source /absolute/path/to/brusselator.h5
python scripts/data/validate_dataset.py datasets/brusselator/brusselator.h5
python cases/brusselator/run.py validate --config configs/base/coordinate_mlp.yaml
```

A one-update CPU smoke checks the integration:

```bash
python cases/brusselator/run.py train-base \
  --config configs/base/coordinate_mlp.yaml \
  --override runtime.device=cpu --max-steps 1
```

The new run is written beneath `cases/brusselator/runs/<experiment>/<run-id>/`. The command prints its actual path. An integration checkpoint only establishes that loading, a training update and saving work; pretrain for the intended learning horizon before using a checkpoint as a scientific source.

Every case exposes the same command interface:

| Goal | Command |
|---|---|
| Check configuration and dataset structure | `validate --config ...` |
| Save matched sensor selections | `build-manifest --config ... --output ...` |
| Pretrain a model | `train-base --config ...` |
| Refine an existing source | `post-train --config ...` |
| Run a case-provided physics-informed trainer | `train-direct --config ...` |
| Compute checkpoint reconstruction diagnostics | `evaluate-run --run ...` |
| Rebuild saved coherence-component curves | `render-history --run ...` |
| Generate reconstruction and set-level figures | `visualize-run --run ...` |
| Refresh explanations from saved set metrics | `render-coherence-explanatory --run ...` |

Use `python cases/<case>/run.py <command> --help` for exact options. A launcher's `--config`, `--run`, `--resume`, sensor and manifest paths are relative to `cases/<case>/`; commands in `scripts/` normally take repository-relative paths. YAML `defaults` paths are relative to the YAML file declaring them.

## 2. Dataset and observation contract

### 2.1 HDF5 schema and shapes

HDF5 is the preferred format. The loader reads the following core datasets:

| HDF5 key | Shape | Meaning |
|---|---|---|
| `fields` | `[B, T, Nx, Ny, Nz, C]` | Dense physical field values; `B` trajectories, `T` times, `C` ordered fields |
| `coordinates` | `[Nx, Ny, Nz, 3]`, or an aligned flattened equivalent | Raw `x,y,z` coordinates for the spatial sites |
| `time` | `[T]` | Stored time coordinates in dataset units |
| `conditions` | `[B, K]` | Per-trajectory condition metadata |
| `trajectory_id` | `[B]`, optional | Stable unique trajectory identifiers; generated identifiers are used if absent |
| `splits/train`, `splits/validation`, `splits/test` | One-dimensional integer arrays | Stored trajectory indices for multi-trajectory data |
| `statistics/train_mean`, `statistics/train_std` | `[C]` | TRAIN-only mean/std normalization |
| `statistics/channel_offset`, `statistics/channel_scale_99` | `[C]` | Alternative saved robust normalization |

Unused spatial axes have size one. A flattened two-dimensional grid can store `fields [B,T,N,1,1,C]` with `coordinates [N,3]`; `grid_shape` must then describe its logical geometry and multiply to `N`. Field names and units come from dataset attributes or explicit case configuration, with the same channel order everywhere. Zero-valued measurements remain valid observations.

For example, a dataset with 100 trajectories, 241 times, a `192 × 192` grid and two fields can store:

```text
fields       [100, 241, 36864, 1, 1, 2]
coordinates  [36864, 3]
time         [241]
conditions   [100, K]
grid_shape   [192, 192]
field_names  [u, v]
```

The shape alone cannot recover point ordering. The default `coordinate_reorder: stored` retains the stored order. The supported `lexicographic_yx` option verifies a Cartesian two-dimensional grid and reorders coordinates and values together into `grid_shape: [Ny, Nx]`. A reshape without that verified correspondence can scramble fields and corrupt spectral or topology diagnostics.

See [the schema](datasets/SCHEMA.md), [dataset catalog](datasets/README.md) and [HDF5 loader](src/phycoflow_reconstruction/data/h5_dataset.py). Trusted `.pt`/`.pth` datasets use a plain tensor/mapping representation of the same logical contract; arbitrary pickled dataset classes are unsupported.

### 2.2 Samples, time and splits

The case selects the reconstruction unit:

| `reconstruction_unit` | One model sample | Coordinates |
|---|---|---|
| `snapshot` | One `[N,C]` state at one `(trajectory,time)` | Spatial coordinates |
| `space_time_trajectory` | One `[T*N,C]` complete trajectory | Current one-dimensional space-time path uses `(t,x)`, as in KS |

Snapshot data retain physical time and trajectory identity even when time is not a model query coordinate. The space-time path is joint reconstruction from sparse measurements across a trajectory.

Multi-trajectory datasets use their stored, disjoint trajectory splits. A single long trajectory without stored splits uses the first 80% of frames for TRAIN, the next 10% for VALIDATION and the final 10% for TEST, in time order. For snapshot sampling, chronological boundaries are computed before applying `time_stride`; explicit train-only integration datasets retain their stored train-only meaning. Do not shuffle neighboring frames into a nominally independent split.

Use `time_stride: 1` initially. Dataset time stride, sensor stride, training query count, Shape raster resolution and evaluation sample fraction control different objects. Reducing evaluation conditions to approximately 10% leaves the native spatial field support intact unless a separate support approximation is explicitly declared.

### 2.3 Field and coordinate normalization

The model sees channel-wise normalized values

$$
\widetilde X_c=(X_c-\mu_c)/s_c,\qquad X_c=s_c\widetilde X_c+\mu_c.
$$

`normalization: mean_std` reads saved TRAIN means and standard deviations; `robust_99` reads saved offsets and robust scales; `none` uses zero offsets and unit scales. The optional `normalization_stats_path` loads a verified JSON artifact tied to the dataset fingerprint, field order and TRAIN split. Missing statistics are an error for a requested normalization; validation and training do not silently fit them on held-out data or modify a shared HDF5 file.

Coordinates used by models are normalized per axis to `[0,1]`. Raw physical coordinates are retained separately for geometry, physical measures, diagnostics and plotting. Coordinate normalization and field normalization are independent. When field or coordinate units are unknown, keep them explicitly labeled as dataset units rather than assigning an assumed SI unit.

### 2.4 Physical support, masks and measure

**Full-domain SSS** measures each reconstructed state over its physically valid computational domain. Conditional scoring determines how to compare those measurements across deterministic and stochastic models. Full-grid execution is one implementation. On a masked grid, native support includes every valid site even when the decoder requires extra storage slots.

For islands, barriers or nonuniform structured maps use [structured_domain_sss.yaml](configs/defaults/structured_domain_sss.yaml) and the [HDF5 onboarding example](docs/Structured_Domain_SSS.md). For an [existing pretrained SOURCE](docs/Structured_Domain_SSS.md#workflow-2-reuse-a-pretrained-source), keep the field archive and supply a small `dataset.physical_measure.geometry_path` file. Check the storage estimate with `--check-support`, then fit new observers in a fresh child. Supply projected geometry, a static physical mask and field placement. Provide area for cell centers. The provider builds valid increment stencils and a native masked Shape complex. [CoastalBench evidence and remaining checks](docs/Structured_Domain_Verification.md)

Coherence and field risk depend on what each spatial point represents. Equal point weights on a nonuniform mesh describe point density, rather than necessarily area or volume.

The field-constrained route requires a declared physical measure. For a complete rectilinear snapshot domain, configure `dataset.physical_measure: native_rectilinear_area`; the implementation derives nodal integration weights from raw coordinates. For other supported domains, an `explicit_weights` provider supplies nonnegative native masses and a nonempty geometry/units receipt. Excluded sites have zero mass, and any supplied `FieldSample.valid_points` mask must agree with those weights. The common HDF5 snapshot loader does not infer a physical domain mask from an arbitrary array name.

State normalizes masses into an occupation probability law. Linear member-MSE risk uses the declared native measure and, when sites are sampled, its inclusion/proposal correction. Shape uses its declared raster and boundary convention. These are related but distinct supports: native field error and reduced-raster topology need not describe the same resolution.

Use [the support guide](docs/Posttraining_Data_and_Artifacts.md) to choose geometry, masks, spatial sampling and topology resolution. The current audited Shape kernel is two-dimensional cubical H0/H1. Rasterizing a point cloud does not establish native-mesh topology or infer holes in its domain.

### 2.5 Sensors and matched observations

Sensor profiles in `cases/<case>/configs/sensors/` declare measured fields, fixed counts or count ranges, sampling protocol and seed. An observation token contains its coordinate, scalar value and field ID. Padded tokens and queries carry Boolean validity masks. Dense target fields are removed before the post-training reconstruction call; targets enter the losses after reconstruction.

Freeze sensor selections when comparing models on the same conditions:

```bash
python cases/brusselator/run.py build-manifest \
  --config configs/base/coordinate_mlp.yaml --split validation \
  --max-samples 8 --output manifests/validation_sensors.json
```

This creates a manifest for the first eight validation samples. Use an appropriate matched panel size for a model assessment. Preserve sample IDs, query indices, sensor values/locations and, for generators, member seeds and the reconstruction solver.

## 3. Configure and pretrain a model

### 3.1 Configuration composition

YAML `defaults` merge recursively in order; later files and then the leaf file override earlier values. Shared architecture fragments live in `configs/models/`, general training defaults in `configs/defaults/`, and scientific choices in the case directory. A complete base profile looks like this:

```yaml
# cases/brusselator/configs/base/custom_coordinate_mlp.yaml
defaults:
  - ../../../../configs/defaults/base_training.yaml
  - ../dataset.yaml
  - ../sensors/u_only_random_variable.yaml
  - ../../../../configs/models/coordinate_mlp.yaml
case: brusselator
optimization:
  epochs: 200
  batch_size: 4
runtime:
  seed: 42
  device: cpu
  plot_every_steps: 10
output:
  experiment_name: Brusselator_CoordinateMLP_Base
```

Dotted overrides select runtime settings or a deliberately changed experiment:

```bash
python cases/brusselator/run.py validate \
  --config configs/base/coordinate_mlp.yaml \
  --override runtime.device=cuda:0 --override optimization.batch_size=4
```

The new run saves the fully resolved configuration. Keep model architecture, field order, normalizer and sensor semantics together with the checkpoint; weights alone are insufficient to reconstruct the same model law.

### 3.2 Available model choices

| Registry name | Reconstruction and native base objective | Practical entry point |
|---|---|---|
| `coordinate_mlp`, `mlp_rbf` | Deterministic point predictions; masked field MSE | Small case-integration baselines |
| `deeponet` | Deterministic branch/trunk operator; masked MSE | Sparse observations with a coordinate trunk |
| `senseiver` | Deterministic latent attention; masked MSE | Variable sparse sensor tokens and point queries |
| `mimonet` | Deterministic multiplicative branch/trunk operator; masked MSE | Fixed-capacity sensor-value/location branches |
| `voronoi_cnn` | Deterministic CNN with Voronoi or learned MLP inputs and masked field MSE | Point measurements on complete two-dimensional snapshot grids |
| `geofno` | Deterministic grid operator; masked MSE | Supported structured-grid observation raster |
| `gl_rbf_cq` | Point-cloud conditional flow; velocity MSE | GL-RBF local geometry and cached query attention |
| `pointcloud_ffm` | Point-cloud rectified flow; velocity MSE | GL-RBF or supported FNO backbone |
| `latent_fm` | Autoencoder followed by conditional latent flow | Two-stage training; Stage 2 is the reconstruction model |
| `diffusion_pde` | Conditional grid diffusion; EDM weighted denoising | Complete two-dimensional grids and native Heun reconstruction |
| `diffusion_reconstruct` | Voronoi and sensor-mask cross-attention; EDM weighted denoising | Native 2D snapshots, static masked domains and EDM DPM-Solver reconstruction |
| `pinn` | Case-provided data and equation residuals | `train-direct` with a supported physics provider |

These are available interfaces, not an accuracy ranking. [Model capabilities and equations](docs/models.md) describe inputs, stages and limitations; [upstream provenance](docs/provenance.md) records reference implementations. Shared post-training dispatch checks model capabilities. An adapter supporting differentiable reconstruction establishes compatibility, while improvement still requires measured field and coherence results on the intended data.

### 3.3 Base-training commands and horizons

The general base defaults use **200 epochs**; individual case profiles can override that horizon. Base training defines an epoch from the training sample count and optimizer batch size. Review the composed horizon, observations, query budget, normalization and checkpoint selection before starting a substantive fit.

```bash
python cases/brusselator/run.py train-base \
  --config configs/base/coordinate_mlp.yaml --override runtime.device=cuda:0

python cases/brusselator/run.py train-base \
  --config configs/base/senseiver.yaml --override runtime.device=cuda:0
```

The supplied turbulent-combustion Senseiver and cached-query flow source profiles specify **5,000 epochs** with TRAIN mean/std normalization and temperature-only sensors. They are larger worked source configurations, rather than a universal required horizon:

```bash
python cases/turbulent_combustion/run.py train-base \
  --config configs/base/senseiver_5000ep.yaml \
  --override runtime.device=cuda:0 --override runtime.plot_every_steps=10

python cases/turbulent_combustion/run.py train-base \
  --config configs/base/gl_rbf_cq_cached_kv_5000ep.yaml \
  --override runtime.device=cuda:0 --override runtime.plot_every_steps=10
```

Some preserved source profiles record an older plotting interval. The explicit override above gives a new fit first/every-ten-epoch curves without altering that profile's historical definition. Training-loss and fixed-validation-loss curves describe their labeled objectives; a flow velocity loss or EDM denoising loss is not a reconstructed-field error. Use held-out field measurements to select a useful source.

The Voronoi-CNN combustion profile reconstructs five fields from 256 temperature points.
Install the `plot` extra to retain the loss figures.

```bash
python cases/turbulent_combustion/run.py validate --config configs/base/voronoi_cnn.yaml
python cases/turbulent_combustion/run.py train-base \
  --config configs/base/voronoi_cnn.yaml --override runtime.device=cuda
```

For another structured snapshot case, compose its dataset and sensor settings with the shared architecture fragment. [Voronoi-CNN configuration and resume](docs/configuration.md#voronoi-cnn-on-a-new-case).

Use `configs/base/voronoi_cnn_mlp_embedding.yaml` in the same combustion command
to train the CNN with learned MLP inputs and the same random temperature sensors.
[MLP embedding settings](docs/configuration.md#optional-mlp-embedding-for-voronoi-cnn).

DiffusionPDE's current source profile uses conditional EDM, complete targets, EMA evaluation and 32-step Heun reconstruction:

```bash
python cases/turbulent_combustion/run.py train-base \
  --config configs/base/diffusion_pde.yaml --override runtime.device=cuda:0
```

For a new EDM case, retain complete two-dimensional queries (`evaluation.query_points: null` and preview queries `null`) and configure both evaluation and preview generation steps. `model.train_microbatch_size` controls native base-loss accumulation. See [the EDM guide](docs/diffusion_pde_edm.md). Older DDPM/DDIM checkpoints retain their original formulation; the EDM config does not convert those weights.

DiffusionReconstruct has its own [combustion launch profile](cases/turbulent_combustion/configs/base/diffusion_reconstruct.yaml). The [setup guide](docs/diffusion_reconstruct.md) covers the optional dependencies, shared templates, and static coastal grid preparation.

Latent flow has an explicit two-stage lifecycle:

```bash
python cases/brusselator/run.py train-base --config configs/base/latent_fm_stage1.yaml
python cases/brusselator/run.py train-base --config configs/base/latent_fm_stage2.yaml \
  --override 'model.stage1_checkpoint=runs/<stage1-experiment>/<run-id>/checkpoints/best.pt'
```

Stage 2 loads and freezes the Stage-1 autoencoder. Keep both checkpoints and their resolved definitions. For interruption recovery and deliberate horizon extensions, use [the saved-run workflow](#7-histories-resume-and-longer-training).

## 4. Field-constrained SSS post-training

### 4.1 What State, Scale and Shape measure

**Physical coherence is measured on individual reconstructed states. Conditional scoring determines how these measurements are compared across deterministic and stochastic reconstruction models.** Each paired TRAIN target and each generated member passes through the same three observers.

| Family and config key | Observable | Interpretation |
|---|---|---|
| **State** — `global_distribution` | Physical-measure field marginals and frozen mixed projections | Which field values and relations occupy the domain; spatial location is discarded |
| **Scale** — `multiscale_spectrum` | [Physical increments](docs/Increment_Scale.md) at declared directions and distances | Self measures increment energy in one field. Mutual measures signed co-variation between fields. |
| **Shape** — `topology` | Fixed-transform unary and joint excursion persistence, finite and essential H0/H1 features | Connected components and holes across filtration levels on the declared raster |

For displacement $b$, group valid origins by physical region $r$. Write $m_{br}=\sum_{i\in r}w_{bi}$ for their share of the valid mass. The [regional default](docs/Increment_Scale.md#position-sensitive-increment-scale) uses one coordinate per nonempty region and lag,

$$
\Phi^{ac}_{br}(z)=
\frac{\sqrt{\lambda_b}}{\sqrt{m_{br}}}
\sum_{i\in r} w_{bi}
\frac{\Delta_b z_a(i)}{s_{ba}}
\frac{\Delta_b z_c(i)}{s_{bc}} .
$$

Self uses $a=c$ and Mutual uses $a\ne c$. They share endpoint stencils, lag weights $\lambda_b$ and frozen TRAIN scales $s$. Scale averages Euclidean distances between these vectors within each query group and gives the nonempty groups equal weight. One region recovers the global curve. Regional agreement can still miss a displaced peak within a bin.

Scale and Shape share the bounded field and pair queries for any field count. Sampling field identities leaves spatial coverage unchanged. ConFIG receives one gradient per family, including a single Scale gradient for both query types. The historical key `multiscale_spectrum` remains for compatibility. The four spectral components are separate diagnostics in this profile.

The three descriptions overlap and omit information. Better descriptor agreement can coexist with worse local field reconstruction. They do not by themselves recover a complete physical law or enforce an application-specific PDE residual. [ModelExplain](ModelExplain.md#7-data-driven-coherence-model) provides the mathematical definitions and implementation map.

### 4.2 Deterministic J1 and conditional JN

A deterministic model supplies its one actual output: **J1**. A generative model supplies **JN**, independent conditional draws with the same observations, solver, prior and endpoint law. For a frozen family distance `d` and paired reference `Y`, conditional scoring separates attraction, member separation and their net score:

$$
A=\frac1J\sum_j d(X_j,Y),\qquad
R=\frac1{J(J-1)}\sum_{j<k}d(X_j,X_k),\qquad S=A-R.
$$

For genuine J1, `R=0` and `S=d(X,Y)`. Copying a deterministic prediction does not create independent members. One stochastic draw measures attraction but cannot estimate the fair member-separation correction. Report `A`, `R` and `S` together; increased separation alone does not establish a better reconstruction law.

The trainer chooses deterministic or conditional scoring from the model capabilities. It reconstructs each member once for SSS and reuses that endpoint across the three family gradients. The trainer caches the full spatial plan for static geometry. DeepONet and MIMONet evaluate their coordinate trunk once per shared grid in a batch. Distinct coordinate sets retain independent evaluations.

### 4.3 Paired SOURCE feedback and field allowances

The controller compares each live batch with the frozen pretrained SOURCE on the same conditions, observations, member draws and physical quadrature. A difficult batch can raise both risks without creating evidence of model deterioration. The difference from the matched SOURCE drives the PI response. A fixed TRAIN calibration supplies positive per-field scales, and the three fresh State, Scale and Shape gradients still go through ConFIG. The controller commits after each successful AdamW action.

| Setting | Initial profile |
|---|---|
| Model step | AdamW at `2e-6` after 50 reporting epochs of warmup from `2e-7` |
| PI response | `gamma: 34.86301518854516`, `tau_epochs: 1`, `horizon_epochs: 10` |
| PI control allowance | Smooth release over 250 reporting epochs to 75% of the declared relative allowance, or +2.25% for the supplied +3% limit |
| Fixed TRAIN assessment | Per-field physical member-MSE at most +3% against its matched SOURCE |
| Held-out assessment | Per-field physical pooled-member RMSE at most +5% and lower held-out State, Scale and Shape |

The PI allowance leaves headroom beneath the fixed TRAIN limit. The held-out allowance applies on a separate population and in RMSE units. Pool squared errors over physical support, conditions and members before taking the root. Report physical absolute errors alongside ratios, and report ensemble-mean error and within-condition member dispersion for generators. The MSE of individual members includes both terms. Shrinking member dispersion can improve that MSE while degrading Scale or Shape. [Fidelity equations and tuning controls](docs/Fidelity_Budget_Posttraining.md#allowance-pi-response-and-config-have-different-roles)

### 4.4 Compose a case configuration

Compose [regional_increment_sss.yaml](configs/defaults/regional_increment_sss.yaml) with a frozen SOURCE and case-specific `coherence.scalable_anchored_coherence.increment_displacements` in raw coordinate units. The [combustion profile](cases/turbulent_combustion/configs/posttrain/field_constrained_sss.yaml) uses six displacements on the full $100 \times 403$ grid. Both point-query and grid-output models use the same spatial rule.

| Training measurement | Default with `spatial_fraction: 1.0` | Opt-in fraction $0<f<1$ |
|---|---|---|
| State | All 40,300 sites with physical masses | Redraw mass-stratified sites each epoch |
| Scale | All valid origins and endpoints for every displacement | Sample origins per displacement and include the required endpoint stencils |
| Shape | Project all native cells by physical overlap onto a fixed $32 \times 128$ raster | Reconstruct from the sampled union before projection. Connectivity can change with the draw. |

Set `coherence.scalable_anchored_coherence.spatial_fraction` to change only the SSS observation support. Fractional training still generates native endpoints. The [regional profile](configs/defaults/regional_increment_sss.yaml) sets both `coherence.prefit.point_count` and `optimization.multitask.fidelity_budget.selected_point_count` to `native`. They follow the verified dataset grid. New runs use full spatial support for TRAIN prefit, online SSS, field risk and assessment. The Shape raster remains a fixed physical projection. Each explicit integer selects its own point budget. A rotating complement applies only to sampled field risk. Verify realized counts in `metrics/training_coupling.jsonl` under `sss_spatial_support`. Historical resumes preserve their recorded support.

The regional profile fixes $\alpha=1$. The [position-sensitive increment profile](docs/Increment_Scale.md#position-sensitive-increment-scale) resolves where variation occurs with one global-to-regional observation for both Self and Mutual. It keeps a single conditional score and Scale gradient. Use `increment_position.bins` in raw coordinate order. Combustion uses $16\times4$ origin regions. The [global profile](configs/defaults/full_domain_sss.yaml) preserves the earlier curve. Scale coherence measures the regional organization of multiscale increment statistics and their cross-field coupling. Exact spatial correspondence remains a complementary reconstruction criterion.

Automatic training supports static [masked and curvilinear planes](docs/Structured_Domain_SSS.md), complete nonperiodic rectilinear grids and [uniform doubly periodic geometry](docs/SSS_Spatial_Support.md#periodic-training-and-execution-options). Declare physical masses, field order, units and boundaries per dataset. The structured profile keeps exact masked Shape and valid-domain field risk when State and Scale use an explicit fraction. Changing domains, unstructured meshes and masked periodic boundaries require separate validation and are outside this profile. See [spatial support and provider contracts](docs/SSS_Spatial_Support.md).

For new post-training runs across datasets and models, start with **12 updates per epoch** and randomly redraw **about 10% of TRAIN frames** every epoch. Use `optimization.sampling: random_epoch_subset` with `train_fraction: 0.10` and `steps_per_epoch: 12`. Each epoch selects distinct frames and splits them into balanced batches. For 8,000 combustion TRAIN frames, the training and coherence batch caps both default to **67**, giving exactly **800 frames** per epoch. For another TRAIN size, set both caps to the ceiling of the target frame count divided by 12. If that batch exceeds memory, lower both caps and adjust the update count to preserve the intended frame coverage. For an existing run, resume with its saved sampling and epoch clock. [Combustion run exposure audit](cases/turbulent_combustion/Posttraining_Train_Exposure_Audit.md)

**Reduce startup time for SSS post-training.** First try reusing a compatible fit with the existing settings. The [shared profile](configs/defaults/scalable_anchored_coherence.yaml) enables automatic lookup under the current case's `runs/<experiment>/<run>/artifacts/`, including other experiment names. A new training batch size or epoch length can reuse the same observer. A different SOURCE checkpoint, TRAIN panel, spatial support, rollout or observer protocol requires a matching fit. If none qualifies, the trainer fits once and saves a local copy. Resume uses the run's own copy.

For an expensive first fit, merge these keys into the case YAML or pass `--override coherence.scalable_anchored_coherence.max_samples=256` to the post-training command. Use the same override with `--check-support` to inspect `prefit_frames` before launch.

```yaml
coherence:
  scalable_anchored_coherence:
    max_samples: 256
  source_calibration:
    auto_reuse_prefit: true
```

Omit `max_samples` or set it to `null` for the default $\lceil 0.10 N_{\mathrm{TRAIN}} \rceil$ frames. With an explicit cap $M$, prefit uses $\min(M, \lceil 0.10 N_{\mathrm{TRAIN}} \rceil)$ frames. Use a positive integer. The capped panel is a prefix of the same seeded random selection. For 13,830 TRAIN frames, 256 reduces the observer panel from 1,383 to 256. Only the SSS prefit frame count changes. The native grid, Shape raster, `optimization.train_fraction`, training batch size, updates per epoch and separate fidelity panel are unchanged. Treat 256 as a starting point and check calibration stability before adopting a smaller panel for comparisons.

**Verify reuse** in the new run's `artifacts/scalable_fit_cost.json`. Check `sample_count`, the previous file path and hash under `loaded_from`, and zero `source_forward_count`. To force a fresh fit, disable automatic lookup and omit any explicit `prefit_artifact`. Explicit files take precedence and allow reuse outside this case. Field risks and objective scale have separate [SOURCE calibration and reuse settings](docs/Fidelity_Budget_Posttraining.md#reuse-source-calibration).

With `inherit_base_config: true`, the source's resolved dataset, model and observations are inherited. Set the intended endpoint solver, step count and observation enforcement explicitly in the case profile. The example uses eight-step Euler for FFM. To use an EMA SOURCE, declare `source.weight_view: ema_materialized` and `model.model_ema_eval: false` in the child profile. For an unclamped deterministic source, use a direct endpoint (`rollout.steps: 1`, `evaluation.generation_steps: 1`, `observation_consistency: {mode: none, final_clamp: false}`). Keep `evaluation.query_points: null` for native evaluation. Use `observation_consistency: {mode: endpoint, strength: 0.0, final_clamp: true}` for a flow whose native solver clamps observations only after integration.

Tune these settings on your own dataset. Begin with a matched short comparison of the model step size and PI gain, and inspect the fields active in the controller. The PI time constants use reporting epochs, so a different number of updates or cases per epoch can warrant recalibration. Use named per-field gain or allowance overrides only when a matched TRAIN comparison identifies a field-specific problem. If spatial subsampling makes the field-risk feedback noisy, compare it against exact native weighted MSE on a small fixed TRAIN panel. With native field risk, omit the rotating complement and its reference law.

**Automatic paired execution.** For combustion, use the [Coverage FFM profile](cases/turbulent_combustion/configs/posttrain/coverage_ffm.yaml) for four-step Euler with materialized EMA or the [Voronoi-CNN profile](cases/turbulent_combustion/configs/posttrain/voronoi_cnn.yaml) for live direct reconstruction. Supply the matching SOURCE run and checkpoint in the commands below. Both profiles draw 800 TRAIN conditions per epoch and use a separate calibration batch of 16. The trainer records the selected path in `run_manifest.json` under `paired_rollout_execution`.

- Coverage FFM uses full native endpoints, then replays query blocks for State, Scale, Shape, active fidelity and calibration derivatives. Only fixed inputs and noise are shared with SOURCE. Each model computes its own learned features. This path supports FP32 CUDA, KeOps, the RFF Coverage CQ architecture with additive FiLM and low-rank readout, two training draws, four or eight Euler steps, smooth endpoint guidance, final clamping and full-model updates. The query block bound comes from `model.reconstruction_query_chunk_size`. Floating-point reduction order can change the training trajectory slightly.
- Voronoi-CNN constructs the fixed observation raster once per paired update. Learned embeddings and the child and SOURCE network evaluations remain independent.
- `optimization.rollout_execution.acceleration` defaults to `auto` even when absent in a saved profile. Unsupported layouts, including different storage and scoring grids, use the existing path. For new comparisons select `reference` to disable acceleration or `accelerated` to require it. Resume from the saved configuration. To reproduce a historical FFM trajectory exactly, retain its original code snapshot. No model parameters or optimizer state are added.

### 4.5 Check SOURCE, train, and diagnose a rebound

For the combustion example, set `SOURCE_RUN` to a completed eight-step Euler FFM run **relative to the case directory**. Use the directory containing `resolved_config.yaml` and `checkpoints/`. The Bash example reads live weights from `last.pt`. For an EMA source, uncomment the extra arguments below. For DeepONet or another direct model, first apply the one-step and observation settings in §4.4 to a copy of the case profile and point `--config` to that copy.

```bash
SOURCE_RUN='runs/<source-experiment>/<source-run-id>'
args=(--config configs/posttrain/field_constrained_sss.yaml
      --override "source_run=$SOURCE_RUN"
      --override source_checkpoint=last.pt
      --override runtime.device=cuda)
# EMA only, when the checkpoint contains the EMA state
# args+=(--override source.weight_view=ema_materialized --override model.model_ema_eval=false)

python cases/turbulent_combustion/run.py post-train "${args[@]}" --check-support
python cases/turbulent_combustion/run.py post-train "${args[@]}" --check-source
python cases/turbulent_combustion/run.py post-train "${args[@]}" \
  --stop-at-epoch 200 --capture-score-components
```

Run the commands in order. **Check support first.** This opens TRAIN without loading weights. For this template expect 40,300 native sites for prefit and field risk, six displacements and 64 occupied regions per displacement. For another case, verify the displacement axes, boundaries and occupied regions against its physical geometry. The standalone SOURCE check is optional because a fresh paired run repeats it automatically. Save the printed child directory as `CHILD_RUN`. The stop at epoch 200 pauses a 500-epoch configuration.

The SOURCE check uses several fixed TRAIN batches, compares SOURCE with its own replay, and records field risk, endpoint extrema, and observation, seed and quadrature identities. Supported flow and Heun adapters also emit individual state-step extrema and conditional member dispersion. Exact zero paired drift gives zero initial PI response, even when the measured SOURCE MSE varies across batches. If a generator produces an invalid endpoint, reproduce the original condition and member seed in the model's native solver and inspect its first unstable step. A tested rollout guard or solver adjustment belongs in the model configuration. Refit the source references if the chosen SOURCE operator changes.

The trainer saves fitted TRAIN artifacts and the check under `artifacts/`, full recovery checkpoints, and actual AdamW products in `logs/epoch_calibrated_pi_updates.jsonl`. For an existing child, `post-train --resume "$CHILD_RUN" --stop-at-epoch 500 --capture-score-components` uses the recorded configuration, moments, controller and random streams. Pass the component flag consistently across resumes. Its sampled scores are intended for diagnosing training behavior.

For current regional runs, [score cached native members](#55-sss-assessment-from-saved-outputs) at matched checkpoints. The following command applies **only to historical spectral runs**. Set `SPECTRAL_CHILD_RUN` to the corresponding historical child directory.

```bash
python cases/turbulent_combustion/run.py post-train \
  --diagnose "$SPECTRAL_CHILD_RUN" --checkpoint epoch_100 --checkpoint epoch_200 --device cuda
```

The historical checkpoint comparison saves native field errors on a fixed TRAIN panel and field errors and SSS on a fixed VALIDATION panel under `evaluation/post_training_diagnostics/`. It uses roughly 10% of each split by default, keeps TEST locked, and caches matching SOURCE and checkpoint predictions. Give it both an early and late checkpoint to check whether the sampled rebound appears on the held-out panel. The same report summarizes the final 25 epochs at each checkpoint from measured AdamW displacements and the separate fidelity and ConFIG directions. Positive family-gradient products with the actual displacement mean first-order ascent. When the composed direction points downhill and the measured AdamW step climbs a family, replay a saved update with its checkpointed moments and inspect the optimizer action before retuning PI. Temporarily use `--diagnostic-phase generate` on the training device and then `--diagnostic-phase score` with the same checkpoint arguments to perform CPU scoring separately.

Review expected changes around epoch 100 and check their persistence at a planned endpoint. Base continuation on which fixed-panel family or field moved and on what the optimizer actually did. Diagnose finite rollout failures before updating the controller. Investigate unreliable estimates before increasing a field gain, or reduce the step size and add control headroom when genuine violations repeatedly dominate the updates. For a generative model, also check that gains in member MSE preserve useful member variation in the representations used by State, Scale and Shape.

### 4.6 Other training routes

Retained native-loss-plus-coherence, fixed weighted sums, other family scalarizations and external constraint policies remain available through explicit profiles. Their objectives and fidelity definitions differ from the current field-constrained SSS route. See [post-training strategies](docs/Posttraining_Strategies.md) and [optimizer alternatives](docs/posttraining/FAST_LAGRANGIAN_LPC_USER_GUIDE.md).

Equation-based training additionally requires a case-owned differentiable physics provider:

```bash
python cases/brusselator/run.py post-train \
  --config configs/posttrain/physics_periodic.yaml \
  --override 'source_run=runs/<source-experiment>/<source-run-id>'
python cases/brusselator/run.py train-direct --config configs/direct_physics/pinn.yaml
```

Use the case's available profile names and physics contract. SSS descriptors and PDE residuals answer different questions and should be evaluated as such.

## 5. Evaluate and visualize saved models

### 5.1 Choose a matched panel and output law

Use approximately **10% of samples in the split needed by the question**, with reproducible selection and identical IDs across compared models. Default routine comparisons to VALIDATION; keep TEST outside representation fitting and model selection. Full-population evaluation is a separate explicit choice. A condition fraction does not reduce each field's spatial resolution.

For a single-trajectory split, adjacent frames do not provide independent-trajectory evidence. Record the checkpoint, sample IDs, sensor manifest, query support, decoded units, normalization, model/EMA weight selection, seeds, generation steps and boundary/mask definition. `best.pt` means the run's configured selection rule; `last.pt` means its recovery/final state. State which one is assessed.

Generate required predictions once per checkpoint, panel and member manifest, and reuse them for field errors, frozen SSS, application diagnostics and figures. The generic reconstruction tools below generate their own outputs; launching both a metric pass and a set visualizer is additional inference. Use the cached comparison path when an assessment already supplies the required outputs.

### 5.2 Checkpoint reconstruction diagnostics

`evaluate-run` evaluates a contiguous range starting at `--sample-index`. For the following commands, set `PANEL_COUNT` to approximately 10% of the selected split and `RUN` to a path relative to the case directory. For a validation split of 1,000 snapshots, for example:

```bash
RUN='runs/<experiment>/<run-id>'
PANEL_COUNT=100

python cases/turbulent_combustion/run.py evaluate-run \
  --run "$RUN" --checkpoint last --split validation \
  --sample-index 0 --max-samples "$PANEL_COUNT" \
  --weight-selection configured --report-name validation
```

The report records normalized and decoded physical field errors, observed/unobserved diagnostics, query/sensor identities, checkpoint/configuration provenance and timing. `--sensor-manifest` replays saved observation selections; omit sensor overrides to use the run's recorded protocol. `--weight-selection configured` respects its configured EMA/live policy; `live` is an explicit alternative.

This command provides ordinary reconstruction diagnostics. It does not by itself calculate the complete frozen-observer conditional SSS comparison or prove the pooled-member RMSE allowance for an independently declared JN assessment.

### 5.3 One full-field reconstruction

```bash
python cases/turbulent_combustion/run.py visualize-run \
  --run "$RUN" --checkpoint last --split validation --snapshot-index 0 \
  --weight-selection configured --contour-levels 20
```

The snapshot index is relative to the selected split. The renderer reconstructs the full grid and uses physical coordinates. Target and reconstruction share the same color limits per field, while absolute error has its own scale. Field/error panels display fieldwise relative L2 or RMSE on the plotted support. Unknown units stay labeled as dataset units.

The usual destination is `evaluation/reconstruction_validation_0000_last/`, containing `reconstruction.png`, `report.json`, `sensor_manifest.json`, `query_indices.pt` and the portable `reconstruction.npz` plotting payload. Re-render a saved snapshot without inference using:

```python
from pathlib import Path
from phycoflow_reconstruction.evaluation.reconstruction_visualization import (
    render_reconstruction_payload,
)

view = Path("cases/turbulent_combustion/runs/<experiment>/<run-id>/evaluation/reconstruction_validation_0000_last")
render_reconstruction_payload(view / "reconstruction.npz", view / "reconstruction_rerender.png")
```

Always set `--split`: the legacy snapshot visualizer defaults to TEST. It also accepts `--generation-steps`, `--device`, `--sensor-config`, `--sensor-manifest` and `--output` when an explicit different evaluation is intended.

### 5.4 Set-level errors and retained family diagnostics

```bash
python cases/turbulent_combustion/run.py visualize-run \
  --run "$RUN" --checkpoint last --eval-set validation \
  --eval-samples "$PANEL_COUNT" --stat-scale log
```

Set visualization selects deterministic, evenly spaced indices across the split; these differ from `evaluate-run`'s first contiguous panel. Use the same tool and recorded indices at both endpoints. The explicit count overrides its legacy 200-sample default.

Outputs under `evaluation/reconstruction_set_validation_last/` include `relative_l2_violin.png`, per-sample `relative_l2.csv`, reusable numerical metrics, the sensor manifest and a JSON report. For a post-trained run, the tool automatically evaluates its recorded source on matching inputs and writes adjacent `-base` figures plus `comparison_report.json`. Corresponding source/child plots share scales. `--no-base-comparison` skips that additional source inference when a comparison is unnecessary or already cached.

The established diagnostic suite can also render global-distribution, cross-spectrum and cubical-persistence statistics:

```bash
python cases/turbulent_combustion/run.py visualize-run \
  --run "$RUN" --checkpoint last --eval-set validation \
  --eval-samples "$PANEL_COUNT" \
  --eval-coherence global_distribution cross_spectrum topology \
  --cross-spectrum-aggregation training_aligned --extraview-coherence
```

Use this command with a compatible saved profile. The legacy `cross_spectrum` family reports snapshot-ensemble statistics separately from the increment observer. The suite is useful for its declared diagnostics; it is not a replacement for complete current J1/JN frozen SSS scoring.

| Diagnostic output under `coherence/` | How to read it |
|---|---|
| `global_distribution/marginal_field_distributions.png` | Per-field distribution discrepancies; lower is better under the saved definition |
| `global_distribution/pairwise_field_distributions.png` | Cross-field distribution discrepancies; distribution matching does not establish spatial fidelity |
| `global_distribution/global_distribution_extra/joint_pdf_<field-pair>.png` | Shared-bin reference/reconstruction joint density and Jensen–Shannon divergence in bits |
| `cross_spectrum/same_frequency_coherence.png`, `cross_frequency_coherence.png` | Bounded agreement by configured field pair; one means exact agreement |
| `cross_spectrum/spectral_band_profiles.png` | Reference/reconstruction graph-band energy fractions |
| `cross_spectrum/cross_pair_scores.png`, `cross_band_error.png` | Paired score changes and band-energy deviations from one reference |
| `topology/persistence_term_distributions.png` | Configured H0/H1 persistence discrepancies and weighted totals |
| `topology/betti_curves.png` | Component/hole counts along the declared filtration and count error |
| `topology/configured_grid_topology.png`, `diagrams/<field>.png` | Representative raster interpretation and birth/death features |

Cross-spectrum `training_aligned` aggregation forms complete ensembles using the run's coherence batch size and reports discarded trailing sample IDs. `pooled` instead uses one all-selected-snapshot diagnostic ensemble. These ensembles group different snapshots; they must not be confused with independent conditional members of one observation. `--stat-scale linear` changes discrepancy-distribution axes; the bounded agreement bars keep their own labeled scales.

Topology plots replay the saved query/raster/filtration contract. Median-level masks are interpretation aids; persistence diagrams summarize features over levels. Per-family CSV/NPZ/JSON files retain numerical evidence. Optional explanatory rendering reads those saved metrics without loading a model:

```bash
python cases/turbulent_combustion/run.py render-coherence-explanatory \
  --run "$RUN" --split validation --checkpoint last
```

### 5.5 SSS assessment from saved outputs

For regional runs, follow the [full-domain scoring example](docs/Increment_Scale_Postprocessing.md#full-domain-state-scale-and-shape-from-one-cache). Supply model-unit truth `[B,N,C]` and cached SOURCE and child predictions `[B,J,N,C]` in the same native order. Use `paired` for one deterministic output or `conditional` for independent draws. Keep the member axis until after scoring.

1. Call `load_observer` once on the chosen run and dataset. Use that frozen observer for both endpoints.
2. Call `measure_full_domain` with matched IDs, then `render_full_domain` in a new directory. Report regional Self and Mutual alongside State and Shape. Global lag curves alone omit regional differences.
3. Compute physical field errors separately. The [scoring API](src/phycoflow_reconstruction/evaluation/full_domain_sss.py) consumes cached arrays and does no checkpoint inference.

For earlier frozen spectral profiles the shared Python interface is `FrozenCoherenceObserver` in [evaluation/frozen_coherence.py](src/phycoflow_reconstruction/evaluation/frozen_coherence.py). Construct it with the common TRAIN-fitted families/artifact identity, reference fields, sample IDs, coordinates, physical masses and frozen query pack. Its `score(members)` accepts `[J,B,N,C]`: one genuine deterministic member or the declared independent conditional members. It performs scoring without fitting, inference or training updates.

The case owns the prediction cache, exact panel and coupling. Compare both endpoints using the same positive observer coefficients, field order, normalization and support. Retain complete attraction/separation/score components where available; totals alone do not provide every descriptor or a complete decomposition for later rendering. Assess per-field pooled-member RMSE separately from ensemble-mean RMSE, spread, each complete SSS family and any application-specific task.

### 5.6 Cached before/after figures

For an already assessed condition, the generic CPU renderer accepts paired physical fields plus saved observer results:

```bash
python scripts/visualization/coherence_comparison.py \
  --payload 'cases/<case>/runs/<experiment>/<run-id>/evaluation/cache/condition.npz' \
  --metadata 'cases/<case>/runs/<experiment>/<run-id>/evaluation/cache/condition.json' \
  --output-dir 'cases/<case>/runs/<experiment>/<run-id>/evaluation/Cached_Comparison'
```

The output directory must be new. The cache supplies `reference [N,C]`, `before/after [J,N,C]`, physical coordinates/weights, member identities and complete saved `[A,R,S]` rows. Optional arrays provide already computed CDFs, spectral coordinates or persistence diagrams. The renderer computes plotted physical RMSE and descriptive spread; it does not recompute SSS scores or fit missing descriptors.

It writes PNG previews, PDF masters and `comparison.json` with input hashes, definitions and fieldwise errors. Structured grids use a supplied index map; unstructured two-dimensional data are shown as points without inventing mesh connectivity. Three-dimensional data need an explicitly declared two-dimensional slice/projection for this renderer. See [the full cache contract and examples](docs/Coherence_Visualization.md).

## 6. Visualization gallery

### 6.1 Senseiver training and reconstruction

Follow one **Senseiver** model trained on turbulent combustion with 256 temperature sensors. The same pretrained checkpoint (epoch 4,930) and post-trained checkpoint (epoch 2,000) appear throughout. The example uses an earlier spectral Scale definition. For new regional runs, replace the spectral comparison with [Self and Mutual increment scores](#55-sss-assessment-from-saved-outputs).

![Senseiver base training and validation MSE over 5000 epochs alongside separate State, Scale and Shape histories over 2000 post-training epochs](docs/assets/coherence_comparison/senseiver_training.png)

*The left panel shows pretraining MSE on a logarithmic scale. The lowest validation MSE occurs at epoch 4,930. On the right, faint lines show the [recorded TRAIN scores](#7-histories-resume-and-longer-training) and dark lines show 25-epoch trailing means. ConFIG combines gradients, so each family is plotted separately. [PDF](docs/assets/coherence_comparison/senseiver_training.pdf)*

![Temperature sensor locations and reconstructions of temperature and unobserved CO on the same validation frame](docs/assets/coherence_comparison/senseiver_maps.png)

*White dots mark temperature sensors on validation frame 8000. Each row shares a color scale. Area-weighted RMSE in standardized units falls for temperature and rises for unobserved CO. [PDF](docs/assets/coherence_comparison/senseiver_maps.pdf)*

![State, spectral Scale and Shape errors decrease while native RMSE increases in each of five fields](docs/assets/coherence_comparison/senseiver_balance.png)

*Across validation frames 8000–8099, all three structural errors fall (left) while native RMSE rises for every field (right). Percentages compare each error with its pretrained value. The structural diagnostics compare projected quantiles, signed spectral alignment and persistence diagrams for four temperature–field pairs on a $24\times96$ raster. [PDF](docs/assets/coherence_comparison/senseiver_balance.pdf)*

### 6.2 Cross-field measurements

![Reference, pretrained and post-trained CO contrast across validation frames, with MAE changes for five cross-field measurements](docs/assets/coherence_comparison/senseiver_readouts.png)

*The left panel tracks the difference in mean squared CO fluctuations between methane-poor and methane-rich regions over validation frames 8000–8099. The bars show the change in mean absolute error (MAE) from pretraining for five measurements selected on this panel. CO contrast MAE falls by 24.1% even as CO field RMSE rises. [PDF](docs/assets/coherence_comparison/senseiver_readouts.pdf)*

<details>
<summary>Definitions of the five measurements</summary>

Use a physical area mean $\langle\cdot\rangle$ and write $f'=f-\langle f\rangle$. Here $C,M,U,p$ denote CO and methane mass fractions, axial velocity and pressure. For each row, compute one scalar per state, then average the absolute difference from its paired reference over frames.

| Physical quantity | Example measurement |
|---|---|
| Speed-weighted CO | Mean of $C$ times absolute axial velocity |
| Methane and CO-rich sites | Correlation of absolute methane departures with the indicator $C'>0$ |
| CO fluctuation contrast | Mean of $(C')^2$ below the methane cutoff minus its mean above or at the cutoff. The cutoff is half the median TRAIN framewise area-weighted 95th percentile of methane. |
| CO center shift | Change in the streamwise centroid of positive CO when weighted by absolute pressure departures |
| Velocity–pressure magnitude | Mean absolute product of their increments across 5% of the transverse span. This discards sign. |

Choose the fields, threshold, direction and separation for your own physical question before comparing checkpoints. Keep them fixed across reference and predictions.

</details>

For other ways to display a result, see the [cached comparison examples](docs/Coherence_Visualization.md) and [single-frame error maps](cases/turbulent_combustion/diagnostics/ExampleVisual/README.md). The examples below use separate historical runs and panels.

![Per-field relative L2 distributions over a retained validation snapshot panel](cases/turbulent_combustion/diagnostics/ExampleVisual/postprocessing/relative_l2_violin.png)

*Per-snapshot relative L2 distributions expose field-specific spread and difficult cases. This retained 64-snapshot panel is a historical example; new assessment counts follow the declared approximately 10% split panel. [Matched source counterpart](cases/turbulent_combustion/diagnostics/ExampleVisual/postprocessing/relative_l2_violin-base.png).*

### 6.3 Distribution and density examples

| Pretrained source | Refined model |
|---|---|
| ![Source reference-versus-reconstruction CO and temperature joint densities](docs/assets/reconstruction_examples/ab_test_last_global_distribution_joint_pdf_CO-T_base.png) | ![Refined reference-versus-reconstruction CO and temperature joint densities](docs/assets/reconstruction_examples/ab_test_last_global_distribution_joint_pdf_CO-T_posttraining.png) |

*The CO–temperature joint-density examples share 200 historical TEST snapshots, bin edges, field axes and normalization. Jensen–Shannon divergence measures density agreement; it does not measure spatial field error. [Original figure provenance](docs/assets/reconstruction_examples/README.md).*

| Pretrained source | Refined model |
|---|---|
| ![Source pairwise field-distribution discrepancies on a matched training panel](docs/assets/reconstruction_examples/ab_train_last_global_distribution_pairwise_base.png) | ![Refined pairwise field-distribution discrepancies on the same training panel](docs/assets/reconstruction_examples/ab_train_last_global_distribution_pairwise_posttraining.png) |

*Matched 200-snapshot TRAIN distribution diagnostics use shared logarithmic limits. Lower discrepancy means closer agreement under these saved legacy components; TRAIN fitting gains still need held-out field and coherence checks. [Original figure provenance](docs/assets/reconstruction_examples/README.md).*

### 6.4 Spectral and topology examples

![Source and refined legacy spectral agreement scores by field pair](cases/turbulent_combustion/diagnostics/ExampleVisual/explanatory/cross_pair_scores.png)

*Legacy same-frequency and cross-frequency scores for two matched 32-snapshot validation ensembles. Higher bounded agreement is better. This snapshot-ensemble diagnostic differs from the current conditional signed Scale observer. [Saved metrics and explanations](cases/turbulent_combustion/diagnostics/ExampleVisual/README.md).*

| Pretrained source | Refined model |
|---|---|
| ![Source CO persistence birth and death features with paired reference](docs/examples/abc_co_posttraining/assets/topology_diagram_CO_base.png) | ![Refined CO persistence birth and death features with paired reference](docs/examples/abc_co_posttraining/assets/topology_diagram_CO_post.png) |

*Retained CO persistence diagrams show finite H0/H1 features and essential-birth summaries on the saved raster. Closeness to the paired reference describes that raster/filtration observable; it does not establish complete native-field fidelity. Representative sample IDs are printed on the panels and can differ between the two saved examples. [Worked diagnostic report](docs/examples/abc_co_posttraining/README.md).*

![Refined model and reference Betti curves over the saved topology filtration](docs/examples/abc_co_posttraining/assets/betti_curves_post.png)

*Betti curves count connected components and holes across levels; the annotated count errors complement persistence distances. Use aggregate matched-set metrics for a source/refined comparison. [Source Betti curves](docs/examples/abc_co_posttraining/assets/betti_curves_base.png).*

## 7. Histories, resume and longer training

### 7.1 What a run saves

The trainer uses a case-owned run directory:

```text
cases/<case>/runs/<experiment>/<run-id>/
  resolved_config.yaml        composed scientific and runtime configuration
  run_manifest.json           identity, source lineage and artifact bindings
  environment.json            software/device environment
  command.txt, status.json     launch and lifecycle records
  checkpoints/                last.pt, selected best.pt, requested epoch states
  logs/                       ordered complete histories and curve PNG/PDF files
  metrics/                    legacy-compatible history locations
  artifacts/                  normalization, fitted families and recovery receipts
  evaluation/                 metrics, prediction/plot payloads and figures
```

Generated checkpoints, prediction arrays, manifests and routine figures remain local and ignored by Git. Publish a separately identified artifact bundle when collaborators need replayable weights/data. A source checkpoint's hash, original model definition, normalizer, observations and EMA policy remain part of the reconstruction contract.

Runs retain complete histories. Field-constrained runs additionally save ordered recording definitions: names, types, units, meanings and loss-component accumulation order. Refresh curves as soon as history exists, every **10 completed epochs**, and at validation, pause and completion. `runtime.plot_every_steps` is a legacy name for an **epoch interval**. Curve rendering uses saved history and adds no model evaluation.

Base runs automatically write `loss_history.png`; coherence runs additionally provide `coherence_history.png` and corresponding PDF masters. The following command rebuilds **coherence-component history only** from an existing run with saved components; it is not a general base-loss replotting command:

```bash
python cases/turbulent_combustion/run.py render-history --run "$RUN"
```

Sampled TRAIN endpoint member-MSE, held-out validation metrics, family scores and gradient diagnostics have distinct meanings. Under ConFIG, a logged weighted family sum is a reporting diagnostic, rather than a scalar objective whose gradient equals the update direction.

### 7.2 Resume an interrupted run

Resume from the run's saved resolved configuration:

```bash
python cases/brusselator/run.py train-base \
  --config 'runs/<experiment>/<run-id>/resolved_config.yaml' \
  --resume 'runs/<experiment>/<run-id>' --override runtime.device=cuda:0

python cases/turbulent_combustion/run.py post-train \
  --config 'runs/<experiment>/<run-id>/resolved_config.yaml' \
  --resume 'runs/<experiment>/<run-id>' --override runtime.device=cuda:0
```

The checkpoint restores model, optimizer, EMA where applicable, controller, fitted representations, sampler and random state. Saved recording definitions govern append order; resume validates the scientific configuration. A runtime device change is permitted. JSON/YAML key order alone does not redefine scientific meaning. Recovery preserves records associated with the saved checkpoint rather than restarting a new history in the same directory.

Evaluation-only loading needs the original model/data/normalizer contract. Exact training continuation additionally needs the compatible saved training state and implementation. A changed objective, source or observer starts a separate child experiment.

### 7.3 Deliberately extend a horizon

Do not pass a larger `optimization.epochs` override to an ordinary resume: the saved run identity still binds its original configuration. For an intentionally extended run, the existing `RunStore.extend_epochs` API archives pre-extension metadata/checkpoint links and updates the saved horizon/manifest consistently. With the run stopped, for example:

```bash
python - <<'PY'
from phycoflow_reconstruction.training.run_store import RunStore

RunStore.extend_epochs("cases/<case>/runs/<experiment>/<run-id>", 750)
PY
```

The new value is the **total run horizon**, so this example extends a 500-epoch run to 750, rather than adding 750 epochs. Then use the same saved-config resume command. Histories, fitted references and controller/sampler state remain the continuation's records. Review any schedule whose definition depends on the horizon; a longer fit is a deliberate experimental choice, not a reason to reinterpret its earlier epochs.

The Python post-training API also accepts `execution_end_epoch` for a run-relative execution limit at or beyond the configured horizon, without rewriting the saved scientific configuration. Use that interface only when the surrounding continuation code explicitly manages it; the case CLI does not expose that argument. See [run storage](src/phycoflow_reconstruction/training/run_store.py) and [post-training lifecycle](src/phycoflow_reconstruction/training/post_training.py).

## 8. Extend the repository

### 8.1 Shared code and case ownership

| Change | Primary location |
|---|---|
| Model math or architecture | `src/phycoflow_reconstruction/models/` |
| Data loading, normalization, splits, sensors | `src/phycoflow_reconstruction/data/` |
| State, Scale or Shape observables | `src/phycoflow_reconstruction/coherence/` |
| Optimizers, recording, checkpoint and resume behavior | `src/phycoflow_reconstruction/training/` |
| Evaluation, diagnostics and plotting | `src/phycoflow_reconstruction/evaluation/`, `scripts/visualization/` |
| Generic configuration composition and validation | `src/phycoflow_reconstruction/config/`, `configs/` |
| Physical field meaning, case diagnostics and launch profiles | `cases/<case>/` |

`contracts.py` defines the shared `DataSpec`, `FieldSample`, `ObservationBatch`, reconstruction and capability boundaries. Case launchers are thin. Shared modules must not import a named case or duplicate its trainer. See [architecture](docs/architecture.md), [configuration](docs/configuration.md) and [contributing](CONTRIBUTING.md).

### 8.2 Add a case

Use `cases/brusselator/` as a complete example:

1. Register a `CaseSpec` in `case.py` with ordered field names/units, coordinate meaning, reconstruction unit and logical geometry.
2. Add a thin `run.py` calling the shared case CLI.
3. Document the payload under `datasets/<case>/README.md` and provide `configs/dataset.yaml`, including splits, TRAIN-only normalization and physical measure where required.
4. Add sensor profiles and base launch profiles composed from shared model/default fragments.
5. Add post-training profiles with source-compatible endpoints, physical support, SSS definitions and explicit horizons. Add a physics provider only when the case supplies the required differentiable residual.
6. Validate the data/configuration and exercise a small relevant integration before a substantive experiment. Preserve tests for field order, shape, splitting and any new scientific boundary.

Keep reusable functionality in the installed package, and update the documentation for the changed interface. Existing checkpoints retain their original state-dict keys, normalization, observation semantics and EMA contract unless a reviewed migration explicitly changes them.

### 8.3 Relevant checks

```bash
ruff check src tests scripts cases benchmarks
pytest tests/test_config_contracts.py
python cases/brusselator/run.py validate --config configs/base/coordinate_mlp.yaml
git diff --check
```

Run focused tests for the behavior being changed. The optional `scripts/smoke/models.py --device cpu` exercises registered models with tiny synthetic inputs; it establishes execution, rather than model quality. For documentation changes, validate affected commands/configuration, render the Markdown and check links and image decoding. [Benchmarks](benchmarks/README.md) describe the repository's retained reproducibility fixtures and their claim boundaries.
