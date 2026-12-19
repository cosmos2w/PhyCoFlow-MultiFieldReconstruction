# Model, Training, and Coherence Logic

This document describes the mathematical contract implemented by `phycoflow_reconstruction`: how sparse measurements become a full-field reconstruction, how each registered model is trained and sampled, and how data-driven or equation-based physical constraints modify a trained model. It is code-oriented: the tables below identify the configuration and Python implementation behind each mathematical term. The limitations listed here describe the current implementation and are intended to guide later model updates.

## Table of contents

- [0. Current implementation and settings](#0-current-implementation-and-settings)
  - [0.1 Registered model map](#01-registered-model-map)
  - [0.2 Canonical model settings](#02-canonical-model-settings)
  - [0.3 Recommended coherence profile and saved examples](#03-recommended-coherence-profile-and-saved-examples)
  - [0.4 End-to-end code path](#04-end-to-end-code-path)
- [1. Reconstruction problem and notation](#1-reconstruction-problem-and-notation)
- [2. Shared coordinate and observation features](#2-shared-coordinate-and-observation-features)
- [3. Deterministic reconstruction models](#3-deterministic-reconstruction-models)
  - [3.1 Coordinate MLP](#31-coordinate-mlp)
  - [3.2 MLP-RBF](#32-mlp-rbf)
  - [3.3 Sparse DeepONet](#33-sparse-deeponet)
  - [3.4 MIMONet operator](#34-mimonet-operator)
  - [3.5 Senseiver regressor](#35-senseiver-regressor)
  - [3.6 GeoFNO regressor](#36-geofno-regressor)
  - [3.7 Voronoi-CNN](#37-voronoi-cnn)
- [4. Generative and flow reconstruction models](#4-generative-and-flow-reconstruction-models)
  - [4.1 Conditional DiffusionPDE model](#41-conditional-diffusionpde-model)
  - [4.2 Two-stage latent flow matching](#42-two-stage-latent-flow-matching)
  - [4.3 PointCloudFFM](#43-pointcloudffm)
    - [GL-RBF/CQ point backbone](#gl-rbfcq-point-backbone)
    - [FNO flow backbone](#fno-flow-backbone)
- [5. Physics-informed coordinate model](#5-physics-informed-coordinate-model)
  - [Brusselator residual](#brusselator-residual)
- [6. Base-training objectives](#6-base-training-objectives)
- [7. Data-driven coherence model](#7-data-driven-coherence-model)
  - [7.1 Unified objective](#71-unified-objective)
  - [7.2 State: occupation geometry and scoring](#72-state-occupation-geometry-and-scoring)
    - [Marginal Wasserstein term](#marginal-wasserstein-term)
    - [Pairwise sliced Wasserstein term](#pairwise-sliced-wasserstein-term)
    - [Joint top-tail sliced Wasserstein term](#joint-top-tail-sliced-wasserstein-term)
  - [7.3 Scale: signed fields and complete anchors](#73-scale-signed-fields-and-complete-anchors)
  - [7.4 Shape: fixed-transform persistence](#74-shape-fixed-transform-persistence)
  - [7.5 Reference policies and target leakage boundary](#75-reference-policies-and-target-leakage-boundary)
  - [7.6 Coherence training-history monitoring](#76-coherence-training-history-monitoring)
- [8. Differentiable reconstruction and observation consistency](#8-differentiable-reconstruction-and-observation-consistency)
- [9. Physics post-training](#9-physics-post-training)
- [10. Gradient combination](#10-gradient-combination)
- [11. Evaluation definitions](#11-evaluation-definitions)
- [12. Cross-cutting limitations](#12-cross-cutting-limitations)

## 0. Current implementation and settings

Configuration has three layers. Shared architecture defaults live in [`configs/models/`](configs/models/), case launch profiles compose them with a dataset and sensor protocol, and a run writes the final merge to `resolved_config.yaml`. The resolved run file is the authoritative record for an experiment; a value in this document is a snapshot, not a second runtime default.

### 0.1 Registered model map

[`models/__init__.py`](src/phycoflow_reconstruction/models/__init__.py) owns the public registry and the allowlist that maps YAML keys into constructor arguments. Capability flags in each adapter, rather than string comparisons in the trainer, determine whether the model needs a structured grid, is stochastic, and supports differentiable post-training.

| Registry name | Adapter implementation | Native base objective | Sparse reconstruction path |
|---|---|---|---|
| `coordinate_mlp` | [`deterministic/coordinate_mlp.py`](src/phycoflow_reconstruction/models/deterministic/coordinate_mlp.py) | masked field MSE | direct point prediction |
| `mlp_rbf` | [`deterministic/mlp_rbf.py`](src/phycoflow_reconstruction/models/deterministic/mlp_rbf.py) | masked field MSE | direct point prediction with local RBF features |
| `deeponet` | [`deterministic/deeponet.py`](src/phycoflow_reconstruction/models/deterministic/deeponet.py) | masked field MSE | sparse branch and coordinate trunk |
| `mimonet` | [`operators/mimonet.py`](src/phycoflow_reconstruction/models/operators/mimonet.py) | masked field MSE | fixed sensor slots, fused value/location branches, coordinate trunk |
| `senseiver` | [`deterministic/senseiver.py`](src/phycoflow_reconstruction/models/deterministic/senseiver.py) | masked field MSE | latent cross-attention |
| `geofno` | [`operators/geofno.py`](src/phycoflow_reconstruction/models/operators/geofno.py) | masked field MSE | rasterized values and masks on a complete grid |
| `voronoi_cnn` | [`deterministic/voronoi_cnn.py`](src/phycoflow_reconstruction/models/deterministic/voronoi_cnn.py) | masked field MSE | Voronoi or learned MLP inputs on a complete 2D grid |
| `diffusion_pde` | [`generative/diffusion_pde.py`](src/phycoflow_reconstruction/models/generative/diffusion_pde.py) | EDM weighted denoising (legacy noise prediction is separate) | native differentiable Heun for EDM; legacy DDIM |
| `latent_fm` | [`generative/latent_fm.py`](src/phycoflow_reconstruction/models/generative/latent_fm.py) | Stage 1 autoencoder MSE; Stage 2 latent velocity MSE | frozen Stage-1 decoder after Stage-2 latent flow |
| `pointcloud_ffm` | [`adapters/pointcloud_ffm_adapter.py`](src/phycoflow_reconstruction/models/flows/pointcloud/adapters/pointcloud_ffm_adapter.py) | rectified-flow velocity MSE | point flow with `gl_rbf_enh` or FNO backbone |
| `gl_rbf_cq` | [`adapters/gl_rbf_cq_adapter.py`](src/phycoflow_reconstruction/models/flows/pointcloud/adapters/gl_rbf_cq_adapter.py) | rectified-flow velocity MSE | portable GL-RBF/CQ flow, cached/streamed reconstruction, EMA |
| `pinn` | [`deterministic/coordinate_mlp.py`](src/phycoflow_reconstruction/models/deterministic/coordinate_mlp.py) | data MSE plus case PDE loss | direct-physics route only |

The historical Demo 50 adapter is deliberately isolated in [`models/compatibility/legacy_tc_demo50.py`](src/phycoflow_reconstruction/models/compatibility/legacy_tc_demo50.py) and is not a new-training registry entry.

### 0.2 Canonical model settings

The following table summarizes the maintained fragments in `configs/models/`. Case files can override these values.

| Model fragment | Current architecture settings |
|---|---|
| `coordinate_mlp` | hidden width 128; 16 Fourier bands; 4096 query points |
| `mlp_rbf` | hidden width 128; RBF sigma 0.08; 16 Fourier bands; 4096 query points |
| `deeponet` | width 128; basis dimension 64; 4096 query points |
| `mimonet` | basis dimension 256; three 512-wide ReLU branch hidden layers; three 256-wide ReLU trunk hidden layers; multiplicative branch merge; canonical point-index sensor ordering for new runs |
| `senseiver` | width 128; 64 latents; 4 heads; depth 3; 4096 query points |
| `geofno` | 32 hidden channels; modes `[16,16]`; 4 layers |
| `voronoi_cnn` | Seven `7 × 7` convolutional layers with 48 channels, followed by a linear `3 × 3` output head |
| `diffusion_pde` | conditional U-Net; base width 64; multipliers `[1,2,4,8]`; 2 residual blocks/level; attention at levels 2–3 with 4 heads; time embedding 256; EDM noise scales 0.002–80, sigma_data 1, rho 7, EMA; source-specific Heun steps (legacy DDPM/DDIM and `plain_cnn` remain separate) |
| `latent_fm` | 16 latent channels; explicit Stage 1/2 fragments; Stage 2 requires a selected Stage-1 checkpoint |
| `pointcloud_ffm` GL-RBF | widths 128; 32 latents; 4 heads; 2 latent blocks; top-16 gathering; 2048 query chunk; RFF prior |
| `pointcloud_ffm` FNO | 32 FNO hidden channels; RFF prior |
| `pinn` | hidden width 64; 8 Fourier bands; model physics weight 1.0 |

The canonical [`gl_rbf_cq.yaml`](configs/models/gl_rbf_cq.yaml) is the current high-capacity coherence-ready model. Its compatibility-sensitive identity is public name `gl_rbf_cq` with historical backbone name `GL_rbf_ENH_CQ`. Its main settings are:

- RFF source prior with 256 features, length scale 0.15, and `sigma_min=1e-4`;
- hidden/condition/field widths 256/128/128; 128 latents, 8 heads, 4 latent blocks, and Fourier coordinates with 32 bands up to frequency 64;
- cached sensor-attention K/V, sensor reinjection every latent block, learnable-width top-32 RBF gathering, KeOps neighbor search, and top-16 sensor-local attention;
- low-rank CQ readout of dimension 128 and rank 64 with 4 heads, additive global/local fusion, sinusoidal-FiLM time conditioning, and normalized RBF measurement support;
- EMA enabled with decay 0.999 and EMA evaluation; 4096 training queries in microbatches of 2048 with reused condition context;
- cached-streamed reconstruction, 8192-query chunks, `static_features` cache, and Euler as the configured native integrator.

These settings map through `_portable_config` in the adapter to the preserved portable core in [`core/portable_core.py`](src/phycoflow_reconstruction/models/flows/pointcloud/core/portable_core.py). The adapter registers the portable children directly so existing checkpoint state-dict keys remain loadable. Native and coherence training gradients update the live parameters; evaluation and reconstruction previews enter the adapter's configured EMA weight context because `model_ema_eval: true`.

### 0.3 Recommended coherence profile and saved examples

Use [field_constrained_sss.yaml](configs/defaults/field_constrained_sss.yaml) for a new constrained SSS composition. It inherits the scalable family definitions, selects the portable factored family executor, and supplies a 3% SOURCE-relative member-MSE TRAIN target. It is not a complete case configuration. Physical units, geometry, masks, independent-member law, source-specific normalizers, fitted calibration and learning budget remain explicit case inputs.

| Stage | Current contract |
|---|---|
| State | Every field marginal, frozen TRAIN/SOURCE mixed directions, one weighted Hilbert norm |
| Scale | Sampled signed/rho additive queries with importance correction; complete signed-coefficient/piece-mean joint and log-power anchors |
| Shape | TRAIN-frozen transform/category scales, declared 2D domain and finite/essential persistence; BaseShape selected in R12 |
| Internal calibration | Supported online first-ten-epoch mode or prefit frozen coefficients; R11/R12 use their saved prefit contracts, not a new automatic warmup |
| Update | Three fresh parameter-space family gradients plus multiplier-weighted field-risk gradient; one optimizer action; no native source training loss |
| Evaluation | Matched cached outputs, common frozen observer, fieldwise 5% pooled-member RMSE point allowance; other costs reported separately |

The profile uses epoch-calibrated PI with transferred gain 11.621005062848388, one-epoch filter timescale and ten-epoch response horizon. These are FFM/Senseiver starting settings, not universal constants. An omitted update clock is derived from the resolved reporting epoch; an explicitly supplied clock must agree. The controller response horizon is not `optimization.epochs`. Optional progressive release over 100 epochs remains a distinct policy.

R12 continued the selected FFM from 1500 to 2000 and a genuine-J1 Senseiver to 2000. Both were selected for scoped PH/event research. FFM's held-out Scale and ensemble-mean costs and Senseiver's regional-error cost remain material. The [post-training evidence](UpdatePlans/Coherence_Manuscript_Foundation/03_Posttraining/POSTTRAINING_EVIDENCE.md) gives the matched comparisons and their interpretation. Old native-loss A+B+C profiles remain historical alternatives, not the current constrained method.

### 0.4 End-to-end code path

1. [Configuration](src/phycoflow_reconstruction/config/load.py) composes defaults. [Source loading](src/phycoflow_reconstruction/training/source.py) restores the immutable model, normalization, observation law and selected checkpoint/EMA semantics.
2. [Post-training](src/phycoflow_reconstruction/training/post_training.py) removes dense targets before differentiable reconstruction. The [rollout adapter](src/phycoflow_reconstruction/training/rollout.py) produces a direct J1 endpoint or independent conditional members under the declared solver.
3. [Coherence composition](src/phycoflow_reconstruction/coherence/compose.py) introduces paired TRAIN targets only as feedback references. Geometry, physical mass, units and frozen transforms define the observable.
4. The family VJP executor obtains fresh State/Scale/Shape parameter gradients. [Multitask aggregation](src/phycoflow_reconstruction/training/multitask.py) and the external fidelity policy form the supplied direction; the optimizer clips/preconditions it and commits controller/sampler state after a successful action.
5. [Monitoring](src/phycoflow_reconstruction/training/monitoring.py) records ordered definitions and complete histories. Cached endpoint assessment applies fixed field and observer contracts rather than treating sampled TRAIN loss as generalization.

```text
observations + coordinates → differentiable model endpoint(s)
                                       ↓
paired TRAIN reference → State / Scale / Shape → fresh family ConFIG
                      → per-field member risk → Lagrangian/PI direction
                                       ↓
                           one clipped AdamW action
```

The reference is supervised feedback; it is not an extra inference input. Shared endpoint computation and exact VJP factoring do not reduce the number of mathematical family directions. The FFM-qualified joint executor did not pass real Senseiver action qualification; factored remains the portable starting route.

## 1. Reconstruction problem and notation

For sample $b$, let the complete normalized physical state be

$$
\widetilde{\mathbf X}_b\in\mathbb R^{N_b\times C},
$$

where $N_b$ is the number of spatial or space-time points and $C$ is the number of physical fields. A physical field value $X_{bnc}$ is normalized channel-wise as

$$
\widetilde X_{bnc}=\frac{X_{bnc}-\mu_c}{s_c},
\qquad
X_{bnc}=s_c\widetilde X_{bnc}+\mu_c,
$$

with serialized offsets $\mu_c$ and positive scales $s_c$. Depending on the dataset, $s_c$ is a training standard deviation, a robust scale, or one for identity normalization.

The sparse observation set is

$$
\mathcal O_b
=\left\{\left(\mathbf r_{bm},y_{bm},c_{bm}\right)\right\}_{m=1}^{M_b},
$$

where $\mathbf r_{bm}\in\mathbb R^D$ is a normalized coordinate, $y_{bm}\in\mathbb R$ is one observed scalar, and $c_{bm}\in\{0,\ldots,C-1\}$ identifies its field. The requested query set is

$$
\mathcal Q_b=\left\{\mathbf q_{bq}\right\}_{q=1}^{Q_b}.
$$

Every reconstruction adapter implements the map

$$
f_\theta:\left(\mathcal O_b,\mathcal Q_b\right)
\longmapsto
\widehat{\mathbf X}_b\in\mathbb R^{Q_b\times C}.
$$

The common `ObservationBatch` pads observations and queries to tensors with shapes $B\times M\times D$ and $B\times Q\times D$ and supplies Boolean masks $m^{\mathrm{obs}}_{bm}$ and $m^{\mathrm{qry}}_{bq}$. It also carries original point indices when a sensor or query corresponds to a known grid entry. Point models consume tokens directly. Grid models rasterize only observed values and binary support:

$$
V_{bcn}=
\begin{cases}
y_{bm},&\text{if observation }m\text{ measures field }c\text{ at point }n,\\
0,&\text{otherwise},
\end{cases}
\qquad
M_{bcn}=\mathbb 1[(c,n)\text{ is observed}].
$$

The separate mask makes an unobserved zero distinguishable from a measured zero. Dense targets never enter this raster.

For direct supervised models, the shared masked data loss is

$$
\mathcal L_{\mathrm{MSE}}
=\frac{
\sum_{b,q,c}m^{\mathrm{qry}}_{bq}
\left(\widehat X_{bqc}-\widetilde X_{bqc}\right)^2
}{C\sum_{b,q}m^{\mathrm{qry}}_{bq}}.
$$

Kuramoto--Sivashinsky uses exactly the same interface after flattening its $T\times X\times C$ state into queries with coordinates $(t,x)$. It is joint space-time reconstruction, not autoregressive forecasting.

## 2. Shared coordinate and observation features

Several point models use fixed Fourier features. With linearly spaced frequencies $f_\ell\in[1,32]$, the coordinate embedding is

$$
\phi(\mathbf r)
=\left[
\sin(\pi f_\ell r_d),
\cos(\pi f_\ell r_d)
\right]_{d=1,\ldots,D;\ \ell=1,\ldots,L}.
$$

The coordinate MLP and MLP-RBF models also use a compact per-field observation summary. For field $c$,

$$
n_{bc}=\sum_m m^{\mathrm{obs}}_{bm}\mathbb 1[c_{bm}=c],
\qquad
\overline y_{bc}
=\frac{\sum_m m^{\mathrm{obs}}_{bm}\mathbb 1[c_{bm}=c]y_{bm}}
{\max(n_{bc},1)},
$$

and

$$
\mathbf h_b
=\left[
\overline y_{b1},\ldots,\overline y_{bC},
\mathbb 1[n_{b1}>0],\ldots,\mathbb 1[n_{bC}>0]
\right].
$$

This summary is derived only from observed entries and cannot expose an unobserved dense target.

## 3. Deterministic reconstruction models

### 3.1 Coordinate MLP

The coordinate MLP broadcasts $\mathbf h_b$ to every query and predicts

$$
\widehat{\mathbf X}_{bq}
=\operatorname{MLP}_\theta
\left([\phi(\mathbf q_{bq}),\mathbf h_b]\right).
$$

The implemented network has three GELU hidden layers followed by a linear $C$-channel head. Base training minimizes $\mathcal L_{\mathrm{MSE}}$.

Current drawbacks:

- $\mathbf h_b$ retains only each observed field's mean and presence flag; it discards sensor locations, value spread, count, and cross-sensor structure.
- The fixed sinusoidal embedding omits raw coordinates and can alias locations under its imposed periodic features.
- The model has no native mechanism for exact sensor interpolation, calibrated uncertainty, or grid-aware spatial coupling.

### 3.2 MLP-RBF

For every query and field, the model constructs Gaussian RBF weights

$$
w_{bqmc}
=m^{\mathrm{obs}}_{bm}\mathbb 1[c_{bm}=c]
\exp\left(
-\frac{\lVert\mathbf q_{bq}-\mathbf r_{bm}\rVert_2^2}{2\sigma^2}
\right),
$$

then local value and support features

$$
\ell^{\mathrm{value}}_{bqc}
=\frac{\sum_m w_{bqmc}y_{bm}}
{\max\left(\sum_m w_{bqmc},10^{-8}\right)},
\qquad
\ell^{\mathrm{support}}_{bqc}=\sum_m w_{bqmc}.
$$

The prediction is

$$
\widehat{\mathbf X}_{bq}
=\operatorname{MLP}_\theta
\left([
\phi(\mathbf q_{bq}),
\mathbf h_b,
\boldsymbol\ell^{\mathrm{value}}_{bq},
\boldsymbol\ell^{\mathrm{support}}_{bq}
]\right).
$$

Base training again uses $\mathcal L_{\mathrm{MSE}}$.

Current drawbacks:

- One fixed $\sigma$ is shared across fields, samples, and spatial regions; it cannot adapt to nonuniform sensor density or different correlation lengths.
- Computing the full distance tensor costs $\mathcal O(BQM)$ memory and time; unlike the PointCloudFFM backbone, this implementation is not chunked.
- Raw support magnitude varies with sensor count. If a field has no nearby effective support, its local value collapses toward zero and the network must infer the missing information from global summaries.

### 3.3 Sparse DeepONet

Each sensor token combines coordinate, scalar value, and one-hot field identity:

$$
\mathbf z_{bm}
=\left[
\mathbf r_{bm},y_{bm},\operatorname{onehot}(c_{bm})
\right].
$$

A token branch produces $CP$ features and masked mean-pools them:

$$
\mathbf B_b
=\operatorname{reshape}_{C\times P}
\left(
\frac{\sum_m m^{\mathrm{obs}}_{bm}
\operatorname{Branch}_\theta(\mathbf z_{bm})}
{\max\left(\sum_m m^{\mathrm{obs}}_{bm},1\right)}
\right).
$$

The trunk produces a field-specific basis at every query,

$$
\mathbf T_{bq}
=\operatorname{reshape}_{C\times P}
\left(\operatorname{Trunk}_\theta(\phi(\mathbf q_{bq}))\right),
$$

and the reconstruction is the branch--trunk contraction

$$
\widehat X_{bqc}
=\sum_{p=1}^{P}B_{bcp}T_{bqcp}+a_c.
$$

Current drawbacks:

- Mean pooling is permutation invariant but represents interactions among sensors only indirectly through a sum of independently encoded tokens.
- The fixed basis dimension $P$ imposes a low-rank bottleneck that may underrepresent sharp or multiscale fields.
- All output fields share the same pooled observation set, and the model does not enforce observations exactly.

### 3.4 MIMONet operator

The [released MIMONet class](https://zenodo.org/records/21986357) accepts a list of fully connected branches, merges their $P$-dimensional outputs, and contracts the result with a query-coordinate trunk. Its published lid-driven-cavity example uses **one** branch and three outputs. The local turbulent-combustion demo and this adapter instantiate that general design with **two** branches, one for temperature values and one for sensor locations, and five output fields. Thus the combustion input construction is a task adaptation, while the ReLU FCN blocks, branch fusion, trunk reshape, contraction, and learned field bias follow the released class. The paper is [Kobayashi et al., *Nature Communications* (2026)](https://doi.org/10.1038/s41467-026-77463-7).

For the maintained [`mimonet_5000ep.yaml`](cases/turbulent_combustion/configs/base/mimonet_5000ep.yaml) profile, $M=256$ valid temperature sensors have normalized values $y_{bm}$ and normalized two-dimensional coordinates $\mathbf r_{bm}$. Each branch slot includes a validity bit $v_{bm}$, so padding differs from a measured zero. Within the declared field, the current template orders sampled sensors by ascending canonical point index before flattening; each slot is the sensor's rank within the selected set, and the value and location branches use the same order. Historical configs without `model.sensor_order` retain their input order for checkpoint compatibility.

$$
\mathbf u_b=\operatorname{flatten}([v_{bm}y_{bm},v_{bm}]_{m=1}^{M}),
\qquad
\mathbf g_b=\operatorname{flatten}([v_{bm}\mathbf r_{bm},v_{bm}]_{m=1}^{M}),
$$

$$
\mathbf h_b=\operatorname{Branch}_{\rm value}(\mathbf u_b)
\odot\operatorname{Branch}_{\rm location}(\mathbf g_b),
\qquad
\widehat X_{bqc}=\sum_{p=1}^{P}h_{bp}
\operatorname{Trunk}(\mathbf q_{bq})_{pc}+a_c.
$$

Here $P=256$, $C=5$, and the trunk sees query coordinates only. The value branch has layer widths `[512,512,512,512,256]`; the location branch has `[768,512,512,512,256]`; the trunk has `[2,256,256,256,1280]`. Each FCN has three ReLU hidden layers and a linear output. The two-dimensional case omits the stored constant $z$ coordinate, giving 2,430,981 trainable parameters. No other measured field, operating condition, or dense target enters either branch. The same 256-dimensional shared branch vector decodes all five fields; its width is not forced to equal another model's parameter count.

The repo trains this deterministic model with masked normalized MSE, 4,096 random query points per update, batch size 128, AdamW at fixed learning rate $10^{-4}$ and weight decay $10^{-6}$, gradient clipping at 1, and a configured 5,000 epochs. It uses the case's chronological 8,000/1,000/1,000 train/validation/test frames and training-only mean/std normalization. The training preview plots one fixed validation snapshot every ten epochs. The local demo run used 192--384 T sensors during training (256 only for fixed diagnostics), sorted them by its stored point index, used the stored three-dimensional coordinates with constant $z$, a random 9,000/1,000 train/validation split, and Adam with cosine annealing. Its validation loss averages all 1,000 held-out snapshots. Those curves therefore measure different data and input protocols. Configs created before `sensor_order` retain input order for checkpoint compatibility; the earlier random-slot-order experiment was retired after diagnosis.

Current drawbacks:

- The fixed branch input capacity and positional FCNs require a consistent sensor-slot convention; changing `sensor_order` changes model semantics even though checkpoint tensor shapes are unchanged.
- A single $P$-dimensional vector carries every sensor and is shared across all output fields. The model has no exact sensor interpolation, uncertainty head, or spatially local query interaction.
- Masked MSE alone does not enforce conservation laws or physical constraints; post-training must supply those objectives separately.

### 3.5 Senseiver regressor

Sensor tokens are embedded as

$$
\mathbf s_{bm}
=g_\theta\left([
\phi(\mathbf r_{bm}),y_{bm},\operatorname{onehot}(c_{bm})
]\right).
$$

Starting from learned latent vectors $\mathbf L^{(0)}$, the encoder performs masked cross-attention from latents to sensors,

$$
\mathbf L^{(1)}
=\mathbf L^{(0)}
+\operatorname{MHA}
\left(\mathbf L^{(0)},\mathbf S,\mathbf S;m^{\mathrm{obs}}\right),
$$

followed by residual latent self-attention/feed-forward blocks. Query tokens $\mathbf u_{bq}=h_\theta(\phi(\mathbf q_{bq}))$ read from the final latent set:

$$
\mathbf d_{bq}
=\mathbf u_{bq}
+\operatorname{MHA}(\mathbf u_{bq},\mathbf L,\mathbf L),
\qquad
\widehat{\mathbf X}_{bq}=\operatorname{Head}_\theta(\mathbf d_{bq}).
$$

Current drawbacks:

- A fixed number of learned latents creates an information bottleneck as sensor count and field complexity grow.
- Output attention costs $\mathcal O(BQL)$ for $L$ latents, and the current Senseiver implementation does not chunk large query sets.
- The compact architecture has no explicit local interpolation branch or exact sensor constraint.

### 3.6 GeoFNO regressor

GeoFNO receives the regular-grid tensor

$$
\mathbf Z^{(0)}=[\mathbf V,\mathbf M]
\in\mathbb R^{B\times 2C\times N_1\times\cdots\times N_d}.
$$

The maintained `neuraloperator` FNO applies layers whose essential spectral operation is

$$
\mathbf Z^{(\ell+1)}
=\sigma\left(
\mathcal F^{-1}
\left(
\mathbf R_\ell(\mathbf k)\odot
\mathcal F(\mathbf Z^{(\ell)})(\mathbf k)
\right)
+\mathbf W_\ell\mathbf Z^{(\ell)}
\right),
$$

where only the configured low-frequency modes $\mathbf k$ are learned. The $C$ output grids are flattened to $B\times Q\times C$ and trained with $\mathcal L_{\mathrm{MSE}}$.

Current drawbacks:

- The adapter supports only one- or two-dimensional logical grids and requires a complete, consistently ordered grid output.
- Sparse observations are inserted without interpolation; very sparse rasters can be difficult for the operator to propagate.
- The forward path follows logical grid order and does not use arbitrary query coordinates. Spectral truncation can smooth discontinuities, and FFT-based layers impose a strong regular-grid/periodicity bias.
- It depends on the optional `neuraloperator` package.

### 3.7 Voronoi-CNN

For each observed field $c$, let $I_c$ be the valid sensors for that field.
At each native grid coordinate $q$, set the input value $V_c(q)$ to the reading
of the nearest sensor in $I_c$ under Euclidean distance in the case's normalized
model coordinates. The companion mask $M_c(q)$ marks only the measured sites.
For an unobserved field, both input channels are zero. Thus
$f_\theta([\mathbf V,\mathbf M])$ predicts every field jointly from the same sparse evidence.

The defaults follow the seven-layer CNN from the cylinder-wake example. The
adapter returns the complete grid in dataset order, uses masked field MSE for
training, and leaves observed sites as part of the CNN's prediction. One forward
pass yields a single deterministic reconstruction. The shared configuration
derives the grid shape and field count from the case.
[Fukami et al.](https://doi.org/10.1038/s42256-021-00402-2) · [New-case configuration](docs/configuration.md#voronoi-cnn-on-a-new-case).

The optional RecFNO-inspired embedding replaces $[\mathbf V,\mathbf M]$ with
a learned feature map. Stack the sparse observation tuples in field and native
point order, zero-pad to the configured capacity, and apply a GELU MLP. Reshape
its output to a coarse scalar grid, lift to $2C$ channels, and resize to the
native grid before the same CNN. Each tuple carries its coordinates and field
identity so moving sensor locations remain observable. The shared decoder and
sensor manifests make the two input embeddings directly comparable in this
project. [RecFNO comparison and configuration](docs/models.md#optional-mlp-embedding).

## 4. Generative and flow reconstruction models

### 4.1 Conditional DiffusionPDE model

The new-source [DiffusionPDE fragment](configs/models/diffusion_pde.yaml) selects conditional EDM. For normalized target $x_0$, noise $\epsilon\sim N(0,I)$ and noise scale $\sigma$, let $x_\sigma=x_0+\sigma\epsilon$. The preconditioned denoiser is

$$
D_\theta(x_\sigma,\sigma;y)=c_{\rm skip}x_\sigma+c_{\rm out}F_\theta(c_{\rm in}x_\sigma,c_{\rm noise};y),
$$

with $c_{\rm skip}=\sigma_{\rm data}^2/(\sigma^2+\sigma_{\rm data}^2)$, $c_{\rm out}=\sigma\sigma_{\rm data}/\sqrt{\sigma^2+\sigma_{\rm data}^2}$, $c_{\rm in}=1/\sqrt{\sigma^2+\sigma_{\rm data}^2}$ and $c_{\rm noise}=\log(\sigma)/4$. Base training uses weighted denoising error with weight $(\sigma^2+\sigma_{\rm data}^2)/(\sigma\sigma_{\rm data})^2$. Sparse value/mask conditioning, the configured noise distribution and the explicit high-noise training mixture are part of the source task.

Reconstruction integrates the EDM probability-flow direction $(x-D_\theta(x,\sigma;y))/\sigma$ over the configured noise schedule with Heun correction and a final Euler step. The differentiable post-training hook preserves that native law, optionally checkpointing denoiser calls. A 32-step schedule is not equivalent to a four-step flow solver. The full native grid is generated before selected score points are gathered, so score-query reduction alone does not remove the U-Net graph.

The conditional U-Net uses residual blocks, multiresolution skip connections, noise embeddings and configured attention levels. Normalization, EMA materialization, solver, precision and observation enforcement belong to the saved source identity. See [implementation](src/phycoflow_reconstruction/models/generative/diffusion_pde.py) and [EDM](https://arxiv.org/abs/2206.00364).

Legacy DDPM noise-prediction and differentiable DDIM checkpoints remain a separate formulation, including the optional compact `plain_cnn` backbone. Their weights cannot be relabeled EDM. Capacity, native-sampler parity and actual-source action/recovery must be checked before a substantive post-training application. An available generic adapter alone is not evidence that this longer sampler is affordable or that its post-training improves coherence.

### 4.2 Two-stage latent flow matching

Stage 1 trains a convolutional autoencoder. With encoder $E_\psi$ and decoder $D_\varphi$,

$$
\mathbf z_1=E_\psi(\mathbf X),
\qquad
\widehat{\mathbf X}=D_\varphi(\mathbf z_1),
\qquad
\mathcal L_{\mathrm{AE}}
=\lVert\widehat{\mathbf X}-\mathbf X\rVert_2^2.
$$

Stage 2 strictly loads and freezes the Stage-1 autoencoder. A condition encoder maps $[\mathbf V,\mathbf M]$ to a latent-resolution tensor $\mathbf c$. With $\mathbf z_0\sim\mathcal N(0,\mathbf I)$ and $t\sim\mathcal U(0,1)$, the rectified bridge is

$$
\mathbf z_t=(1-t)\mathbf z_0+t\mathbf z_1,
\qquad
\mathbf v^\star=\mathbf z_1-\mathbf z_0,
$$

and the velocity objective is

$$
\mathcal L_{\mathrm{latent\ flow}}
=\mathbb E
\left[
\lVert
v_\theta(\mathbf z_t,\mathbf c,t)
-(\mathbf z_1-\mathbf z_0)
\rVert_2^2
\right].
$$

Sampling uses explicit Euler integration,

$$
\mathbf z^{(j+1)}
=\mathbf z^{(j)}+\Delta t\,
v_\theta(\mathbf z^{(j)},\mathbf c,t_j),
\qquad
\Delta t=\frac{1}{S},
$$

then decodes and exactly inserts observed values on the grid.

Current drawbacks:

- Stage 1 instantiates condition and velocity modules even though its loss trains only the autoencoder; those unused parameters remain in the model and optimizer state.
- Stage 2 freezes the autoencoder completely, so reconstruction bias in the latent representation cannot adapt to sparse conditioning.
- Stage-2 reporting computes the autoencoder MSE only as a detached diagnostic; it does not contribute to the optimized flow loss.
- The native sampler is first-order Euler on a two-dimensional grid. Downsample and transposed-convolution cropping can be restrictive for odd grid sizes.

### 4.3 PointCloudFFM

PointCloudFFM learns a rectified-flow velocity directly at query points. Its source can be IID Gaussian noise or a smooth random-Fourier-function prior. For the latter,

$$
\Phi_f(\mathbf q)
=\sqrt{\frac{2}{F}}
\cos(\boldsymbol\omega_f^\top\mathbf q+\beta_f),
\qquad
X_{0,bqc}=\sum_{f=1}^{F}\Phi_f(\mathbf q_{bq})W_{bfc},
$$

with $W_{bfc}\sim\mathcal N(0,1)$. Given target $\mathbf X_1$, training uses

$$
\mathbf X_t=(1-t)\mathbf X_0+t\mathbf X_1,
\qquad
\mathbf v^\star=\mathbf X_1-\mathbf X_0,
$$

and

$$
\mathcal L_{\mathrm{RF}}
=\frac{
\sum_{b,q,c}m^{\mathrm{qry}}_{bq}
\left(
v_\theta(\mathbf X_t,t,\mathcal O,\mathcal Q)_{bqc}
-(X_{1,bqc}-X_{0,bqc})
\right)^2
}{C\sum_{b,q}m^{\mathrm{qry}}_{bq}}.
$$

The native reconstruction solves

$$
\frac{d\mathbf X_t}{dt}
=v_\theta(\mathbf X_t,t,\mathcal O,\mathcal Q),
\qquad
\mathbf X_{t=0}\sim p_0,
$$

with Euler steps. The common post-training rollout can instead select Euler or Heun while retaining gradients.

#### GL-RBF/CQ point backbone

Sensors are embedded from coordinate, value, and learned field identity. A learned latent array cross-attends to sensors, passes through self-attention, and receives sensor reinjection after each latent block. Queries read the global latents. In parallel, the $K$ nearest valid sensors receive learned-width Gaussian weights

$$
w_{bqk}
=\exp\left(-\frac{d_{bqk}^2}{2\sigma_\theta^2}\right),
$$

and their enriched tokens are aggregated as

$$
\mathbf l_{bq}
=\frac{\sum_{k=1}^{K}w_{bqk}\mathbf s'_{bqk}}
{\max\left(\sum_{k=1}^{K}w_{bqk},10^{-8}\right)}.
$$

The `gl_rbf_enh` head fuses current-state/time features, query-to-latent readout, local RBF features, and the global latent mean. Distance and query-attention work are chunked to avoid allocating one global $Q\times M$ matrix. The public alias is in [`gl_rbf_enh_core.py`](src/phycoflow_reconstruction/models/flows/pointcloud/core/gl_rbf_enh_core.py) and the checkpoint-compatible implementation is in `portable_core.py`.

The registered `gl_rbf_cq` model retains that condition encoder and local GL-RBF residual, then adds a conditional-query (CQ) readout. Public aliases are in [`gl_rbf_cq_core.py`](src/phycoflow_reconstruction/models/flows/pointcloud/core/gl_rbf_cq_core.py); the implementation remains in `portable_core.py` so parameter names are not changed.

With the canonical additive fusion, each query first combines the encoded current point state, global condition, local GL-RBF condition, and query-specific latent readout:

$$
\mathbf h_{bq}
=\mathbf h^{\mathrm{point}}_{bq}
+s_g\mathbf h^{\mathrm{global}}_b
+s_lP_l\mathbf h^{\mathrm{local}}_{bq}
+s_r\mathbf h^{\mathrm{readout}}_{bq}.
$$

The query-specific term is a low-rank multihead query-to-latent readout and the local term carries the GL-RBF neighborhood feature. Normalized per-field RBF measurement and support features are concatenated to $\mathbf h_{bq}$ before the CQ head. Sinusoidal time features modulate the point representation through FiLM. The scales $s_g,s_l,s_r$ are initialized by `cq_global_scale_init`, `cq_local_scale_init`, and `cq_readout_scale_init`; they are learned model parameters and are serialized in checkpoints. With `topk_rbf_glres`, the final velocity is the CQ residual plus a separately scaled coarse prediction.

The adapter in [`gl_rbf_cq_adapter.py`](src/phycoflow_reconstruction/models/flows/pointcloud/adapters/gl_rbf_cq_adapter.py) connects this tensor model to repository contracts. It also owns query microbatching, cached condition context, cached/streamed reconstruction, portable observation consistency, and EMA lifecycle. Thus the CQ mechanism is part of the ML velocity model, whereas coherence remains an external post-training loss computed from its reconstructed endpoint.

#### FNO flow backbone

For a complete grid, the alternative velocity model applies an FNO to

$$
[\mathbf X_t,\mathbf V,\mathbf M,t]
\in\mathbb R^{B\times(3C+1)\times N_1\times\cdots\times N_d}
$$

and returns a grid velocity.

Current drawbacks:

- Rectified-flow accuracy depends on the chosen prior, number of integration steps, and the straight-line bridge assumption.
- The GL-RBF path still performs $\mathcal O(BQM)$ distance arithmetic even though chunking bounds peak memory; top-$K$ selection is piecewise smooth.
- Nearest sensors are selected across all fields. Field identity is learned in each token, but the neighbor search itself is not field-aware.
- Exact clamping in the native sampler uses index lookups and Python loops and is available only when sensor/query point IDs coincide.
- The FNO backbone requires complete regular-grid queries and inherits spectral truncation and optional-dependency constraints.

## 5. Physics-informed coordinate model

`PINNRegressor` is the coordinate MLP with an active case-owned physics provider. It is constructed only by the direct-physics route. Its objective is

$$
\mathcal L_{\mathrm{direct}}
=\mathcal L_{\mathrm{MSE}}
+\lambda_{\mathrm{model\ physics}}
\mathcal L_{\mathrm{physics}}.
$$

This is a physics-regularized supervised regressor: the current implementation does not sample independent, target-free collocation points and should not be interpreted as a classical continuous PINN solely constrained by initial and boundary data.

### Brusselator residual

Brusselator is the case with an active differentiable physics provider. In physical units, its reaction terms are

$$
R_u=a-(b+1)u+u^2v,
\qquad
R_v=bu-u^2v.
$$

Using a periodic spectral Laplacian and paired finite-difference temporal derivatives supplied by the dataset, the residuals are

$$
r_u=u_t-D_u\nabla^2u-R_u,
\qquad
r_v=v_t-D_v\nabla^2v-R_v.
$$

With detached RMS scales

$$
s_u=\max\left(\sqrt{\mathbb E[u_t^2]},10^{-6}\right),
\qquad
s_v=\max\left(\sqrt{\mathbb E[v_t^2]},10^{-6}\right),
$$

the provider returns

$$
\mathcal L_{\mathrm{physics}}
=w_u\mathbb E\left[\left(\frac{r_u}{s_u}\right)^2\right]
+w_v\mathbb E\left[\left(\frac{r_v}{s_v}\right)^2\right]
+w_+\mathbb E\left[\operatorname{ReLU}(-[u,v])^2\right].
$$

Current drawbacks:

- The residual requires a complete $192\times192$ grid in fixed $u,v$ order.
- $u_t$ and $v_t$ come from adjacent stored frames, not differentiation of a continuous time-coordinate network. Their truncation/noise error becomes part of the training signal.
- Residual normalization depends on target-derived temporal-derivative context.
- Only Brusselator currently exposes a trainable physics provider. Other cases expose evaluation diagnostics but not equation-loss training.

## 6. Base-training objectives

The base trainer calls each adapter's native `training_loss`:

$$
\mathcal L_{\mathrm{base}}=
\begin{cases}
\mathcal L_{\mathrm{MSE}},
&\text{coordinate MLP, MLP-RBF, DeepONet, Senseiver, GeoFNO, Voronoi-CNN},\\
\mathcal L_{\mathrm{diff}},
&\text{DiffusionPDE},\\
\mathcal L_{\mathrm{AE}},
&\text{latent flow Stage 1},\\
\mathcal L_{\mathrm{latent\ flow}},
&\text{latent flow Stage 2},\\
\mathcal L_{\mathrm{RF}},
&\text{PointCloudFFM}.
\end{cases}
$$

On a legacy native-retention route, “data loss” means the source adapter's native loss; for flow/diffusion this differs from endpoint MSE. On the current constrained route, recorded `data_loss` is a sampled endpoint member-MSE diagnostic, and the native objective is not replayed. Each optimizer step uses AdamW, optional gradient clipping, deterministic sample indexing, and a step-dependent sensor seed. Checkpoints serialize model, optimizer, normalization, data specification, resolved-config hash, and random state required for supported resume paths.

## 7. Data-driven coherence model

### 7.1 Unified objective

The selected family map is `global_distribution`→State, `multiscale_spectrum`→Scale and `topology`→Shape. Finite representations and positive frozen coefficients define their scientific meaning. For a distance $d$ between represented outputs and $J\ge2$ independent draws of the same condition,

$$
A=J^{-1}\sum_jd(X_j,Y),\qquad
R=[J(J-1)]^{-1}\sum_{j<k}d(X_j,X_k),\qquad S=A-R.
$$

For genuine deterministic J1, $R=0$ and $S=d(X,Y)$. A single stochastic draw estimates only attraction; it is not an unbiased fair ensemble score. Finite-observer propriety needs the distance/embedding and conditional-independence assumptions in the [theory](UpdatePlans/Coherence_Manuscript_Foundation/01_Theory/LPC_THEORY.md); a ConFIG trajectory is not minimization of a scalar proper score for the complete field law.

Let $r_c$ be each field's physical-measure member MSE in model units and $r_c^0$ its frozen matching SOURCE TRAIN risk. The current profile uses

$$
g_c=\frac{r_c-1.03r_c^0}{\max(r_c^0,\varepsilon_R)},\qquad
v=\frac{\operatorname{ConFIG}(\nabla_\theta L_{\rm State},\nabla_\theta L_{\rm Scale},\nabla_\theta L_{\rm Shape})}{C_0}
+\sum_c\lambda_c\nabla_\theta g_c.
$$

Here $C_0>0$ is calibrated on the matching SOURCE/TRAIN law. Internal metric/scalar coefficients follow the declared calibration protocol: the generic profile probes reporting epochs 1, 3, 6, 8 and 10 before freezing; the R11/R12 recipes reuse their saved prefit coefficients. Comparisons use a separately fixed observer and must not refit it for each candidate. The optimizer receives $v$ before clipping and AdamW. The original backbone training loss is absent. Supervision remains in paired references and field-risk feedback. The family sum is a diagnostic, not a scalar ConFIG objective.

Within-family weights change what is optimized and still matter: ConFIG balances normalized direction geometry, not semantic units or each constituent's influence. State weights are inside its common root; Scale complete anchors and Shape finite/essential normalization retain their definitions. Fitting must not split attraction and separation into independent preferences.

Legacy native-loss-plus-coherence scalarization and two-task ConFIG remain selectable historical routes. They answer different optimization questions and must not be presented as the current field-constrained method. The same endpoints are reused by all enabled families; observation consistency belongs to the endpoint law and PDE residuals are a separate case-physics route.

### 7.2 State: occupation geometry and scoring

For field vector $X_n$ at spatial site $n$, declared nonnegative physical masses $m_n$ define the occupation law $\mu_X=\sum_n q_n\delta_{X_n}$, where $q_n=m_n/\sum_r m_r$. It describes which multi-field values occupy the domain; it discards their spatial location. `marginal_mixed_weighted_v3` combines all field marginal $W_2^2$ distances and the mean projected $W_2^2$ over a fixed mixed direction bank. Marginal channel weights and mixed direction weights are positive and normalized within their blocks. Unlike a top-tail score, this observer uses the same directions for every pair.

Weighted one-dimensional transport integrates the squared difference of inverse CDFs over their merged breakpoints. This remains exact for unequal endpoint masses and point counts. [`base.py`](src/phycoflow_reconstruction/coherence/base.py) implements the distance; [`state_compute.py`](src/phycoflow_reconstruction/coherence/state_compute.py) sorts each endpoint once and reuses a common finite Hilbert embedding. Cache reuse requires matching values, masses, field order, transforms, directions and support identity. It does not replace weighted transport with unweighted ranks.

Let $D_s^2$ and $D_m^2$ be the marginal and mixed occupation distances. The conditional observer uses the **unsquared common norm**

$$
d_\Phi(X,Y)=\sqrt{c_s\lambda_s D_s^2(X,Y)+c_m\lambda_m D_m^2(X,Y)}.
$$

For independent generated members $X_1,\ldots,X_J$ and paired reference $Y$,

$$
S_d(X_{1:J},Y)=\frac1J\sum_jd(X_j,Y)-\frac{1}{J(J-1)}\sum_{j<k}d(X_j,X_k).
$$

`conditional_quantile_fair_v1` is the fixed-bank conditional definition; the scalable score uses its separately bound selected direction bank. The attraction and member separation use exactly the same measure, transform, directions and positive coefficients. For this fixed metric and the fair coefficients above, finite-sample scores are nonnegative in exact arithmetic by the triangle inequality; tiny floating cancellation is a separate numerical issue. Coincident endpoints use a zero norm subgradient. Paired squared occupation distance and paired norm are separately identified deterministic interpretations; copying a deterministic prediction twice does not create independent draws. With one field the mixed channel is absent and the marginal remains active.

The scalable bank starts from seeded unit directions. It removes sign-equivalent duplicates, selects four farthest-first angular directions, then four high-discrepancy directions with a diversity penalty. Hardness is mean projected weighted $W_2^2$ measured on matched TRAIN/SOURCE outputs. The frozen artifact records directions, selected IDs, field order, seed and identities. Every field marginal remains present. The finite observer identifies its represented law; it does not determine the full multi-field physical law.

#### Legacy distribution components

Let generated and reference empirical states be

$$
\mathbf X,\mathbf Y\in\mathbb R^{N\times C}.
$$

They must have equal point counts, finite values, and an explicitly resolved field subset.

#### Marginal Wasserstein term

For each field $c$, sorting produces the exact equal-mass empirical one-dimensional quadratic Wasserstein distance

$$
W_{2,c}^2(\mathbf X,\mathbf Y)
=\frac{1}{N}\sum_{i=1}^{N}
\left(X_{(i)c}-Y_{(i)c}\right)^2.
$$

`self.marginal_w2` is the configured weighted mean over fields.

#### Pairwise sliced Wasserstein term

For field pair $(i,j)$ and fixed unit direction $\boldsymbol\theta_r\in\mathbb S^1$,

$$
p^{X}_{nr}=\boldsymbol\theta_r^\top[X_{ni},X_{nj}],
\qquad
p^{Y}_{nr}=\boldsymbol\theta_r^\top[Y_{ni},Y_{nj}],
$$

and

$$
\operatorname{SW}_2^2
=\frac{1}{R}\sum_{r=1}^{R}
\frac{1}{N}\sum_{n=1}^{N}
\left(p^X_{(n)r}-p^Y_{(n)r}\right)^2.
$$

`mutual.pairwise_swd` averages this value over configured pairs.

#### Joint top-tail sliced Wasserstein term

For the selected $C'$-field vector, fixed seeded Sobol-normal directions $\boldsymbol\theta_r\in\mathbb S^{C'-1}$ produce per-direction distances $d_r$. If $\mathcal T_\rho$ contains the largest fraction $\rho$ of those distances, then

$$
\mathcal L_{\mathrm{joint\ top}K}
=\frac{1}{|\mathcal T_\rho|}\sum_{r\in\mathcal T_\rho}d_r.
$$

Optional axis directions ensure individual channels are represented.

Current drawbacks:

- Marginal matching discards all cross-field and spatial dependence.
- Pairwise slicing cannot represent interactions that appear only jointly among three or more fields.
- Joint projections approximate multivariate transport; sorting and top-tail selection are only piecewise differentiable.
- Every term ignores where values occur, so spatially permuted fields can have perfect distribution coherence.
- Equal empirical point counts are required; the current estimator does not solve unequal-weight or unequal-cardinality optimal transport.

### 7.3 Scale: signed fields and complete anchors

[`multiscale_spectrum/`](src/phycoflow_reconstruction/coherence/families/multiscale_spectrum/README.md) fits a mass-orthonormal spatial basis and fixed smooth bands. Each connected piece has its mass-weighted mean removed before spectral analysis. For coefficient vector $a_{kc}$, band filter $g_b(k)$, frozen positive TRAIN scale $s_{bc}$ and total mass $M$, the signed band representation is $g_b(k)a_{kc}/(s_{bc}\sqrt M)$. Signed axis and $(e_f\pm e_g)/\sqrt2$ pair projections retain signs and represented spatial arrangement.

The joint vector in `signed_spectral_mean_augmented_v4` contains **all signed band coefficients and all connected-piece means**. Its distance is

$$
d_{\rm joint}^2(X,Y)=\frac1M\sum_{k,c,b}g_b(k)^2\frac{(a_{kc}(X)-a_{kc}(Y))^2}{s_{bc}^2}
+\lambda_\mu\sum_{p,c}\pi_p\frac{(\mu_{pc}(X)-\mu_{pc}(Y))^2}{s_{\mu,pc}^2},
$$

where $\pi_p=M_p/M$. Frozen mean scales use TRAIN variance and explicit positive field-unit floors. A positive complete joint weight preserves dependence between represented fluctuations and piece means. Coefficient-space evaluation is algebraically identical to synthesizing these band fields; differences are formed before norms to preserve exact coincident values and gradients.

The conditional score applies $S_d$ above to signed projections and the full joint vector. The additional complete log-power-self energy score and signed normalized band relation $\rho_{bfg}=G_{bfg}/\sqrt{(P_{bf}+\delta_{bf})(P_{bg}+\delta_{bg})}$ provide complementary views. Improving self-power or rho cannot substitute for preserving signed/joint scores. Deterministic `paired_signed_spectral_mean_v1` uses one point distance with the same signed and joint representation; the sampled deterministic extension also retains the self/rho views.

The scalable query implementation samples only additive signed and rho terms. The full joint norm, connected-piece means and full log-power vector are evaluated intact. With $C$ fields, the signed axis mean has weight $1/C$ and the signed pair mean $1-1/C$. An implicit $C(C-1)/2$ pair population provides sampling support for every pair without storing a quadratic bank. For $K$ draws, population $P$, proposal probability $p_i>0$ and multiplicity $n_i$, the population-mean coefficient is $n_i/(KPp_i)$. This corrects additive values and gradients before nonlinear gradient aggregation; it does not make the entire training trajectory unbiased.

Physical finite-element mass, a graph fallback, retained modes, wavelength/band conventions and disconnected-piece handling are explicit in the family artifact. A graph-scale index is not automatically a physical wavelength. Complete anchors and reconstruction retain their dependence on field count and spatial resolution.

#### Legacy graph cross-spectrum

All states must share identical coordinates and node ordering. A Gaussian $k$-nearest-neighbor graph uses

$$
W_{ij}
=\exp\left(-\frac{\lVert\mathbf r_i-\mathbf r_j\rVert_2^2}{2\sigma_g^2}\right)
$$

on selected neighbor edges, followed by symmetrization. With degree matrix $D_{ii}=\sum_jW_{ij}$, the normalized graph Laplacian is

$$
\mathbf L
=\mathbf I-\mathbf D^{-1/2}\mathbf W\mathbf D^{-1/2}.
$$

Its low-frequency eigenvectors $\mathbf U\in\mathbb R^{N\times K}$ define graph Fourier coefficients

$$
A_{bkc}=\sum_{n=1}^{N}U_{nk}X_{bnc}.
$$

For an ensemble of $B$ states,

$$
P_i(k)=\frac{1}{B}\sum_b|A_{bki}|^2,
\qquad
P_{ij}(k)=\frac{1}{B}\sum_bA_{bki}A_{bkj}^{\ast}.
$$

The explicit per-field auto-spectrum is the first quantity above:

$$
S_i(k)=P_i(k)=\frac{1}{B}\sum_b|A_{bki}|^2.
$$

For generated and reference ensembles $X$ and $Y$, `self_spectrum` compares this power mode by mode for every selected field, rather than requiring a configured field pair:

$$
\mathcal L_{\mathrm{self\ spectrum}}
=\frac{1}{|\mathcal C|K}
\sum_{i\in\mathcal C}\sum_{k=1}^{K}
\left(S_i^{X}(k)-S_i^{Y}(k)\right)^2.
$$

This term is independently controlled by `cross_spectrum.components.self_spectrum` and is opt-in because its current raw-power calculation can be unstable. Omitting the component or its `enabled` key defaults to disabled; it runs only when `enabled: true` is explicit. Its weight defaults to 1.0 after it is enabled, and disabling it does not disable either distinct-field component. A self-spectrum-only family may select one field and use no field pairs.

The auto-spectrum estimate needs only $B\ge1$ state. The family still requires the largest minimum batch among its enabled components: $B\ge2$ when same-frequency is enabled and $B\ge3$ when cross-frequency is enabled.

The same-frequency magnitude-squared coherence is

$$
\gamma_{ij}^2(k)
=\frac{|P_{ij}(k)|^2}{P_i(k)P_j(k)+\varepsilon}.
$$

`same_frequency.magnitude_squared` compares generated and reference curves for configured pairs of distinct fields. It is therefore complementary to `self_spectrum`: the latter matches each field's absolute modewise power, while the former matches normalized within-mode coupling between two fields and can agree even when their individual power levels differ.

For graph-frequency band $\mathcal B_m$, per-state energy is

$$
E_{bmc}=\sum_{k\in\mathcal B_m}|A_{bkc}|^2.
$$

After centering across samples, cross-band coupling is

$$
Q_{mnij}
=\frac{
|\operatorname{Cov}(E_{mi},E_{nj})|^2
}{
\operatorname{Var}(E_{mi})\operatorname{Var}(E_{nj})+\varepsilon
}.
$$

`cross_frequency.band_energy_coupling` compares cells with $m\ne n$ for configured pairs of distinct fields, so it measures cross-field coupling between different graph-frequency bands rather than the same-mode auto-power or same-mode cross-field coherence. The optional `band_energy.log_power` also compares

$$
\log\left(\mathbb E_b[E_{bmc}]+\varepsilon\right),
$$

because normalized coherence alone discards absolute spectral power. It is a coarse per-band summary; `self_spectrum` retains modewise resolution but is opt-in while its raw-power calculation remains unstable.

Current drawbacks:

- The graph, point order, and eigenbasis are geometry-specific; a changed coordinate set invalidates the artifact.
- Auto-spectrum matching is an absolute-power term in the configured units, so its raw scale can differ substantially across fields; use the component weight and, where appropriate, family calibration deliberately.
- Magnitude-squared coherence loses cross-spectrum phase and sign.
- Only retained eigenmodes are measured. Results depend on graph neighbor count, kernel scale, zero-mode policy, and band boundaries.
- Degenerate or nearly degenerate Laplacian eigenvalues can make individual eigenvectors basis-dependent even when their invariant subspace is stable.
- These are ensemble estimators: same-frequency mode requires $B\ge2$ and cross-frequency mode requires $B\ge3$, while small batches yield noisy covariance estimates.
- Graph construction/eigendecomposition is preprocessing overhead, and the stored basis scales with $NK$.

### 7.4 Shape: fixed-transform persistence

The current fixed-transform conditional definition is `conditional_fixed_transform_fair_v1`, with a genuine J1 reduction using the same frozen distance. The older paired definition `finite_primary_v1` remains a distinct historical observer. The scalable pooled observer has a separate version because its normalization pools TRAIN discrepancies across fields/pairs. All retain explicit unary positive/negative signs, four mutual sign combinations, three fixed positive pair lines, H0/H1 finite birth–death pairs, and essential births. Their implementation and category conventions are described in [the Shape reference](src/phycoflow_reconstruction/coherence/families/topology/README.md).

For the conditional fixed-transform and pooled observers, first apply a frozen TRAIN field/descriptor transform. The paired `finite_primary_v1` observer instead uses per-snapshot paired-reference mean/std with TRAIN-frozen loss scales. A signed pair $(\sigma_f z_f,\sigma_g z_g)$ and positive line $(a,b)$ give the scalar filtration $h=\max_i(\sigma_i z_i-b_i)/a_i$. The same transform, line, domain and positive scales apply to member/reference and member/member distances. Finite diagrams use fixed-angle sliced Wasserstein with diagonal augmentation and valid-raster-vertex-count normalization; essential births are retained separately with their declared count convention. The pooled observer divides finite and essential discrepancies by positive category-specific TRAIN scales, averages H0/H1, and combines finite/essential categories with weights 0.9/0.1. For J2, conditional scoring is $(d(X_1,Y)+d(X_2,Y)-d(X_1,X_2))/2$; arbitrary J uses the coefficients in Section 7.1. Genuine J1 uses $d(X,Y)$ with the same frozen transform.

The pooled categories distinguish unary/mutual, sign, line, homology dimension and finite/essential status. They are fitted from a fixed bounded uniform TRAIN/SOURCE query sample and then frozen. Scale and Shape share outer field/pair IDs and proposal probabilities. Shape additionally samples its signs/lines with the declared reference probabilities and builds only those filtrations. Full-query scoring is a useful reference on small systems; all-pair support does not imply every pair is visited in a finite run.

Raster dimensions, physical cell-overlap or fixed interpolation, smoothing, valid mask and periodicity are part of the definition. A sparse/reduced raster measures that raster's topology. A fixed mask has fixed essential-class counts; unsupported mask/boundary combinations fail explicitly. TRAIN transforms and positive floors never depend on the current prediction or held-out data. Exact pairing/cache reuse requires the same raster values, mask, boundary, homology and filtration definition.

#### Legacy topology strategies

The persistence method explicitly selects `strategy: cubical_persistence` and `persistence.distance: sliced_wasserstein`. It compares full finite H0/H1 persistence diagrams and essential births rather than sampled Betti-curve values. [`topology/family.py`](src/phycoflow_reconstruction/coherence/families/topology/family.py) maps values onto a fixed two-dimensional raster; [`persistence_objective.py`](src/phycoflow_reconstruction/coherence/families/topology/persistence_objective.py) constructs the self and mutual filtrations; and [`persistence.py`](src/phycoflow_reconstruction/coherence/families/topology/persistence.py) obtains pairings and diagram distances.

For a fixed shared query set, rasterization is a linear map of field values,

$$
\mathcal R:\mathbb R^{B\times N\times C}
\longrightarrow\mathbb R^{B\times C\times H\times W}.
$$

The coordinate map uses a compatible full Cartesian grid's count/block averages (not physical-area quadrature on nonuniform grids) when `antialias_downsample` applies; otherwise it uses fixed inverse-distance neighbor weights. Periodic configurations include wrapped coordinate copies. The turbulent-combustion A+B+C profile selects 4096 shared points and a nonperiodic $32\times128$ raster with four interpolation neighbors; its `antialias_downsample: true` flag does not turn those sparse queries into native-grid topology.

For each selected scalar field, the reference raster determines a detached per-sample mean $\mu^Y_c$ and scale $s^Y_c=\max(\operatorname{std}(\mathcal R(Y)_c),\epsilon)$. Generated and reference values use the **same** standardization:

$$
z^X_c(p)=\frac{\mathcal R(X)_c(p)-\mu^Y_c}{s^Y_c},
\qquad
z^Y_c(p)=\frac{\mathcal R(Y)_c(p)-\mu^Y_c}{s^Y_c}.
$$

A sublevel filtration uses $f_c=z_c$; a superlevel filtration uses $f_c=-z_c$ as a lower-star filtration. For threshold $t$, its cubical subcomplex is $K_t(f)=\{\text{cells admitted by }f\le t\}$. GUDHI computes the exact cubical pairing for each configured homology dimension $d\in\{0,1\}$, retaining every positive-persistence finite birth--death pair $D_d(f)$ and essential birth $E_d(f)$. There is no top-$k$ bar truncation or training-time threshold sampling.

For a mutual group of fields, each fixed Sobol line has positive direction $a_i$ and offset $b_i$. The restriction of the joint sublevel filtration is the scalar field

$$
h_{a,b}(p)
=\max_i\frac{f_i(p)-b_i}{a_i},
\qquad a_i>0.
$$

The same lines and reference-derived standardization are used for generated and reference rasters. In the formal A+B+C profile, one CO--T group uses three such lines for each filtration direction. Each line distance is multiplied by $\min_i a_i$ before aggregation. These finite line restrictions summarize a two-parameter filtration; they do not determine the full multiparameter persistence module.

For generated and reference diagrams $D^X_d,D^Y_d$, let $\Delta(D)$ project each finite pair to the diagonal, and let $\pi_{\theta}$ project a point in birth--death space onto angle $\theta$. With $R$ fixed angles $\theta_r=(r-\tfrac12)\pi/R$, the implemented distance is

$$
\begin{aligned}
\delta_d(X,Y)
={}&\frac{1}{HW R}\sum_{r=1}^{R}
\left\|\operatorname{sort}\pi_{\theta_r}
\bigl(D^X_d\cup\Delta(D^Y_d)\bigr)
-\operatorname{sort}\pi_{\theta_r}
\bigl(D^Y_d\cup\Delta(D^X_d)\bigr)\right\|_1 \\
&+\eta\left\|\operatorname{sort}E^X_d-\operatorname{sort}E^Y_d\right\|_1.
\end{aligned}
$$

The first term is a fixed-angle sliced Wasserstein-1 approximation with cross-diagonal augmentation, not an exact diagram assignment; $HW$ normalizes its finite-bar sum. Essential births cannot match the diagonal and have separate weight $\eta$. The formal profile uses $R=32$ and $\eta=0.1$. The code averages $\delta_d$ over H0/H1 and then over selected self fields and directions or mutual groups, lines, and directions. Their component-weighted sum is the topology family loss $\mathcal L_{\mathrm{top}}$; Section 7.1 applies the outer family weight and fixed family calibration afterward.

GUDHI pairing runs on the CPU. The implementation batches transfers and pairing jobs, caches reference pairings by exact raster content, and evaluates packed sliced distances with PyTorch on the input device. `PHYCOFLOW_TOPOLOGY_WORKERS` sets CPU pairing workers (default 1), and `PHYCOFLOW_TOPOLOGY_REFERENCE_CACHE` bounds cached reference pairings (default 4096 entries); these controls do not change the objective. Only the discrete pairing indices are detached: birth and death values are gathered from the live generated raster, so gradients follow the implemented distance within each region of fixed pairings. Ties or pairing changes are nonsmooth. Neither a GPU-only pairing claim nor a straight-through Betti-gradient claim applies to this method.

Historical saved configurations remain explicit. Omitted `topology.strategy` retains the v1 `betti_curves` interpretation, with reference-quantile thresholds and straight-through count gradients; `spatial_self_mutual` is another compatibility strategy, while `spatial_wasserstein` is an explicit alternative diagram-distance mode for cubical persistence. Their losses and gradients must not be compared as if they were the sliced-persistence objective. The topology-only native-grid recipe combines persistence with source-relative endpoint and anchor penalties through `topology_regularized`; the A+B+C profile uses the `config` two-objective gradient combiner and selects `best.pt` by validation topology subject to total and per-field source-relative MSE limits.

Current drawbacks:

- The fixed query set, interpolation, raster size, field selection, boundary convention, and optional smoothing define the topology being measured. A reduced-raster result is not a native-grid guarantee.
- Finite-angle sliced Wasserstein is an approximation; positive-line restrictions sample rather than fully characterize joint topology.
- Pairing changes and tied critical values are nonsmooth, and exact CPU pairing across many rasters remains costly even with worker and reference-cache acceleration.
- A smaller topology loss does not ensure improved held-out fidelity, every H0/H1 component, or every field. Inspect the selected checkpoint and matched held-out metrics separately.

### 7.5 Reference policies and target leakage boundary

With `target_use: training_reference`, a frozen empirical bank is fitted only from the training split. It records dataset fingerprint, split policy, sample IDs, point indices, seed, field order, normalization, and units. Geometry-aware families require a fixed shared query set and verify its point indices against the bank.

With `target_use: paired_supervised`, the reference is the dense target of the current training sample. This is supervised structural regularization, not target-free physical refinement. The current `cubical_persistence` strategy requires this policy; it does not train against an independently sampled reference bank.

This target policy is independent of the cross-spectrum component choice: in either policy, `self_spectrum` remains a per-field modewise power comparison. Only the source of the reference ensemble changes—paired current-sample target versus an independently selected frozen training reference.

In both modes, dense targets are removed from the batch passed into the model's differentiable rollout:

$$
\widehat{\mathbf X}
=f_\theta(\mathcal O,\mathcal Q),
\qquad
\mathbf X_{\mathrm{ref}}
\notin \operatorname{inputs}(f_\theta).
$$

The reference is supplied only after reconstruction to compute $\mathcal L_{\mathrm{coh}}$. Validation and test states are never used to fit a training reference bank.

### 7.6 Coherence training-history monitoring

New histories and PDF/PNG curves are written to the run-owned `logs/` directory; readers also accept legacy `metrics/` files. Curves refresh at the first available history, every 10 completed epochs, validation, pause and completion. A checkpoint restores the successful-update cursor, independent draw/query RNG, fitted geometry/transforms, sampler and internal calibration state. Recovery archives records beyond the saved cursor before replay.

Two calibration lifecycles are supported and must be distinguished. The online mode probes semantic-block parameter gradients at epochs 1,3,6,8,10 and then freezes positive coefficients. Later R11/R12 artifacts use their saved prefit coefficients from the beginning. The blocks are State marginal/mixed, Scale signed/joint/log-power-self/rho and Shape self/mutual; State weights remain inside the common norm and every fair block retains attraction and separation together. A new source needs its own fitted artifacts; an ordinary resume never reruns fitting.

At every recorded epoch, post-training retains each executed component's raw scalar and its additive contribution to the aggregate coherence objective. For component $k$ in family $F$, the history contract records

$$
\mathcal L^{\mathrm{contribution}}_{Fk}
=w_Fa_Fw_{Fk}\mathcal L^{\mathrm{raw}}_{Fk}.
$$

For additive scalarization these contributions sum before the optimizer-level schedule. Root-aggregated State leaves are interpretive channels, not additive pieces of its final norm; family totals and A/R/S have their own saved semantics. Under ConFIG the plotted sum is a diagnostic. Metrics use family-independent keys of the form `coherence_component/<family>/<component>/raw` and `.../weighted_contribution`; the historical flat `<family>.<component>` raw keys remain available for compatibility.

Run-owned `logs/` retains complete histories and PNG/PDF curves, refreshed at first history, every 10 completed epochs, reviews, pauses and completion. `loss_history.png` is the compact sampled-TRAIN diagnostic view; its data diagnostic on the constrained route is endpoint member MSE, not the source native loss. Data-driven post-training additionally writes `coherence_history.png`. Its first row separates total coherence on the left from calibrated weighted family totals on the right, while subsequent family-grouped small multiples give every enabled component its own adaptive vertical scale. This is necessary because valid component losses can differ by many orders of magnitude. Disabled terms are absent, unevaluated epochs are not fabricated, partial epochs receive open markers, and resume collisions use the last recorded value at a given epoch. The standalone `render-history` command reconstructs the figure from the saved configuration and run-owned histories (legacy `metrics/history.jsonl` remains readable) without loading a checkpoint or dataset, including for runs created before the namespaced component history contract.

## 8. Differentiable reconstruction and observation consistency

Post-training dispatches by capability rather than model name:

- PointCloudFFM, `gl_rbf_cq`, and the legacy combustion adapter expose source sampling and velocity hooks for differentiable Euler/Heun integration.
- Direct regressors, GeoFNO, and Voronoi-CNN use their direct prediction.
- DiffusionPDE preserves its formulation: native differentiable EDM/Heun or explicitly legacy DDIM.
- Latent flow Stage 2 uses differentiable latent integration and decoding.
- Latent flow Stage 1 cannot be a sparse-reconstruction source.
- PINN belongs to direct physics training and has no plain base source.

For a flow state $\mathbf x_t$, velocity $\mathbf v_t$, and remaining time $r=1-t$, the estimated endpoint is

$$
\mathbf e_t=\mathbf x_t+r\mathbf v_t.
$$

`endpoint_smooth` constructs Gaussian sensor value and confidence maps $\mathbf V_s$ and $\mathbf M_s$. With strength $\eta$ and schedule power $p$,

$$
\mathbf G_t=\eta r^p\mathbf M_s,
\qquad
\widetilde{\mathbf e}_t
=(\mathbf 1-\mathbf G_t)\odot\mathbf e_t
+\mathbf G_t\odot\mathbf V_s,
$$

and replaces the velocity by

$$
\widetilde{\mathbf v}_t
=\frac{\widetilde{\mathbf e}_t-\mathbf x_t}{r}.
$$

For a non-flow endpoint $\widehat{\mathbf X}$, the smooth blend is

$$
\widehat{\mathbf X}'
=(\mathbf 1-\mathbf B)\odot\widehat{\mathbf X}
+\mathbf B\odot\mathbf V_s,
\qquad
\mathbf B=\operatorname{clip}(\eta\mathbf M_s,0,1).
$$

`hard` and `endpoint` modes operate only where exact sensor/query index matches exist. Optional final clamping replaces those entries with measured values.

Current drawbacks:

- Gaussian maps use one coordinate-space bandwidth and are built under `no_grad`; their construction and bandwidth are not learned.
- Smooth blending can bias unobserved neighbors toward a kernel interpolant and can be physically inappropriate across discontinuities or non-Euclidean boundaries.
- Exact clamping is index-based, so it does not apply when sensors and queries represent coincident coordinates with unrelated point IDs.

### SOURCE-output anchoring

[`evaluation/source_anchor.py`](src/phycoflow_reconstruction/evaluation/source_anchor.py) exposes matched-output composition:

$$
X_\alpha=(1-\alpha)X_{\rm SOURCE}+\alpha X_{\rm child},\qquad 0\le\alpha\le1.
$$

A qualification record binds the coefficient to TRAIN evidence and checkpoint identities. The outputs must share observations, sample/draw order, prior/latent realization, solver, field order, normalizer, spatial support and clamp semantics. Hard observations preserved by both endpoints remain preserved by the blend. Models and checkpoint parameter keys are unchanged. The caller supplies the matched outputs; the interface records the measured cost of running both models. Each new case qualifies its own coefficient and then assesses that fixed choice on matched held-out samples.

## 9. Physics post-training

Physics post-training strictly loads a native base checkpoint, selects either the full model or named modules, and creates a child run. Its differentiable endpoint objective is

$$
\mathcal L_{\mathrm{physics\ post}}
=\lambda_{\mathrm{retain}}
\mathbb E\left[\lVert\widehat{\mathbf X}-\mathbf X\rVert_2^2\right]
+\lambda_{\mathrm{physics}}
\mathcal L_{\mathrm{physics}}(\widehat{\mathbf X}).
$$

Unlike coherence post-training, the retention term here is always endpoint MSE, not the adapter's native diffusion or flow objective. The source run is hashed before and after refinement and is never overwritten. A post-training config selects either data-driven coherence or physics; it cannot enable both within one child run.

Current drawbacks:

- Physics and data-driven coherence cannot yet be jointly optimized in one post-training configuration.
- Physics post-training resume is not implemented.
- For stochastic models, one seeded endpoint per update estimates the loss and can have high gradient variance.

## 10. Gradient combination

The constrained route uses fresh parameter-space family gradients through the current reconstruction graph. Factored execution first differentiates SSS with respect to endpoints, then propagates those signals through the model. Qualified joint schedules batch selected family/field rows. Exact factoring is a chain-rule rearrangement; stale gradients, output-space ConFIG or reduced member counts are different algorithms. Three independent family VJPs still carry three signals even if one autograd invocation batches them.

For the current projected PI policy, let $u_c=(r_c-r_c^0)/\max(r_c^0,\varepsilon_R)$ denote measured drift and let $a_c(e)$ be the separately defined normalized allowance. With $\Delta e=1/K$ for $K$ accepted updates per reporting epoch,

$$
\nu=e^{-\Delta e/\tau},\quad z^+=\nu z+(1-\nu)f,\quad
\lambda_c^+=\max[0,\lambda_c+k_I\Delta e(u_c-a_c(e))+h k_I(z_c^+-z_c)],
\qquad k_I=0.0012\gamma.
$$

With an active allowance-release schedule the filter input is $f=u$ (measured drift), so budget release does not itself manufacture proportional feedback. Without a schedule, the existing static PI path uses $f=u-a(e)$ (normalized violation). Both paths integrate the violation. The new fragment leaves progressive release disabled unless requested. Current multipliers affect the action; detached pre-action measurements commit after success. $\tau$ is the filter timescale and $h$ the response horizon in epochs; neither is the total learning horizon. An explicitly configured clock remains checked, while an omitted clock is derived from the resolved epoch definition. See [νPI](https://proceedings.mlr.press/v235/sohrabi24a.html) and the [current strategy](UpdatePlans/Coherence_Manuscript_Foundation/03_Posttraining/POSTTRAINING_STRATEGY.md) for the algorithm/evidence distinction.

ConFIG's conflict property concerns its supplied family direction under its assumptions. The added field gradient, clipping, weight decay, optimizer preconditioning and finite step can change actual family losses. PI is sampled expected-risk feedback, not a per-action or validation guarantee. Inspect multiplier/risk traces and realized parameter actions when diagnosing drift; a lower scalar history does not resolve these questions.

R12 adopted the qualified FFM executor and factored Senseiver path. The FFM joint path failed the actual Senseiver Shape-gradient/action equivalence check; a synthetic generality test cannot overrule that result. Retain the reference executor for matched action/recovery checks. The older `gradient_balance: config` path combines native loss with aggregate coherence via a different conflictfree implementation and is not this three-family algorithm.

## 11. Evaluation definitions

For the constrained release, average squared error over declared conditions, independent members and physical spatial mass **before** taking the square root. For field $c$,

$$
r_c=\frac1{BJ}\sum_{b,j}\sum_i w_{bci}(X_{bjci}-Y_{bci})^2,\qquad
\mathrm{RMSE}_{\mathrm{member},c}=\sqrt{r_c},\qquad
q_c=\sqrt{r_c/r_c^0}.
$$

Weights are nonnegative and normalized on each declared valid physical support. Fieldwise $q_c\le1.05$ is the current evaluation point allowance; the equivalent member-MSE ratio is 1.1025, not 1.05. TRAIN controller target 1.03 is a different contract/population. Report units and the exact pooling rule; average per-sample RMSE is not pooled RMSE. For ensembles, member MSE equals ensemble-mean MSE plus population member spread on the same support. Preserve both terms so an apparent improvement cannot silently conceal diversity loss.

Use approximately 10% matched conditions for the relevant split; preserve native spatial support unless the assessment explicitly defines another observable. Reuse cached predictions and immutable SOURCE/reference transforms. VALIDATION used for selection is development evidence. New TEST evaluation needs authorization. Full A/R/S and direct descriptor/task panels complement field risk; fair-score improvement is neither a direct physical-quality guarantee nor evidence of calibration of the complete conditional law.

The formulas below describe additional legacy/convenience metrics. They do not replace the fieldwise physical-measure contract above.


For valid query entries, normalized reconstruction MSE is

$$
\operatorname{MSE}_{\mathrm{norm}}
=\frac{1}{C\sum_{b,q}m^{\mathrm{qry}}_{bq}}
\sum_{b,q,c}m^{\mathrm{qry}}_{bq}
\left(\widehat X_{bqc}-\widetilde X_{bqc}\right)^2.
$$

Physical-unit MSE decodes both tensors before comparison:

$$
\operatorname{MSE}_{\mathrm{phys}}
=\frac{1}{BQC}
\sum_{b,q,c}
\left[s_c(\widehat X_{bqc}-\widetilde X_{bqc})\right]^2.
$$

The evaluator also reports per-field MSE, observed-entry MSE, unobserved-entry MSE, inference time, and peak CUDA memory. If a model returns an ensemble $\{\widehat{\mathbf X}^{(s)}\}_{s=1}^{S}$, it reports

$$
\overline{\mathbf X}
=\frac{1}{S}\sum_s\widehat{\mathbf X}^{(s)},
\qquad
\operatorname{Var}(\widehat{\mathbf X})
=\frac{1}{S}\sum_s
\left(\widehat{\mathbf X}^{(s)}-\overline{\mathbf X}\right)^2.
$$

Case-owned diagnostics are evaluated in addition to these shared metrics. Brusselator reports differentiable PDE residuals; Kolmogorov, KS, turbulent combustion, and mass transport currently provide diagnostic-only physical checks. For a configured cubical-persistence family, set evaluation reports paired self/mutual persistence distances on the recorded raster, exact H0/H1 Betti-count curves as an interpretation diagnostic, and representative birth--death diagrams. Source and post-training set metrics use matched samples; representative diagram panels may select different snapshots and identify them explicitly. Reproducible evaluation stores the checkpoint hash, resolved config hash, dataset fingerprint, sensor manifest, query indices, sample IDs, metrics, and portable plotting arrays.

## 12. Cross-cutting limitations

- LPC organizes the joint-field question; finite SSS maps overlap and do not identify a complete physical law, causality or PDE validity. Post-training is a motivated reuse strategy, not a theorem that training from scratch cannot work.
- State forgets spatial location. Scale depends on retained basis/support/boundaries. Shape persistence can agree at the wrong location; the optional positional branch has not established a general held-out advantage.
- Geometry support is explicit: native masked Shape is nonperiodic 2D; periodic masks are unsupported. Unstructured IDW rasters do not infer holes or connectivity. Spectral FEM supports its declared 1D/2D construction; arbitrary-dimensional graph fallback describes graph scales.
- Live tensor operations and gradients use the selected device, but deterministic setup/CDF work and GUDHI persistence pairing retain CPU boundaries. A batched VJP is not a single ordinary backward's work. Complete-epoch costs and memory determine practical adoption.
- Paired member-MSE constraints can favor reduced conditional spread. If a SOURCE equals a conditional mean, an independent correctly calibrated draw can have twice its paired MSE. Thus a tight fidelity budget can exclude the correct conditional law; no fair-score formula removes that conflict.
- R12 supports PH/event-focused repair on two architectures within one physical trajectory. FFM Scale/mean and Senseiver regional costs remain. The 5% RMSE point allowance is not uncertainty-adjusted feasibility on every condition, nor a universal application standard.
- Existing checkpoints retain their source, solver, EMA, support and recording identities. New scientific definitions require a named child; GPU portability and an authorized horizon extension alone do not migrate logs.
