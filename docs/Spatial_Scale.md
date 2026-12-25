# Spatial Scale for post-training

Spatial Scale asks whether a pattern occurs in the right place at a chosen
scale. For example, moving a temperature front can preserve its Fourier power
while changing the filtered field at many sites. The additional loss compares
that field with the paired TRAIN target. It joins the existing Scale gradient,
so ConFIG still receives three gradients for State, Scale and Shape.

The feature is opt-in. Existing scalable SSS profiles use `composite` by default.

## Use it on another dataset

Start with a working [scalable SSS profile](Scalable_Anchored_Coherence.md)
and a completed native parent for the same case. The parent supplies the model,
dataset, field names, normalization and sensors. The profile supplies the
physical measure, geometry, rollout and post-training settings. Match the solver
and observation policy to the source model.

For example, run the following from the repository root with `PARENT` set to
the completed combustion run and `FIT` set to a new absolute directory on
campaign storage. The example selects temperature and carbon monoxide on the
[combustion profile's](../cases/turbulent_combustion/configs/posttrain/field_constrained_sss.yaml)
shared sites. Omit the override to use all dataset fields.

```bash
case_dir=cases/turbulent_combustion
python scripts/posttraining/fit_spatial_scale.py \
  --config "$case_dir/configs/posttrain/field_constrained_sss.yaml" \
  --source "$PARENT" --out "$FIT" \
  --override 'coherence.scalable_anchored_coherence.spatial_fields=[T, CO]'

python "$case_dir/run.py" post-train \
  --config "$FIT/posttrain.yaml" --capture-score-components
```

The [fitter](../scripts/posttraining/fit_spatial_scale.py) activates
`scale_objective: spatial` and calibrates the term without updating the model.
It draws 10% of TRAIN snapshots, rounded up, without replacement at seed 42.
Use `--samples` and `--seed` to change the gradient calibration panel. The SSS
reference fit has its own TRAIN panel. Use `--case-dir` to resolve relative
case paths outside `cases/<case>`, or `--override runtime.device=cpu` for CPU.

Keep the three files together at their recorded paths.

| File | Purpose |
|---|---|
| `posttrain.yaml` | Resolved case configuration, fitted coefficients and reference path |
| `scalable_coherence.pt` | Reusable TRAIN and SOURCE reference, verified by hash and training context |
| `fit.json` | Sample IDs, seeds, source hashes, target powers and gradient measurements |

Refit into a new directory when changing the parent, selected fields, bands,
operator, support, trainable parameters, batch size or spatial weight. Resume
the resulting child with its saved configuration and the same component
recording flag. The trainer writes the operator and number of sites to
`metrics/training_coupling.jsonl`. With component recording enabled, inspect
`scale.spatial_scale/score/family_units` in `logs/score_components.jsonl`.

## Choose the spatial support

Add one of the following fragments to the case's calibration profile.

### Fitted Scale basis

```yaml
coherence:
  scalable_anchored_coherence:
    spatial_operator: scale_basis
    spatial_fields: [T, CO]
    spatial_bands: [0]
    spatial_weight: 0.1
```

This is the default operator. It reuses the predictions, fixed shared query
sites, mass weights and filters from `multiscale_spectrum`. It removes the
mean of each connected component on the fitted support. No extra model
rollout is needed. This works with the existing finite-element (`fem_p1`) and
nearest-neighbor graph (`knn_graph`) operators, including nonperiodic and
irregular supports. Graph bands describe the fitted graph. Physical wavelengths
require a suitable finite-element geometry and coordinate scale.

`spatial_bands` contains zero-based indices into the case's Scale filters.
Omit it to sum all fitted bands. `spatial_fields` contains unique dataset
field names. The score averages those fields in model units. Check the parent
normalization when combining fields of different magnitudes. A high-amplitude
field can dominate the average.

### Periodic grid

```yaml
coherence:
  scalable_anchored_coherence:
    spatial_operator: periodic_fft
    spatial_fields: [phi]
    spatial_wavelength_cells: [4, 6]
```

Choose this operator to score a specific range of wavelengths on the native
grid. It keeps modes strictly inside the two bounds in grid cells, using the
radial frequency in cycles per cell. Both edges are excluded. Each cell has
equal weight. Choose a band containing at least one Fourier mode.

The FFT accepts 1D, 2D or 3D arrays, including rectangular grids. Declare
`dataset.grid_shape`, `grid_mapping_verified: true` and a Scale geometry
periodic on every active axis. The complete grid must be uniform, unmasked
and in array order. For an axis with $n$ sites normalized from 0 to 1, the
period is $n/(n-1)$ in coordinate-column order. A repeated endpoint would
double-count the seam. Use `uniform_periodic_grid` for equal physical cell
masses.

FFT scoring requires full-grid predictions and can cost more memory. The
trainer gathers ordinary SSS sites from those same predictions. The optional
`spatial_chunk_size` splits FFT work by condition. With GL-RBF/CQ it also
replays seeded random Fourier features in chunks, requiring the RFF prior,
an evaluation-mode model, factored gradients and a pointwise final clamp.
The [Active Emulsion example](../cases/active_emulsion/README.md) uses this
route for GL-RBF/CQ and reuses native grid predictions for Latent FM.

## Score and calibration

For each selected field $f$ and filter $B_k$, let
$e_{jfk}=B_k(X_{jf}-Y_f)$ be the filtered prediction error against the
paired target. The [score](../src/phycoflow_reconstruction/coherence/spatial_scale.py)
for two independent conditional draws is

$$
D=\frac{1}{s|F|}\sum_{f\in F}\sum_k
  \langle e_{1fk},e_{2fk}\rangle_M,
\qquad L_{\rm Scale}=c\left(L_{\rm composite}+w\,rD\right).
$$

The inner product uses the fitted mass measure or the uniform grid average.
For a deterministic model the score uses the squared norm of its one residual.
For a generator the expected product measures error in the conditional mean
pattern for the given target. A single pair can give a negative value.
This term does not directly penalize draw variance.

The fitter sets `spatial_s` to the RMS of the selected target band power.
`spatial_r` matches the RMS gradient norm of the normalized term to the
original Scale gradient. `spatial_c` preserves the original RMS after mixing,
including the measured gradient inner product. Thus `spatial_weight` ($w$,
default 0.1) sets the relative gradient strength at calibration. Zero TRAIN
power or a disconnected gradient cannot give a usable fit.

## Compatibility limits

The training path inherits the existing SSS requirements for snapshot data,
paired targets, compact valid nodes, fixed shared sites, a physical measure
and a compatible Shape geometry. A raw masked lattice needs a supported
compact representation before fitting. The FFT's dimensionality does not
extend the other families' geometry support. Use a differentiable native
parent and the standard two-draw State and Scale configuration. Deterministic
parents still produce just one prediction. The generic fitter supports
ordinary case profiles without a separate cached SOURCE panel.

Training scores are diagnostics. Check field errors and held-out State,
Scale and Shape separately before drawing conclusions about accuracy.
