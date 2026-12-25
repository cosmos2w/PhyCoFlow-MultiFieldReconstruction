# Active-emulsion post-training

## Spatial Scale on the 256 × 256 lattice

The [GL-RBF/CQ](configs/posttrain/ae256_gl_spatial.yaml) and
[Latent FM](configs/posttrain/ae256_latent_spatial.yaml) profiles opt into
`scale_objective: spatial`. Both retain the original field-constrained State,
Scale and Shape (SSS) formulation. The [shared case settings](configs/posttrain/ae256_spatial.yaml)
specify the original 3% per-field feedback policy, two conditional draws, eight
Euler steps, and 2,000 reporting epochs. Each epoch comprises 12 updates with
up to 16 conditions per update. The shuffled TRAIN pass continues across epoch
boundaries. These profiles leave the shared SSS defaults unchanged.

This case selects `periodic_fft`, field `phi` and wavelengths strictly between
4 and 6 cells. The [Spatial Scale guide](../../docs/Spatial_Scale.md) covers
other fields, grid sizes, nonperiodic domains and irregular sampling.

### Fit and run

Start with a completed native parent trained on a verified periodic grid in
`[phi, vx, vy]` order. The parent supplies its data, normalization, point sensors
and architecture. GL uses a random Fourier feature prior. Latent FM requires
a stage-2 parent with local raster conditioning and access to its stage-1
checkpoint. Only the condition encoder and velocity network are trained in
stage 2. Install the repository's [post-training dependencies](../../CONTRIBUTING.md#required-checks)
and make the parent, dataset and output storage available on the training host.

From the repository root, set `PARENT` to the completed run directory and
`FIT` to a new directory on campaign storage. Select `ae256_latent_spatial.yaml`
instead of `ae256_gl_spatial.yaml` for Latent FM. Fit each parent separately.

```bash
case_dir=cases/active_emulsion
python "$case_dir/fit_spatial_scale.py" \
  --config "$case_dir/configs/posttrain/ae256_gl_spatial.yaml" \
  --source "$PARENT" --out "$FIT"

python "$case_dir/run.py" post-train \
  --config "$FIT/posttrain.yaml" --capture-score-components
```

The [fitter](fit_spatial_scale.py) uses 91 TRAIN snapshots selected without
replacement at seed 42 by default. Use `--samples` and `--seed` to specify a
different panel, or `--override runtime.device=cpu` for CPU execution. The
fitter records sample IDs, source hashes, and gradient measurements in
`fit.json`. The separate SSS reference fit uses its usual 10% TRAIN panel.
Keep `scalable_coherence.pt` at the path recorded in `posttrain.yaml` so the
trainer can verify and reuse it. No previous experiment directories are needed.

The trainer writes a new child under the case's `runs/` directory. Validation
is external to these profiles. To pause at a reporting epoch, pass
`--stop-at-epoch 100` to the training command. To continue, use
`python cases/active_emulsion/run.py post-train --resume "$CHILD" --capture-score-components`
with the absolute child directory. Keep the same fitted configuration across
resumes. Historical experiments retain their own configuration and source code.

### What changes in Scale

Let $B$ retain Fourier modes with wavelengths strictly between four and six
grid cells. For two independent conditional composition draws $X_1,X_2$ and
the paired target $Y$, the additional score is

$$
D = \frac{1}{s}\,\mathrm{mean}_{x}\!
  \left[B(X_1-Y)(x)\, B(X_2-Y)(x)\right],
\qquad L_{\rm Scale} = c\left(L_{\rm composite}+0.1\,rD\right).
$$

Here $s$ is the TRAIN root mean square of target band power. The fit chooses
$r$ to match the RMS gradient norms of $rD$ and the original composite, then
$c$ to preserve the composite gradient RMS after addition. This includes
the measured inner product between gradients. The 0.1 factor sets a relative
gradient strength at calibration. ConFIG still receives three family gradients.

The [score](../../src/phycoflow_reconstruction/coherence/spatial_scale.py)
uses one batched real FFT and Parseval's identity. Independence makes the
expected product target the conditional mean pattern up to an additive
target-variance term. Individual scores can be negative. The objective does
not directly constrain draw variance or impose an equation residual.

The [training helper](../../src/phycoflow_reconstruction/training/spatial_scale.py)
uses the full grid for this score and retains the original 16,384 shared
sites for SSS. Every periodic cell has equal mass. GL replays each draw in
condition chunks, preserving its random features and final observation clamp.
Latent FM reuses the two full-grid rollouts. On the first update, a check
compares full-grid values against the same draws at the shared sites.

## Topology on the 128 × 128 lattice

The [case recipe](configs/posttrain/topology.yaml) uses efficient sliced
persistence on periodic 128×128 physical fields. Self components compare phi,
vx, and vy; the mutual component compares phi with signed vorticity. The
[family configuration](configs/coherence/topology.yaml) declares the grid,
periods, filtrations, and four mutual slices.

From the repository root, with a compatible completed native source run:

```bash
python cases/active_emulsion/run.py post-train \
  --config cases/active_emulsion/configs/posttrain/topology.yaml \
  --override source_run=/path/to/source/run
```

The source supplies the dataset path, model, and sensor configuration. The example
[block-mean layout](configs/sensors/block_means.yaml) pools physical observations;
its nonlinear field transform belongs inside the physical model adapter.
[Dataset documentation](../../datasets/active_emulsion/README.md) describes the
required payload and metadata.

The case selects 30% of training snapshots, stratified by `regime` and `m`, with
at least four temporal bins per original simulation (`file`). Its budget is 3,000
reporting epochs of nine updates. The sampler continues across those reporting
boundaries and retains short final batches. Adjust the schedule and subset for
your dataset and compute budget.

| Run artifact | Meaning |
|---|---|
| `progress.json` | Updates, reporting epochs, and sample exposures |
| `artifacts/training_subset.json` | Selected rows and metadata mapping |
| `metrics/constraint_updates.jsonl` | Optimization and fidelity diagnostics |
| `metrics/topology_validation.jsonl` | Fixed-panel validation results |
| `evaluation/checkpoint_status.json` | Checkpoint eligibility |
| `checkpoints/last.pt` | Model, optimizer, and recovery state |

The [topology reference](../../src/phycoflow_reconstruction/coherence/families/topology/README.md) explains the persistence objective. [Shared post-training defaults](../../configs/defaults/topology_post_training.yaml) define execution and fidelity settings. Cluster profiles, checkpoint import adapters, and historical campaign reports are local artifacts.
