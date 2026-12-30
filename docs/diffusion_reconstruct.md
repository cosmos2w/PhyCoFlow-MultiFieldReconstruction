# DiffusionReconstruct source training

DiffusionReconstruct uses sparse sensor measurements to generate an ensemble of complete multi-field snapshots. The adapter implements the cross-attention variant of Zhuang, Cheng and Duraisamy. Voronoi interpolation fills the observed fields on the native raster. A patch encoder modulates the value patches with sensor-mask patches and passes the resulting tokens to the U-Net's cross-attention blocks. The model trains with EDM-weighted denoising and samples with the official conditional pipeline's EDM DPM-Solver and observed-value projection. [Paper](https://doi.org/10.1016/j.cma.2024.117623) · [Pinned upstream code](https://github.com/tonyzyl/DiffusionReconstruct/tree/36ae40fe2f72507ac2a9d0625d3ac5752e6cde01)

## Install and validate

Use the project's usual environment and install the model extra. The extra pins the upstream Diffusers and Transformers versions and their compatible Hugging Face Hub dependency. Model construction initializes weights locally.

```bash
python -m pip install -e '.[diffusion-reconstruct,keops,plot]'
python cases/turbulent_combustion/run.py validate --config configs/base/diffusion_reconstruct.yaml
```

The [combustion case](../cases/turbulent_combustion/configs/base/diffusion_reconstruct.yaml) uses 192–384 temperature measurements per frame to reconstruct CH4, CO, T, U_1 and p on the complete 100 × 403 grid. The dataset supplies field order, TRAIN statistics and storage order. The sensor profile supplies field names and counts. When ready to fit a source, use the same case entry point with `train-base`.

```bash
python cases/turbulent_combustion/run.py train-base --config configs/base/diffusion_reconstruct.yaml
```

Use `--resume` with the saved run's `resolved_config.yaml` to restore the optimizer, random streams, EMA and ordered recording definitions. Training curves report weighted denoising and unweighted clean-estimate MSE. The fixed reconstruction panel selects `best.pt` from generated outputs at the configured milestones and completion.

## Use a different two-dimensional dataset

Compose the [shared base profile](../configs/defaults/diffusion_reconstruct_base.yaml), your dataset file and your sensor protocol. An existing case-local `run.py` can use this configuration directly. For a new generic case, the shared launcher can run from a thin local script once the package is installed.

```python
from pathlib import Path

from phycoflow_reconstruction.cli import run_case_cli

if __name__ == "__main__":
    case_dir = Path(__file__).resolve().parent
    raise SystemExit(run_case_cli(case_dir.name, case_dir))
```

- Supply canonical HDF5 snapshots with the native height and width, ordered field names and units, static coordinates, and embedded TRAIN mean/std or a verified `normalization_stats_path`. Use stored native raster order for curvilinear grids. A Cartesian case can use the existing `lexicographic_yx` reorder.
- In `observations.fields`, list the observed fields and each fixed `count` or a `count_min` and `count_max` range. The adapter derives its tensor widths from the data contract. Each field has its own sensor mask, so fields can have different counts and independently placed sensors. An entirely unobserved output field has an empty conditioning raster.
- Use `query_points: null` and set `evaluation.max_samples` to about 10% of VALIDATION. Use the same sample IDs, observation draws and member count for comparisons.

### Static coastal and curvilinear grids

Use the [masked-grid profile](../configs/defaults/diffusion_reconstruct_masked_grid.yaml). Provide a full native raster and the repository's [structured-domain geometry](Structured_Domain_SSS.md). Select and collocate a horizontal slice and declare a permanent wet support. The model uses nearest neighbors in native row/column space, as in the upstream implementation. The structured-domain geometry supplies physical areas and coordinates for the data and metric layers. Confirm the slice, vector orientation and geographic projection against the source mesh before fitting.

If the HDF5 stores only the wet points, expand it once with [the conversion command](../scripts/data/expand_compact_masked_grid.py). It accepts `fields[B,T,P,1,1,C]` and a `native_grid_indices[P,2]` row/column map. The supplied full grid coordinates must match the packed coordinates at those indices. The converter writes the static mask, retains trajectory/time order and computes statistics on TRAIN wet sites. For geographic inputs, supply projected `physical_xy.npy` and the cell areas in the declared units.

```bash
python scripts/data/expand_compact_masked_grid.py compact.h5 native.h5 \
  --grid-coordinates grid_xyz.npy --physical-xy physical_xy.npy --area cell_area.npy
```

A 201 × 381 cell-centered slice could use the following profile at `cases/coastal_slice/configs/base/diffusion_reconstruct.yaml`. Relative payload paths resolve from the case directory.

```yaml
defaults:
  - ../../../../configs/defaults/diffusion_reconstruct_masked_grid.yaml

case: coastal_slice
dataset:
  path: ../../datasets/coastal_slice/native.h5
  grid_shape: [201, 381]
  coordinate_dim: 2
  field_names: [temperature, salinity, eastward, northward]
  field_units: [degC, psu, m/s, m/s]
  physical_measure:
    provider: structured_domain
    placement: cell
    units: m
    metric: euclidean
    crs: local_projected_grid
    colocated: true
observations:
  protocol: random_uniform
  fields:
    temperature: {count_min: 192, count_max: 384}
    eastward: {count: 64}
evaluation:
  max_samples: 100
output:
  experiment_name: DiffusionReconstruct_Coastal_Slice
```

Replace the field declarations, observation counts, CRS and validation count with the dataset's settings. The case `validate` command checks the static mask and reports the wet-site count. The supported geometry is a fixed two-dimensional plane. A moving wet/dry boundary or fields on different staggered grids require a separate data definition.

## Starting model and cost

| Profile | Parameters | Largest U-Net attention map | Conditioning patches |
| --- | ---: | ---: | ---: |
| Official compressible Navier–Stokes profile, 4 fields on 128 × 128 | 74,787,972 | 64 × 64 | 256 |
| Compact combustion profile, 5 fields on 100 × 403 | 7,296,261 | 26 × 102 | 663 |
| Masked-grid profile, 4 fields on 201 × 381 | 6,476,612 | 26 × 48 | 312 |

The compact default uses widths 32/64/128/128, one residual block per level, and cross-attention at the two coarsest levels. The masked-grid profile uses only the coarsest attention level and 16 × 16 observation patches. Dimensions are padded internally and cropped back to the original native grid. Use the masked-grid profile on larger rasters and recalculate token counts before fitting a larger domain.

The existing five-field combustion EDM profile has 50,164,677 trainable parameters. The compact combustion profile uses about one seventh as many. Cross-attention cost also depends on the number of query sites and conditioning patches. The Voronoi step computes nearest sensors for the native sites. A matched GPU comparison needs the same effective batch, frame and sensor draws, precision, and assessment cadence. [Combustion EDM profile](../cases/turbulent_combustion/configs/base/diffusion_pde_edm_5000ep.yaml)

The presets keep the upstream learning rate of $10^{-4}$, weight decay of $10^{-2}$, and 1,000 training noise levels. They start with 16 conditions per update, process microbatches of four on combustion or two with the masked-grid profile, and use CUDA BF16 for the neural networks with FP32 diffusion arithmetic. Use `model.precision: fp32` on hardware without CUDA BF16 support. For a memory-limited device, reduce `model.train_microbatch_size` before changing the effective batch. The sampler defaults to 20 denoiser calls per generated member. The initial learning review is at epoch 100, with a 500-epoch configured endpoint. Measure epoch time and occupied GPU time on the target hardware before extending that horizon.

The base fit samples one noise level per condition. The 20 reconstruction calls are used for generated outputs. Parameter counts and attention sizes describe the architecture, and CUDA time, peak VRAM and reconstruction skill require a matched experiment.

## Implementation and checks

The upstream U-Net and EDM DPM-Solver are provided by Diffusers 0.29.2. Transformers 4.42.4 provides the CLIP encoder used by the upstream field transformer. The project adapter retains the patch FiLM, discrete Karras noise lookup, EDM preconditioning, weighted squared error, EMA warmup and conditional sampling. TRAIN standardization uses the project's data normalizer. The adapter rescales it internally to the upstream data scale of $0.5$ and returns the original normalized field units to the shared trainer.

The interface adaptations cover per-field masks, rectangular padding, masked physical support, project split handling, and exact projection at observed sites. Grid cells excluded by the static mask contribute neither noise nor loss, and fully invalid conditioning patches are masked in attention. The official CFD weights and experiments keep their own architecture and training law. Cite the source method and identify the compact settings when reporting an adapted run. [Provenance](provenance.md)

The CPU check against the pinned upstream source transferred weights on a matched square fixture. It reproduced the Voronoi raster, condition tokens, denoiser output, and four-step reconstruction exactly, with a $1.2\times10^{-7}$ absolute loss difference. A real combustion TRAIN frame exercised the native 40,300-site interface with an untrained model. A synthetic curvilinear four-field fixture covers compact conversion, independently sampled channels, masked loss, seeded generation and checkpoint recovery. [Regression tests](../tests/test_diffusion_reconstruct.py)
