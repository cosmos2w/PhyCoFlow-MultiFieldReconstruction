# Full-domain SSS for masked and curvilinear snapshots

Physical coherence is measured on individual reconstructed states over their physically valid computational domain. Conditional scoring determines how these measurements are compared across deterministic and stochastic reconstruction models.

For a static structured domain, provide the physical geometry once. The [profile](../configs/defaults/structured_domain_sss.yaml) uses the shared TRAIN prefit, conditional scoring, bounded field queries and three ConFIG gradients. The existing [rectilinear and periodic providers](SSS_Spatial_Support.md#geometry-contracts) retain their fast paths and their own Shape projections. For a new coastal case, read [the CoastalBench checklist](#coastalbench-checklist-for-joseph-and-alexis) before converting any frames.

## Run a working example

From the project root with the topology and test dependencies installed, run

```bash
python -m pytest -q tests/test_structured_domain.py
python -m pytest -q tests/test_spatial_observation.py -k domain
```

The [integration example](../tests/test_spatial_observation.py) constructs a tiny HDF5 fixture, fits a synthetic SOURCE, selects a curved grid with one hole, runs SOURCE checks, fits the three observers, takes updates, loads a held-out observer and restores a checkpoint in a new process. It compares two reporting epochs against uninterrupted execution. Cases include a deterministic coordinate MLP, stochastic point FFM with fractional observations and grid diffusion. These short checks exercise execution only.

## Workflow 1. Embed geometry in a new dataset

Use a new [project HDF5 snapshot](../README.md#24-physical-support-masks-and-measure) with logical shape $[H,W]$. The field storage, coordinates and all geometry arrays must have the same row-major order, with the column index varying fastest. The physical grid must be planar, finite and consistently oriented throughout storage, including excluded sites. The model keeps the original coordinates and its original normalization. The physical provider uses double precision.

| Input | Contract |
|---|---|
| `coordinates` | Existing model coordinates with three columns, constant third column and `coordinate_dim: 2`. The first two columns must be physical $x,y$ unless a separate physical map is supplied. |
| `sss_geometry/xy` | Optional $[H,W,2]$ physical positions. Required for angular, normalized or index model coordinates. Use a documented projected or local Cartesian frame in m or km. |
| `sss_geometry/valid` | Required Boolean $[H,W]$. True marks a physically valid site for every condition and every colocated field. |
| `sss_geometry/area` | $[H,W]$ in squared coordinate units. Positive finite on valid sites, zero elsewhere. Required for cell centers and for any node without a complete incident quadrilateral. Explicit areas take precedence. |
| Field values | All valid entries must be finite. Invalid storage may contain NaNs. Sensor availability, temporary missing values and physical land each have different meanings. |

When preparing a **new** HDF5 file, add the geometry alongside the standard arrays. This example constructs a synthetic $32\times48$ domain with a hole and a breakwater. Replace the arrays with verified case data. Here the computed map is a nodal grid so the provider can integrate its cells.

```python
import numpy as np

def write_geometry(h5):
    row, col = np.indices((32, 48), dtype=np.float64)
    xy = np.stack((100 * col + 0.3 * row**2, 100 * row + 0.1 * col**2), -1)
    valid = np.ones(row.shape, dtype=bool)
    valid[6:12, 8:14] = False
    valid[:20, 25:27] = False
    group = h5.create_group("sss_geometry")
    group["xy"] = xy
    group["xy"].attrs["units"] = "m"
    group["valid"] = valid
    # For colocated cell centers use placement: cell and also write
    # group["area"] = np.where(valid, verified_cell_area_m2, 0.0)
```

For a SOURCE using the same grid, preserve its spatial order, observed channels, conditional law and field transform. Verify externally supplied or embedded TRAIN statistics were fitted on valid data. The loader encodes only valid targets. It cannot recover the population used to fit a pretrained normalizer. A changed normalizer requires a compatible SOURCE. Do not modify an archived dataset to retrofit a mask.

## Workflow 2. Reuse a pretrained SOURCE

Use this route for a historical field archive **without** an embedded `sss_geometry` group. Keep the archive, checkpoint, model coordinates, field order, normalizer and observation protocol unchanged. Supply a separate, static HDF5 geometry file. Start a **fresh post-training child** and let it fit State, Increment Scale, Shape and SOURCE calibration on TRAIN. Do not import an old sparse prefit, fidelity reference or optimizer state into this child. Retrain the original SOURCE only if its inputs, normalization or training assumptions are incompatible with the intended observations.

### Prepare a geometry file

Run this example from the case directory. It assumes the historical archive already contains the example's ordered coordinate triples. The synthetic physical map and mask below reproduce workflow 1. Replace them with the verified map and permanent physical mask for an actual case. With projected coordinates keep the original angular or index triples in `model_coordinates`. Pass the projected map separately in `xy`.

```python
import h5py
import numpy as np
from phycoflow_reconstruction.data.physical_measure import write_structured_geometry

with h5py.File("data/original.h5", "r") as source:
    native = source["coordinates"][:].reshape(32, 48, 3)

row, col = np.indices((32, 48), dtype=np.float64)
xy = np.stack((100 * col + 0.3 * row**2, 100 * row + 0.1 * col**2), -1)
valid = np.ones(row.shape, dtype=bool)
valid[6:12, 8:14] = False
valid[:20, 25:27] = False
# Verify native-to-map landmarks and boundaries before certifying this ordering.
write_structured_geometry(
    "data/physical_geometry.h5", model_coordinates=native, valid=valid, xy=xy,
    placement="node", units="m", crs="local_cartesian_test_grid", colocated=True,
)
```

For cell centers, set `placement="cell"` here and `placement: cell` in YAML. Pass `area=np.where(valid, verified_cell_area_m2, 0.0)` in the same order. Use the actual projected CRS and consistent squared units. Omit `xy` only for original planar coordinates already in physical units. The writer validates the physical grid and creates a new file exclusively. It reads no field frames.

The provider checks `sss_geometry` attributes for placement, units, metric, CRS, colocation and `model_coordinates_sha256`. The latter binds the logical shape and ordered original coordinate triples in row-major little-endian FP64. It detects reordered storage even with identical dimensions. A digest cannot establish that someone originally associated each mask value or projected point with the right triple. Check control points, land, cell areas and field placement independently before writing. The shared provider builds the same measurement identity for equivalent embedded and external arrays. It rejects dual geometry sources, missing files and metadata conflicts. Changing the map, mask or physical weights invalidates the frozen observer.

### SOURCE inheritance and paths

The public CLI inherits `dataset`, `model` and `observations` from the SOURCE resolved configuration. A generic case default may name a different example archive. An explicitly conflicting top-level child `dataset.path` or command-line override now fails. Omit it. The child supplies the physical measure and can explicitly attest a verified storage mapping. If the SOURCE inferred dimensions, the CLI reads them from the original archive. A flattened archive without verified logical axes needs its original mapping established first. Never infer axes from the new mask.

Resolve relative dataset and geometry paths from the **case directory**. The saved configuration records absolute paths. Content determines the observer identity. A new child or an independent loader can use an identical relocated file. Resume retains the saved configuration contract, so keep a stable case alias or restore the original path. Do not edit a saved configuration to point to a different archive.

## Configure and check the case

In a case with the standard post-training base configuration, save this example as `configs/posttrain/domain.yaml`. The example assumes an eight-step Euler SOURCE and 120 TRAIN frames. Match solver, enforcement and batch sizes to the actual case. The inherited dataset must resolve to `grid_shape: [32, 48]`, `coordinate_dim: 2` and stored order. Verify the mapping before setting the flag. This complete example selects workflow 2. **For workflow 1 remove only the geometry_path line.** With `inherit_base_config`, check the resolved dataset path, model and random-uniform sensor settings. The child supplies the physical measure.

```yaml
defaults:
  - _common/reconstruction.yaml
  - ../../../../configs/defaults/structured_domain_sss.yaml
stage: post_training
inherit_base_config: true
source_run: null
source_checkpoint: last.pt
dataset:
  augmentation: null
  grid_mapping_verified: true
  physical_measure:
    provider: structured_domain
    geometry_path: data/physical_geometry.h5
    metric: euclidean
    placement: node
    colocated: true
    units: m
    crs: local_cartesian_test_grid
rollout: {steps: 8, solver: euler}
optimization:
  epochs: 500
  sampling: random_epoch_subset
  train_fraction: 0.10
  steps_per_epoch: 12
  batch_size: 1
coherence:
  compute_budget: {batch_size: 1}
  families:
    topology:
      geometry: {grid_shape: [32, 48]}
  scalable_anchored_coherence:
    increment_position: {bins: [4, 4]}
    increment_displacements: [[100, 0], [0, 100], [200, 0], [0, 200]]
    spatial_fraction: 1.0
runtime: {plot_every_steps: 10, prefit_frame_chunk_size: 3}
evaluation:
  query_points: null
  generation_steps: 8
  batch_size: 1
  external_assessment: true
  preview: {enabled: false}
output: {experiment_name: Structured_Domain_Regional_SSS}
```

The profile fixes $\alpha=1$, native prefit, native field risk, unsmoothed native masked Shape and full-domain independent evaluation. Keep `coherence.prefit.point_count: native` and `optimization.multitask.fidelity_budget.selected_point_count: native`. Omit a rotating field complement. TRAIN prefit uses roughly $10\%$ of frames. Online training redraws roughly $10\%$ each epoch. For a larger TRAIN split, adjust both batch caps and updates per epoch to preserve exposure. See [case configuration](../README.md#44-compose-a-case-configuration).

```bash
# Set CASE to the case directory and SOURCE_RUN relative to that directory.
args=(--config configs/posttrain/domain.yaml --override "source_run=$SOURCE_RUN")
python "$CASE/run.py" post-train "${args[@]}" --check-support
python "$CASE/run.py" post-train "${args[@]}" --check-source
# Fresh training performs the TRAIN prefit and calibration automatically.
python "$CASE/run.py" post-train "${args[@]}" --stop-at-epoch 1
# For the same child, pass its saved directory as CHILD_RUN.
python "$CASE/run.py" post-train --resume "$CHILD_RUN" --stop-at-epoch 100
```

For the synthetic map and YAML above, the support check should find 1,536 storage slots, 1,460 valid sites, 1,290, 1,294, 1,232 and 1,240 eligible origins in listed lag order, and 16 occupied bins for each lag. This is a separate example from the timing fixture.

Before training, compare site and element counts, physical area, component count, lag-specific mass coverage, occupied regions and endpoint counts with the original mesh. The SOURCE check records actual model and valid query counts and paired replay drift. A grid model retains every internal slot. Only valid outputs enter the observations. A point decoder requests the sorted valid IDs. All fields, references and stochastic members share the plan. No additional rollout is needed for Scale.

For optional fractional training append `--override coherence.scalable_anchored_coherence.spatial_fraction=0.25` to the **fresh** argument list. This redraws stratified State samples and lag-specific origins every epoch, retaining every interpolation endpoint. The native topology and field risk still require all valid sites. There is no promised decoder speedup or unbiasedness for nonlinear scores. Inspect `metrics/training_coupling.jsonl` for draws, unique State sites, endpoint counts and Shape support. Always assess on full valid support.

### Plan host memory before rollout

Read `prefit_storage_estimate` in `--check-support`. Use the paired or generative member count appropriate to the SOURCE. This is a panel estimate before any extra TRAIN subset, excluding geometry, model activations, sorting, diagrams and allocator overhead. The reference and each member retain one compact FP32 panel. Shape also holds two native FP32 rasters and computes global moments in FP64. The [measured examples and scaling estimate](Structured_Domain_Verification.md#prefit-memory-and-replay) show why a small pilot cannot establish production capacity.

Set `runtime.prefit_frame_chunk_size` before the fresh run to limit the number of frames in a Shape projection or filtration block. The default is 8. Start at 1 on large coastal grids and budget the remaining panels separately. This setting leaves sample order, global reductions, SOURCE seeds and member pairing fixed. The SOURCE prefit separately rolls out one native grid or up to eight point-model frames per call. Increment calibration still reduces eight frames at a time. The `coherence.source_calibration.batch_size` setting governs separate field-risk and coherence calibration work. Spatial thinning leaves the native prefit unchanged.

### Common failures

| Symptom | Resolution |
|---|---|
| Conflicting field path or duplicate geometry | Remove the child field path. For embedded geometry omit the external path. |
| Ordered coordinates disagree | Regenerate from the original unmodified triples, after checking row order and landmark correspondence. |
| Nonpositive Jacobian or perimeter intersection | Check row and column order, coordinate projection and folds. Reorder every aligned array and verify SOURCE consistency before changing storage. |
| Missing positive area | Check the mask and control areas. A node in a thin channel may have no complete face. Supply justified positive weights for those sites. |
| Empty lag or unresolved TRAIN scale | Inspect visibility and physical units. Select a supported lag bank before fitting. A shorter step in a different direction can answer a different question. |
| Invalid sensor or missing valid measurement | Audit channel alignment, sensor manifests and time-varying wetness. Do not turn missing measurements into land. |
| Frozen identity differs | Restore the original dataset, mask, units and source or use a fresh child with new TRAIN artifacts. |
| Memory pressure | Reduce matched batch caps and preserve epoch frame coverage. A smaller spatial fraction does not shrink native Shape. |

## Independent assessment

Cache matched conditions from about $10\%$ of VALIDATION. Use arrays in **model units** and original storage order, with shapes $[B,HW,C]$ and $[B,J,HW,C]$. For compact point predictions scatter the last spatial axis to `dataset.valid_sites` in the cache and fill unused slots with NaN. Keep actual sample IDs and member manifests for each model. This example expects one NumPy archive with separate ID arrays and scalar string metadata. Use `paired` for a deterministic model or `conditional` for independent draws. Set `PANEL`, `CHILD_RUN` and a new `REPORT` directory in the environment.

```bash
python - <<'PY'
import os
from pathlib import Path
import numpy as np
from phycoflow_reconstruction.config import load_config
from phycoflow_reconstruction.data.factory import open_field_dataset
from phycoflow_reconstruction.evaluation.full_domain_sss import (
    load_observer, measure_full_domain, render_full_domain,
)
from phycoflow_reconstruction.evaluation.increment_panel import Prediction

run = Path(os.environ["CHILD_RUN"])
cfg = load_config(run / "resolved_config.yaml")
ds = open_field_dataset(cfg["dataset"], split="validation")
try:
    with np.load(os.environ["PANEL"], allow_pickle=False) as p:
        models = {
            k: Prediction(p[k], str(p[k+"_mode"]), str(p[k+"_manifest"]), tuple(p[k+"_ids"]))
            for k in ("SOURCE", "Child")
        }
        result = measure_full_domain(
            p["reference"], models, **load_observer(run, ds), dataset=cfg["case"],
            sample_ids=tuple(p["reference_ids"]), split="validation",
            distance_unit=ds.domain.units, include_field_mse=True, chunk_size=1,
        )
        render_full_domain(result, Path(os.environ["REPORT"]), before="SOURCE", after="Child")
finally:
    ds.close()
PY
```

For large arrays use separate memory-mapped files. The scorer gathers valid sites per condition chunk. It writes scores, signed increment diagnostics, observer IDs and PNG/PDF plots. Optional fieldwise member MSE uses the physical measure in squared model units and remains separate from SSS. Report physical-unit errors after the declared inverse transform. For field maps use the original mask and physical elements, avoiding interpolation across gaps.

## Physical construction and limits

The [structured provider](../src/phycoflow_reconstruction/coherence/structured_domain.py) defines the row-major map, planar coordinates, mask, masses, valid quadrilaterals and remaining grid links. A positive corner Jacobian and a simple outer ring rule out folds. Every valid horizontal or vertical link counts. A face requires four valid vertices. This is a declared observation complex on the sites, including when they are cell centers. A site mask cannot encode a wall between two adjacent valid sites. Supply a representation that resolves the wall or reject the case.

For nodal values, use $m_i=\sum_{K\ni i}\int_{[0,1]^2}N_i\det J_K\,d\xi\,d\eta$ over complete quadrilaterals. The bilinear map has affine determinant. Integrating the basis products gives a local matrix with diagonal, adjacent and opposite entries $4/36,2/36,1/36$ applied to corner determinants. This recovers tensor-product nodal weights on a rectangle. See [isoparametric integration](https://engcourses-uofa.ca/finite-element-analysis/one-and-two-dimensional-isoparametric-elements-and-gauss-integration/). For cell centers, use physical control areas from the data. The center lattice defines interpolation and topology. It does not extrapolate to outer half cells.

State uses $\mu_i=m_i/\sum_{j\in V}m_j$ on valid sites $V$. For a physical displacement $b$, keep origin $i$ only if the whole segment $[x_i,x_i+b]$ is covered by valid faces or links. A [spatial index](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.cKDTree.query_ball_point.html) retrieves candidates. Clip the segment against the oriented half-planes, merge parameter intervals and require coverage of $[0,1]$ within $10^{-10}$. A collinear channel edge can contribute. A segment that leaves a curved channel fails even if graph connectivity supplies a detour. Boundary contact along admissible elements is allowed. This conservative rule can reduce long-lag coverage near coasts. Inspect coverage before choosing physical lags.

Split each valid quadrilateral along its fixed $(0,0)$ to $(1,1)$ diagonal and use nonnegative barycentric weights on the containing triangle. Channels use linear interpolation on the edge. The [linear interpolation principle](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.LinearNDInterpolator.html) applies on supplied elements only. No unconstrained triangulation is used. The four-corner validity rule follows [ESMF masking practice](https://earthsystemmodeling.org/docs/release/ESMF_7_0_1/ESMC_crefdoc.pdf#page=81). Segment visibility is an additional physical requirement here. [Wrench and Parashar](https://arxiv.org/abs/2412.10053) illustrate how filling measurement gaps can distort structure functions. Physical barriers and temporal gaps have distinct meanings.

For eligible origins $V_b$, define $w_{bi}=m_i/\sum_{j\in V_b}m_j$, $p_{br}=\sum_{i\in V_b\cap r}w_{bi}$ and $\Delta_b z_a(i)=\sum_j h_{bij}(z_a(j)-z_a(i))$. The physical origin bins span the fixed coordinate bounds. With frozen TRAIN units $s_{ba}$, the regional coordinates are

$$
L_{br}^{ac}=\frac{\sum_{i\in V_b\cap r}w_{bi}\Delta_b z_a(i)\Delta_b z_c(i)}
{s_{ba}s_{bc}\sqrt{p_{br}}}.
$$

An empty region contributes zero. A displacement without support or resolved TRAIN variation fails. Self uses $a=c$, Mutual uses $a<c$. A single norm covers the weighted lag and region vector. Its projection onto $\sqrt{p_b}$ recovers the normalized global curve. Sampling keeps full-domain denominators. The [conditional score](Increment_Scale.md) compares measurements on individual members. Historical spectral metrics and filtered Spatial Scale remain independent diagnostics.

Shape uses the native vertex lower-star complex with both filtration signs. Diagonal-only contacts stay disconnected. The backend selects persistence pairs on finite valid vertices. An excluded vertex enters at infinity only for combinatorial bookkeeping. Births there are discarded, and finite births killed only there are essential. Domain holes and disconnected components can contribute essential classes with field-dependent birth values. They are distinct from finite field-induced features. No constant fill participates in calibration, no blur crosses land and no changing sparse cloud defines the topology. Shape retains its valid-vertex normalization. See [digital image constructions](https://arxiv.org/abs/2102.11397) and the [GUDHI cubical reference](https://gudhi.inria.fr/python/latest/cubical_complex_ref.html).

The manifest and checkpoint record `increment_sha256` for the complete frozen TRAIN calibration. Independent assessment checks it before scoring. The TRAIN file `increment_scale.pt` includes the structured stencils and regional normalization tensors. Their digest binds the coordinate maps, CRS, units, mask, area, connectivity convention, displacements and bins. Shape and State additionally bind the native projection and prefit. Use a fresh run for a changed geometry. Historical all-valid or selected-site artifacts retain their own identities. Mixing a sparse prefit into the new profile fails. The current adapter rejects time-varying masks, mixed field placement, masked periodic seams, inverted elements, unstructured connectivity, three-dimensional topology and sparse Shape on a masked domain. A future provider can supply a new `SpatialDesign` per geometry identity, with an explicit comparability rule for the frozen calibrations.

## CoastalBench checklist for Joseph and Alexis

1. Start with the [official distribution](https://github.com/spatialdatasciencegroup/CoastalBench) and the [geometry verification note](Structured_Domain_Verification.md). Choose a horizontal slice, field order, units and time alignment. Verify the mapping of velocities and vertical levels to the observation sites. Rotate vector components if required. Matching array dimensions alone cannot confirm colocation.
2. Preserve SOURCE inputs. Supply projected $x,y$ as `sss_geometry/xy` when model inputs use longitude and latitude or grid indices. Check distances, axis orientation and area against the ROMS metrics. Confirm whether $1/(pm\,pn)$ is appropriate for the exported sites. Keep ocean and river boundaries nonperiodic.
3. Review both `mask_rho` and `wetdry_mask_rho`. Use a documented permanent domain only if it answers the scientific question and is wet on every assessed condition. Audit lost area, islands, narrow channels and disconnected components. Do not derive the support from held-out target values. Reject moving-shoreline experiments that require condition-specific topology.
4. Check the normalizer and sensor manifest, then compare support diagnostics and a few hand-verified segments with the source mesh. Confirm memory for the TRAIN panel and full-resolution persistence on the target host. Run paired SOURCE replay, a short save/restore trial and a matched VALIDATION comparison before committing a campaign. No production CoastalBench training has been qualified.
