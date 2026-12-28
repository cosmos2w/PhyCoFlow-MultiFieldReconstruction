# Full-domain SSS and spatial support

Physical coherence is measured on individual reconstructed states over their physically valid computational domain. Conditional scoring determines how these measurements are compared across deterministic and stochastic reconstruction models.

For a masked or curvilinear plane use the [structured provider and worked example](Structured_Domain_SSS.md). A static mask, physical coordinates, field placement and quadrature define the domain. For an unchanged SOURCE archive use [a separate geometry file](Structured_Domain_SSS.md#workflow-2-reuse-a-pretrained-source) with the original ordered coordinate identity. Embedded and external geometry use one provider. The sidecar path is excluded from the scientific geometry digest. The [CoastalBench check](Structured_Domain_Verification.md) shows why a time-dependent wet mask requires a separate decision.

A reconstruction and its observation grid are separate decisions. A native decoder may produce a complete state even when a loss inspects only a subset of sites. A point decoder may still need thousands of additional queries to measure a few thousand increments. Count the actual union of model sites, the State quadrature points, the Scale edges and the Shape cells separately.

## Default for new increment runs

**Use full spatial support for every reconstructed member.** Keep the independent sampling of TRAIN conditions and field queries. A point-query network and a grid-output network see the same physical quadrature. The [trainer](../src/phycoflow_reconstruction/training/post_training.py) evaluates all three families from one prediction per member, keeping the independent field-risk estimator and calibration settings separate.

Start with [the full-domain profile](../configs/defaults/regional_increment_sss.yaml), which selects `coherence.scalable_anchored_coherence.scale_objective: increment`. Declare `increment_displacements` in physical coordinate units and `increment_position.bins` in raw coordinate order. The candidate fixes $\alpha=1$. Choose regions with enough valid origins at the longest displacement to resolve the physical question. The [earlier profile](../configs/defaults/full_domain_sss.yaml) keeps its global behavior. For example, the following fragment assumes two verified, resolved displacements of one raw unit.

```yaml
coherence:
  scalable_anchored_coherence:
    enabled: true
    scale_objective: increment
    increment_displacements: [[1.0, 0.0], [0.0, 1.0]]
    increment_position: {bins: [2, 2], locality: 1.0}
    spatial_fraction: 1.0
```

### Bring a new dataset

1. Start with the [case template](../cases/turbulent_combustion/configs/posttrain/field_constrained_sss.yaml) and a compatible frozen SOURCE. Copy the structure and set the case's own field order, coordinate units, native measure, solver, observations, member law and TRAIN exposure. Choose Shape dimensions in height and width order, independent of the origin bins. See the [periodic example](#periodic-training-and-execution-options) for wrapping.
2. Leave both counts at `native` and declare the verified `dataset.grid_shape`. On complete rectilinear or periodic grids, if explicitly sampling either role, use an integer that fits the native grid. The risk selection plus any rotating complement must also fit. Prefit sites may overlap risk sites. Omit the complement and its reference law when field risk covers the grid. Leave the historical `compute_budget.point_count` out of new profiles.
3. Run the case CLI with `post-train --check-support` using the same configuration and SOURCE as [the launch command](../README.md). Read the native count, prefit and risk counts, eligible edges, occupied regions per lag and first-epoch draw. This check opens TRAIN and constructs the geometry without fitting or loading model weights. Investigate missing regions and verify physical orientation and units against the dataset. A matching support hash alone cannot verify those choices.
4. Run `--check-source` separately to verify model execution. Fit the new observer on TRAIN. Keep identical observer artifacts across endpoints in the [cached comparison](Increment_Scale_Postprocessing.md#full-domain-state-scale-and-shape-from-one-cache). Changing the support, binning or displacement bank defines a new comparison.

### Native fitting and compatibility

| Stage | Spatial support for a fresh regional profile | TRAIN conditions |
|---|---|---|
| State direction selection | All sites with physical masses for projected SOURCE and reference occupations | One reproducible random $10\%$ panel |
| Scale units | All admissible native origins for each displacement and field, FP64 reductions with the frozen floor | Every tenth TRAIN frame |
| Shape transform and pooled persistence scales | Same physical overlap, periodic blocks or native masked complex and boundary conventions used online | Same fixed panel as State |
| Online SSS and member-MSE field feedback | Full native endpoints, one independent field-risk setting | Redraw $10\%$ per epoch |
| Matched assessment | Full native observations and field errors with one common frozen observer | Normally a matched $10\%$ of VALIDATION |

The fixed TRAIN panels can have different IDs. Full spatial support does not change their sizes. The State direction bank and finite Shape raster still limit what can be detected. TRAIN Shape grids are projected in condition chunks and reused for calibration. The spectral family slot is retained for dispatch. New native runs fit no spectral basis. Use separate fitted artifacts for spectral diagnostics.

The `native_state_shape_v1` prefit binds the native quadrature, projection, calibration inputs and version. A requested incompatible prefit fails. Start fresh without imported artifacts when switching from old support. An integer `coherence.prefit.point_count` selects the historical fitting algorithm including its own raster and spectral dependency. Even a matching count alone cannot certify an identical projection. Keep old saved configurations for recovery. The earlier single `compute_budget.point_count` remains a replay option. On complete grids, for an optional field-only reduction, set `selected_point_count` to a smaller integer. A complement needs its matching `reference_law: training_selected_complement_v1`. Do not carry it into full-grid risk.

Omitting `spatial_fraction` in a fresh run selects $1$. A value $0<f<1$ requests a new quadrature each reporting epoch. In a fixed geometry, let $N$ count positive-mass sites and $N_b$ count supported origins for displacement $b$.

| Observable | Full domain | Fractional training |
| --- | --- | --- |
| State | All $N$ physical masses | $\lceil fN\rceil$ stratified draws on the mass CDF |
| Scale | Every valid origin at every lag | $\lceil fN_b\rceil$ draws on each lag's mass CDF plus the endpoint stencil |
| Shape on complete Cartesian or periodic grids | Physical overlap or periodic block projection | Reconstruct from the shared union before projection |
| Shape on structured domains | Masked native vertex complex | Retain all valid sites and links. Only State and Scale are thinned. |

The optional `condition_query_groups: 8` partitions conditions into balanced groups with independent uniform field queries shared across Scale and Shape. The default uses a single group. The spatial plan is common to every group.

All members, both sides of every comparison and the calibration probe use the same plan. [Runtime support](../src/phycoflow_reconstruction/training/spatial_observation.py) caches one plan, derives redraws from the absolute reporting epoch and query seed, and records a hash and actual counts in `metrics/training_coupling.jsonl` under `sss_spatial_support`. The manifest and checkpoint bind the policy and the complete Increment Scale TRAIN digest. Native `--check-support` also estimates panel storage. The optional `runtime.prefit_frame_chunk_size` limits temporary projection and filtration work without changing the physical support or the SOURCE rollout stream. A fresh SOURCE coherence calibration uses the first plan. Previously fitted directions and pooled persistence units can remain frozen, so changes in observer support need their own calibration review. Set `coherence.prefit.point_count` for the frozen TRAIN fitting geometry and `optimization.multitask.fidelity_budget.selected_point_count` for the selected native field-risk sites. The field-risk estimator can add a rotating complement. Each of these budgets is separate from the online SSS observation plan. Archived configurations with `compute_budget.point_count` retain their original sampling, binding and checkpoint recovery rules.

A fraction is an observation budget. The shared trainer generates native endpoints even when the observers take a subset. This preserves the stochastic law and supplies the field-risk sites. In the matched benchmark, the verified DeepONet and FFM adapters can restrict inference to the union, with FFM initial noise drawn on the native grid. GeoFNO generates the full field in both arms. For production, budget condition memory separately. The FFM benchmark uses four-condition microbatches, cached sensor features and chunked point queries with activation checkpointing disabled. Its memory use does not qualify a single simultaneous batch of 67 conditions.

Use full support for paired validation, including checkpoints trained with reduced observations. Keep masks, topology grid, field units and signed increment calibration common to both sides.

## Geometry contracts

* The automatic training path covers verified, all-valid, static, nonperiodic two-dimensional rectilinear grids in raw $x,y$ order. [SpatialDesign.rectangular](../src/phycoflow_reconstruction/coherence/spatial_support.py) uses physical overlap, including on nonuniform axes. Sparse IDW needs at least four sites spanning two dimensions. A draw with insufficient support fails explicitly.
* [periodic_lattice_design](../src/phycoflow_reconstruction/coherence/periodic_support.py) accepts explicit periods, grid-aligned displacements and a dividing Shape lattice on a doubly periodic uniform grid without duplicated endpoints. It wraps origins and endpoints and uses periodic distances for interpolation, followed by block averages at fixed locations. The corresponding persistence calculation must use periodic connectivity. The [periodic profile](#periodic-training-and-execution-options) uses this same design for TRAIN calibration and runtime scoring.
* [StructuredDomain](../src/phycoflow_reconstruction/coherence/structured_domain.py) supplies the third automatic path for static nonperiodic structured HDF5 planes. The provider clips complete physical segments against admissible elements, binds the native mask to cubical persistence and keeps exact topology and field risk at every fraction. Apply the same declared placement and physical support to every field.
* For other meshes the lower-level API accepts `SpatialDesign(mass, cells, weights, None, geometry, valid_mask=..., cell_valid_mask=..., project_sparse=...)`. Projection indices are global native IDs at construction. The sparse callback takes sorted native IDs and returns local indices and nonnegative weights on the original raster rows. Valid rows sum to one and excluded rows carry zero mass. Pass the physical cell mask to the topology computation. Mesh element containment, connectivity and barrier checks belong to the case provider. Refuse sparse mode without a validated projector.
* For future changing-support implementations, construct one design per geometry and valid-region identity and gather each plan by that identity. The fixed-grid trainer does not infer this binding. Compare only matched regions at a common set of lag weights. The [sampling tests](../tests/test_spatial_plans.py) cover masked support and disconnected regions. [Periodic tests](../tests/test_periodic_support.py) cover seam crossings and arbitrary native order.

These explicit providers expose the same `plan(fraction, epoch, seed=...)` interface. Automatic training supports the first three geometries. Apply `plan.sites` before using its local State IDs, Scale edges and Shape rows. For evaluation on compacted domains pass the same compact field order and `plan.edges` to the [increment panel](Increment_Scale_Postprocessing.md).

## Historical fixed-query path

The [post-training loop](../src/phycoflow_reconstruction/training/post_training.py) uses `_selected_coherence_batch` followed by `_rollout_coherence_members`. For structured models, `fixed_shared` builds one seeded subset, predicts a native member, then gathers the selected field. The increment profile also retains each native member for Scale. In the point path the batch builder can supply the same fixed queries in advance. The separate local DeepONet increment campaign added a native pass for Scale. The [fixed-query implementation](../src/phycoflow_reconstruction/data/training_batches.py) regenerates the same sorted indices from the same seed. Increasing the number of epochs changes the conditions and field queries but does not rotate these spatial indices.

The fixed bank originally tied the physical measure, spectral geometry, Shape interpolation, calibration and conditional comparisons to one support. That makes historical comparisons reproducible. Its limitation is persistent spatial blind spots. Even with a dense decoder, sparse State sorting can be cheaper than native weighted quantiles. The extra gather also changes the observation being optimized. The incremental cost and distortion have to be measured together.

## Common target

For each geometry and valid region, define native control masses $m_i>0$ with $\sum_i m_i=1$. Compact masked sites out before constructing operators. Fix fields, units, coordinate order, boundary treatment, physical directions and distances, reference normalization, and the topology lattice. On the same condition, use exactly the same geometry and quadrature for the reference, all members and all member pairs. Apply the [conditional score](Increment_Scale.md) to measurements of individual states. Average over conditions outside this score. Keep field and sign queries on a separate random stream from spatial sampling.

### State

Use the empirical pushforward $\sum_i m_i\delta_{z_i}$ for each marginal and fixed projected field. For fractional training, partition the normalized cumulative site mass into $K=\lceil fN\rceil$ equal intervals. Draw one independent uniform location per interval and assign mass $1/K$ to its site. Sorting sites in a stable physical order can improve local balance. This is one instance of stratification. For the fixed-count benchmark, take a partition of physical volume with cell masses $a_k$ and normalized conditional site weights $P_{ki}$, such that

$$
P_{ki}\ge0,\quad \sum_i P_{ki}=1,\quad \sum_k a_kP_{ki}=m_i .
$$

Draw $I_k\sim P_{k\cdot}$ independently once per cell per reporting epoch and use $\sum_k a_k\delta_{z_{I_k}}$. The linear measure estimate is unbiased. Sorting, quantiles, distance and the final gradient are nonlinear. A repeated site retains every mass contribution even if the decoder evaluates it only once. On unstructured grids, compute overlaps from cell or dual volumes or partition a weighted adjacency graph into contiguous strata. Uniform in site index can overrepresent highly refined regions.

### Scale

For a physical displacement $b$, select supported origins first. Attach an edge to the physical endpoint, with precomputed barycentric or multilinear interpolation. Let $h_{bij}$ be its endpoint weights, $\pi_{bi}$ the normalized supported origin mass and $\Delta_{bi}z_a=\sum_j h_{bij}(z_{ja}-z_{ia})$. For Self and Mutual use the same signed product

$$
D_b^{ac}=\sum_i \pi_{bi}\Delta_{bi}z_a\Delta_{bi}z_c.
$$

Full support uses every valid origin. Redraw divides each lag's mass CDF into $K_b$ equal intervals and samples one uniform mass coordinate per interval. The average of those products estimates $D_b^{ac}$ without bias for fixed fields. Include all endpoint interpolation nodes and the sampled origins in the model query union. Keep the native TRAIN denominators, complete lag vector and lag weights fixed. Neither the norm of a noisy curve nor its gradient is generally unbiased. The outer [field query law](../src/phycoflow_reconstruction/coherence/query_sampling.py) is unchanged.

Use a stable physical ordering for the CDF. On an irregular domain, locate endpoints in valid elements, reject paths through excluded regions, and use only declared periodic identifications. Report valid mass, counts and achieved displacement per lag. If the region changes with condition, bind the geometry and sampler to the epoch, stable region identity and that condition's mask. Bucket compatible geometries. Never fill holes with zeros, silently move an endpoint to its nearest node, or compare two scores with different effective lag weights. With missing support, choose a common available lag set before comparison or report separate strata.

### Shape

Keep the physical cell boundaries, connectivity, filtration units and mask fixed for a given comparison. The full raster is $r_k=\sum_i P_{ki}z_i$. Every native cell contributes before the same persistent-homology computation. It measures the topology of this resolution-limited field. Computing persistence directly on $100\times403$ vertices would change both the scientific observable and its cost.

The simplest redraw uses $z_{I_k}$ as a noisy cell mean. A second estimator reconstructs the native field using all sites already required by State and Scale, then applies the same physical overlap operator. The combustion implementation uses four neighbors and inverse squared raw distance, exact at known samples. Neither estimator recovers full topology in expectation. Recomputing a persistence diagram after spatial sampling can create or remove critical points. Compare fixed maps under multiple draws against the full raster, including gradients and connected components. An irregular or changing mask needs a validated domain-aware projection and consistent topology on that region. Keep the masked complex or mesh fixed within a paired comparison. Do not apply the rectangular interpolation routine across barriers.

## Removing overhead without changing the target

1. Evaluate the union once per member. Gather from native decoder outputs directly. Use conditional feature caches for point models only when query restriction preserves the requested values. Test full versus subset outputs, observation clamps and gradients. Couple stochastic starts by native IDs.
2. Cache immutable overlap maps, edge indices, weights and TRAIN calibration by geometry. Share selected-field differences within a lag. Accumulate family derivatives through a single prediction boundary and call ConFIG once per optimizer batch. Never average independently scalarized microbatch directions.
3. Reuse the exact State sorts and CDFs across member comparisons. The existing [State owner](../src/phycoflow_reconstruction/coherence/state_compute.py) supports prepared endpoints. Native nonuniform weights require the actual merged CDF. Equal-rank matching is valid only for common equal masses.
4. On a complete rectangular grid the fixed physical overlap separates as $W_y Z W_x^\top$. Verify reductions, topology and derivatives before enabling an alternate floating-point execution order. Use the existing bounded `PHYCOFLOW_TOPOLOGY_WORKERS` setting for independent [CPU pairings](../src/phycoflow_reconstruction/coherence/families/topology/persistence.py) where measured to help. Cache reference pairs only for the same raster, mask and filtration. Preserve all persistence pairs and the existing objective.

## Matched development experiment

The [benchmark](../scripts/posttraining/spatial_benchmark.py) uses the [model adapters](../scripts/posttraining/spatial_models.py), [State and Shape owners](../scripts/posttraining/spatial_observers.py), [support plans](../scripts/posttraining/spatial_support.py) and [endpoint reuse](../scripts/posttraining/spatial_reuse.py). The comparison isolates SSS spatial support. It deliberately leaves out field-risk PI and online internal recalibration. The fixed State directions and pooled Shape scales come from a common DeepONet TRAIN/SOURCE prefit with historical sparse interpolation. The signed Scale denominators come from native TRAIN. These choices support within-model comparisons at a fixed calibration and do not establish performance under a recalibrated production policy.

Use the matched pretrained sources, eval mode with trainable weights, three ordered family gradients, FP64 ConFIG, AdamW and gradient clipping at one. DeepONet and GeoFNO use one paired endpoint. FFM uses two independent native-noise members and eight smooth Euler steps. The full and rotating paths share all 800 TRAIN frames per reporting epoch, 12 updates, batch cap 67, eight condition groups, field-query draws, sensor seeds and model-specific microbatch boundaries. The redraw uses 4,096 State draws and 4,096 directed edge rows divided across six lags. The topology lattice has $32\times128$ cells in every arm. Redraw applies once at each reporting epoch. The [summary tool](../scripts/posttraining/summarize_spatial_benchmark.py) checks shared exposures and model settings.

Compare mean completed-epoch wall time including data and update work. Account for plots, checkpoint writes, validation and cold startup separately. Use identical saved SOURCE maps to isolate spatial perturbations. Keep early learning traces as descriptive history. The decision depends on measurement distortion and cost. Compute fieldwise RMSE on the same first 100 VALIDATION frames at full support and keep TEST locked. No sum of the three losses represents a ConFIG objective.

The shared spatial design accepts precomputed positive cell weights and increment stencils. The model, split and calibration adapters in this study are combustion-specific. Support for changing domains above is a design contract. It requires independent geometry checks for each dataset before training.

## Combustion decision

Use the full domain for the default repair. The comparison used one RTX 6000 Ada, six ten-epoch arms, plus four epochs for the separate uninterrupted and resumed replay. Each training arm covered 5,173 distinct TRAIN frames in 8,000 objective-bearing visits. The timings are means over complete epochs. The fixed-count redesign averaged 12,753 unique model sites per epoch after adding endpoints. GeoFNO always decoded 40,300 sites. The last two columns use identical saved SOURCE fields on 100 VALIDATION conditions with four spatial draws.

| Model | Full s/epoch | Fixed-count redraw s/epoch | Full cost ratio | One-site Shape bias | Fractional Shape bias |
| --- | ---: | ---: | ---: | ---: | ---: |
| DeepONet | 41.76 | 34.44 | 1.21 | +98.22% | +0.51% |
| GeoFNO | 69.32 | 63.78 | 1.09 | +98.04% | +0.94% |
| FFM | 240.86 | 122.09 | 1.97 | +78.97% | +0.11% |

One-site Shape uses the fixed-count training raster. Fractional Shape uses $f=0.1$ per lag, reconstructing from an average of 29,817 distinct sites, or 74.0% of the native grid. Its mean raster-gradient cosines against full support were 0.903, 0.878 and 0.830 respectively. This second control used cached predictions and carries no training-time estimate. Full FFM cost was driven mainly by reverse computation, which rose from 65.17 to 162.52 seconds per epoch. SSS observation forward time increased from 40.61 to 41.55 seconds. Preserve condition microbatching before changing the physical target.

The pilot did not constrain field errors. Full-domain DeepONet field RMSE rose by 16.45% to 33.36% across the five fields. Keep the field controller in subsequent repair work. GeoFNO validation was recovered on CPU after the neural-operator metadata key prevented initial loading. All learned tensors were verified on both checkpoints. No TEST panel was opened.

The local campaign index is `cases/turbulent_combustion/runs/02_Posttrained/_Campaigns/SSS_Spatial_Support/README.md`. The decision note under `reports/paired/` includes per-field changes, timing breakdowns and spatial controls. The immutable attempt is `matched_20261225T030626Z`.

## Periodic training and execution options

The [periodic training fixture](../tests/test_spatial_observation.py) uses four endpoint-free coordinates per axis with raw pitch one. The fragment below overrides an increment profile with an existing two-dimensional dataset, verified grid mapping and fixed geometry. It illustrates the difference between raw periods and the normalized periods used in family prefit.

```yaml
dataset:
  augmentation: null
  physical_measure: {provider: uniform_periodic_grid, periods: [4, 4]}
coherence:
  families:
    topology:
      geometry:
        periodic: true
        periods: [1.3333333333333333, 1.3333333333333333]
        antialias_downsample: true
        grid_shape: [4, 4]
  scalable_anchored_coherence:
    increment_displacements: [[1, 0], [0, 1]]
    increment_position: {bins: [2, 2], locality: 1.0}
```

The periodic adapter also accepts a third, constant coordinate column. Keep the original model input and specify two physical axes for bins, lags and periods. Explicit `augmentation: null` in the incremental child disables inherited SOURCE augmentation on the fixed domain. A genuinely varying third axis requires its own observer. For $n$ equally spaced nodes on a min-max normalized axis the normalized period is $n/(n-1)$. Supply raw periods and displacements in active coordinate order. Shape uses height then width and must divide the native lattice. Keep periodic connectivity on both axes. Only the integer-count compatibility prefit builds a legacy spectral family on selected sites. Use an explicit periodic graph prefit with fewer neighbors than sites when sparse periodic triangulation is inconsistent. That graph does not define the increment score. The [physical measure](../src/phycoflow_reconstruction/data/physical_measure.py) checks the complete lattice and assigns equal cell masses. The lower-level measure and FFT also support one and three active axes. Automatic SSS training here covers two axes.

For GL-RBF/CQ with the RFF prior in evaluation mode, `optimization.rollout_execution.condition_chunk_size` splits conditions while keeping the same full-batch random coefficients for each member. Use a direct adapter, final clamp and `hard`, `endpoint` or `endpoint_smooth` consistency. For Latent FM, `optimization.rollout_execution.checkpointing: true` recomputes velocity activations during backward. These are optional memory controls. [Rollout tests](../tests/test_rollout_execution_parity.py) cover draws, endpoint agreement and derivatives. State shares interval weights across members. Shape shares the first matched physical-unit conversion with the reference. Neither change alters the spatial observation.
