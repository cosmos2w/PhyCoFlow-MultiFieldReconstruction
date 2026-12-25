# Which spatial support does SSS measure?

A reconstruction and its observation grid are separate decisions. A native decoder may produce a complete state even when a loss inspects only a subset of sites. A point decoder may still need thousands of additional queries to measure a few thousand increments. Count the actual union of model sites, the State quadrature points, the Scale edges and the Shape cells separately.

## Audit of the existing path

The [post-training loop](../src/phycoflow_reconstruction/training/post_training.py) uses `_selected_coherence_batch` followed by `_rollout_coherence_members`. For structured models, `fixed_shared` builds one seeded subset, predicts a native member, then gathers the selected field. The increment profile also retains each native member for Scale. In the point path the batch builder can supply the same fixed queries in advance. The separate local DeepONet increment campaign added a native pass for Scale. The [fixed-query implementation](../src/phycoflow_reconstruction/data/training_batches.py) regenerates the same sorted indices from the same seed. Increasing the number of epochs changes the conditions and field queries but does not rotate these spatial indices.

The fixed bank originally tied the physical measure, spectral geometry, Shape interpolation, calibration and conditional comparisons to one support. That makes historical comparisons reproducible. Its limitation is persistent spatial blind spots. Even with a dense decoder, sparse State sorting can be cheaper than native weighted quantiles. The extra gather also changes the observation being optimized. The incremental cost and distortion have to be measured together.

## Common target

For each geometry and valid region, define native control masses $m_i>0$ with $\sum_i m_i=1$. Compact masked sites out before constructing operators. Fix fields, units, coordinate order, boundary treatment, physical directions and distances, reference normalization, and the topology lattice. On the same condition, use exactly the same geometry and quadrature for the reference, all members and all member pairs. Apply the [conditional score](Increment_Scale.md) to measurements of individual states. Average over conditions outside this score. Keep field and sign queries on a separate random stream from spatial sampling.

### State

Use the empirical pushforward $\sum_i m_i\delta_{z_i}$ for each marginal and fixed projected field. For a redraw, take a partition of physical volume with cell masses $a_k$ and normalized conditional site weights $P_{ki}$, such that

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

Compare mean wall seconds per completed epoch including data and update work. Account for plotting, checkpoint writes, validation and cold startup separately. For each component report first-three to last-three mean change, the sample standard deviation of adjacent differences divided by the epoch mean, and the count of increases. For ten epochs there are only nine adjacent differences. These diagnostics cannot establish convergence. Compare endpoint changes on a common full-domain panel of the first 100 VALIDATION frames and raw field RMSEs. Use identical saved SOURCE maps to isolate spatial perturbations. TEST remains locked. No sum of the three losses represents a ConFIG objective.

The shared spatial design accepts precomputed positive cell weights and increment stencils. The model, split and calibration adapters in this study are combustion-specific. Support for changing domains above is a design contract. It requires independent geometry checks for each dataset before training.
