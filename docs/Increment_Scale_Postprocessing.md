# How does Scale change with separation?

Compare the size of changes within each field and the signed products of changes between fields. Start with the individual reconstructed states, then compare models on the same conditions. The [Scale definition](Increment_Scale.md) gives the physical operator and conditional score.

## What belongs in a comparison?

| Question | Evidence |
| --- | --- |
| Does a field change by the right amount? | Self curves for each field, with reference values at the same physical displacements |
| Do two fields change together or in opposite directions? | Mutual curves with a visible zero, member errors and sign counts on common support |
| Does the conditional prediction improve? | Paired change in the complete curve score, with attraction and separation shown separately |
| Does it preserve the actual field? | The corresponding native field RMSE and independent physical readouts from the parent assessment |

For query $q=(a,c)$, the global panel stores $V_{qb}=D_b^{ac}/(s_{ba}s_{bc})$ before weighting. Each member contributes its own curve. Only the distance uses $\sqrt{\lambda_b}V_{qb}$. Averaging fields before measurement can erase fluctuations. Pooling different conditions as ensemble members changes the question.

Scores use the [shared implementation](../src/phycoflow_reconstruction/coherence/increment_scale.py). For a deterministic reconstruction use `paired` with one member. For a stochastic reconstruction use `conditional` with $J\ge 2$ independent draws per condition and the fair separation denominator $J(J-1)$ over unordered member pairs. Repeating a deterministic map or grouping dependent solver states does not supply independent draws. Each available group receives equal mass. With one field, Self receives all the mass. With sampled queries, the group estimates include the recorded sampling weights exactly once. Individual query rows show unweighted scores.

Compare changes within each dataset using matched conditions, preprocessing, masks, directions, physical units and frozen TRAIN scales. Keep the evaluation panel, member design and query bank fixed across checkpoints. Record the split, normally a reproducible $10\%$ VALIDATION subset for development. Keep TEST locked. Report the coverage and the physical meaning of the displacements per dataset. Differences in support, calibration, fields or displacements preclude a common numerical leaderboard.

## Create a panel from saved fields

The [panel API](../src/phycoflow_reconstruction/evaluation/increment_panel.py) accepts a reference array with axes $[B,P,C]$ and predictions with axes $[B,J,P,C]$. These are conditions, members, sites and ordered fields. Supply fields in the coordinates used for calibration. The caller owns the sensor conditions, member identities and independence, coordinate mapping and split selection. Model sample IDs must match the reference order. Input maps can be sliceable arrays on disk. The CPU path measures chunks in FP64 and retains the small curves.

The example expects existing maps and the corresponding frozen calibration for a complete periodic grid. The array axes are ordered as $y,x$ with $x$ varying fastest. The two displacements have equal length on this square lattice.

```python
from phycoflow_reconstruction.coherence.query_sampling import full_target_query_batch
from phycoflow_reconstruction.evaluation.increment_panel import (
    Lag, PanelSpec, Prediction, measure_increment_panel, periodic_grid_geometry,
)

geometry = periodic_grid_geometry((192, 192), [(0, 8), (8, 0)])
spec = PanelSpec(
    dataset="Brusselator", split="VALIDATION", sample_ids=tuple(reference_ids),
    fields=("u", "v"), units=("1", "1"), support="Uniform periodic grid, x fastest",
    train_calibration=calibration_id, distance_unit="domain units",
    lags=tuple(Lag(axis, 8 * 20 / 192, 0.5, 192**2) for axis in ("x", "y")),
    queries=full_target_query_batch(2),
)
models = {
    "Deterministic": Prediction(deterministic[:, None], "paired", model_id, tuple(deterministic_ids)),
    "Conditional": Prediction(members, "conditional", member_seed_rule, tuple(conditional_ids)),
}
panel = measure_increment_panel(spec, geometry, train_scales, reference, models)
panel.save("panel.npz")
```

Use a new case-owned output path for the example. The scale array is ordered by lag and field. Its identity must bind TRAIN samples, preprocessing, stencils and tolerance. Use `rectangular_increment_geometry` for a complete nonperiodic Cartesian grid with cropped support and physical interpolation. For [structured masks and curvilinear grids](Structured_Domain_SSS.md#independent-assessment) load the frozen observer and retain its native site map. On other irregular meshes supply an explicit `IncrementGeometry` with verified origin masses, endpoint interpolation and barriers. A lag's origin count alone cannot establish the geometry. Never wrap a nonperiodic boundary. For a verified uniform periodic lattice, obtain the full native stencils from [periodic_lattice_design](../src/phycoflow_reconstruction/coherence/periodic_support.py) using `design.full().edges`. The [spatial support guide](SSS_Spatial_Support.md) describes masks, point order and the optional training fraction.

For many fields replace enumeration with a recorded `SharedQuerySampler(...).draw()` from the existing N-field framework. Use the same draw for the entire comparison. Unmeasured pairs remain absent. When only a few queries are sampled, interpret the result conditionally on that bank. Retain exact enumeration for small problems when affordable.

## Score or render a saved panel

For the current regional comparison, pass `position=observer["position"]` to `measure_increment_panel` with the corresponding `observer["design"].full().edges` and frozen scales, or use the [full-domain example](#full-domain-state-scale-and-shape-from-one-cache). The example above illustrates the global projection. The `regional_increment_panel_v1` archive adds the region axis $R$, ordered bins, locality and $\sqrt{p_{br}}$ for each lag. Unoccupied coordinates are stored as zero. Per-query scores take one norm across the entire weighted lag and region vector. Summary scores and paired differences keep this regional meaning. The lag curves and sign diagnostics use `panel.global_projection()`, which contracts each row with $\sqrt{p_{br}}$. A global archive cannot recover regional values. Recompute them from saved native members. Report the collaborator's filtered Spatial Scale separately on its declared support.

The pickle-free `increment_panel_v1` archive embeds the ordered specification and member manifests as JSON. It stores the reference as $[B,Q,L]$ and each model as $[B,J,Q,L]$, where $Q$ counts measured queries and $L$ counts displacements. The [comparison API](../src/phycoflow_reconstruction/evaluation/increment_comparison.py) exposes `compare_increment_scores(panel, before=..., after=...)` for summary rows and a per-condition iterator, and `lag_metrics(panel, name)` for descriptive diagnostics. Neither requires plotting. The [CLI](../scripts/visualization/increment_scale.py) writes all tables, PDF masters and PNG previews to a new directory.

```bash
python scripts/visualization/increment_scale.py --panel panel.npz \
  --before Deterministic --after Conditional --output-dir comparison
```

For an existing completed LatentFM milestone, use the dedicated adapter with the original assessment and baseline receipt available. It verifies hashes, query and lag order, sample IDs and member counts, and saves a reusable panel with SOURCE, the historical spectral child and the increment candidate. The same command works for each completed epoch by changing the two paths.

```bash
python scripts/visualization/increment_scale.py \
  --combustion-assessment "$ASSESSMENT_DIR/epoch_100/assessment.json" \
  --focus 'self U₁' 'self p' 'U₁–p' --output-dir "$REPORT_DIR/epoch_100"
```

The optional `--before 'Spectral epoch 2000'` compares both models on **increments**. Disclose differences in training age and recipe. No model runs, gradients, calibration fits or legacy cache writes occur during rendering.

## Read the output

* `frame_scores.csv` and `summary.csv` contain full-curve score, attraction and positive separation by condition and in aggregate. Changes are after minus before. The changes figure shows $\Delta S=\Delta A-\Delta R$ with the sign of the separation contribution already reversed. Lower scores are better. Increased separation alone does not establish useful diversity.
* `changes_*.png` aligns each query with its change in member MAE at each lag. Symmetric log scales retain small changes around zero. These errors do not sum to the energy score. Group rows have no per-lag score.
* `curves_*.png` shows means of measured curves by direction and physical distance. The vertical units are dimensionless TRAIN-calibrated products. A mean can conceal sign errors across conditions. The optional `--focus` limits only these panels.
* `lags.csv` reports signed bias, member MAE, MAE after averaging measured members within each condition, and mean within-condition population standard deviation when available. For Mutual, `resolved_reference_members` counts member comparisons with $|V_{ref}|>\epsilon$. Among these, `opposite` counts resolved opposite signs and `unresolved` counts $|V_{pred}|\le\epsilon$. Set `--sign-floor` in calibrated units before comparison. The default zero excludes exact zeros. With no resolved comparisons, a sign rate is unavailable.
* `comparison.json` records the specification, member counts, comparison order, query coverage, sign floor, interval settings and figure files. For a generic panel, intervals are omitted unless `--block-size` specifies equal contiguous blocks in sample order. The combustion adapter defaults to ten blocks of ten frames. Both use 10,000 paired resamples and pointwise $95\%$ percentile intervals. Check that blocks respect trajectories. The intervals omit query-selection uncertainty, multiple-comparison correction and between-training-seed variation.

## Transition and compatibility

The [existing comparison tool](Coherence_Visualization.md) continues to read `coherence_comparison_v1` and render physical maps and original descriptors. Historical spectral scores retain their original meaning. The four spectral diagnostics, State, Shape and independent signed physical tasks remain separate. An old aggregate spectrum cannot recover signed member increments. Reuse saved maps if the new curves are missing. Keep the two versioned outputs side by side until an explicit migration decision.

## Full-domain State, Scale and Shape from one cache

Use [full_domain_sss.py](../src/phycoflow_reconstruction/evaluation/full_domain_sss.py) with cached model-unit arrays in native order. Choose one observer run before comparing models. State and Shape retain that run’s prefit definition. Identify selected-site prefit explicitly when assessing historical runs on full spatial support. A regional panel from the same displacement bank does not establish identical prefit units for the other families. Its dataset must share the coordinate order, normalizer and fields of every input. A paired comparison can use the child run's frozen observer for both SOURCE and child. Cross-model comparisons require one common observer because State directions, Shape calibration and increment floors can differ. Historical fixed-site results use a different measurement.

```python
from phycoflow_reconstruction.evaluation.full_domain_sss import (
    load_observer, measure_full_domain, render_full_domain,
)
from phycoflow_reconstruction.evaluation.increment_panel import Prediction

observer = load_observer(observer_run, validation_dataset)
models = {
    "SOURCE": Prediction(source, mode, source_manifest, tuple(source_ids)),
    "Child": Prediction(child, mode, child_manifest, tuple(child_ids)),
}
result = measure_full_domain(
    reference, models, **observer, dataset=dataset_name, split="validation",
    sample_ids=tuple(reference_ids), distance_unit=coordinate_unit,
)
render_full_domain(result, new_output_directory, before="SOURCE", after="Child")
```

Use arrays with axes $[B,N,C]$ for truth and $[B,J,N,C]$ for predictions. Set mode to `paired` for one deterministic member or `conditional` for independent draws. Use a common validation panel and declared member manifests. The CPU scorer uses exact weighted State, all increment queries and exhaustive pooled Shape on the declared projection or masked native complex with unit internal coefficients. For structured masks keep original storage slots in the cache. The scorer compacts each chunk before arithmetic. Add `include_field_mse=True` for per-field member MSE in squared model units on the same valid physical measure. The output includes per-condition scores, separate mean panels, observer identities and reusable increment curves. Assess physical field errors separately. This API performs no model inference or checkpoint writes.
