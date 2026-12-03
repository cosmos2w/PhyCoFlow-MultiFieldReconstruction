# Cached before/after State, Scale and Shape views

Use `scripts/visualization/coherence_comparison.py` to explain an already assessed comparison with physical reference/before/after maps, signed error panels, complete attraction/separation/fair-score bars, and optional saved descriptor views. The helper accepts arbitrary field names and units, structured 2D grids or unstructured 2D point clouds. Its public Python seam is `phycoflow_reconstruction.evaluation.coherence_comparison.render_cached_comparison`.

This is a CPU postprocessing tool. It does not load a model or dataset, fit an observer, run inference, select conditions, or evaluate State/Scale/Shape. It reuses the caller's frozen observer results. It computes only physical RMSE and finite-ensemble descriptive spread from the supplied single-condition fields. Follow the matched approximately 10% panel and TEST restrictions in [AGENTS.md](../AGENTS.md) when producing new upstream assessments; plotting existing selected cases does not authorize additional evaluation.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python scripts/visualization/coherence_comparison.py \
  --payload cases/example/runs/comparison/cache/selected_condition.npz \
  --metadata cases/example/runs/comparison/cache/selected_condition.json \
  --output-dir cases/example/runs/comparison/reports/Cached_Comparison_v1
```

The output directory must be new. `--fields tracer_fraction potential` optionally selects an existing subset. The helper writes paired PDF masters/PNG previews and `comparison.json` with the full definitions, input hashes, fieldwise errors and figure inventory. Generated payloads and raw renders belong to the DATA2 campaign, following [Experiment_Artifacts.md](Experiment_Artifacts.md); selected publication copies are ordinary files under `UpdatePlans/_Reports/`.

## NPZ arrays

Write a pickle-free NPZ with `np.savez(path, **arrays)`. One cache represents one predeclared displayed condition. Establish the identical sample, site order, physical coordinates, decoded units, reference, mask and member coupling before exporting either endpoint. A single shared reference/coordinate/weight array declares that match; the renderer cannot independently prove a custom export's lineage.

| Key | Shape | Meaning |
| --- | --- | --- |
| `reference` | `[N, C]` | Decoded physical reference at all supplied sites. |
| `before`, `after` | `[J, N, C]` | Physical members in the same site, field and member order. J1 must remain genuine J1; do not repeat a deterministic output to create an ensemble. |
| `coordinates` | `[N, 2]` | Coordinates of the declared 2D view, used verbatim. |
| `physical_weights` | `[N]` or `[N, C]` | Nonnegative physical masses/areas/volumes, with zero for excluded sites. Each field must have positive total weight. |
| `member_ids` | `[J]` | Unique integer/string identities of matched member draws, such as the saved noise seeds. |
| `grid_index` (optional) | `[H, W]` | Explicit structured layout: a permutation of all site indices. Both dimensions must be at least two. Missing or excluded physical sites retain zero weight; no adjacency is inferred. |

Additional arrays supply the optional cached diagnostics below. Finite fields are required on positive-weight support; masked sites may contain NaN sentinels. Coordinates and weights must remain finite. `physical_weights` defines the field masks and the physical measure together, avoiding an accidental switch to an unweighted pixel error.

For field `c`, each error panel displays `sqrt(sum_n w[n,c] * (display[n,c] - reference[n,c])**2 / sum_n w[n,c])` in that field's declared units. The display is the J1 prediction or the JN ensemble mean. `comparison.json` separately records `sqrt(E_member MSE)` and the mean-map RMSE. They are not interchangeable. JN RMS spread is the descriptive finite-ensemble population spread; it is not an unbiased member variance or signed-risk estimate. J1 spread is unavailable and separation must be exactly zero.

## JSON contract

The required metadata is small and independent of any dataset or campaign. This skeleton shows one illustrative score row per family; replace all sample identities, definitions, units and numbers with the saved comparison's declarations.

```json
{
  "schema": "coherence_comparison_v1",
  "sample_id": "selected_condition_17",
  "split": "validation",
  "selection": "SOURCE-only median error, fixed before repair outcomes",
  "physical_support": "positive native area weights; zero excludes exterior sites",
  "model_law": "same observation, endpoint operator and decoded field law at both endpoints",
  "endpoint_law_ids": ["sha256:frozen-output-law", "sha256:frozen-output-law"],
  "member_mode": "deterministic",
  "members_independent": false,
  "endpoint_labels": ["SOURCE", "Repaired epoch 500"],
  "field_names": ["tracer_fraction", "potential"],
  "field_units": ["fraction", "V"],
  "coordinate_labels": ["x [m]", "y [m]"],
  "view": {"kind": "native_2d", "description": "native sites with declared geometry"},
  "observer": {
    "identity": "sha256:existing-frozen-observer-identity",
    "fit_split": "train",
    "frozen": true,
    "definition": "same saved TRAIN-fitted State, complete Scale and Shape observers",
    "shape_domain": "declared masked 2D cubical raster and boundary convention"
  },
  "score_scope": "one displayed condition, not a population estimate",
  "score_sample_ids": ["selected_condition_17"],
  "scores": [
    {"family": "State", "label": "complete State", "units": "frozen State units", "definition": "saved paired Hilbert observable", "before": [1.0, 0.0, 1.0], "after": [0.8, 0.0, 0.8]},
    {"family": "Scale", "label": "complete expanded Scale", "units": "frozen Scale units", "definition": "saved complete Scale with its original block weights", "before": [1.2, 0.0, 1.2], "after": [1.1, 0.0, 1.1]},
    {"family": "Shape", "label": "PH", "units": "frozen PH units", "definition": "saved self and mutual PH observable including essential terms", "before": [0.7, 0.0, 0.7], "after": [0.6, 0.0, 0.6]}
  ],
  "diagnostics": []
}
```

For JN use `member_mode: "conditional"`, `members_independent: true` and every genuine saved member. This is the exporter's declaration of independent draws, not an independence test. `model_law` describes the matched endpoint/observation law and `endpoint_law_ids` identifies its independently checked declaration at each endpoint; unequal law identities are refused. Changed sampling laws or output policies need a separate scientifically justified comparison. Different J values and independently ordered endpoint arrays are rejected by the shared `[J,N,C]` contract.

Every score row requires the saved `[A, R, S]`, including positive separation, and validates `S = A - R` at the existing float32-scale tolerance (`rtol=2e-5`, `atol=1e-7`). Missing components are refused; they are never inferred from a total. Multiple rows per family can show self/mutual, finite/essential or position components. Units and weights remain those of the supplied observer; there is no cross-family sum, rescaling, ranking or invented training objective. Lower S is better; a higher R alone does not establish improvement. `score_sample_ids` and `score_scope` must identify whether the saved scores describe the displayed condition or an already evaluated matched panel.

## Intuitive cached descriptor views

Add optional `diagnostics` entries and their arrays to show the observable behind a score. All entries require `family`, `label`, `definition`, `member_scope`, `x_label` and `y_label`. Use the definition to state physical/transformed units, support, field/projection/band, boundary conventions and any omitted features. Member scope must distinguish a named member, a pooled member distribution, a distribution of the ensemble mean, or another saved reduction. The renderer does not substitute one for another.

For State CDFs or frozen projections, or Scale band-energy/spectral curves, use:

```json
{"family": "Scale", "kind": "curves", "label": "declared band energy", "definition": "already saved physical-support energy fractions in the frozen bands", "member_scope": "saved all-member expectation", "x_label": "wavenumber [1/m]", "y_label": "energy fraction", "x": "band_x", "reference": "band_reference", "before": "band_before", "after": "band_after"}
```

The four named arrays are finite one-dimensional vectors with the same length. The x vector is used verbatim; no binning, interpolation, FFT or new projection is performed. Optional `x_tick_labels` identifies categorical bands or saved persistence summaries. A Shape finite/essential/position summary can use the same curve form when that is what the cache contains.

For already cached finite persistence diagrams, use:

```json
{"family": "Shape", "kind": "diagram", "label": "self H0, finite features", "definition": "saved finite pairs on the declared masked raster; essential features are omitted from this view and remain in the complete A/R/S score", "member_scope": "matched saved member draw_0", "x_label": "birth [frozen units]", "y_label": "death [frozen units]", "reference": "diagram_reference", "before": "diagram_before", "after": "diagram_after"}
```

Each named diagram is a finite `[features, 2]` birth/death array with birth <= death. Feature counts may differ, including empty diagrams. Infinite/essential coordinates are refused by this view; export an explicitly labelled finite/essential summary instead. No diagrams are generated from fields and no distances are recalculated. Complete Shape A/R/S remains required even if a descriptor view omits essential or position features.

## Geometry and topology limits

With `grid_index`, maps use the supplied physical grid coordinates and masks. Without it, maps display colored points only. Point clouds and meshes do not acquire connectivity through this helper: there is no triangulation, remeshing, interpolation across holes or implicit graph construction. The helper accepts cached Shape observations from a declared upstream domain, but displaying them does not qualify that observer on a new geometry.

The current `FrozenCoherenceObserver` Shape implementation consumes its fitted, declared 2D raster/cubical topology contract. A graph, unstructured mesh, 3D volume or nontrivial manifold needs an appropriate separately implemented/frozen upstream topology observer or a justified predeclared map; this renderer does not provide one. It refuses 3D coordinate arrays. Export a chosen 2D `slice_2d` or `projection_2d` with its support and interpretation explicitly stated in `view.description`; that display does not turn a projected diagram into a valid topology score for the original 3D domain.

## Exporting current assessment caches

Reuse physical native rows and complete components already produced by the assessment path. Apply the row's saved normalization exactly once: `reference = truth_model[0] * normalizer_scale + normalizer_offset` and `members = members_model[:,0] * normalizer_scale + normalizer_offset`. Check both rows' sample identity, coordinates, physical masses, field order, reference, normalization and member seeds before combining them. Copy native physical masses, saved member identities, and original units; if units are unknown, label them explicitly as `dataset units (unit unspecified)` rather than inventing SI units.

For Round 12, State A/R/S is `per_condition[side][i].state_components`; complete expanded Scale is `.expanded_scale`. Shape A/R/S can be copied from saved `position.records[i][side][kind].ph_ARS` for self and mutual rows, or use the original saved weighted PH component sum while checking its S against `.scores.shape`. Keep observer normalizers and original weights explicit if exporting normalized scores. Use the existing hash-bound source/native-bank receipts and SOURCE-only figure selection; do not regenerate predictions to plot them.

`FrozenCoherenceObserver.score()` supplies immutable observer identity, member count, sample IDs, score definitions and totals. Its totals alone do not contain every family's complete A/R/S or descriptor curves; use saved assessment components and descriptors when available. If they were not recorded, omit a descriptor view, or explicitly plan a separate authorized upstream export. This plotting command must not quietly fill the gap by running a new assessment.

The focused tests in `tests/test_coherence_comparison.py` demonstrate fresh NPZ/JSON reload, structured and unstructured rendering, mask/weight semantics, mean versus expected-member RMSE, genuine J1 behavior, complete A/R/S validation and saved descriptor views. The R13 [visualization audit and worked examples](../UpdatePlans/_Reports/Coherence_Adaptive_Repair/Round_13/evidence/VISUALIZATION_AUDIT.md) reuse R12 caches without additional inference or observer scoring.
