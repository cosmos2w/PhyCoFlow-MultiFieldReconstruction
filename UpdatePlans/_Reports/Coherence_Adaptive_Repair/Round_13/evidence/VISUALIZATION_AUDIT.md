# Reusable coherence comparison audit

Adopt the cache-only comparison seam for future before/after figures. `src/phycoflow_reconstruction/evaluation/coherence_comparison.py` and `scripts/visualization/coherence_comparison.py` now accept a documented, dataset-independent NPZ/JSON cache, preserve decoded physical units and fieldwise physical weights, and show complete State/Scale/Shape attraction, positive separation and fair score. Optional saved descriptor views explain State distributions/projections, Scale spectra/bands and Shape finite persistence or supplied summaries. The interface and export correspondence are in [Coherence_Visualization.md](../../../../../docs/Coherence_Visualization.md).

The helper supports an explicitly supplied structured 2D grid or an unstructured point cloud. It never invents mesh connectivity or interpolates a field. J1 remains deterministic with exactly zero separation and unavailable member spread; JN retains all supplied independent members and distinguishes the displayed ensemble-mean RMSE from expected-member RMSE. Each plotted error panel carries RMSE from exactly the plotted prediction/reference and its positive physical weights. Saved observer A/R/S is checked for `S = A - R`, without replacing or recalculating the observer.

## Checks and scope

- The final focused run passed **28 tests** in **11.81 s**: `tests/test_coherence_comparison.py`, `tests/test_coherence_visualization.py`, and `tests/test_reconstruction_visualization.py`. The new helper contributes 19 tests, covering fresh NPZ/JSON reload, both geometries, field-specific masks and NaN sentinels, float64 displayed means with a cancellation-sensitive member example, J1 semantics, incomplete A/R/S refusal, cached descriptor displays, PDF/PNG output and non-overwriting output directories.
- Ruff passed for the three new Python files. CLI help and the file-based API were exercised. Tests and rendering used `phycoflow_env` with `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`; the cache exporter also set Torch CPU threads to one.
- Both R12 examples reuse the original SOURCE-only typical-condition selection, native prediction rows, normalization, native physical-area weights, matched member seeds, matching SOURCE-plan/child endpoint laws and saved State/Scale/Shape components. Input receipt and row hashes, identical references, coordinates, weights and normalization were checked before export. There was **no new inference, training, TEST access, observer fitting or population metric evaluation**.
- The selected eight figure pairs are ordinary publication files. Every PNG decoded, every one-page PDF master rendered, error-panel annotation text was checked, and all eight figures and the rendered Markdown audit were inspected. Portable Markdown links and a relocated export were checked; raw previews/HTML and render evidence remain DATA2-owned. The selected files and input hashes are indexed in [VISUALIZATION_DEMO_INDEX.json](VISUALIZATION_DEMO_INDEX.json).

The original seven-figure export/render used 5.445 wall seconds and 5.657 CPU seconds. Five short preparatory/render versions, including layout corrections and aligning the displayed mean's precision with its annotation, remain in the DATA2 campaign; their combined render cost was 27.094 wall seconds and 27.877 CPU seconds. These are CPU figure-production costs, separate from the historical R12 learning/assessment costs. Raw inputs, export sources, comparison inventories and receipts are local evidence under `cases/turbulent_combustion/runs/coherence_adaptive_repair/round_13/cache/Visualization_Export_R13_v5/` and `cases/turbulent_combustion/runs/coherence_adaptive_repair/round_13/reports/Cached_Coherence_Comparison_R13_v5/`.

## Worked examples

These R12 views are two selected conditions, not new population measurements or a cross-architecture ranking. The existing scientific decisions remain those of the R12 report. Unknown original field units are explicitly marked as unspecified dataset units. State and Scale below use their original raw saved units, without the report normalizers; Shape retains the saved weighted self/mutual finite/essential PH total. The generic example uses explicitly illustrative descriptor arrays and A/R/S values; it establishes the display interface, not scientific efficacy or a fitted observer.

| Figure | Content | Master |
| --- | --- | --- |
| 1 | R12 FFM J4 selected temperature field and physical errors | [PDF](../figures/comparison_r12_ffm_fields.pdf) |
| 2 | Same-condition FFM complete A/R/S | [PDF](../figures/comparison_r12_ffm_ars.pdf) |
| 3 | R12 Senseiver J1 selected temperature field and physical errors | [PDF](../figures/comparison_r12_senseiver_fields.pdf) |
| 4 | Same-condition Senseiver complete A/R/S with zero separation | [PDF](../figures/comparison_r12_senseiver_ars.pdf) |
| 5 | Illustrative unstructured field and physical errors | [PDF](../figures/comparison_illustrative_fields.pdf) |
| 6 | Illustrative saved complete A/R/S | [PDF](../figures/comparison_illustrative_ars.pdf) |
| 7 | Illustrative saved State, Scale and Shape descriptor relationships | [PDF](../figures/comparison_illustrative_descriptors.pdf) |
| 8 | Actual frozen descriptors for the existing R12 Senseiver J1 condition | [PDF](../figures/comparison_r12_senseiver_actual_descriptors.pdf) |

![R12 FFM J4 ensemble-mean temperature before and after repair, with weighted RMSE on each error panel](../figures/comparison_r12_ffm_fields.png)

Figure 1. On the existing SOURCE-selected condition `trajectory_000000:8034`, FFM temperature mean-map RMSE is 289.887 before and 301.266 after repair in unspecified dataset units; these field costs coexist with the Shape improvement below. [PDF master](../figures/comparison_r12_ffm_fields.pdf).

![Complete saved State, expanded Scale and Shape attraction, separation and score for the same R12 FFM condition](../figures/comparison_r12_ffm_ars.png)

Figure 2. The saved FFM Shape fair score falls while complete expanded Scale rises; the display preserves attraction and positive separation separately, illustrating why a fair-score gain does not alone establish field repair. [PDF master](../figures/comparison_r12_ffm_ars.pdf).

![R12 Senseiver J1 temperature before and after repair with weighted physical RMSE on the error panels](../figures/comparison_r12_senseiver_fields.png)

Figure 3. On the existing SOURCE-selected condition `trajectory_000000:8024`, Senseiver temperature RMSE is 301.085 before and 302.577 after repair in unspecified dataset units; this is its single deterministic output. [PDF master](../figures/comparison_r12_senseiver_fields.pdf).

![Complete saved State, expanded Scale and Shape scores for the same R12 Senseiver J1 condition with separation exactly zero](../figures/comparison_r12_senseiver_ars.png)

Figure 4. All three saved fair scores improve for this condition and separation remains exactly zero, making the J1 meaning explicit without manufacturing ensemble risk or spread. [PDF master](../figures/comparison_r12_senseiver_ars.pdf).

![Illustrative unstructured tracer-density point cloud before and after with supplied field masks and weighted RMSE](../figures/comparison_illustrative_fields.png)

Figure 5. The non-combustion illustration uses arbitrary field metadata and field-specific physical weights; the excluded fourth site is absent and no triangle, raster or interpolated region is created. Its supplied perturbations give displayed RMSE 0.8 and 0.2 kg/m^3. [PDF master](../figures/comparison_illustrative_fields.pdf).

![Illustrative cached complete State Scale Shape A/R/S values used solely to demonstrate the generic input contract](../figures/comparison_illustrative_ars.png)

Figure 6. These explicitly illustrative A/R/S values test the common rendering contract and are not measurements of the synthetic field's observer or any trained model. [PDF master](../figures/comparison_illustrative_ars.pdf).

![Illustrative supplied State marginal CDF, Scale band-energy profile and finite Shape persistence diagram shown against reference before and after](../figures/comparison_illustrative_descriptors.png)

Figure 7. The helper plots supplied descriptor coordinates and values directly: State's distribution, Scale's band balance and Shape's finite birth/death relationships can be inspected without rerunning their transforms. These illustrative finite diagrams omit essential features explicitly; a real complete Shape score must retain its declared essential/position terms. [PDF master](../figures/comparison_illustrative_descriptors.pdf).

## Actual frozen descriptor export for the existing condition

![Actual weighted temperature marginal CDF, frozen Scale self log-power coordinates and finite H0 persistence diagram for the existing Senseiver J1 condition](../figures/comparison_r12_senseiver_actual_descriptors.png)

Figure 8. For the same condition as Figures 3–4, the frozen small-band temperature log-power coordinate moves from 17.069 before repair to 18.189 after repair, toward the reference value 18.570; native temperature RMSE still rises from 301.085 to 302.577. The State CDF and finite H0 diagram show direct observable relationships without replacing the saved complete A/R/S. Essential terms are explicitly omitted from the plotted finite diagram. [PDF master](../figures/comparison_r12_senseiver_actual_descriptors.pdf).

This export uses only `trajectory_000000:8024`, ordinal 24, which R12 already selected from SOURCE. It loads the saved deterministic J1 SOURCE and epoch-2000 outputs on the original **4,096 selected observer sites**. Figures 3–4 retain the original native field display and saved scores. The native map has 40,300 sites; its values restricted to the selected sites differ from the separately saved selected outputs by at most `9.12e-6` model units, so this export uses the original selected outputs and does not silently substitute the native restriction. References, coordinates, physical masses, normalization and member identity match exactly between the descriptor endpoints.

The observer and its compiled target reload through their original validation checks in the preserved R12 execution capsule at Git commit `d787ecfe91819f9bce026035943825d1090475fa`; all capsule source files were checked against that Git tree. No dataset or model is loaded, no observer is fitted, and no score or distance method is called. The single-condition transforms are newly exported for display; this is not a new population assessment. The generic R13 renderer reads the resulting NPZ/JSON without computing these transforms. The recorded successful export/render used 2.714 wall seconds and 2.877 CPU seconds, excluding interpreter imports, with one CPU thread.

| Display | Exact frozen meaning and omitted content |
| --- | --- |
| State | Original physical-area weighted marginal CDF of temperature in model units; exact endpoint sorts and masses, plotted at the union of observed levels with duplicated left/right limits. Other fields and mixed projections are omitted. The re-extracted reference sorts/CDFs match the original compiled target exactly. |
| Scale | Temperature coordinates of the existing `log_power_self` descriptor: `log1p(sum_k filter[b,k]^2 * coefficient[k,T]^2 / power_floor[b,T]) / (relation_self_scale[b,T] * sqrt(15))`. All basis, piece means, masses, filters and TRAIN calibration are loaded unchanged. The three band wavelengths are 1.5, 0.45 and 0.15 in unspecified dataset length units. Signed, joint, mean, rho and third-order terms are omitted. The re-extracted reference descriptor matches its compiled target exactly. |
| Shape | Existing positive-temperature self query, query index 11; nonperiodic vertex lower-star cubical persistence over F2, on the frozen 32×128 `sparse_idw_then_physical_cell_overlap_v1` raster. The saved upstream raster deliberately includes its fixed sparse interpolation; the renderer creates none. Temperature uses the frozen TRAIN mean −0.0067215822 and scale 1.0207780431. All 95/98/136 positive-persistence finite H0 pairs for reference/SOURCE/child are retained. One essential H0 feature per endpoint is omitted from the figure and retained in the receipt, with birth values −0.93180144/−0.92890388/−1.32012916. H1, negative-temperature, other-field, mutual and position terms are omitted. Pair counts or this one diagram do not reconstruct the complete Shape score. |

The frozen observer SHA256 is `6b87cbf36ce77c8f87315e9216e8c5273b03ca9fadc785d23b7745cc3754c819`; the compiled reference cache SHA256 is `583a8b97eca585b555ae10f668fb12fd297bd21a36a8f504a1d088582bfc55c8`. The core artifact remains `5bec44a8706e0e202222c857021f5514185962e9c7246a05c084fec0f63a4326` and its TRAIN normalizer remains `50c5e65e563fee03f4c15df336e064753981f8555a06e7465a4722553b3746f1`. Exact source, row, artifact, transform, raster and output identities are recorded under `actual_descriptor_export` in [VISUALIZATION_DEMO_INDEX.json](VISUALIZATION_DEMO_INDEX.json); raw arrays, source and receipts remain DATA2-owned under `round_13/cache/Actual_Descriptor_Export_R13_v1/` and `round_13/reports/Actual_Cached_Descriptors_R13_v1/`.

The current R13 ordinary artifact loaders were also qualified once on these same frozen inputs after their narrow historical-source compatibility repair. All **18 NPZ arrays match the R12 capsule exactly in dtype and value**, and all **15 identity fields match**, including the observer/cache IDs, Shape query/domain, finite pairs, omitted essential births and Scale coordinates. All **23 frozen input files retain their original hashes**. This current-loader extraction/render took 5.374 whole-process wall seconds and 5.580 CPU seconds, with one thread and no inference, fitting, score or population evaluation. Exact source hashes, the complete parity inventory and timings are indexed under `actual_descriptor_export.current_loader_qualification`; raw evidence is in `round_13/reports/Actual_Cached_Descriptors_Current_R13_v1/`. This qualifies real historical-artifact compatibility for this cached condition; it adds no learning claim.

## Material limitations and disposition

The renderer verifies format, member count, matching endpoint-law IDs, declared support and A/R/S identities; a custom export still owns its matching model/observation law, real draw independence, observer lineage and units. The R12 single-condition examples retain their upstream matched assessment contract, including the historical FFM SOURCE provenance. They cannot establish population efficacy.

The additional real export demonstrates one named descriptor subset per family for one existing condition, alongside the fully illustrative schema example. It establishes neither a complete descriptor atlas nor population efficacy. The current frozen Shape observer's declared 2D raster/cubical domain does not automatically qualify a graph, mesh or 3D topology study. Such a study needs an appropriate upstream frozen observer or a justified map; this helper supplies neither a new topology domain nor an unannounced projection. Three-dimensional coordinate arrays and infinite persistence coordinates are refused; documented explicit 2D views and labelled finite/essential summaries are the supported alternatives.

Adopt the reusable visualization interface and close this engineering task. The figures introduce no new scientific adoption claim.
