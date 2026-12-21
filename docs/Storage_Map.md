# Project storage map

The original DATA2 migration took place on 23 November 2026. The combustion catalog was created on 11 December and its physical run directories were consolidated on 12 December 2026. Measurements and cleanup decisions from the original migration are recorded locally in `UpdatePlans/_Reports/Project_Organization/report.md`. The current storage rules are in the [artifact guide](Experiment_Artifacts.md).

The HOME checkout is `/home/wanglz/Desktop/src/PhyCoFlow/Proj_MultiFieldReconstruction`. The physical bulk-storage owner is `/data2/wanglz/PhyCoFlow-MultiFieldReconstruction`. Git distributes reusable source, configurations, contracts, catalog documentation and the shared manuscript foundation. The foundation includes four chapters and the selected background and post-training results bundles. Development material under `UpdatePlans/` stays in the local checkout.

| HOME path | Ownership and actual location |
| --- | --- |
| `src/`, `configs/`, `scripts/`, `tests/`, `tools/`, `.github/` | Ordinary tracked code and development tools; runtime outputs belong in DATA2 |
| `cases/<case>/` | Thin case code, configuration and diagnostics source |
| `cases/<case>/runs` | Ignored symlink to DATA2 `cases/<case>/runs`; includes checkpoints, complete histories, ten-epoch curves, raw assessment, operations and failed attempts |
| `datasets/` | Tracked schemas/catalogs and ignored local payload links; datasets retain their existing physical owners below |
| `UpdatePlans/_Plans/` | Ordinary reviewed plan reading copies; closed plans under collection-owned `_bk/` |
| `UpdatePlans/_Reports/` | Ordinary reviewed publication bundles with colocated figures/evidence summaries; closed reports under collection-owned `_bk/` |
| `docs/` and `ModelExplain.md` | Maintained engineering and method reference documentation |
| `UpdatePlans/_Plans/Coherence_Adaptive_Repair/_bk/Legacy_Source_Contracts/` | Small retained original scientific contracts and local campaign aliases; reading copies live in the plan library |
| `UpdatePlans/_Plans/_bk/Legacy_Aliases/CoherenceComputeEnhancement_20261106` | Ignored alias to DATA2 `_bk/research_collections/CoherenceComputeEnhancement_20261106` |
| `UpdatePlans/Coherence_Manuscript_Foundation` | Ordinary directory with four shared chapters, the two premise bundles and the [manuscript index](../UpdatePlans/Coherence_Manuscript_Foundation/00_Overall/README.md) |
| `_bk/legacy_sources/LegacyCoherence` | Archived local alias to DATA2 `_bk/research_collections/Legacy_LegacyCoherence`; the old root entrance is retired |
| `_bk/legacy_exports/reports`, `_bk/legacy_exports/figures` | Archived local aliases to the DATA2 historical exports; the old root entrances are retired |
| `cases/turbulent_combustion/diagnostics/ExampleVisual/.work` | Ignored alias to DATA2 `_bk/diagnostics/ExampleVisual_Work` |
| `UpdatePlans/_Reports/_bk/Retired_Local_Aliases/` | Four archived historical review aliases; no review alias remains at the repository root. Read ordinary files in the report library. |
| `UpdatePlans/{_Plans,_Reports}/_bk/Legacy_Aliases/` | Twenty-four archived old flat aliases; maintained reading links use the ordinary `Legacy_Local_*` archive copies |

The intended DATA2 structure is:

```text
PhyCoFlow-MultiFieldReconstruction/
  README.md                         physical storage navigation
  cases/<case>/runs/
    README.md                       current and historical run index
    01_Pretrained/                  combustion base endpoints and snapshots
    02_Posttrained/                 combustion candidates and working campaigns
    03_Archive/                     combustion history by campaign and round
    <campaign>/                     physical campaign layout in other cases
      configs/ operations/ sources/ runs/ artifacts/ assessment/ reports/
      _bk/ cache/                   closed material and explicitly disposable caches
    _bk/README.md                   historical inventory; path-bound originals retain their locations
  datasets/<case>/<version>/        new project-owned dataset versions
  operations/migrations/<task>/     inventories, checksums and migration receipts
  reports/
    <standalone-collection>/         non-campaign generated reports
    _bk/                            retained historical exports
  _bk/
    research_collections/            exact historical plans, reports and source snapshots
    diagnostics/                     retained one-off diagnostic work
```

Existing DATA2 `artifacts/coherence_adaptive_repair/`, `experiments/LPCAccel_20261022_01a16674/`, and the dated `coherence-compute-enhancement-round*/` collections remain at their recorded locations. Their path-bound originals are catalogued as legacy material; moving them again would break provenance for no additional HOME-space saving. Existing `archive/` folders likewise retain their literal names. `_bk` is the name for new archive organization, not an instruction to rename frozen receipts.

All five case run roots reside on DATA2. In turbulent combustion, use `01_Pretrained/` for native campaigns and exact base endpoints, `02_Posttrained/` for nominated repairs and their working campaigns, and `03_Archive/` for historical models, diagnostic controls and manuscript evidence. The archive indexes Adaptive Repair Rounds 1–13 and the older computation rounds. `03_Archive/Legacy_Path_Map.tsv` records every relocated root and the legacy symlinks required by maintained executables. The local root README gives the exact model roster and frozen SOURCE paths. [Combustion run catalog](../cases/turbulent_combustion/Run_Catalog.md)

Dataset ownership is separate from the run migration:

| Catalog entries | Existing physical owner | Disposition |
| --- | --- | --- |
| Brusselator, Kolmogorov, KS, mass-transport demo | `/data/wanglz/PhyCoFlow/datagen/processed/` | Existing external data owner retained; catalog links verified |
| Two turbulent-combustion HDF5 files | Sibling project `../0_demo_TurbulentCombustion/Dataset/` on HOME | Outside this checkout and potentially shared; retained for owner/dependency review rather than silently moved |
| New project-owned datasets | DATA2 `datasets/<case>/<version>/` | Create directly on DATA2 and expose ignored catalog links; never copy payloads into Git |

The old flat plan and report collections are grouped under their library `_bk/Legacy_Local_*` directories. Exact original snapshots on DATA2 preserve original source bytes before presentation-link rebasing. They are local historical context, not new public or scientific authority.

The navigation follow-up archived 31 duplicate symlink entries without changing any DATA2 target inode or original regular file. Historical path strings in immutable source documents remain source records; archived alias mappings identify their former targets. Current reading links were rebased. `build/`, `dist/` and the four original source/research collections directly under `UpdatePlans/` remain protected, explicitly listed migration exceptions pending approval of their path changes. They are not destinations for new reports or scratch. The local follow-up is `UpdatePlans/_Reports/Project_Organization/NAVIGATION_FOLLOWUP.md`.
