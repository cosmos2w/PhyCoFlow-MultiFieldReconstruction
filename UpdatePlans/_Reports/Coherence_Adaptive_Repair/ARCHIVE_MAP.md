# R13 reading archive and publication ownership

R13 moves terminal R5–R12 reviewed reading bundles under this collection's `_bk/`; R1–R4 were already archived. This is a navigation change, not a scientific revision. Original Markdown/PDF/figure/evidence bytes were copied and SHA-256 checked into the R13 DATA2 campaign before moving. Relative Markdown navigation was then rebased where needed; PDF masters and immutable experiment receipts were not regenerated or edited. Source runs, checkpoints, TEST boundaries and active work were not moved.

| Former reading directory | Archived directory |
|---|---|
| `Round_5/` | [_bk/Round_5/](_bk/Round_5/report.md) |
| `Round_6/` | [_bk/Round_6/](_bk/Round_6/report.md), including its Scale followup |
| `Round_7/` | [_bk/Round_7/](_bk/Round_7/report.md) |
| `Round_8/` | [_bk/Round_8/](_bk/Round_8/report.md) |
| `Round_9/` | [_bk/Round_9/](_bk/Round_9/ROUND9_REPORT.md) |
| `Round_10/` | [_bk/Round_10/](_bk/Round_10/report.md) |
| `Round_11/` | [_bk/Round_11/](_bk/Round_11/report.md) |
| `Round_11_Extension1500/` | [_bk/Round_11_Extension1500/](_bk/Round_11_Extension1500/report.md) |
| `Round_12/` | [_bk/Round_12/](_bk/Round_12/report.md) |

All R1–R12 plans were already closed under `UpdatePlans/_Plans/Coherence_Adaptive_Repair/_bk/`; their source index and frozen launch copies remain intact. R13 stays current during release work. Older branch-local reading collections had already been archived under the DATA2 research collections; their locally retained navigation and protected studies are not copied wholesale into this PR.

The current manuscript foundation was previously an ignored local symlink to a DATA2 archive. R13 publishes the eight maintained chapters, index, existing figure assets as ordinary tracked files under `UpdatePlans/Coherence_Manuscript_Foundation/`. The original archive, protected premise studies and historical render receipts remain untouched. Historical payload URLs unavailable in a clone are labeled literal local locators, not presented as working portable links.

Raw R13 campaign locator: `cases/turbulent_combustion/runs/coherence_adaptive_repair/round_13/` (case alias to DATA2). Its `operations/Reading_Archive.json` records 872 file moves, original/published hashes and changed navigation documents. `sources/Reading_PreArchive/` preserves the pre-relocation reading bytes. `operations/Foundation_Publication_Source.json` identifies the original foundation alias/target and copied source hashes. `operations/Foundation_Archive_Helpers.json` records the four redundant copied legacy helpers omitted from the portable publication after confirming their unchanged originals; no archived original was deleted. The staged Git identity check preserves 870 of the 872 relocated file blobs exactly; only two Markdown navigation files differ. The existing CSV byte-preservation attributes were relocated with their files, retaining all 14 published CSV masters exactly. These raw receipts are local evidence, not additional publication entrances.
