# Branch release review guide

This PR integrates the accumulated `Coherence_Adaptive_Repair` branch with `main`; it is not a single new training recipe. The R13 starting point was `d20d7a6`, with 174 existing branch commits above `origin/main@19e6c23`. The R13 closeout preserves that history and separates reusable engineering from the scoped research decisions. The PR is submitted for review, not merged.

## Read in this order

1. [R13 disposition and completed verification](../report.md), then [R12's final evidence](../../_bk/Round_12/report.md). The selected FFM/Senseiver outputs support PH/event research; they do not replace SOURCE/C8 operationally.
2. [Collaborator README](../../../../../README.md), [ModelExplain](../../../../../ModelExplain.md) and [manuscript foundation](../../../../Coherence_Manuscript_Foundation/README.md). The generic method has no native backbone-loss replay, uses genuine J1/JN and keeps TRAIN member-MSE feedback separate from held-out pooled-member RMSE.
3. [SSS audit](SSS_AUDIT.md), [training/source audit](TRAINING_AUDIT.md), [visualization audit](VISUALIZATION_AUDIT.md) and [independent review](INDEPENDENT_RELEASE_REVIEW.md). These identify tested contracts and geometry/precision/learning boundaries.
4. [Archive map](../../ARCHIVE_MAP.md). Reading-directory moves dominate the file count; raw runs and scientific evidence are preserved.

## Code map

| Concern | Main review locations | Evidence to inspect |
|---|---|---|
| Frozen finite State/Scale/Shape | `src/phycoflow_reconstruction/coherence/`, `training/scalable_runtime.py`, `evaluation/frozen_coherence.py` | Physical masses/support, fixed transforms, independent-member reduction, all retained Scale anchors, 2D Shape domain and CPU pairing |
| Model-independent fidelity and update | `training/post_training.py`, `fidelity_budget.py`, `fidelity_quadrature.py`, `multitask.py`, `update_budget.py` | Fresh parameter-space family gradients, weighted constraint row, actual optimizer action, 3% member-MSE feedback and derived epoch clock |
| Source preparation and native models | `training/scalable_prefit.py`, `scalable_fitting.py`, `coherence_sampling.py`, `source.py`, `rollout.py` | Own-source J1/JN calibration, native-grid generation followed by fixed-support gather, native solver/EMA/observation law, exact artifact admission |
| Recording and recovery | `training/monitoring.py`, `score_component_recording.py`, `run_store.py`, `checkpointing.py` | Ordered saved recording definitions, loss accumulation, full state, source identities and fresh-process append/resume tests |
| Before/after display | `evaluation/coherence_comparison.py`, `scripts/visualization/coherence_comparison.py` | No inference/refit, physical mask/weights, displayed-map RMSE, member versus mean error, complete supplied A/R/S and declared cached descriptors |
| Portable entry and checks | `configs/defaults/field_constrained_sss.yaml`, `config/validate.py`, `tests/`, `.github/workflows/ci.yml` | Complete case composition, real deterministic/EDM integration, CPU/CUDA parity, unchanged default-off experimental reuse, lint and clone-local execution |

R13's functional changes are concentrated at these interfaces: the portable field-constrained profile; omitted PI-clock resolution; accurate fork descriptions; scalable native-grid calibration admission; consistent fixed-support gathering; genuine J>=2 common-core admission; exact qualified State artifact compatibility after that admission-only source change; no-gradient native-endpoint reuse with a separate default-off training option; and cached visualization. No new coherence definition or learned acceleration claim is introduced by those changes.

The release also resolves the branch's accumulated Ruff findings under pinned Ruff 0.16.3. Mechanical imports, literals, callback capture and entrypoint modes are covered by regression tests. The four hash-bound observer files retain their original bytes; narrow file-specific lint exceptions preserve those scientific identities rather than globally weakening lint. Closed research recipes remain available as explicitly historical code, not promoted defaults.

## Evidence preservation and claim limits

The 872 relocated R5–R12 publication files preserve 870 Git blobs exactly; only two Markdown navigation files differ. All 14 hash-bound CSV masters retain their exact bytes through relocated Git attributes. Original pre-relocation reading copies and inventories remain in the DATA2 campaign. Foundation chapters become ordinary portable sources while their original archive and premise study remain untouched.

Generated predictions, checkpoints, calibration banks and raw render scratch are not included in Git. The optional native DiffusionPDE application is separately bound to its actual epoch-1400 EMA source; its status and costs are reported independently. Execution qualification is not learning evidence, and a running optional application does not strengthen the PR's completed FFM/Senseiver conclusions.

The finite SSS framework, constrained training, accepted exact execution and recording infrastructure are the reusable contribution. Universal physical-law recovery, all-metric improvement, arbitrary 3D topology, hard validation feasibility and a new R13 epoch-speed percentage are not claimed.
