# Upstream References and Provenance

This project uses upstream software in one of three explicit ways: a pinned library dependency, a clean-room local implementation guided by publications and public interfaces, or a version-locked extraction from this repository's own historical demo. No upstream repository is vendored as a monolith.

The table records the reviewed revisions. A future upgrade must update this file and rerun model-contract and real-case integration checks.

| Reference | Reviewed revision | License | Use in this project |
|---|---|---|---|
| [NeuralOperator](https://github.com/neuraloperator/neuraloperator) | `00b7d86f8d74ff0af55da53eb585fe26df9c71f0`; package `2.0.0` | MIT | Pinned runtime dependency; `GeoFNORegressor` and the PointCloudFFM FNO backbone wrap `neuralop.models.FNO`. |
| [Senseiver](https://github.com/OrchardLANL/Senseiver) | `e443eb0ca188b5e83a0e6ce5afb8db7d90393de1` | BSD-3-Clause | Architectural/paper reference only. The local sparse-attention adapter is independently organized around the shared project contract. |
| [Voronoi-CNN](https://github.com/kfukami/Voronoi-CNN/blob/99f043dc3a481a1a524bce15c687e7da707a3809/Voronoi-CNN-cy.py) | `99f043dc3a481a1a524bce15c687e7da707a3809` | Upstream LICENSE says Apache-2.0. The README and example state academic use. | Method and architecture reference for the local PyTorch implementation. The example's nearest-neighbor fill, point mask, and CNN widths and kernels are retained. The local implementation uses the shared multi-field data and training contracts. |
| [DiffusionPDE](https://github.com/generativepde/DiffusionPDE) | `1e2bc8b9e312f3a936630a30d2f49aedabf0cea7` | CC BY-NC-SA 4.0 | Mathematical reference for EDM preconditioning, weighted denoising, noise distribution and Heun sampling. No upstream source was copied. Legacy DDPM and the conditional EDM U-Net are independently implemented local adapters; the latter retains project sparse-observation interfaces and does not reproduce the paper's unconditional PDE-guided solver. |
| [DeepXDE](https://github.com/lululxvi/deepxde) | `91bda9aafb8b1c1ea7e932c232ad4880a088f7f3` | LGPL-2.1 | Conceptual API reference for PINN and DeepONet. It is not a dependency and no code was copied. |
| [Meta Flow Matching](https://github.com/facebookresearch/flow_matching) | `11568d37f8d5a080e12aa7b5305d9c35ae07d136` | CC BY-NC 4.0 | Mathematical reference only. The local 1-RF interpolation, Euler integration, and losses are independently implemented. |
| [PhyCoFlowModel Cross-Spectral Coherence](https://github.com/ctrl-is/PhyCoFlowModel-Cross-Spectral-Coherence) | `add1b1a6422c` | MIT | Scientific/source reference for the normalized graph-Laplacian basis, same-frequency coherence, and cross-band energy-coupling estimators. The integrated adapter adds project contracts, fixed-geometry hashes, vectorization, validation, and artifacts. |
| [PhyCoFlow topology development](https://github.com/jachen25/PhyCoFlow_dev/tree/main/src) | v1: `ab49ea37a`; v2: `0ae5ef73bf3d76c0d07f53695f35a525a51cdf31` plus the [audited working-tree hashes](topology_source_manifest.json) | Project-supervised contribution | V1 preserves historical straight-through Betti curves. V2 adapts N195/N197 selected-field spatial self, derived-anchor self, and generated-output mutual objectives, with exact H0/H1 evaluation. The common trainer, other coherence families and case physics remain separate. No sibling checkout is required at runtime. |

## Optional local historical compatibility source

`src/phycoflow_reconstruction/models/compatibility/legacy_tc_demo50.py` is a focused extraction of the architecture and RF/RFF behavior required by `0_demo_TurbulentCombustion/Save_TrainedModel/ffm_tc_pointcloud_DemoN50_20260706_084857`. It has no runtime import from the demo, is absent from the new-model registry, and is accepted only after strict key/shape loading and fixed-seed equivalence against the historical implementation. The extracted compatibility code remains tracked inside this standalone repository; the old demo tree is now an optional local-only reference and is not tracked on this validation branch. Live historical equivalence validation requires that separately retained local source tree, checkpoint, and dataset. `pykeops==2.3` is pinned solely for that checkpoint's original neighbor-search path.

The `global_distribution` estimators and endpoint-consistency behavior are focused, typed refactors of the optional local historical source `0_demo_TurbulentCombustion/src/{coherence_dist.py,direct_coherence_loss.py,obs_consistency.py}`. They have no runtime import from the demo. A compatibility test compares every refactored component numerically when that local source is available; clean checkouts skip this optional historical comparison explicitly.

`conflictfree==0.1.8` is an optional post-training dependency used only when `optimization.gradient_balance: config` is selected. Weighted-sum training does not import it.

## Optional multitask dependency

[TorchJD](https://github.com/SimplexLab/TorchJD), package `0.17.1` (reviewed 2026-10-10), is an optional MIT-licensed library dependency for STCH and the ConFIG, UPGrad, and CAGrad aggregators. The `multitask` and `all` extras include its CAGrad and quadprog-projector solver support; no upstream code is vendored. The installed package retains its upstream LICENSE and third-party NOTICES.

The local DWA adapter follows [Dynamic Weight Average](https://openaccess.thecvf.com/content_CVPR_2019/html/Liu_End-To-End_Multi-Task_Learning_With_Attention_CVPR_2019_paper.html) and the TorchJD public scalarization interface. It stores the completed-epoch means and partial-epoch accumulation required by the existing checkpoint lifecycle; its weights and outputs are checked numerically against TorchJD.
