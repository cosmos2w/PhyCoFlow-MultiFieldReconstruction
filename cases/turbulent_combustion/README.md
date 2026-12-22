# Turbulent Combustion Case

Sparse measurable combustion fields condition reconstruction of all five fields. The single long trajectory uses chronological frames 0–7999 for train, 8000–8999 for validation, and 9000–9999 for test.

The [diagnostic figure gallery](diagnostics/README.md) defines the roles,
comparison rules, and reviewable examples for training, reconstruction,
distribution, spectral, and topology figures.

The legacy clock resets at frame 4000; sample identity and splitting therefore use saved frame indices while retaining the raw clock as provenance.

New PointCloudFFM runs use `GL_rbf_ENH/topk_rbf`; Demo 50 uses the isolated legacy compatibility path with explicit `CO,T,U_0,U_1,p` field mapping. Run `python import_demo50.py` here to perform the strict non-destructive import and write its local compatibility manifest.

`configs/posttrain/demo50_global_distribution.yaml` maps the historical flat direct-coherence settings into the structured Phase-5 schema. It preserves the paired-supervised self/mutual/cross estimators, two-step clean rollout, endpoint-smooth observation consistency, data-retention loss, and optional ConFIG update while writing only to a new child run. The compatibility dataset uses the checkpoint's actual positional fields `CO,T,U_0,U_1,p` and explicitly retains the stored constant third coordinate required by Demo50's encoders.

The canonical loader verifies 403 unique x positions, 100 unique y positions, one constant z coordinate, and all 40,300 unique `(x,y)` pairs. It reorders the stored permutation to ascending y then x, giving logical shape `(100,403)`. New base and training-reference post-training templates live in `configs/base/` and `configs/posttrain/`; the compatibility configuration remains separate.

## Primary post-training workflow

The new-run template redraws 800 of the 8,000 TRAIN frames every epoch and balances them across 12 updates. Training and coherence both use a batch cap of 67. The [run exposure audit](Posttraining_Train_Exposure_Audit.md) records the historical configurations and actual frame visits for retraining decisions.

Start with the [case post-training template](configs/posttrain/field_constrained_sss.yaml) and the repository [constrained post-training guide](../../README.md#4-field-constrained-sss-post-training). Run `post-train --check-source` before a new source is used. The paired PI compares both models on identical conditions, sensors, member draws and physical weights. Run `post-train --diagnose` with the early and late checkpoints for a fixed TRAIN and VALIDATION review and the actual AdamW action summary. The current method uses fresh State/Scale/Shape parameter gradients, ConFIG and member-MSE Lagrangian/PI feedback; the 3% TRAIN MSE target and 5% held-out pooled-member RMSE allowance are distinct. The [post-training evidence](../../UpdatePlans/Coherence_Manuscript_Foundation/03_Posttraining/POSTTRAINING_EVIDENCE.md) covers the local FFM, Senseiver and DiffusionPDE comparisons. The [older dense warm-up recipe](configs/posttrain/fidelity_budget/lagrangian_config_warmup.yaml) and its original Run 11f result below remain historical examples, rather than the current scalable profile.

Install `multitask,posttrain_constraints,topology,keops` alongside the base package (and `plot` for figures). Supply a source with fields `CH4, CO, T, U_1, p`; the source model, dataset, normalization and sensor contracts are inherited. Source `last.pt` is explicit. Keep each experimental variant under a distinct output name, and resume the same child with its original configuration and SOURCE.

The [strategy guide](../../docs/Posttraining_Strategies.md) explains other scalarization, aggregation and fidelity policies, selection versus final checkpoints, state-preserving continuation and how to extend the framework. The [completed comparison](../../docs/Posttraining_Results.md) records the evidence and limitations: Run 11f's selected epoch-595 checkpoint passed both pooled guards, while its final checkpoint exceeded CO's +5% allowance. The training feedback is not a guarantee on held-out samples.

Run artifacts, payloads, local operations scripts and generated report figures stay local. Share maintained profiles, code and tests; record resolved configurations and checkpoint identities when exchanging numerical results.

## MLP-RBF baseline

The [MLP-RBF profile](configs/base/mlp_rbf.yaml) uses 256 random temperature
points and predicts all five fields. Training samples 4,096 query points per
condition. Reconstruction previews use the complete native grid. The profile
saves ordered MSE records with the shared base-training checkpoint state and
selects deterministic PyTorch algorithms for exact same-device resume.

## Voronoi-CNN baseline

The [base profile](configs/base/voronoi_cnn.yaml) reads exactly 256 random point
temperatures and reconstructs `CH4, CO, T, U_1, p` on the native `100 × 403` grid
using TRAIN mean/std normalization. It uses the same sensor fragment as the
fixed-count MIMONet profile. Freeze the same sensor locations and VALIDATION
frames before comparing checkpoints. The default assessment size is 100 frames.

```bash
python cases/turbulent_combustion/run.py validate --config configs/base/voronoi_cnn.yaml
python cases/turbulent_combustion/run.py train-base \
  --config configs/base/voronoi_cnn.yaml --override runtime.device=cuda
```

The model settings live in the shared fragment and can be reused with other
structured snapshot cases. [New-case configuration](../../docs/configuration.md#voronoi-cnn-on-a-new-case).

The [MLP embedding profile](configs/base/voronoi_cnn_mlp_embedding.yaml) uses the
same CNN decoder and 256 random temperature points. It can be trained directly
with the shared runner.

```bash
python cases/turbulent_combustion/run.py train-base \
  --config configs/base/voronoi_cnn_mlp_embedding.yaml --override runtime.device=cuda
```

See the shared instructions when changing the number of sensors or measured
fields. [MLP embedding settings](../../docs/configuration.md#optional-mlp-embedding-for-voronoi-cnn).

## MIMONet baseline

`configs/base/mimonet_5000ep.yaml` adapts the released MIMONet branch--trunk class as a five-field deterministic baseline. It uses exactly 256 random temperature sensors and sorts their slots by canonical point index before the value and location branches; the trunk receives query coordinates and predicts all five fields. The 256-dimensional basis, multiplicative fusion, ReLU activations, 512-wide branch layers, and 256-wide trunk layers are retained from the local combustion demo. Its configured training and preview query count is 4,096. The repository trainer uses AdamW at a fixed $10^{-4}$ learning rate with $10^{-6}$ weight decay; it does not use the demo wrapper's Adam plus cosine schedule. The corrected GPU 0 run is under `runs/tc_mimonet_point_index_256t_5000ep_gpu0/`. The earlier random-slot-order experiment was retired after diagnosis.

The 256-sensor input is the specified information budget for this profile. Existing baseline configs should be checked individually before claiming a matched sensor budget, because some use a 192--384 sensor range. The local demo MIMONet also trained with 192--384 T sensors; it used exactly 256 only for fixed diagnostics and evaluated a different random train/validation split. Dataset and normalization assets remain local and are configured through the existing case contract.

```bash
python cases/turbulent_combustion/run.py validate \
  --config configs/base/mimonet_5000ep.yaml
python cases/turbulent_combustion/run.py train-base \
  --config configs/base/mimonet_5000ep.yaml \
  --override output.experiment_name=01_Pretrained/_Campaigns/MIMONet/PointIndex256T \
  --override runtime.device=cuda:0
```

The architecture and source citation are documented in [ModelExplain.md](../../ModelExplain.md#34-mimonet-operator); its paper is Kobayashi et al., *Nature Communications* (2026), [10.1038/s41467-026-77463-7](https://doi.org/10.1038/s41467-026-77463-7), with code release [10.5281/zenodo.21986357](https://doi.org/10.5281/zenodo.21986357).

## Sliced-persistence readiness profiles

`configs/readiness/C_sliced_persistence_smoke.yaml` is a one-epoch, topology-only smoke profile with a 0.1% training fraction and batch size 1. `configs/readiness/ABC_sliced_persistence_50ep_gpu1.yaml` uses the `AB_balanced.yaml` global-distribution and cross-spectrum settings together with nonperiodic CO/T cubical persistence and sliced Wasserstein distance. It runs 50 epochs on GPU 1 with a 1% training fraction and batch size 8, selects checkpoints every five epochs using topology with 5% total and per-field source-relative MSE budgets, logs validation loss every five epochs, and renders a reconstruction preview at epoch 50. Native-grid topology evaluation is disabled because this profile evaluates a reduced 4096-point query set. Both profiles select source `last.pt` and use live evaluation weights for persistence rollout agreement; the A+B terms keep `self_spectrum` disabled.

`configs/readiness/ABC_sliced_persistence_ABscale_50ep_gpu1.yaml` repeats the 50-epoch A+B+C test with the completed A+B run's batch size 32, training fraction 0.25, 32-sample validation panel, and reconstruction-preview interval of 200 epochs. It keeps the A+B learning rate, data/coherence weights, and family calibration. This is a formal-scale test profile, not a 5000-epoch launch configuration.

`configs/readiness/ABC_sliced_persistence_formal_5000ep_gpu1.yaml` records the completed A+B+C GL-RBF/CQ experiment: 5000 epochs, optimizer and coherence batch size 32, training fraction 0.15, source `last.pt`, topology-with-fidelity checkpoint selection, a 32-sample validation panel, and a 200-epoch reconstruction interval. At that training fraction, each epoch has 38 updates and 1216 coherence sample presentations. Its run-local `resolved_config.yaml` is the authority for the completed experiment. The [portable profile](configs/posttrain/abc_sliced_persistence.yaml) uses the same A+B+C objective for a coworker's completed GL-RBF/CQ base run, with `source_run` supplied at launch and source `best.pt` as its default checkpoint.

Cubical-persistence post-training uses up to four CPU workers for independent GUDHI pairings by default; `PHYCOFLOW_TOPOLOGY_WORKERS` overrides this count. The AB-scale continuation from step 660 uses `PHYCOFLOW_TOPOLOGY_REFERENCE_CACHE=24000`; from the epoch-25 checkpoint at step 1575 it uses `PHYCOFLOW_TOPOLOGY_REFERENCE_CACHE=100000` so the 8000-frame training set's ten reference filtrations per frame can remain cached. These settings only affect execution; the persistence definition, diagrams, and gradients are unchanged. Pair extraction remains on the CPU, while sliced diagram distances run on the configured PyTorch device.

Validate from the repository root after selecting your completed base run:

```bash
BASE_RUN=runs/BASE_EXPERIMENT/RUN_ID
python cases/turbulent_combustion/run.py validate \
  --config configs/posttrain/abc_sliced_persistence.yaml \
  --override source_run="$BASE_RUN" --override runtime.device=cuda:0
```
