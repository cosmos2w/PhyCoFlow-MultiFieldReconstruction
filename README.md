# PhyCoFlow Multi-Field Reconstruction

PhyCoFlow studies **physical-coherence enhancement of pretrained multi-field reconstruction models**. Given sparse observations, a reconstruction model predicts a coupled state. Post-training improves finite State–Scale–Shape (SSS) descriptions of that state under explicit field-error budgets. It uses paired TRAIN references, but the current constrained route does **not** replay the backbone's native regression, flow-matching or diffusion loss.

The common interface supports deterministic predictions and conditional ensembles. It does not require an explicit PDE residual, guarantee every scientific metric improves, or establish the complete physical law from a finite set of descriptors. Start with a capable pretrained model and an application-specific definition of acceptable error.

- [Mathematics and code correspondence](ModelExplain.md)
- [Portable field-constrained SSS profile](configs/defaults/field_constrained_sss.yaml) and [configuration guide](docs/Scalable_Anchored_Coherence.md)
- [Data, support, downsampling and run artifacts](docs/Posttraining_Data_and_Artifacts.md)
- [Cached before/after visualization](docs/Coherence_Visualization.md)
- [Manuscript foundation](UpdatePlans/Coherence_Manuscript_Foundation/README.md), [research reports](UpdatePlans/_Reports/Coherence_Adaptive_Repair/README.md) and [plans](UpdatePlans/_Plans/Coherence_Adaptive_Repair/README.md)

## 1. Install and validate a case

Run commands from the repository root. Data payloads, trained weights and generated experiments are local; they are not bundled in a clone.

```bash
conda env create -f environment.yml
conda activate phycoflow_reconstruction
python -m pip install -e '.[dev,multitask,posttrain_constraints,topology,plot]'
```

`multitask` supplies TorchJD ConFIG; `posttrain_constraints` supplies constrained-training dependencies; `topology` supplies GUDHI; `plot` supplies figures. Install `keops` for a source that uses that neighbor backend and `operator` for an operator backbone. The older `posttrain` extra is a separate legacy ConFIG implementation, not a replacement for `multitask`. See [configuration](docs/configuration.md) and [model capabilities](docs/models.md).

```bash
python scripts/data/link_dataset.py --case brusselator --source /absolute/path/to/brusselator.h5
python scripts/data/validate_dataset.py datasets/brusselator/brusselator.h5
python cases/brusselator/run.py validate --config configs/base/coordinate_mlp.yaml
python cases/brusselator/run.py train-base --config configs/base/coordinate_mlp.yaml \
  --override runtime.device=cpu --max-steps 1
```

The last command is an integration smoke, not a scientific source. Remove the limit only after choosing a learning horizon and budget. Case `--config` paths are case-relative; scripts normally receive repository-relative paths. Use `--help` for the exact CLI.

## 2. Dataset and model contracts

A dataset declares ordered field names and units, coordinates, condition/time identity, physical masks and mass/quadrature, normalization fitted on TRAIN, and disjoint split semantics. See [schema](datasets/SCHEMA.md), [catalog](datasets/README.md) and [reproducibility](docs/reproducibility.md). Node counts alone do not define physical area or volume. Unknown units must remain labeled unknown.

| Model class | Examples | Post-training endpoint |
|---|---|---|
| Deterministic coordinate/operator models | Senseiver, coordinate MLP, DeepONet, MIMONet, GeoFNO | One differentiable reconstruction, genuine `J=1` |
| Conditional flow models | GL-RBF/CQ FFM, PointCloudFFM, latent flow | Independent conditional draws under the saved solver/prior/observation law |
| Conditional diffusion | DiffusionPDE | Native differentiable EDM/Heun path for an EDM source; legacy DDIM stays a separate saved formulation |

Model capability flags and source contracts determine compatibility. A generic adapter does not establish learning efficacy on every architecture. R12 demonstrated the same constrained SSS procedure on FFM and genuine-J1 Senseiver within one combustion trajectory. Native-grid models may still generate a complete grid before selected-query scoring; fewer score queries do not necessarily reduce model cost.

To add a dataset, keep scientific meaning in `cases/<case>/`: register a `CaseSpec`, provide dataset/sensor/base/post-training configs and a thin `run.py`; add case diagnostics only where needed. Shared models, SSS and trainers belong in `src/phycoflow_reconstruction/`. See [architecture](docs/architecture.md). Do not copy a trainer into each case.

## 3. What State, Scale and Shape measure

Here `C` is the number of physical fields, `N` the number of spatial nodes, and `J` the number of conditional members. The construction has no fixed five-field assumption.

| Family | Observable | Geometry and scope |
|---|---|---|
| State | Physical-measure occupation distributions: all field marginals and frozen mixed projections | Supports weighted point sets; loses spatial location |
| Scale | Signed multiscale coefficients and piece means, sampled signed/correlation queries, complete joint and log-power anchors | Uses declared geometry, basis, mass and boundaries; graph frequency is not automatically physical wavelength |
| Shape | Fixed-transform unary/joint excursion persistence, with optional positional features | Current audited persistence path is 2D cubical H0/H1; unstructured rasterization is an approximation and does not infer domain holes |

For `J≥2`, the conditional fair score is attraction to the paired reference minus the correctly weighted member-separation term. For genuine `J=1`, separation is zero and the same observable supplies a paired distance; duplicating a deterministic prediction is not an ensemble. Report attraction, separation and net score together. Improved training loss alone does not establish held-out scientific quality.

Representations, positive normalizers, field order, query distribution, support, masks and units are part of the observable. Fit them on TRAIN/SOURCE, save them and freeze them for comparison. Do not refit an observer on each candidate or use VALIDATION to estimate its transforms. Finite SSS descriptors overlap and omit information; they are not exact LPC sectors or an exhaustive test of physics.

Tensor distances, spectral transforms and differentiable field operations use the selected device. GUDHI persistence pairing and some deterministic setup/CDF operations remain on CPU. Exact shared computation and factored VJPs reduce repeated model work; three fresh parameter-space family gradients remain distinct mathematical signals. No universal all-GPU or speedup claim is made.

## 4. Configure constrained post-training

Compose [field_constrained_sss.yaml](configs/defaults/field_constrained_sss.yaml) after a complete case post-training profile. It selects fresh family ConFIG, member-MSE Lagrangian/PI feedback, evaluation-mode reconstruction and the portable factored executor. It inherits the SSS representation choices from the scalable profile. The case profile must first supply the stage, source/model/data/sensor contract, rollout, observation consistency, optimizer and evaluation/checkpoint settings; the SSS fragment alone does not supply them.

This concrete combustion composition extends the existing complete [case profile](cases/turbulent_combustion/configs/posttrain/global_distribution_canonical.yaml). Save it as `cases/turbulent_combustion/configs/posttrain/field_constrained.yaml`, then provide a completed SOURCE in both commands below. It illustrates configuration composition, not an R12 reproduction or an authorized training budget.

```yaml
defaults:
  - global_distribution_canonical.yaml  # complete case post-training profile first
  - ../../../../configs/defaults/field_constrained_sss.yaml
source_run: null  # supply the completed case-owned SOURCE with --override
source_checkpoint: last.pt
source: {allow_integration_source: false}
dataset: {physical_measure: native_rectilinear_area}
optimization:
  epochs: 500
  batch_size: 1
  train_fraction: 1.0
  sampling: full_pass
coherence:
  compute_budget: {batch_size: 1, point_count: 4096}
  families:
    topology:
      geometry: {grid_shape: [32, 128]}
runtime:
  device: cuda:0
  plot_every_steps: 10  # legacy key; interpreted in completed reporting epochs
evaluation:
  external_assessment: true
  query_points: null
  preview: {enabled: false}
checkpointing: {selection_metric: reconstruction_mse}
output:
  experiment_name: Combustion_FieldConstrained_SSS
```

For another case, extend its own complete post-training profile before the portable fragment. The native-area measure, 4096 score points and `32 × 128` raster above are combustion choices. Keep optimizer/coherence batch caps consistent, and choose the source-compatible rollout, member law, physical geometry, units and calibration/support choices using [the profile guide](docs/Scalable_Anchored_Coherence.md). A fresh source needs its own reference risks and calibration; copying an FFM reference into Senseiver or diffusion is invalid. This example leaves population assessment to the explicit matched-panel workflow below; saving a checkpoint does not automatically run or select on a held-out panel.

The current release separates two choices:

- **Training feedback:** each field's physically weighted member-MSE target is at most `1.03 × SOURCE TRAIN member-MSE`, with zero absolute allowance in this profile. PI supplies adaptive feedback; this is not an exact feasible projection.
- **Evaluation allowance:** each field's pooled-member RMSE ratio is assessed against `1.05` on a matched held-out panel. Equivalently its member-MSE ratio is at most `1.1025`, under the same units, weights and support. The point allowance is an application choice, not a confidence guarantee or a promise of hard validation constraints.

These are intentionally different TRAIN and evaluation contracts. The 3% MSE target corresponds to about 1.49% RMSE under an identical measure; it must not be relabeled 3% RMSE. Ensemble-mean error and predictive spread are separate quantities.

The profile's PI gain and 10-epoch response horizon are transferred starting settings from the FFM/Senseiver study, not universal optima. Its update clock is resolved from the actual reporting epoch. Total training horizon, PI response horizon, learning-rate warmup and progressive allowance release are separate controls. Optional 100-epoch progressive release protects startup; it remains disabled unless explicitly selected. The original backbone loss stays absent.

```bash
python cases/turbulent_combustion/run.py validate --config configs/posttrain/field_constrained.yaml \
  --override source_run=runs/<source_experiment>/<run_id>
python cases/turbulent_combustion/run.py post-train --config configs/posttrain/field_constrained.yaml \
  --override source_run=runs/<source_experiment>/<run_id> \
  --override source_checkpoint=last.pt --override runtime.device=cuda:0
```

For an interrupted child, use `post-train --config ... --resume cases/<case>/runs/<experiment>/<run-id>` with the compatible saved definition. Preserve optimizer, controller, sampler, RNG, source and recording semantics. A permitted runtime device change or authorized epoch-horizon extension alone does not redefine the experiment. Existing historical profiles remain unchanged; selecting the new fragment does not silently migrate an old run.

A 100-epoch learning review and provisional 500-epoch endpoint are useful starting points for a similar repair study, not universal convergence requirements. Forecast source fitting, full training epochs, failed attempts, generation and CPU scoring. A weak short smoke cannot reject a learning method. Longer training needs a useful unresolved question and remaining budget.

## 5. Sampling and evaluation

Use full available native resolution initially (`time_stride: 1` where applicable) unless the scientific question justifies a coarser dataset. Sensor stride, dataset stride, selected training support, Shape raster resolution and evaluation sample fraction are different controls. There is no universal “4096 nodes” or downsample ratio for a new physical system; the combustion values are worked examples only. See [support recommendations](docs/Posttraining_Data_and_Artifacts.md).

Routine model evaluation uses approximately **10% of the relevant split's conditions**, reproducibly selected and matched across SOURCE/child. This does not authorize dropping 90% of each field's native spatial support. Keep TEST outside calibration and selection. Generate required predictions once per checkpoint and reuse the cache for field risk, complete frozen SSS, tasks and figures. Report the selected checkpoint and endpoint separately if they differ.

For the ordinary case interface, set the split and coverage explicitly. In the following command, `PANEL_COUNT` means approximately 10% of the validation split, with the same sample indices and sensor/member identities at both endpoints. The generic checkpoint command provides reconstruction diagnostics; it is not a substitute for the complete frozen-observer J1/JN assessment used by a declared study.

```bash
python cases/<case>/run.py evaluate-run --run runs/<experiment>/<run_id> \
  --checkpoint last --split validation --sample-index 0 --max-samples PANEL_COUNT
python cases/<case>/run.py visualize-run --run runs/<experiment>/<run_id> \
  --checkpoint last --split validation --snapshot-index 0
```

Legacy visualization defaults can target TEST or a fixed sample count; do not rely on those defaults for a new study. Use cached comparison rendering when predictions and scores already exist.

Useful comparison layers are fieldwise pooled-member RMSE, ensemble-mean RMSE/spread for generators, each family's complete A/R/S, direct descriptor panels and a small number of independent scientific tasks. Show benefits and costs separately rather than requiring every metric to win or hiding them in a single scalar. A development-panel result is not independent generalization to a new physical trajectory.

## 6. Figures, histories and run layout

Training owns `logs/`: complete ordered histories and first/every-ten-epoch/review/pause/final curves. Rendering those histories adds no inference or optimizer updates. A checkpoint restores state; saved column definitions own append order, units and meanings. Resume must not rewrite historical records.

A campaign groups configs, immutable attempts, source references, operations, assessment, reports and cache under one index. On the development host, generated payloads live under the DATA2 project root with stable case-owned aliases. Portable publication Markdown and selected PNG/PDF assets are ordinary tracked files; raw predictions/checkpoints remain local. See [artifact policy](docs/Experiment_Artifacts.md) and [run guide](docs/Posttraining_Data_and_Artifacts.md).

The [cached coherence comparison](docs/Coherence_Visualization.md) accepts reference and before/after fields, physical masks/mass, coordinates and saved observer summaries. It produces reusable field/error panels, A/R/S comparisons and available State/Scale/Shape descriptor panels without rerunning a model. Every reconstruction panel with a reference reports fieldwise RMSE or explicitly labeled relative L2 on the plotted physical support. Do not invent a triangulation across holes in an unstructured domain.

Existing case commands remain available:

```bash
python cases/<case>/run.py render-history --help
python cases/<case>/run.py evaluate-run --help
python cases/<case>/run.py visualize-run --help
python scripts/visualization/coherence_comparison.py --help
```

## 7. Evidence and practical limits

The [R12 publication](UpdatePlans/_Reports/Coherence_Adaptive_Repair/_bk/Round_12/report.md) selects epoch-2000 FFM and Senseiver for **scoped PH/event research**. FFM PH improves 11.97% against SOURCE and event score 36.97% against its epoch-1500 parent; Senseiver PH improves 6.05% and event score 35.20% against its own SOURCE. Both satisfy the 5% pooled-member RMSE point allowance. FFM Scale/ensemble-mean costs and Senseiver regional-error cost remain. These are matched development results from one physical trajectory, not an architecture ranking or universal repair claim.

Earlier exact-executor studies established a substantial matched FFM epoch-time reduction with increased memory use. R11's additional gain was about 1%; R12's optional invariant-reuse proposal was rejected at 0.3176%. The FFM-qualified joint executor failed the real Senseiver action comparison, so Senseiver retained the qualified factored executor. Prefer the tested portable route and qualify a more aggressive executor on the actual source before claiming equivalence.

SOURCE/C8 and all accepted historical checkpoints remain preserved. The [R13 closeout](UpdatePlans/_Reports/Coherence_Adaptive_Repair/Round_13/report.md) records code adoption, tests, archive locations and the separate optional DiffusionPDE application. The [manuscript foundation](UpdatePlans/Coherence_Manuscript_Foundation/README.md) distinguishes mathematical guarantees, finite-observer assumptions and empirical evidence.

## 8. Contributing

Keep generic changes in the shared package; put dataset-specific units, geometry and tasks in the case. Use descriptive experiment names, immutable source references and runtime-configured devices. Do not commit data/checkpoints or reproduce local GPU restrictions in a scientific contract.

Before proposing a change, run focused value/gradient/action tests for the affected seam, plus lint and relevant integration checks. Verify fresh-process resume when state or recording changes. Do not infer efficacy from tests or a synthetic speed measurement.

```bash
ruff check src tests scripts cases benchmarks tools
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 pytest
python tools/docs/check_markdown_links.py UpdatePlans/_Reports --portable
python tools/docs/check_workspace_layout.py
git diff --check
```

See repository [agent instructions](AGENTS.md) for bounded experiments, monitoring and publication conventions. Keep PRs reviewable and distinguish adopted implementation from research results.
