# Experiment setup

## December branch

Use [Canonical(Zituo)](../code/Canonical-Zituo/README.md) in a separate environment from the September source. The branch includes [environment.yml](../code/Canonical-Zituo/environment.yml), [Python dependencies](../code/Canonical-Zituo/pyproject.toml), [dataset contracts](../code/Canonical-Zituo/datasets/README.md) and [observation settings](../code/Canonical-Zituo/docs/Posttraining_Data_and_Artifacts.md).

From the package root, follow the branch installation instructions in a clean environment.

```bash
cd code/Canonical-Zituo
conda env create -f environment.yml
conda activate phycoflow_reconstruction
python -m pip install -e '.[dev,multitask,posttrain_constraints,topology,plot]'
```

The [shared settings](../code/Canonical-Zituo/configs/defaults/field_constrained_sss.yaml) extend the [scalable profile](../code/Canonical-Zituo/configs/defaults/scalable_anchored_coherence.yaml). The [combustion template](../code/Canonical-Zituo/cases/turbulent_combustion/configs/posttrain/field_constrained_sss.yaml) leaves the pretrained source unspecified. For a new experiment supply a compatible source, sensor contract, solver and case data. The template sets 500 epochs, samples 10% of TRAIN each epoch and caps both training and coherence batches at 67. The separate SOURCE calibration batch size is 1. [Calibration reuse](../code/Canonical-Zituo/docs/Fidelity_Budget_Posttraining.md) explains how the trainer checks compatibility.

The [published comparison](../code/Canonical-Zituo/UpdatePlans/Coherence_Manuscript_Foundation/Premise_Visualization_Study/Posttraining_Results/evidence/README.md) uses epoch 2,000 for each post-trained model and documents the historical evaluation conditions. The current defaults cannot recover those historical runs by themselves.

## September canonical experiments

The [source tree](../code/PhyCoFlow-MultiFieldReconstruction-main/) preserves the original Python package structure. The [case folders](../code/PhyCoFlow-MultiFieldReconstruction-main/cases/) hold the case-specific code. This directory collects settings from the completed runs. The original configuration files and protocols remain in their repository locations under `code/` and `docs/`.

| Stage | Configuration and protocol | Recorded run |
|---|---|---|
| Kolmogorov | [Scale configuration](../code/PhyCoFlow-MultiFieldReconstruction-main/cases/kolmogorov/configs/canonical/scale256.yaml), [family protocol](../docs/kolmogorov-family-protocol.md), [confirmation lock](../docs/kolmogorov-confirmation-lock-v1/lock.json) | [Seed 142](scale256_seed142/resolved_config.json) and sibling directories for seeds 143–146 |
| KS and Brusselator | [Per-seed inputs, post-training and supplementary settings](../docs/canonical-extension-source-v1/) | [Ten source configurations](canonical_extension_sources_v1/), [primary selections](canonical_extension_selections_v1/), [supplementary selections](canonical_extension_supplement_selections_v1/) |
| KS residual source | [Training setup](../docs/ks-residual-source-v1/seed142.json), [matched protocol](../docs/ks-residual-matched-post-results/protocol.md) | [Source 142](ks_residual_source_v1/seed142/) and [search design](ks_residual_source_v1/seed142/matched_post_v1/design.json) |
| Brusselator sampler | [Alignment](../docs/brusselator-sampler-alignment-v1/) | [Three alignment runs](brusselator_sampler_alignment_v1/) |
| Filtered Brusselator | [Source replication](../docs/brusselator-filtered-replication-v1/), [post-training protocol](../docs/brusselator-filtered-matched-v1/protocol.md) | [Seeds 143–146](brusselator_filtered_replication_v1/), [seed 142 search](brusselator_filtered_source_v1/seed142/filtered_matched_v1/design.json), [final status](brusselator_filtered_source_v1/seed142/filtered_matched_v1/status.json) |

### September environments

Use the [report environment](environment/report-and-notebooks.txt) for the lightweight checks in the [package guide](../README.md). It includes IPython for executing notebook cells.

The original training environment used Python 3.11.16 and PyTorch 2.5.1 with CUDA 12.4. The [frozen inventory](environment/requirements-freeze.txt) preserves the original editable install path. The commands below use the packaged source tree instead. Run them from the package root on a compatible Linux GPU system. The availability of all historical wheels and a full training replay have not been tested.

```bash
python3.11 -m venv .venv-model
source .venv-model/bin/activate
project=code/PhyCoFlow-MultiFieldReconstruction-main
python -m pip install torch==2.5.1+cu124 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r "$project/cases/kolmogorov/configs/canonical/scale-requirements.txt"
python -m pip install -e "$project"
cd "$project"
python -m pytest -q tests/test_canonical_extension_numerics.py tests/test_kolmogorov_large_data.py
```

The [general Conda environment](../code/PhyCoFlow-MultiFieldReconstruction-main/environment.yml) describes the broader framework and uses different version constraints. For experiment history, consult the [original inventory](environment/package-inventory.json) and the individual run records. The source tree includes other cases and pilot configurations. Only the study-specific settings above correspond to this report.
