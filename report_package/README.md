# PhyCoFlow report package

**[Read the December synthesis, v3](PhyCoFlow_report_v3.pdf)** · [Editable LaTeX](revision/PhyCoFlow_report_v3.tex) · [September–December changes](revision/README.md)

The five-page synthesis connects the moment-generating function and mixed cumulants to the State, Scale and Shape observers. It separates December combustion validation from the historical A/B/C experiments. The package includes the complete [Canonical(Zituo) snapshot](code/Canonical-Zituo/README.md) at [2dad8c0d](https://github.com/cosmos2w/PhyCoFlow-MultiFieldReconstruction/commit/2dad8c0d28aa57298ba6992eceb354685c1da375) and preserves the local September code used by the canonical reports.

## December method and application

| Topic | Start here | Details |
|---|---|---|
| Method | [Current method manuscript, 4 pages](code/Canonical-Zituo/UpdatePlans/Coherence_Manuscript_Foundation/00_Overall/method_main.pdf) | [Chapter index](code/Canonical-Zituo/UpdatePlans/Coherence_Manuscript_Foundation/00_Overall/README.md) and [earlier draft](code/Canonical-Zituo/UpdatePlans/Coherence_Manuscript_Foundation/00_Overall/method.pdf) |
| Mathematical basis | [Local, Pair and Collective terms](code/Canonical-Zituo/UpdatePlans/Coherence_Manuscript_Foundation/01_Theory/LPC_THEORY.md) | [Derivations and limits](code/Canonical-Zituo/UpdatePlans/Coherence_Manuscript_Foundation/01_Theory/LPC_EVIDENCE.md) |
| Measurements and learning | [State, Scale and Shape](code/Canonical-Zituo/UpdatePlans/Coherence_Manuscript_Foundation/02_Computation/SSS_COMPUTATION.md) | [Field-constrained training](code/Canonical-Zituo/UpdatePlans/Coherence_Manuscript_Foundation/03_Posttraining/POSTTRAINING_STRATEGY.md) |
| Combustion application | [Background, 9 pages](code/Canonical-Zituo/UpdatePlans/Coherence_Manuscript_Foundation/Premise_Visualization_Study/Manuscript_Background/report.pdf) | [Seven-model results, 45 pages](code/Canonical-Zituo/UpdatePlans/Coherence_Manuscript_Foundation/Premise_Visualization_Study/Posttraining_Results/report.pdf) and [validation tables](code/Canonical-Zituo/UpdatePlans/Coherence_Manuscript_Foundation/Premise_Visualization_Study/Posttraining_Results/evidence/README.md) |
| Implementation | [Case setup](code/Canonical-Zituo/README.md) | [Shared profile](code/Canonical-Zituo/configs/defaults/field_constrained_sss.yaml) and [combustion template](code/Canonical-Zituo/cases/turbulent_combustion/configs/posttrain/field_constrained_sss.yaml) |

Use the [revision guide](revision/README.md) to rebuild v3 and verify the snapshot. Run `python3.11 revision/check_results.py` from this directory to check the 1,385 branch files and recalculate the headline validation counts from the included tables. No datasets or checkpoints are required for these checks.

## September reports and supporting files

The [six-page synthesis, v2](PhyCoFlow_report_v2.pdf) and [Brusselator addendum](brusselator_update/Brusselator_addendum.pdf) retain the September definitions. The addendum covers two studies completed after v2. Earlier references to running jobs in archived files describe their status at the time.

| Study | Report | Evidence |
|---|---|---|
| Cross-system synthesis | [Editable manuscript](docs/cross-canonical-synthesis-results/v2/manuscript.md) | [Figures, tables and 28 archived inputs](docs/cross-canonical-synthesis-results/v2/) |
| Kolmogorov | [Five-source confirmation](docs/kolmogorov-confirmation-results/five-source-v1/confirmation/canonical/paper/manuscript.pdf) | [Frozen analysis and decisions](docs/kolmogorov-confirmation-lock-v1/) |
| KS and Brusselator | [Five-source development study](docs/canonical-extension-development-results/five-source-v3/manuscript.pdf) | [Dataset and numerical study](docs/canonical-extension-data-results/v1/manuscript.pdf) |
| KS residual model | [Matched search](docs/ks-residual-matched-post-results/source142-v1/manuscript.pdf) | [Source assessment](docs/ks-residual-source-results/source142-v1/manuscript.pdf) |
| Brusselator | [Sampler comparison](docs/brusselator-sampler-results/source142-paper-v1/manuscript.pdf) | [Filtered source audit](docs/brusselator-filtered-source-preparation-v1/audit-paper-v1/manuscript.pdf) |
| Later Brusselator runs | [Four-source results](brusselator_update/source_replication/analysis.json) | [Source 142 post-training](brusselator_update/matched_post_training/README.md) and [49 candidates](brusselator_update/matched_post_training/candidates.csv) |
| Methods and cost | [Methodology](docs/cross-canonical-methodology-results/v1/manuscript.pdf) | [Gradients](docs/cross-canonical-family-gradient-results/v1/manuscript.pdf) and [costs through v2](docs/cross-canonical-cost-results/v3/report/manuscript.pdf) |

## Code and settings

- [September model and experiment code](code/PhyCoFlow-MultiFieldReconstruction-main/) includes the framework, case modules, configuration templates, scripts and tests.
- [Data generation guide](datagen/README.md) maps each case to its production generator, solver, numerical settings, splits and visualization notebooks.
- [Experiment settings](settings/README.md) identifies the recorded configurations, selection rules, training environment and launch records.

The two code snapshots must use separate environments because both expose the same Python package name. The package contains source files, settings and report evidence. It omits HDF5 datasets, model weights, optimizer states, caches and the original virtual environment. The archived launch scripts and receipts retain their original absolute paths and cluster settings. For a new training run, use a separate working copy, supply the data and weights, adapt the paths and regenerate any path-dependent release records. The reports can be read and the synthesis rebuilt without these external files.

## Rebuild September v2 and check the notebooks

Run from this directory with Python 3.11. The commands below use a separate environment for analysis and a fresh output directory. The original builder and verifier expect a new location on each run.

```bash
python3.11 -m venv .venv-report
source .venv-report/bin/activate
python -m pip install -r settings/environment/report-and-notebooks.txt
export MPLBACKEND=Agg
out=$(mktemp -d)/synthesis
python docs/cross-canonical-synthesis-results/build_v2.py --output "$out"
python docs/cross-canonical-synthesis-results/verify_v2.py "$out"
python -m pytest -q tests/test_viz_notebooks.py
```

The new PDF can have a different file hash because of renderer versions and PDF metadata. The package check reproduced the manuscript text, effects CSV, effects JSON and new-evidence JSON byte for byte. The numerical verifier reconciled 28 inputs, 24 original effects, 150 KS contrasts and 220 Brusselator comparisons. All five notebook checks passed. No training or full dataset generation was repeated.

[PROVENANCE.tsv](PROVENANCE.tsv) maps each copied file to its original path or pinned GitHub URL and SHA-256 digest. [SHA256SUMS](SHA256SUMS) also covers v3, its source, the guides, the environment list, the exported Kolmogorov metadata and the addendum. Run `sha256sum --check --quiet SHA256SUMS` from this directory to verify the package.
