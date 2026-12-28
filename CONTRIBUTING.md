# Contributing

PhyCoFlow is a shared research workspace. Keep each change within a clear contract boundary, preserve scientific meaning, and make the resulting run traceable for the next coworker.

## Workflow

1. Check the repository root, branch and `git status` before pulling or changing branches. Preserve local work; use `git pull --ff-only` when an update is needed, and create a focused branch when the task requires one.
2. Keep the change reviewable: separate layout, model, config and artifact changes into logically scoped commits.
3. Open a pull request to `main` using the repository template. Do not merge your own research change without review.
4. Explain checkpoint, config, data, and artifact compatibility impact in the PR description.

Do not add coworker-named source directories or a second installable package. Put reusable library code under `src/phycoflow_reconstruction/` and thin command or visualization entry points under `scripts/`. Keep case-owned scientific choices in their case and frozen execution copies with their campaign. Extend the existing contracts and tools before introducing a new framework, scheduler or compatibility layer.

## Where new work belongs

- New reconstruction model: add a core/adapter pair under `src/phycoflow_reconstruction/models/`, register the public name in the model registry, and add its shared config under `configs/models/`.
- New coherence family: add it under `src/phycoflow_reconstruction/coherence/families/`, register the family, and define its contract/geometry/reference provenance. Compose families through the shared post-training lifecycle.
- New case: add `cases/<case>/` with metadata, a thin `run.py`, dataset and sensor configs, case-owned coherence/physics settings, and diagnostics. Do not copy general models or trainers into the case.
- New dataset: document the contract under `datasets/<case>/README.md` and `datasets/SCHEMA.md`; keep payloads, links, caches, and large manifests local. Add a small immutable fixture only when a test genuinely requires it.
- New plotting/benchmark helper: use `scripts/visualization/` or `scripts/benchmarks/`. Routine generated reports, figures, telemetry and run summaries remain with the ignored campaign. The [artifact guide](docs/Experiment_Artifacts.md) explains the local report library and the four shared manuscript chapters.

Case-specific sensor layouts, normalization sources, physical geometry, coherence weights, and benchmark schedules remain case-local when they carry scientific meaning. Generic optimizer/runtime/evaluation/checkpoint policy belongs in `configs/defaults/`; do not repeat byte-identical model definitions under every case.

## Contracts and compatibility

Prefer the common `ObservationBatch`, `LossBundle`, `ReconstructionBatch`, `ModelCapabilities`, `CaseSpec`, and shared trainer/evaluator over a bespoke trainer. General modules must not import named cases or the historical Demo50 source. Randomness must be explicit and seeded; evaluation sensor manifests and query indices must be persisted for matched comparisons.

Treat model names, parameter prefixes, field order, normalization statistics, sensor semantics, checkpoint selection, EMA state, and coherence/physics definitions as compatibility contracts. GL-RBF/CQ changes additionally need the hard gates for state keys/shapes, seeded initialization, gradients, microbatching, cached-K/V execution, geometry/reconstruction caches, observation consistency, source sampling, EMA, and strict checkpoint loading. Never hide a compatibility failure with `strict=False` or by weakening a numerical regression test.

Keep GPU selection in runtime configuration, separate from frozen scientific protocols; do not hard-code physical GPU indices or UUID allowlists in code or frozen contracts. Record the actual device and environment and honor current exclusions. Use epochs for training schedules. Saved recording definitions own ordered columns, their types, units and meanings, and loss-component accumulation order across resume; incoming configuration validates scientific content. JSON key order alone is not a scientific change, and ordinary resume or an authorized device or horizon change does not rewrite logs. Changes to resume or recording need a fresh-process save, reload, resume and append comparison against uninterrupted training.

External code requires a pinned upstream revision, license note, and attribution in [docs/provenance.md](docs/provenance.md). Do not vendor a historical repository as a monolith.

## Required checks

GitHub chooses checks from the changed paths. Keep documentation and parameter-only updates in separate PRs when they can stand on their own. Merge these updates after their applicable lightweight checks and the normal review requirements are satisfied.

| Changed area | GitHub checks |
| --- | --- |
| Ordinary README and documentation text or assets | Change classification |
| Shared, case and benchmark parameter files | YAML/JSON syntax, defaults composition and canonical stage validation |
| Manuscript bundles, layout metadata and publication checkers | Publication scope, links, previews and checker tests |
| CI rules and standalone analysis helpers | Routing tests and full CPU suite for CI changes, syntax for standalone helpers |
| Shared runtime source, case entry points, training/data/qualification launchers, runtime tests or dependencies | Full CPU suite |

Mixed changes receive all applicable checks. Manual workflow dispatch and unavailable comparisons run the full suite. The required GitHub status is `cpu-contracts` on every route.

The workflow cancels superseded runs on the same PR. The config job checks all canonical stage templates, including inherited settings, in parallel with runtime tests. Full runs use a history and rendering job plus four training jobs. The pytest plugin in `tools/ci/cpu_shards.py` assigns each remaining module to one job, including new modules. Register new tests that require historical commits or external rendering tools in the history group. The final `cpu-contracts` check requires every selected job to pass.

The complete CPU suite includes report generation and rendered-PDF checks. In addition to the Python extras in CI, Ubuntu/Debian environments need these system tools and fonts:

```bash
sudo apt-get update
sudo apt-get install --yes --no-install-recommends \
  poppler-utils pandoc libreoffice-writer fonts-dejavu-core fonts-liberation \
  texlive-latex-extra texlive-fonts-recommended lmodern
```

Poppler supplies `pdfinfo`, `pdftoppm`, `pdftotext` and `pdfimages`; Pandoc uses the TeX packages for its `pdflatex` path, while other report exporters use LibreOffice Writer. CI installs these explicitly rather than relying on the runner image. History-dependent compatibility fixtures also require a Git checkout with the historical commits, as provided by CI's full-depth checkout.

For runtime changes, run these from the repository root before opening a PR:

```bash
ruff check src tests scripts cases benchmarks tools
pytest
```

Also run the relevant config/case contract and smoke checks for your change:

- model changes: registry, state-dict, native-loss/backward, reconstruction, and checkpoint tests;
- data/sensor changes: dataset validation, split, manifest, and case tests;
- coherence changes: family contract, composition, observation-consistency, and short post-training tests;
- training/evaluation changes: checkpoint lifecycle, resume, rollout, and representative evaluation tests;
- physics changes: direct-PINN and physics post-training tests on a valid case;
- flow/GL-RBF/CQ changes: all point-cloud hard-gate tests;
- local GPU acceptance: when required and a compatible permitted GPU and optional dependencies are available, select the device at runtime and run `python scripts/smoke/models.py --device cuda:0`; here `cuda:0` is the logical device within the selected visibility, not a frozen physical index.

Cloud CI is intentionally CPU-oriented and does not run long training or require a GPU. Do not add generated benchmark outputs to make a test pass. If a payload or optional dependency is absent, report a clean skip with the reason and retain the contract coverage.

Under `UpdatePlans/`, Git shares only the four [manuscript chapters](UpdatePlans/Coherence_Manuscript_Foundation/00_Overall/README.md). Keep the plan and report libraries local. To reproduce the public link check in Bash, install the `docs` extra and run `python tools/docs/check_markdown_links.py UpdatePlans/Coherence_Manuscript_Foundation/{00_Overall,01_Theory,02_Computation,03_Posttraining} --portable` from the checkout root. For a local report, supply its own bundle path instead. Validate figure decoding, rendered pages and PDF links as described in [experiment artifact organization](docs/Experiment_Artifacts.md), and check the selected publication again in a clean Git export. Review the outgoing tracked files, including previously tracked files beneath ignored directories, and keep machine-specific file and directory aliases and raw campaign payloads out of Git.

For changes to publication scope or navigation, also run `python tools/docs/check_workspace_layout.py`. Never create root review/report aliases or put generated report workspaces in the current reading libraries. Use a unique task-owned temporary directory for small scratch and DATA2 cache storage for large/resumable work. Promote unique results and job/report verification evidence before cleaning confirmed disposable files; preserve unknown or pre-existing material. The location and deletion rules are defined in [the temporary-file lifecycle](docs/Experiment_Artifacts.md#temporary-files-and-cleanup).
