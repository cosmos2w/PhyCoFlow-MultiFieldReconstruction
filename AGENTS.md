# Project instructions

## Git handoff and publication

- Review the working tree (`git status --short`, `git diff`), staged diff (`git diff --cached`), and outgoing commits (`<remote-tip>..HEAD`) separately. Stage by path (`git add -- <paths>`) or hunk (`git add -p -- <path>`). Review staged paths and diff before committing. Preserve unrelated local work.
- Commit and push shared models, training and evaluation entry points, tests, reusable configuration, and maintained collaborator documentation during task closeout. Keep one-off report and analysis scripts, experiment-only configurations and launchers, and generated reports, figures, logs, checkpoints, and data local by default. Follow the publication rules below for explicitly shared material.
- Before pushing, refresh the destination tip. Review every outgoing commit and path, including earlier local commits and files added and later removed, plus the aggregate diff. Push the approved scope to the intended branch. Query the remote afterward and verify that its SHA equals the intended local commit. Report that SHA and what was uploaded or kept local.

## Research priorities and proportionate execution

- Use the minimum comparison that answers the model question. Engineering must enable it or fix a demonstrated failure. Blocking gates need a stated decision or scientific requirement. Tests, reproducibility and bookkeeping alone do not justify new work.
- Prioritize physical field accuracy and retention, held-out State/Scale/Shape improvement and training cost. Report fieldwise errors and coherence tradeoffs separately. Training loss alone cannot establish improvement. Inference latency, deployment throughput and memory require an explicit deployment study request and cannot gate scoring, checkpoint comparison or conclusions.
- Apply new defaults to new plans. Preserve active jobs, frozen protocols, historical evidence and authorization. Unrelated manifests, bookkeeping and optional diagnostics must not block ready experiments.

## Training horizons and useful checkpoints

- Smoke and resume trials qualify execution. For similar pretrained-model repairs, plan a **100-reporting-epoch learning review and provisional 500-reporting-epoch comparison**. Justify other horizons from prior curves and the model question. Add reviews only when they can change a decision.
- Use reporting epochs in descriptions and explicit config fields for training, learning rates, warmup, checkpoints, evaluation, plots and continuation. Derive backend counters from resolved epochs and verify conversions. Preserve historical configurations, logs and resume counters. Record objective-bearing visits and dataset-pass equivalents as exposure. Extra visits alone cannot establish optimization equivalence. Keep optimizer and coherence batch caps consistent.
- Before launch, state the initial and maximum authorized horizons, full cost forecast, and continuation and stop rules. Continue within authorization when field retention and coherence trends leave a useful question. Close persistent invalid or uncompetitive routes after adequate learning evidence. A weak short trial or round-number endpoint alone does not justify stopping or extending. Reaching 1000 epochs is never automatic. Extensions require a concrete question, evidence and remaining budget. Match learning age and exposure or disclose differences.
- Measure seconds per completed epoch and occupied GPU time from trainer records, separating data waits, updates and assessment. Reuse valid source, resume and recording qualifications. Repeat only checks affected by change or failure.

## Evaluation scope and turnaround

- **Use approximately 10% of each needed split by default**, including TRAIN, VALIDATION, TEST and diagnostic metrics. Select reproducibly at random or take the first 10% in dataset order. Use matched sample IDs across models. Full-population evaluation requires an explicit request, including for complete comparisons or final reports.
- **Keep TEST locked unless explicitly authorized.** Default routine held-out evaluation to the declared VALIDATION panel. Use TRAIN evaluation only for a specific fitting or diagnostic need. Disclose selection on VALIDATION and reserve independent confirmation for evidence independent of selection.
- Default expensive assessments to a cached baseline, one useful learning review and the planned endpoint. Recovery checkpoints and ten-epoch plot refreshes do not authorize more inference or scoring. Evaluate one predeclared raw or TRAIN-nominated output per checkpoint. Amplitude or frontier sweeps need an explicit question and budget.
- Generate predictions once per checkpoint, matched panel and member manifest. Reuse them for field errors, coherence, task metrics and figures. Cache immutable SOURCE and reference transforms and blend cached endpoints where authorized. Preserve physical masks, units, support, member independence and count, and metric definitions.
- Forecast I/O, GPU generation, CPU State/Scale/Shape scoring and the final CPU queue. Report CPU and GPU work separately. Plan for added wall time at **20% or less of planned training time** while keeping coverage. Remove unneeded checkpoints, output policies and metrics first. Reuse exact computations with existing scorers and workers bounded by measured CPU and memory costs. Budget essential excess before launch. Avoid new schedulers, provenance frameworks or broad synthetic testing for one comparison.
- Return field retention and available coherence from saved predictions promptly. Identify pending required metrics before the final decision. Keep required report checks and proportionate diagnostics. Include failures in costs, and label missing costs as unknown or bounded. Limit only affected cost claims. Unrelated profiling and accounting must not delay valid model measurements.

## GPU portability

- Select GPUs in runtime configuration. Keep physical indices and UUID allowlists out of training and evaluation code, frozen protocols, provenance identities and qualification gates. Record the actual device and environment, check compatibility and ownership, and honor the latest explicit exclusions. A permitted device change alone needs no refreeze, requalification or approval. Retire superseded preferences. Use the same hardware for performance comparisons or label hardware differences.

## Loss-curve recording and refresh

- **Plot every training and validation loss and loss component against reporting epochs on a logarithmic y-axis** across all backbones and stages, including the first plot, resumes, refreshes, exports and reports. Use `style_loss_axis` in `src/phycoflow_reconstruction/training/history_plotting.py`. It uses log for positive values and labeled symmetric log when values include zero or negatives. Preserve recorded values and choose diagnostic axes independently.
- Save curves when history first becomes available, **every 10 completed epochs**, and at validation checkpoints, pauses and completion, including on resume. Keep this cadence in plans, launchers and configs unless explicitly changed by the user. The legacy `runtime.plot_every_steps` counts epochs and defaults to `10`. Refresh from existing history without extra inference, evaluation or optimizer updates. Keep complete histories and curves in the case-owned run `logs/`. Trainer plotting grants no monitoring authority.

## Mandatory run-monitoring policy

Applies to all cases, experiments, runs and delegated tasks, including primary and coordinating agents.

1. **Primary agents may repeatedly poll an ongoing run only on explicit request for primary-agent polling.** Routine requests to finish, wait, monitor or report status grant no repeat polling authority. A direct status question allows one bounded check. Polling includes logs, status, processes, GPUs, terminal/tmux and checkpoints read to learn progress.
2. **Delegate ongoing monitoring to a Luna light subagent** with `model: "gpt-6-luna"` and `reasoning_effort: "low"`. If Luna is unavailable, report it and use no substitute. Use launch receipts and available timing to brief the monitor without another inspection when they suffice. Give the run identity, expected duration or epoch-time estimate, meaningful milestones, completion/failure signals and notification requirements.
3. Schedule sparse checks in advance around the expected finish and decision-relevant milestones. Wait until those times. Default to no short-interval, per-epoch or per-update polling. Revise the next check from the latest scheduled observation when timing changes.
4. The monitor pushes milestones, completion and actionable failures with the run identity, observed state and relevant paths. Omit unchanged updates and raw log dumps. The primary agent does independent work or hands off with the arrangement recorded. Avoid repeated status requests, agent listings, and sleep or wait-timeout loops to recover progress.
5. Keep automatic trainer logging, validation, checkpoints and plots on schedule. One-time launch/resume verification, bounded diagnosis after a failure notification and final artifact analysis are permitted. Monitoring is read-only unless separately authorized. Stopping monitoring leaves the experiment running.

For long-running execution plans and prompts, reference this policy, name the Luna monitor and give the check schedule. Only explicit user instructions override the corresponding monitoring restriction.

## Mandatory experiment artifact organization

Follow the [artifact guide](docs/Experiment_Artifacts.md) for campaign layout, publication, migration and cleanup. Locate owners and aliases in the [storage map](docs/Storage_Map.md).

- **Store generated payloads on DATA2** under `/data2/wanglz/PhyCoFlow-MultiFieldReconstruction/` with a stable case-owned alias. Verify mount, write access, capacity and alias target before launch. Never fall back silently to HOME. Keep one campaign index, immutable attempts, provenance, split and coupling identities, complete job and lease timers, and failed attempts. [Campaign layout](docs/Experiment_Artifacts.md#campaign-organization).
- **Protect active and historical material.** Never move or relink active work. Relocate only authorized terminal material. Verify ownership, copies, hashes and aliases before authorized cleanup. Preserve originals, hash-bound paths and historical bytes as specified in the guide, and record archive and relocation status. Leave other legacy layouts in place. [Verified migration](docs/Experiment_Artifacts.md#verified-migration).
- **Limit remote `main` publication from `UpdatePlans/`** to `Coherence_Manuscript_Foundation/{00_Overall,01_Theory,02_Computation,03_Posttraining}/`. Keep the manuscript index and method PDFs under `00_Overall/` and chapter assets with their chapters. Other plan and report collections stay local. Follow the [publication rules](docs/Experiment_Artifacts.md#plans-reports-and-archives).
- **Keep reading copies in ordinary directories** under `UpdatePlans/_Plans/` and `UpdatePlans/_Reports/`. Use `_bk` for closed copies and retired aliases and update maintained links. Keep raw evidence, earlier report versions, previews, receipts and scratch with their DATA2 campaign. Keep report aliases and generated reports out of the checkout root.
- **Verify report portability.** Keep selected Markdown/PDF and relative PNG/PDF figure pairs as ordinary files, with a compact evidence index. Run `python tools/docs/check_markdown_links.py <report-bundle> --portable` and verify a relocated or clean Git export. Run `python tools/docs/check_workspace_layout.py` before delivery.
- **Keep scratch and cleanup scoped.** Use task-owned `/tmp/phycoflow-<task>-<unique>/` for small disposable files and DATA2 cache for large or resumable work. Preserve unique evidence, resumable state and required logs in durable storage. Clean only confirmed task-owned, reproducible files with no active writer or retained dependency. Unlinking an alias grants no authority over its target. Keep uncertain files in one review list. [Temporary-file rules](docs/Experiment_Artifacts.md#temporary-files-and-cleanup).

## Manuscript publication

- Within `UpdatePlans/`, share only the four chapters under `Coherence_Manuscript_Foundation/` and the selected `Premise_Visualization_Study/{Manuscript_Background,Posttraining_Results}/` bundles, on both `main` and `cosmos2w/theory-repair-v6`. Keep the manuscript index and method PDFs under `00_Overall/`, and keep chapter assets with their chapters. Store work-in-progress manuscript reports and prior editions under `UpdatePlans/_Reports/Coherence_Manuscript_Foundation_Develop/`. The top level of `UpdatePlans/` contains only `_Plans/`, `_Reports/` and `Coherence_Manuscript_Foundation/`. See `docs/Experiment_Artifacts.md`.
