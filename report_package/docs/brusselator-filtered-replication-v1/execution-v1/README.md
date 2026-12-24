# Ready bounded Brusselator replication job

**Execution update, 2026-09-08:** the user approved this request. Job
**18158333** was submitted once after all 326 inputs authenticated again and
was observed running with the approved resources. See [submission.json](submission.json).
Scientific completion remains pending. The preparation record below describes
the state before this authorization and submission.

The executable [submission](run.sh) is ready for a resource decision: **one H100,
at most four hours**, 12 CPUs and 125 GiB host memory. It sequentially repeats
the fixed 5,500-update eight-step alignment on sources 143–146, imports the
grid-32 filtered endpoint, evaluates all six controls and collects/independently
verifies the complete study. Total new optimization is capped at 22,000 updates.
Source 142 remains the design source and is excluded from the primary estimate.

The [release](release.json) pins 326 inputs, including all source imports,
scientific code, protocol, collector, independent verifier and launcher. Its
SHA-256 is `0f4787c979eff51c74eb78c64cd4fb16ca16d80f4024f3a18fba22d2c11eb675`.
The script SHA-256 is
`88742900aff7a19d54cbacda41c9e08a39aa514ed4cee94660c1d3c10a10f13d`.

Thirty-eight focused checks pass, alongside the previously completed two CPU
pipeline checks. The production-sized synthetic collection independently
reconciles 4,608 rows, 1,650 means, 385 contrasts/intervals and the development
screen. It retains full spent budgets and selected checkpoints separately.
The real incomplete trial is rejected before report output creation.

`launch.py --validate-only` authenticated all 326 inputs and four prepared sources
without launching workers. Shell syntax and `sbatch --test-only` pass. The latter
returns an admission estimate, not a submitted job. A subsequent named-job queue
query was empty. See the [preflight record](preflight.json).

The launcher requires its exact job name, project account, one H100, four-hour
time limit and host resources; it rejects requeue/restart and pre-existing
optimization. Allocation and per-source locks prevent duplicate workers. Each
source keeps its first optimizer update and must pass the 14 GiB memory-headroom
check before continuing. A failure stops the job and retains its artifacts;
there is no automatic new allocation, restart or tuning. Source receipts bind
each completion to this execution release and the same allocation. The report
archives that provenance as well as all evaluation rows and metadata.

After explicit authorization, the exact submission command is:

```bash
sbatch --parsable /home/zituoc/PhyCoFlow/docs/brusselator-filtered-replication-v1/execution-v1/run.sh
```

No job has been submitted. This would be a new allocation beyond the two completed
approved trials. It performs development replication, not fresh confirmation,
and introduces no confirmation margin. Native memory usage and scientific results
remain unmeasured until the authorized run. Numerical completion will still need
production figures, visual review and integration into the paper/cost inventory.
