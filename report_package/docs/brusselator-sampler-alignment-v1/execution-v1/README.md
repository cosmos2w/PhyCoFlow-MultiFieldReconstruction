# Proposed bounded sampler allocation

Status: prepared and checked; **not submitted**. Authorization for this one
additional allocation has been requested because CURRENT_GOAL.md explicitly
limits automatic submissions beyond job 18104837.

[run.sh](run.sh) requests one H100, 12 CPUs, 125G host memory and at most eight
hours under account `cnteef`, partition `gpu-h100`. Dependency
`afterok:18104837` requires the archived cohorts and KS residual continuation to
finish successfully. An invalid dependency cancels this proposed job. Requeue
and automatic further submissions are disabled. These resources are a cap,
not a guarantee that all work will finish within the walltime.

The script binds [launch.py](launch.py) by SHA-256. The wrapper verifies the
existing 232-file sampler release, the new allocation's identity and the
predecessor's scheduler completion plus scientific completion receipt. It then:

1. Runs exactly one new Align32 update through the frozen trial entrypoint.
2. Requires the saved optimizer step, post-training identity, allocation and
   release to agree. The recorded allocated-memory peak must leave at least
   14 GiB below total device memory. This engineering gate does not measure all
   CUDA reserved/non-PyTorch memory and makes no scientific success claim.
3. Preserves the pilot optimizer checkpoint and runs Align32, Align8_updates
   and Align8_calls sequentially, including their full validation evaluations.
4. Verifies all three declared update budgets and records success or failure.

The fixed total is 8,500 additional updates and 112,500 training batch denoiser
forward calls. The pilot update belongs to the Align32 trajectory and is not
discarded or counted twice. Prior partial sampler optimization is rejected by
this fresh-pilot submission; a later resume requires an explicit review. No
sampler source has yet passed its production memory or scientific screens.

Six focused pilot checks passed. The exact shell entrypoint passed `bash -n`
and validation-only authentication without launching workers. Its production
path rejected the current workspace allocation before accessing CUDA or starting
training. [submission-plan.json](submission-plan.json) records the exact submit
arguments, resource cap, code hashes and checks. After authorization, verify
these hashes and submit that single recorded command; retain the returned job ID
and scheduler receipt. No submission was made during preparation.

Slurm's `sbatch --test-only` also accepted this exact script with exit zero;
see [the scheduler check](scheduler-test-only.json). Its printed job number and
start estimate describe a hypothetical request. A subsequent live queue query
found no `phycoflow-sampler-v1` job. This check is not submission or authorization.
