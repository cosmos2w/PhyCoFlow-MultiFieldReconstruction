# One bounded allocation continuation

Purpose: finish archived KS/Brusselator source, post-training, supplement and report
cohorts, then resume the separately versioned KS residual Native/Base source trial.
This is continuation of approved studies under the relaxed compute budget, not
new confirmation or an unlimited allocation policy.

Resource cap: one H100, 12 CPUs, 125 GiB requested memory, eight hours, account
cnteef / gpu-h100. Depend on termination of verified allocation 18037781; never
borrow allocation 18037809. No automatic submission of another allocation.

The entrypoint independently verifies that the predecessor is absent from the
active queue and has a terminal accounting state before launching any scientific
worker. Original commands are copied verbatim and identity-checked. New logs and
a new host/allocation receipt preserve old queue records; cross-host PIDs are not
interpreted as local liveness. A shared lock excludes duplicate continuation
drivers. All training uses its own immutable run identity and optimizer resume.

Legacy workers run with their existing concurrency. The residual Native and Base
commands run sequentially only after those workers finish, avoiding an added
full-DDIM alignment memory load. Completed phases authenticate and return without
retraining. A nonzero child exit stops only the continuation's own child process
groups and records failure; it does not silently bypass scientific checks.

The syntax/manifest-only check uses PHYCOFLOW_CONTINUATION_VALIDATE_ONLY=1 and
performs no training or allocation submission. Pending scheduler state is not
evidence that a computation has run. Generated production PDFs still require
visual inspection. A completed batch is not the full PhyCoFlow goal's completion.
# Read-only inspection

Run `../../.venv/bin/python inspect.py` from this directory, or
`.venv/bin/python docs/canonical-continuation-v1/inspect.py` from the workspace
root. The saved script queries live scheduler/process state separately from
completion artifacts and reads update budgets directly from each frozen config.
It starts no workers and changes no experiment files. History steps are the last
recorded validation step, not necessarily the current optimizer step. Completion
records and report existence still require scientific authentication before use.
