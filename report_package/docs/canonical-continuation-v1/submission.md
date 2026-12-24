# Submission and guard checks

Active continuation job: **18104837**, submitted with dependency
`afterany:18037781`, one H100, 12 CPUs, 125G memory, eight-hour maximum,
account cnteef, gpu-h100. No automatic subsequent allocation is submitted.

Job 18104647 was verified pending with an unfulfilled dependency, then cancelled
before running and replaced by 18104837. The replacement uses an active-job list
instead of querying a possibly purged predecessor job directly with squeue.
Terminal accounting state is still independently required. No checkpoint or
dataset was removed; the cancelled job can be reproduced from the archived
submission/protocol, but should not be relaunched alongside its replacement.

Checks before submission:

- `bash -n` passed.
- Manifest-only validation authenticated five unchanged legacy commands and both
  pinned residual phase commands; it launched no workers.
- Running the entrypoint in the predecessor allocation was correctly rejected
  before worker launch: a distinct continuation allocation is required.
- The residual adapter passed 29 focused regression tests; after import cleanup,
  its eight new tests passed again and lint passed.

The scheduler copies the submitted shell script. Its runtime manifest is
checksum-bound, and source/config/protocol hashes are verified before scientific
work. Later edits must use a new, separately validated submission, not silently
reinterpret this queued job. See manifest.json, run.sh and the KS source release
receipt for exact commands, source identities and tests.

Runtime logs: `/scratch/zituoc/phycoflow-scaleup.lG3n7e/canonical-continuation-v1-18104837.log`.
Per-worker logs/status: `/scratch/zituoc/phycoflow-scaleup.lG3n7e/canonical_continuation_v1/18104837/`.
Pending scheduler state is not a completed computation or a finished scientific goal.
