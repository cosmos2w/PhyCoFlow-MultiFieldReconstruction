# Execution-only queue split

2026-09-07: split the serial cross-case post-training queue into one queue per case
to use the existing H100 allocation more effectively. The old worker is deliberately
terminated; its logs and atomic optimizer checkpoints are retained. No completed
run, source checkpoint, experiment setting, update budget, random seed schedule,
calibration, selection rule or scientific artifact is replaced.

Both new workers call the unchanged `study.run_source`, `CanonicalPost` and
evaluation code. They resume existing incomplete children from their optimizer
checkpoints. The external queue launch records archive the exact commands. Each
case has a unique writer; no worker is allowed to train the same source/arm as
another worker. The new workers set one CPU intra-op thread to reduce host-side
oversubscription alongside the unchanged source-training queue. This is a runtime
execution setting, not a different numerical solver or training objective.

Original post queue: `canonical_extension_post_queue_v1`, worker PID 3913193,
study child PID 3913204. Inspect its authoritative liveness and parent/command
binding before sending SIGTERM to that child. The deliberate interruption may
appear as exit code -15 in the preserved old queue result. New case queues use
distinct directories and never relaunch the serial worker concurrently.
