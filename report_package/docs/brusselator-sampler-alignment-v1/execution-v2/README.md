# Approved sampler submission

Submitted once as **18146188** after the user approved both pending bounded jobs.
See the [shared submission receipt](../../bounded-resume-2026-09-08/submission.json).
The scientific release, launcher, 8,500-update budget and resource cap are unchanged.

The original `afterok:18104837` dependency failed Slurm's read-only scheduler test
with `Job dependency problem`. Accounting confirms that predecessor completed with
exit 0:0, and its scientific receipt is complete. This version removes only the
obsolete dependency line. The unchanged launcher independently checks predecessor
scheduler/scientific completion before execution. The original script is preserved.

Shell syntax and the revised scheduler test passed. All 232 scientific release
inputs and the launcher hash authenticated before submission. Each allocation is
capped at one H100, 12 CPUs, 125 GiB and eight hours, with no automatic resubmission.
The pilot and scientific screens remain execution gates, not claimed successes.
