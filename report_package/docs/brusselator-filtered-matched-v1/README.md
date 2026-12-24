# Filtered Brusselator matched post-training

**Submitted and running:** job18186395, one H100 with a four-hour cap.
The [submission receipt](execution-v1/submission.json) records the single
submission and release digest. All359 released inputs authenticate; shell syntax
and scheduler test-only checks passed. The [engineering review](engineering-review.json)
records17 passing checks, including real filtered Data training through300
updates, first updates for PDE and all seven coherence combinations, source
preservation, corrupted-artifact rejection and complete synthetic report replay.
Monitor
`/scratch/zituoc/phycoflow-scaleup.lG3n7e/brusselator_filtered_source_v1/seed142/filtered_matched_v1/status.json`
and the job log `br-filtered-matched-v1-18186395.log` in the parent scratch root.
Do not resubmit the existing release.

The user requested proceeding with the Brusselator test after reviewing the
filtered source replication. The [protocol](protocol.md) defines the next
development study on source142:21 coherence candidates,21 PDE candidates and
seven exact-rate Data controls,300 updates each. Every method uses the same
eight-step, grid32 filtered endpoint during loss, calibration and evaluation.

The prior four-source trial found clear MSE gains but uncertain additional
v-gradient gains from alignment. This study retains that qualification while
directly testing coherence post-training. Source142 supplies development
selection; subsequent fixed-recipe replication remains separate.

The implementation lives in
[cases/filtered_matched](../../code/PhyCoFlow-MultiFieldReconstruction-main/cases/filtered_matched/).
It adapts the existing KS matched plan, gated execution, artifact collection and
independent numerical verifier in a new namespace, preserving all sealed prior
code and source identities. Brusselator uses relational B and native v-gradient
selection, with17 native evaluation metrics and three frames per IC. The common
development MSE safeguard is5% against Data at2e-5; no confirmation margin is set.

The complete synthetic file report covers49 candidates plus frozen filtered Base,
9,600 evaluation rows,850 means and153 metric contrasts with paired-IC intervals.
It is stored at
`/scratch/zituoc/phycoflow-scaleup.lG3n7e/br-filtered-matched-engineering-v1/filtered_matched_v1/report-v1`.
Its figure was visually checked. Synthetic values are prominently labeled and
are not scientific results. The source142 import files remain byte-identical.

Production uses one H100,12 CPUs,125GiB and a four-hour cap, with no requeue,
automatic restart or automatic resubmission. Eight-batch GPU calibration must
finish at all seven rates with all A/B/C/PDE active before any child trains.
First-update optimizer and14GiB memory-headroom checks precede continuation.
All candidates must complete before physical strategy selection; negative
findings, no-ops and full spent costs remain explicit.

The automatic report writes every candidate's metrics, selected roles, all fixed
contrasts and independent replay results, plus a physical-effect figure. Actual
scientific conclusions require the completed job and review of its report.
