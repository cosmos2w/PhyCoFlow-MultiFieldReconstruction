# Fixed Brusselator sampler analysis

## Completed production result: 2026-09-08

Job 18146188 completed with exit 0:0 at 15:40:21 UTC after all three budgets
(1,500, 1,500 and 5,500 updates) and full evaluations. The unchanged frozen plan
produced the [numerical archive](source142-v1/analysis.json) and
[three-page report](source142-paper-v1/manuscript.pdf). Independent raw-row replay
reconciled 550 means, 220 contrasts/intervals and all three screens; every PDF
page was visually inspected. Collection authenticated 302 inputs and copied
284 metadata/code inputs. The ten evaluation records contain 1,920 rows, including
the exact duplicate Frozen8 replay.

All three predeclared mean-order screens fail. Align32's native v-gradient
error is 1.011 times Frozen32's, despite lower mean MSE; both endpoint difference
intervals include zero. Against the forward-call-matched Align8_calls control,
Align32 has 14.48% higher MSE but 61.69% lower v-gradient error. Against archived
Data+Smoothing32, its MSE ratio is 0.9320 and v-gradient-error ratio is 2.3624;
the latter absolute difference is 1.1595 (nominal 95% interval 0.8004 to 1.5947).
These results do not establish raw-source competitiveness or justify promotion.
Smoothed outputs remain separately reported; they do not replace raw Align32
in the fixed screens. This is single-source validation, not fresh confirmation.

Align8_calls selected update 3,250 after spending all 5,500 updates. Its 23
checkpoint opportunities versus seven in each short arm remain explicit.
Scheduler duration was 3,723 seconds (1.03417 allocated H100-hours), overlapping
the reported phase timers rather than adding to them. See the
[production review receipt](production-review-v1.json).

The required [source-design review](source-design-review-v1.md) closes the raw
Align32 trial and proposes investigating a separately defined eight-step filtered
source. It identifies the current filter's detached evaluation path as an
implementation issue to resolve before training, and retains the post-hoc nature
of the proposal, source-replication requirement and separate compute boundary.

## Historical preparation and execution: 2026-09-08

The user approved the bounded trial; job 18146188 is running. Align32 and
Align8_updates are complete, while Align8_calls is still running. This supersedes
the historical not-run/pending-approval status below. Full comparisons remain
deferred until the third arm completes.

The separate [numerical replay checker](verify.py) and [PDF presentation](presentation.py)
are now prepared without changing the original analysis plan or computation.
Five new replay checks plus the original thirteen checks pass. The checker uses
independent IC averaging and multiplicity-weighted bootstrap arithmetic to
reconcile 550 means, 220 comparisons/intervals and all three screens from archived
rows. Production execution of this checker remains unverified until the report
exists. Corrupted means, intervals, screen decisions and coverage are rejected by
the synthetic checks.

All three pages of the [synthetic PDF](presentation-engineering-v1/manuscript.pdf)
were visually reviewed. Its two-IC fixture tests layout only; every page labels
it as engineering data. The planned production cohort remains 32 ICs. The PDF
preserves native metrics, endpoint intervals, common-band diagnostics and costs,
including the 23-versus-seven checkpoint opportunity difference in the long
control. All 55 metrics remain in the original numerical archive. The production
report probe still rejects incomplete Align8_calls before outcomes and creates
no output directory. See [preparation evidence](presentation-preparation-v1.json).

After producing the original report with the command below, obtain its
`analysis.json` SHA-256 and replace `ACTUAL_ANALYSIS_SHA256` in both commands:

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python docs/brusselator-sampler-results/verify.py --report docs/brusselator-sampler-results/source142-v1 --analysis-sha256 ACTUAL_ANALYSIS_SHA256
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python docs/brusselator-sampler-results/presentation.py --source docs/brusselator-sampler-results/source142-v1 --analysis-sha256 ACTUAL_ANALYSIS_SHA256 --output docs/brusselator-sampler-results/source142-paper-v1
```

The production PDF requires the completed independent verification and a fresh
output directory. Every actual production page still needs visual inspection.

## Original frozen preparation record

Status: **analysis prepared; production alignment has not run**. This implements
the existing [sampler protocol](../brusselator-sampler-alignment-v1/protocol.md),
without changing the source trial, checkpoint rule or numeric screens. It does
not submit or run training. The additional allocation remains a separate pending
authorization decision.

[plan.json](plan.json) binds the original release, zero-update import receipts,
report code and the original full validation contract. Its SHA-256 is
`2cc5585e27b0511d5b3b0d4112938e96b70d3490154dd1a9c7acffd338aac8c4`.
The archived smoothing control was already observed when the source protocol
was written; no new alignment outcome existed when this analysis was frozen.

The collector requires all three completed training arms before opening
evaluation outcomes. It authenticates release files, checkpoint digests, imported
source identities, phase budgets, complete selection histories, MSE-selected
steps, sidecar/status checksums and example archives. Every arm must cover all
32 validation ICs, three frames and two draws exactly once with all 55 native,
common-band and tail-power metrics. The duplicate Frozen8 evaluations must replay
exactly. Dataset split metadata are read directly; full dataset bytes are not
rehashed by this reporting command.

The three screens remain separate:

- Alignment mechanism: lower native v-gradient error and no higher MSE than
  both Frozen32 and Align8_updates.
- Training-call advantage: that ordering against Align8_calls separately.
- Competitive raw source: no higher MSE or native v-gradient error than archived
  Data+Smoothing32. Smoothed Align32 cannot replace the raw candidate.

Paired IC-bootstrap differences use 10,000 resamples with seed 20260908 after
averaging frames and draws within IC. A mean advantage with an endpoint interval
including zero is labelled uncertain. These descriptive intervals omit source
replication and checkpoint-selection uncertainty. Zero control means give
undefined ratios; comparisons still use the direct mean ordering. Passing a
screen does not automatically promote a source or authorize another trial.

Once all trial outputs are complete, run from the workspace root:

```bash
.venv/bin/python docs/brusselator-sampler-results/report.py \
  --plan docs/brusselator-sampler-results/plan.json \
  --plan-sha256 2cc5585e27b0511d5b3b0d4112938e96b70d3490154dd1a9c7acffd338aac8c4 \
  --output docs/brusselator-sampler-results/source142-v1
```

The output includes Markdown, all metric means in CSV, detailed JSON with paired
intervals and source/event/cost evidence, and a native-endpoint figure in PNG/PDF.
Prior report directories are preserved. Large checkpoints/datasets/example
archives stay at their authenticated paths; copied metadata/code do not establish
durable preservation of those large artifacts. Runtime-event records retain the
separate pilot and failures; final invocation time is not total campaign time.
Controlled inference latency and full acquisition costs remain separate work.

Thirteen focused checks passed, including a complete synthetic-file collection,
strict/inclusive screen boundaries, zero controls, independent cost-matched
failure, damaged checkpoint rejection, missing selection-history rejection,
coverage/identity failures and unchanged Frozen8 replay. Synthetic records are
test fixtures only. The actual production command failed before output creation
at the missing Align32 status, as intended. Lint passed. Production collection
and figure rendering/visual inspection are still unverified until the real trial
finishes. See [preparation-receipt.json](preparation-receipt.json).

```bash
.venv/bin/python -m pytest docs/brusselator-sampler-results/test_analysis.py -q
```
