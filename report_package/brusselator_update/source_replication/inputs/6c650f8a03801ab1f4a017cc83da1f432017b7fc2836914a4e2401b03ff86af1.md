# Fixed filtered Brusselator source replication

Prepared 2026-09-08 after the complete source-142 sampler trial and filtered
endpoint engineering/gradient/import checks. This protocol precedes new alignment
outcomes on sources 143–146. Source 142 motivated the design and is excluded from
the primary replication estimate. This is development, not fresh confirmation.

## Claim and decisive comparison

The fixed eight-step source obtained by 5,500 additional raw Data-alignment
updates and grid-32 observation-preserving filtering improves native unobserved-v
gradient reconstruction without increasing normalized MSE against both frozen
Base plus the same filter and archived 300-update Data plus that filter, across
four independently initialized source models in the existing canonical regime.

This tests source competitiveness and whether additional alignment helps beyond
filtering alone. It does not test a coherence benefit, an equal-compute training
advantage, a posterior-identifiability claim or PDE comparability. The long
alignment has more optimization and checkpoint opportunities than the archived
300-update control; both costs and selection differences remain explicit.

## Fixed source, information and acquisition

Use completed archived Brusselator Native/Base sources 143, 144, 145 and 146,
with authenticated configurations, full 8,000/1,500-update completion histories,
selected checkpoint digests and existing data audit. Models share the same 192
training trajectories, normalizer and architecture; independent seeds do not
make the shared dataset independent. Prior archived results on these sources
are already known. No new Native optimization or source-seed selection occurs.

Import each Base into a separate raw-alignment directory. Continue the unchanged
CanonicalPost Data objective: raw full-field endpoint MSE plus 0.1 native
v-prediction loss, AdamW at 2e-5, original weight decay and clipping, no EMA,
batch four, eight DDIM steps. Complete exactly 5,500 additional updates per
source. Use the existing source-seeded batch/noise schedules. Checkpoint and
one-draw validation-MSE selection every 250 updates, including step zero: 23
opportunities. Preserve full spent updates even if an earlier checkpoint wins.

Only after raw alignment completes, import its selected weights unchanged into
FilteredExperiment. Its endpoint downsamples and upsamples both fields through
the existing periodic grid-32 operator, then restores exact observed u. The
import is zero-update source preparation, with full acquisition provenance;
filtering is not inserted retrospectively into the raw alignment loss. All later
post-training arms must use this same filtered endpoint in loss and evaluation.

The 256-by-256 fields, 128 u-only observations, observation masks, sampler,
normalization and information contract remain fixed. No v observation or
physical-time input is introduced. Dense targets and paired derivatives are
evaluation/training supervision only, never model conditioning.

## Complete comparator matrix

For every source evaluate these six outputs on all 32 validation ICs, frames
1/120/239 and two paired draws, at native resolution, with common-band 64/128
diagnostics retained separately:

| Output | Additional optimization | Endpoint |
| --- | ---: | --- |
| Frozen8 | 0 | Original Base, eight steps |
| Frozen8+Filter | 0 | Same Base with grid-32 filter |
| Aligned8 | 5,500 | Completed raw alignment |
| Filtered8 | Same 5,500, counted once | Authenticated filtered source |
| ArchivedData | Historical 300 | Existing selected Data checkpoint |
| ArchivedData+Filter | Same historical 300, counted once | Same checkpoint with grid-32 filter |

The archived Data validation values are recomputed into this study's output
directory under the same evaluation contract. Existing test records stay closed.
Each output has 192 IC/frame/draw records; the four-source study has 4,608 rows.
Preserve every native metric, both field-specific errors, physical residual
floors, common-band metrics and fixed first-two-IC field examples. Common-band
success cannot replace a failed native endpoint.

## Frozen analysis and development decisions

Average frames/draws within each IC and source, then average the four source
means equally. The primary contrasts are Filtered8 versus Frozen8+Filter and
versus ArchivedData+Filter. Report paired absolute differences and relative
changes for all metrics. Use 10,000 crossed source/IC bootstrap draws with
seed 20260908; draw four source indices and 32 IC indices independently with
replacement and preserve their pairing across methods. Four-source percentile
intervals have limited seed precision and omit checkpoint-selection uncertainty.

The prospective development mean screen requires normalized MSE no higher and
native v-gradient error strictly lower for both primary comparators on the
four-source aggregate. Zero is a proposed strict ordering threshold, justified
by the extra optimization cost and strong controls; it is not a confirmation
non-inferiority margin. Also report each source's endpoint ordering, the worst
source and leave-one-source-out signs; do not remove adverse seeds or make
source-specific recipes. Source 142 is shown separately, never pooled into the
primary estimate to rescue a failed ordering.

- Pass with both endpoint difference intervals entirely favorable motivates a
  separately frozen matched post-training protocol; it is not source promotion
  or authorization to launch that protocol automatically.
- Mean screen passes but any primary interval includes zero: label uncertain;
  review source variation and acquisition cost before deciding on further work.
- Any primary mean ordering fails: retain the failure and perform source-design
  review. No grid, learning-rate, budget or seed expansion follows automatically.
- Missing, corrupt, nonfinite or incomplete source/evaluation evidence: no
  aggregate screen. Preserve the failed attempt and optimizer history for review.

Secondary contrasts separate raw alignment and filtering: Aligned8 versus
Frozen8/ArchivedData, Filtered8 versus Aligned8, Frozen8+Filter versus Frozen8,
and ArchivedData+Filter versus ArchivedData. They cannot override the primary
screen. No physical-metric checkpoint reselection is allowed.

## Assumptions, budget and stopping

| Assumption | Current evidence / next check | Failure consequence |
| --- | --- | --- |
| Endpoint preserves differentiability and exact sensors | Completed native-grid engineering tests and source-142 forward import | Reject changed implementation identities |
| All objectives can act through filtering | Source-142 paired training audit; activity is source-dependent | Recalibrate on each future post-training source; do not inherit scales |
| Source benefit survives model variation | Unknown; this four-source experiment | Retain failure/uncertainty rather than choose successful seeds |
| u-only inputs identify useful v structure | Unresolved, no identifiability bound | Preserve information limitation and all v diagnostics |
| Bounded execution fits | Source-142 long training took 1,907.6 seconds; four repeats suggest about 2.12 training hours | One H100 allocation capped at four hours; stop without automatic resubmission |

The budget is 22,000 new updates and 198,000 training batch forward calls
(792,000 sample forwards at batch four), excluding validation and backward
work. Run sources sequentially in one proposed four-hour allocation, CPU12,
125 GiB host memory, no requeue. Each source retains a first optimizer update
and requires 14 GiB allocated-memory headroom before continuation. Checkpoint
pauses preserve that update; do not run a disposable pilot or restart from Base.

Record training phase timers, synchronized evaluation invocation time, whole
invocation time, peak allocated GPU memory, scheduler occupancy and source/import
hashes. These overlap and are not summed into a false total. Evaluation invocation
time includes metrics/I/O and is not a pure inference latency benchmark. Original
Native/Base and archived Data costs are already in the cost ledger.

The ladder is completed engineering and training-only audits, this independent
source development trial, fair post-training and selected-recipe replication,
then separately locked fresh confirmation. Unknown-PDE and forecasting claims
remain deferred. No script submits jobs. A concrete release, tested launcher,
complete-cohort collector and analysis verification are required before execution;
this document alone neither launches a worker nor changes confirmation margins.
