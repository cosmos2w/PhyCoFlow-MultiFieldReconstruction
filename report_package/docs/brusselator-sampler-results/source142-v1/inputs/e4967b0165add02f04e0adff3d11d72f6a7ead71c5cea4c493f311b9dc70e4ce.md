# Brusselator sampler-alignment development trial v1

Status: prospective source-development protocol, prepared under CURRENT_GOAL
priority 4 and the accepted bounded development budget. Production training has
not started. This trial opens validation only and changes no archived source,
post-training selection, test cohort or confirmation verdict.

## Hypothesis and competing explanations

Starting from the same source-142 eight-step Base weights, endpoint alignment at
32 DDIM steps can improve unobserved-v gradient reconstruction over using those
weights at 32 steps without adaptation, and over additional eight-step alignment,
without increasing validation MSE. This tests a source/sampler intervention, not
coherence benefit, PDE comparability or an identifiable conditional posterior.

The completed validation sampler audit motivates 32 steps: Base v-gradient error
was 1.98891 versus 5.81837 at eight steps, with MSE 0.186233 versus 0.187676.
The 64-step error was 1.85298 at twice the 32-step inference calls. These already
observed development values inform this protocol; the trial is not a pristine
confirmation. Thirty-two steps is fixed before new alignment outcomes.

Competing explanations are a pure inference effect, extra optimization, extra
training denoiser calls, and removable high-frequency noise. Separate controls
address each; no one comparison matches all computational dimensions.

## Fixed model, data and supervised information

Reuse the completed archived source-142 Base checkpoint, with its checkpoint,
completion, configuration and data identities pinned in settings.json. Import
weights into separate run directories with explicit zero-update import receipts.
The compatibility path Base/best.pt in each new directory is an imported
initialization, not a second Native/Base training phase. Original source training
and its costs remain separately attributed.

The model, 256-by-256 fields, normalization fitted on 192 training ICs, 128
u-only sensors, mask/noise rules and native-retention coefficient 0.1 are fixed.
There is no physical-time conditioning and no v observation. Full reconstructed
fields enter endpoint MSE. No PDE or coherence loss enters this source trial;
paired time derivatives are used only in clearly labeled evaluation diagnostics.

## Bounded comparison matrix

| Run | DDIM steps | Additional updates | Training denoiser forward calls per batch | Purpose |
| --- | --- | --- | --- | --- |
| Frozen8 | 8 | 0 | 0 | Archived reference, replayed from imported weights |
| Frozen32 | 32 | 0 | 0 | Pure sampler change |
| Align8_updates | 8 | 1500 | 13,500 | Same-update continuation |
| Align32 | 32 | 1500 | 49,500 | Primary intervention |
| Align8_calls | 8 | 5500 | 49,500 | Training-forward-call control |
| Archived Data+Smoothing32 | 8 | previously completed 300 | historical cost, reported separately | Strong deterministic postprocessing control |

Per update there are N sampler forward calls plus one native-loss forward call.
Thus 1500*(32+1) = 5500*(8+1). This matches training forward-call counts, not wall
clock, backward work, validation calls, optimizer steps or total cost. Batch size
is four; sample-level forward counts are four times these numbers. The long
8-step control has more checkpoint-selection opportunities, disclosed below.

All three adaptation runs use the existing CanonicalPost Data path: AdamW at
2e-5, original weight decay and clipping, no EMA, full DDIM endpoint MSE plus
0.1 native v-prediction loss. Batches, noise and native-retention timestep seeds
match over shared update indices. The 32-step branch is a continuation of Base,
not a new 8,000-update Native acquisition or a re-run from Native.

Validate and checkpoint every 250 updates. Select by one-draw validation MSE over
all 32 validation ICs and frames 1/120/239; include step zero. This gives seven
selection checkpoints for the 1500-update arms and 23 for the 5500-update arm.
No physical-based checkpoint re-selection or new learning-rate grid is allowed.
Every run finishes its declared budget even if its selected checkpoint is step
zero. Numerical failure is recorded and reviewed, not silently retried with new
hyperparameters. The total adaptation cap is 8,500 updates and 112,500 training
batch forward calls, executed sequentially with resumable optimizer checkpoints.

## Evaluation and prospective decisions

Evaluate every completed branch and both frozen sources on all 32 validation ICs,
frames 1/120/239 and two paired draws, native 256 resolution. Preserve all native
metrics, common spatial bands 64/128 and fixed grid-32 observation-preserving
smoothing sensitivity on each adapted branch. Smoothing is a separate output;
it is not silently incorporated into the primary source. Include the already
locked archived Data+Smoothing grid-32 validation control (0.181607 MSE and
0.851098 v-gradient error), retaining its distinct 300-update adaptation history.
No smoothing grid is tuned in this trial. Report exact sensor restoration through
a training-only engineering check and the model's existing observation contract.

Primary source endpoints are normalized MSE and native v_gradient_error.
Other native diagnostics include field-specific MSE, u/v gradients/Laplacians,
reaction rates, mean concentrations, positivity, spectrum, and paired/integral
residuals with target floors. Common-band changes cannot replace a failed native
comparison. Report paired IC-level contrasts, averaging frames/draws within IC;
95% bootstrap intervals are descriptive, conditional on this one source seed.

Prospective development screens (chosen for this trial, not confirmation margins):

1. **Alignment mechanism:** Align32 must have lower mean native v-gradient error
   and no higher mean MSE than Frozen32 and Align8_updates. Failure against
   Frozen32 means no demonstrated benefit beyond the sampler change. Failure
   only against Align8_updates leaves no demonstrated same-update advantage.
2. **Training-call advantage:** separately require the same endpoint ordering
   against Align8_calls. Passing the update screen does not imply passing this
   more expensive control. If intervals include zero, label the apparent advantage
   uncertain; no source-seed claim follows from a mean ordering.
3. **Competitive source:** the raw Align32 candidate must have no higher mean MSE
   or v-gradient error than archived Data+Smoothing32. This strict mean screen is
   justified by the fourfold inference cost and the readily available strong
   control. A failed screen is retained; do not claim a competitive raw source.
4. **Decision:** pass motivates a separately recorded source-replication and
   training-gradient audit before matched post-training; ambiguity motivates
   bounded replication only after reviewing costs; fail motivates a recorded
   source-design review, not automatic additional tuning. Smoothing sensitivity
   may motivate a separate source definition, never retrospective promotion.

No numeric fresh-confirmation margin is set. PDE/coherence grids, family
calibration, source replication and fresh confirmation require later protocols.

## Assumptions and failure consequences

| Assumption | Evidence / cheapest test | Status and consequence |
| --- | --- | --- |
| A changed sampler uses unchanged weights and exact sensors | Real engineering checkpoint import and seeded forward comparison | Tested; reject altered source identities |
| Resume preserves optimization | Interrupted/uninterrupted engineering Data continuation | Tested on CPU; no cross-GPU bitwise claim |
| Native high-frequency artifacts can be reduced without MSE loss | Frozen sampler audit; prospective full-field trial | Testable; retain failure and smoothing control |
| u-only snapshots identify enough v structure | Existing imperfect reconstructions; no time conditioning | Unresolved; this trial cannot establish an irreducible-error bound |
| 32-step full-gradient training fits resources | Engineering integration passes; production memory not yet measured | Require a bounded first update on an authorized GPU before full execution |
| Selected source generalizes across seeds | Only source 142 in this trial | Unresolved; replicate before cross-source claims |

The benchmark ladder here is engineering import/resume tests, the fixed
source-142 canonical validation trial, independent-source replication, then a
separately locked fresh confirmation. No unknown-PDE application or forecasting
claim is made at any rung of this source trial.

## Execution boundary and artifacts

The current allocation 18104837 is already pinned to archived cohorts and KS
residual completion. Do not modify that driver or add an overlapping 32-step
worker. No further allocation is submitted by this protocol or its entrypoint.
Production execution awaits a separately recorded project allocation after
reviewing the outstanding queue and first-update memory. The entrypoint may
prepare CPU imports now; that is not training completion.

Retain settings, code/config/source hashes, imported weight provenance,
optimizer states, histories, complete-cohort evaluation rows, all no-op/failure
records, measured peak allocated memory and training/validation wall time. Report
historical Native/Base acquisition, additional adaptation and inference costs
separately. A GPU pilot update, if interrupted for memory, remains part of the
same optimizer trajectory when resumed; it is not discarded or counted twice.
