# Brusselator source-design review after the sampler trial

Decision recorded on 2026-09-08 after the complete source-142 validation report.
The failed raw Align32 trial is closed. It provides no basis for another
32-step alignment grid or for promoting raw Align32 into matched post-training.
The next design to investigate is a separately defined eight-step source with
fixed observation-preserving grid-32 filtering. This is a post-hoc design
proposal motivated by the completed sensitivity analysis, not a passed result
under the original protocol and not authorization for another GPU allocation.

## Evidence and interpretation

The [fixed report](source142-paper-v1/manuscript.pdf) follows the original
[sampler protocol](../brusselator-sampler-alignment-v1/protocol.md). Its three
predeclared screens all fail. Independent replay verified all 550 means,
220 contrasts and intervals, and three screen decisions. The analysis digest is
`ebf5aef0b770e3c18823e79154510747d7c0c352ea2701c322de865097bcee85`.

| Output | Normalized MSE | Native v-gradient error | Interpretation |
| --- | ---: | ---: | --- |
| Frozen32 | 0.186233 | 1.988910 | Unadapted 32-step comparator |
| Align32 | 0.169263 | 2.010636 | Lower mean MSE, no lower mean native v-gradient error than Frozen32 |
| Align8_updates | 0.176439 | 7.084888 | Same 1,500-update budget |
| Align8_calls | 0.147860 | 5.248124 | Same 49,500 training batch forward calls; all 5,500 updates spent |
| Align32+Smoothing32 | 0.169057 | 0.825874 | Separate filtered output |
| Align8_calls+Smoothing32 | 0.147527 | 0.737066 | Separate filtered output; motivates the new design hypothesis |
| Archived Data+Smoothing32 | 0.181607 | 0.851098 | Strong existing control with its distinct 300-update history |

The primary Align32 comparison does not demonstrate an alignment benefit beyond
the sampler change: the native v-gradient difference against Frozen32 is
+0.02173, with a nominal 95% interval of −0.22908 to +0.31192. Its MSE difference
is −0.01697, with an interval of −0.03308 to +0.00139. Against Align8_calls,
Align32 trades lower v-gradient error for higher MSE, whose difference interval
is +0.00415 to +0.04189. Against archived smoothing, Align32's native v-gradient
error ratio is 2.3624; its absolute difference interval is +0.80035 to +1.59468.
These results support retaining the failed screens rather than extending this
trial until its signs change.

The filtered eight-step output has favorable descriptive endpoint means. No
new bootstrap comparison or confirmation decision is made for that post-hoc
candidate here. All means condition on one validation-selected source and the
same 32 ICs. The long control selected update 3,250 from 23 checkpoints, compared
with seven opportunities for each short arm. It spent 5,500 updates and cannot
be costed as a 3,250-update run.

## What the frequency evidence establishes

For raw Align8_calls, native v-gradient error is 5.2481, while the common-64
diagnostic is 0.7879. Fixed grid-32 filtering gives native error 0.7371. This
supports removable fine-scale content as a useful source-design target; it does
not identify the cause of the learned artifacts or establish a lower bound on
recoverable v structure from u-only observations.

The recorded tail-power fractions average the two fields' individual fractions.
They are not v-only power measurements. Sensor restoration can also introduce
fine-scale u content: the saved filter downsamples and upsamples both fields,
then restores observed u values. Consequently, the nonzero filtered tail-power
fraction cannot by itself diagnose residual v noise. Native field-specific
gradients, Laplacians and spectrum remain necessary in the next evaluation.

## Candidate contract and assumption ledger

The proposed reconstruction is the eight-step diffusion endpoint followed by
the existing periodic grid-32 downsample/upsample operation and exact sensor
restoration. Every later Data, PDE and coherence arm would use that same output
operator during endpoint optimization and evaluation. Grid 32 is fixed from
the existing sensitivity definition; no grid search is proposed here. Source
weights, acquisition history, normalization and filtering jointly identify this
new source. An eight-step source requires 48 denoiser calls per three-frame IC
with two draws, plus filtering; these are call counts, not measured latency.

| Assumption | Current evidence | Cheapest next check | Failure consequence |
| --- | --- | --- | --- |
| Filtering can define a consistent trainable endpoint | The evaluation implementation produces the saved favorable means | Training-only forward equivalence and derivative checks on the proposed operator | Reject the implementation before training |
| Exact sensors and conditioning isolation survive the new output definition | Existing filter restores sensors; model input adapter removes dense targets and physics | Check observed entries and unchanged output when excluded dense metadata change | Fix the interface before any trial |
| All objectives remain meaningful through filtering | Not measured on this proposed source | Fixed training-only A/B/C/PDE gradient activity and compatibility audit | Record inactive or conflicting objectives; redesign before locking a search |
| Favorable endpoints survive independent source training | Only source 142 supports this new design hypothesis | A separately locked independent-source replication protocol | Retain source dependence; no competitive-source claim |
| u-only snapshots contain sufficient v information | The current reconstruction errors do not establish identifiability | Compare unchanged observation-only and learned controls under the existing information contract | Keep irreducible uncertainty unresolved; do not add privileged v or time labels silently |
| Eight-step filtered inference has a useful cost profile | Fewer denoiser calls than 32 steps; filtering cost unmeasured | Controlled paired inference timing with synchronization and warm-up | Report the measured trade-off without a speed claim from calls alone |

The current `smooth_reconstruct` is decorated with `torch.no_grad()` and is an
evaluation control. Calling it unchanged inside post-training would cut the
endpoint gradient. Any implementation must therefore introduce a separately
versioned differentiable operator and prove forward equivalence to the archived
control. The sealed evaluation helper and completed run definitions stay intact.
The full-grid endpoint and exact sensor restoration must be checked together;
projecting the target and reporting only common-band errors changes the task.

## Next decision and dependencies

Proceed first with the training-operator engineering checks and a concrete
training-only gradient-audit design. This can retire implementation risks before
spending on new source optimization. The proposed mechanism claim is that a
fixed filtered endpoint can remove avoidable fine-scale reconstruction error
while retaining learnable physical structure; a passing derivative check alone
would establish only that optimization can reach the endpoint.

If engineering passes, prepare a bounded source-replication protocol with fixed
checkpoint selection and the full native validation contract. It must include
raw and filtered outputs, the frozen source, the strongest archived smoothed
control, and honest source-acquisition/selection costs. Define prospective
development gates before opening those new outcomes. Favorable old means are
motivation, not a pristine test set. Any new confirmation margins remain a
separate author decision.

Only a sufficiently supported source should proceed to the equal-opportunity
Data/PDE/coherence search, independent-source post-training replication and
separately locked fresh confirmation required by CURRENT_GOAL. No coherence
benefit, ABC increment, PDE comparability, posterior calibration, unknown-PDE
transfer or forecasting capability follows from this sampler trial.

## Implementation evidence

- `cases/canonical_extension/supplement.py`: fixed filter, restoration and
  field-averaged tail-power definition. Archived SHA-256:
  `5a765e4bc4dedbf43b5acb90eab0be795dce1e935236aa806134a84da7ae1079`.
- `cases/canonical_extension/model.py`: `model_inputs` removes dense target
  fields and physics metadata from conditioning.
- `cases/canonical_extension/post.py`: endpoint predictions enter retention and
  auxiliary gradient calibration; a detached filter would invalidate that path.

All paths are under `code/PhyCoFlow-MultiFieldReconstruction-main/`. This review
changes neither the sealed trial nor its report, introduces no new metric
threshold and launches no training.
