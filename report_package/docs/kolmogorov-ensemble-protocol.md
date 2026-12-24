# Kolmogorov coherence-ensemble sensitivity

Status: prospective design, fixed before production ensemble-sensitivity outcomes.
Engineering tests and the training-only 256-grid preflight do not constitute
production results. Production selection/launch/evaluation remains to be connected
after the main three-source matrix and shared-source replication finish. This
supplement does not change the frozen main family search or its confirmation gates.

## Question and controlled comparison

Does the cross-example statistical ensemble used by B materially change B-only or
ABC post-training when optimizer exposure is held fixed? The case implementation
of B estimates complex cross-spectra and cross-band coupling across examples.
A and C instead compute per-snapshot distribution/topology costs and average them;
their costs and gradients should be invariant, up to floating-point reductions,
to regrouping the same snapshots. Verify that property rather than presenting
group size as a distinct A/C estimator parameter.

For every sensitivity update, draw **16 distinct training trajectories**, one
interior frame per trajectory, using the existing training sampler. Keep this
ordered batch identical for every sensitivity arm and group size at a given step.
Evaluate coherence on contiguous groups of 4, 8 or 16 examples and average the
group scalar losses. This produces four groups of four, two of eight or one of
sixteen; no example is discarded or counted multiple times within the update.

Keep endpoint MSE and native diffusion retention averaged across all 16 examples,
one optimizer update per batch, 200 updates, learning rate 1e-5, the source's
unchanged weight decay and gradient clipping, and the same eight-step endpoint
sampler. Every production sensitivity arm therefore receives 3,200 example
exposures and 200 optimizer updates. Larger ensembles do not receive additional
data or fewer optimizer updates in this comparison.

The original main batch-four/200-update arms used 800 example exposures. They
remain context in the supplement, **not** a matched isolated comparison with these
new effective-batch-sixteen arms. This study isolates statistical grouping within
a fixed effective optimizer batch, not every possible optimizer-batch-size effect.

## Methods and frozen coefficients

Use all five source models 142–146. Take the single shared validation-selected
weight for B and the single shared weight for ABC from the complete main
three-source selection. Do not tune a new weight at any group size or source.
If a family has no eligible main selection, withhold that family's sensitivity
runs and disclose why; do not insert an alternative weight. If neither is
eligible, withhold the production study rather than run Data alone.

For each source, run B and ABC at statistical group sizes 4, 8 and 16, plus one
new matched effective-batch-sixteen Data continuation. Data has no coherence
grouping and is shared across all six comparisons. Preserve source-specific
training-only A/B/C calibration scales from the original batch-four family
calibration. Do not recalibrate per group size: the auxiliary coefficient is
held fixed. Report that the realized auxiliary gradient magnitude can still
change with the estimator; fixed coefficients are not fixed gradient norms.

For ABC, keep lambda times the arithmetic mean of its three calibrated family
losses. No PDE labels enter any auxiliary here. The existing source training,
paired endpoint MSE and native retention still use dense training targets; this
is not a no-dense-reference or wholly unpaired training claim.

## Forward computation and pairing

Use fixed four-example forward chunks for **every** sensitivity method and group
size. Concatenate their differentiable endpoints before computing cross-example
statistics; ordinary independent gradient accumulation of group-four B losses
would not implement a group-sixteen B objective.

For zero-based update `s`, training-batch seed is `source_seed + 200000 + s`.
For forward chunk `j` among four chunks, let `q = 4*s + j`; native/global RNG seed
is `source_seed + 200000 + q`, and endpoint generator seed is `1100000 + q`.
These seeds never depend on statistical group size or auxiliary arm. Native loss
is averaged across the four chunks. Retain the original batch-four validation
ordering and sampler; do not silently change early-stopping validation noise.

Use non-reentrant activation checkpointing with RNG preservation. Explicitly bind
each chunk's batch and generator seed so backward recomputation cannot refer to a
later loop iteration. The local PyTorch 2.5.1 behavior is tested against the same
non-checkpointed computation, including parameter gradients and RNG state. This
choice follows the documented recomputation and RNG semantics, but the tests—not
the API's shape/device determinism check alone—establish the checked numerical
agreement. [PyTorch 2.5 checkpoint documentation](https://docs.pytorch.org/docs/2.5/checkpoint.html).

Log the ordered sample IDs, cumulative example exposures, raw losses, gradient
norm, validation MSE when checked, runtime, selected step and exact source/donor
identities. Resume from optimizer state with deterministic step-indexed sampling;
never restart an observed live worker after an observation timeout.

## Evaluation and interpretation

Primary sensitivity comparisons use each completed **final 200-update checkpoint**
to avoid confusing statistical grouping with different stopping times. Preserve
best-validation checkpoints as a separately labeled procedural sensitivity, with
step-zero selections visible. Use identical development-validation predictions
for every method: 32 trajectories × three frames × two diffusion draws per source.
Export all existing physical and reconstruction metrics, complete paired rows and
source-specific effects. Do not pool different group sizes or pick a favorable
source subset.

Compare B/ABC against the new matched Data control and report the 4/8/16 grouping
contrasts within each family. These are descriptive sensitivity results, not a
new model-selection search, a multiplicity-protected superiority claim or an
automatic replacement for the selected method in fresh confirmation. Training
stability at one group size does not prove convergence to an infinite-ensemble
coherence target. No forecasting, `kl_only`, Brusselator/KS training or fresh
confirmation evaluation is authorized by this supplement alone.
