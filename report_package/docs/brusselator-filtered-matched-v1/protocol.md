# Filtered Brusselator matched post-training development

The user authorized proceeding with the Brusselator test like the previous two
cases after reviewing the four-source filtered-baseline result. That result is
uncertain for additional physical improvement and is retained unchanged. This
study asks whether A/B/C post-training helps on the defined filtered source;
running it does not retrospectively pass the source-development screen.

Use the authenticated source142 filtered alignment import, with eight DDIM steps,
grid32 periodic Fourier filtering followed by exact sensor restoration. Its
Base checkpoint is 13e6e1b64cf47c1df96923d10c47cb1b814387ecbcb464dd14df6bef7bb356af.
No new Native/Base acquisition occurs. Its 5,500 spent alignment updates and
selected step3,250 retain their original provenance. Sources143–146 remain
available for later fixed-recipe replication; no source is selected by its
recent outcome. Source142 is the design source used in the preceding KS workflow.

Every child uses FilteredExperiment for endpoint loss, calibration, checkpoint
selection and evaluation. Raw native diffusion retention stays at0.1. The filter
is fixed and receives no grid search. All children share the source, 128 u-only
observations, normalization, data, sampler and seed schedules. No v observations
or physical time are added to conditioning.

A is the existing paired distribution objective; B is the existing relational
cross-field spectral objective; C is periodic H0/H1 topology with its existing
hard-forward, straight-through estimator. The existing Brusselator auxiliary
grid is32. PDE retains the existing native spatial residual with privileged
paired target temporal derivatives. That additional supervision must be stated
in the report; it is not inferred-time PDE supervision. No loss definitions,
resolutions, inactive thresholds or normalization floors are changed.

Before optimization, recalibrate RMS parameter-gradient norms relative to Data
using eight training batches700000–700007 and paired noise800000–800007, batch4.
All rates must finish calibration before any candidate trains. All A/B/C are
expected active from the earlier three-batch paired audit. GPU activity is checked
afresh. Any inactive A/B/C/PDE stops this fixed 49-candidate round before updates;
no silent reduced grid or reused CPU scales. Preserve the recorded failure.

## Matched search and selection

Reuse the KS strategy-level design: seven nonempty A/B/C subsets, each with
weights0.01/0.1/1 at learning rate2e-5 (21 coherence candidates); PDE at those
three weights and seven rates2.5e-6/5e-6/1e-5/2e-5/4e-5/8e-5/1.6e-4
(21 PDE candidates); and one Data child per rate (seven controls).

Each child completes300 updates, with validation-MSE checkpoints at0/50/100/
150/200/250/300. Retain the first minimum, all no-ops, full spent budgets and
every negative outcome. Common optimizer/batch/noise conventions are inherited.
No interim physical reselection, early pruning, rate expansion or automatic retry.
Equal search counts do not imply equal runtime or identical search axes.

Select on native v_gradient_error under the existing development MSE tolerance
of5% relative to the common Data_lr2e-05_w0 anchor. This uses the repository's
existing development safeguard and the preceding KS selection rule; it creates
no confirmation margin. Choose lowest v-gradient error, then MSE, then stable ID.
If all candidates in a strategy fail the guard, retain minimum MSE and label
the strategy failed. Preserve each single/pair/full choice, best single and
best proper subset. Compare coherence with best Data, exact-rate Data and PDE;
PDE with best and exact-rate Data; ABC with best single/proper subset. Frozen
filtered Base is also evaluated under the identical endpoint contract.

All50 outputs cover validation ICs70192–70223, frames1/120/239, two paired draws
(9,600 rows with all17 native metrics). Average frames/draws within IC before
means and paired-IC bootstrap:10,000 resamples, seed20260908. Preserve integral,
reaction, spectrum, both-field derivatives, positivity and target residual floors.
Targets are not smoothed. Intervals condition on one validation-selected source
and selected methods; they omit selection/source uncertainty and multiplicity.
No fresh-test or confirmation verdict. Test-split data remain closed.

## Execution and interpretation

One H100,12 CPUs,125GiB host memory, at most four hours, no requeue and no automatic
resubmission. Maximum14,700 new optimizer updates. Keep each first update and
verify optimizer identity plus14GiB allocated-memory headroom before continuing.
Authenticate immutable inputs, complete all candidates before strategy selection,
reconcile selected checkpoints with optimizer/history records, and independently
verify means, selection and intervals. Record calibration, training, evaluation
and allocation times separately; nested timers overlap.

The matched-post benefit is unresolved and this experiment tests it directly.
Negative/uncertain results remain findings, not triggers for more tuning. Any
later selected-recipe source replication and fresh confirmation are separately
specified stages. The broader research goal is unfinished.
