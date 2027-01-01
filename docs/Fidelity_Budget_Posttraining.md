# SOURCE-relative fidelity policies and internal ConFIG

This reference records the mathematical and configuration contracts for SOURCE-relative fidelity policies. The recommended [field-constrained SSS profile](../configs/defaults/full_domain_sss.yaml) selects physical member-MSE, a **3% TRAIN allowance and epoch-calibrated paired SOURCE PI feedback**. The separate held-out assessment allowance is **5% pooled-member RMSE**. The underlying older scalable fragment retains its 10% MSE allowance, and the endpoint-MSE/5% examples below retain their legacy definitions; neither is the current recommendation. Use [Posttraining strategies](Posttraining_Strategies.md) for route selection and commands, [Posttraining results](Posttraining_Results.md) for completed comparisons, and [Posttraining development](Posttraining_Development.md) when changing shared implementation. Older operational notes and generated run evidence are optional historical archive material and may not be present in a fresh clone.

## Allowance, PI response and ConFIG have different roles

All parameter paths in this table are relative to `optimization.multitask`.

| Setting | Meaning |
| --- | --- |
| `fidelity_budget.metric` | Which field risk is controlled. The current shared profile uses `physical_member_mse_model_units`; the older examples use `endpoint_mse_model_units`. |
| `fidelity_budget.relative_increase: 0.03` | Current final TRAIN target for each field, giving a bound of `1.03 * SOURCE member-MSE` with zero absolute allowance. This is not a ConFIG parameter. |
| `fidelity_budget.absolute_allowance: 0.0` | Additive allowance in that field risk's units, independent of the relative allowance. |
| `external_policy.lagrangian.control_reference: paired_source` | Compute the frozen SOURCE risk with the same train batch, observation and member law and weighted support as the current model. |
| `control_schedule: epoch_smoothstep` and `control_release_epochs: 250` | Release the relative control allowance smoothly over 250 reporting epochs. |
| `control_allowance_fraction: 0.75` | Use 75% of the released relative allowance in PI. Keep the full relative allowance for the fixed TRAIN assessment. |
| `epoch_calibrated_pi.{gamma,tau_epochs,horizon_epochs,steps_per_epoch}` | The profile uses `gamma: 34.86301518854516` as a starting gain, with `tau_epochs: 1.0` and `horizon_epochs: 10.0`. The update clock resolves from the reporting epoch. |
| `coherence_aggregation.method: torchjd_config` | Combine the separate State/Scale/Shape parameter-gradient rows. Field-fidelity feedback is composed through the external policy. |

For current member-MSE, each field risk is the physical/population-weighted mean squared error of individual generated members against the paired target, averaged over the genuine members and sampled conditions. It is not the squared error of the ensemble mean and not the historical signed mean-risk diagnostic. The frozen SOURCE reference must use the declared matching risk and observation law. The generic final bound and normalized violation are

\[
b_f=(1+\epsilon_f)M_{0,f}+\delta_f,\qquad
d_f=\max(M_{0,f},\mathrm{denominator\_floor}),\qquad
v_f=(\widehat M_f-b_f)/d_f.
\]

Here `relative_increase` supplies epsilon and `absolute_allowance` supplies delta. The denominator floor scales feedback; it does not relax the bound. A 3% MSE increase is approximately a 1.49% RMSE increase under the same measure, rather than 3% RMSE. Allowances are per field, so an average across fields cannot establish that all fields qualify.

At pre-action reporting age e, the paired PI control bound is `(1 + f_c * epsilon_c * s(e/H)) * M_source,c(batch) + delta_c`. Here `s(u)=3u²−2u³` on clipped u in [0,1], H is `control_release_epochs`, and `f_c` is the global or named field allowance fraction. The supplied values release from 0% to +2.25% over 250 epochs with zero absolute allowance. Learning-rate warmup and the fixed TRAIN acceptance bound each have their own settings. Resuming or extending a run retains its controller state and advances the existing schedule.

The scheduled PI recursion filters measured SOURCE-relative risk drift q, while the integral feedback uses the scheduled violation v:

\[
q_{t,f}=(\widehat M_{t,f}-M_{0,f})/d_f,\quad
z_{t+1}=\nu z_t+(1-\nu)q_t,\quad
\lambda_{t+1}=[\lambda_t+k_I\Delta e\,v_t+k_P(z_{t+1}-z_t)]_+.
\]

Here `delta_e=1/steps_per_epoch`, `nu=exp(-delta_e/tau_epochs)`, `kI=0.0012*gamma`, and `kP=horizon_epochs*kI`. The current multiplier contributes to the model update; feedback uses the pre-update measurement and commits only after a successful action. Positive violation raises the integral contribution, but smoothing and history also affect the multiplier; it is not an on/off switch triggered only after crossing the target. Moving the bound alone does not feed a false risk change into the proportional channel. The current profile's active gain comes from its PI parameters; the legacy `dual_lr` is not its tuning knob. The plain dual update described below applies to an explicitly selected route without PI.

With fresh three-family ConFIG and physical member MSE, paired SOURCE feedback evaluates the same native or selected support for both models, including the same rotating complement when configured. The denominator remains the frozen positive field scale. SOURCE predictions are detached. Pool live and paired SOURCE MSE separately before forming a TRAIN relative comparison. The journal records the original fixed-calibration diagnostic, the matched SOURCE MSE, the paired drift and products with the realized AdamW displacement.

For paired feedback, `control_allowance_fraction` multiplies the scheduled relative allowance only in the PI control bound. A fraction of 0.75 puts the fully released PI setpoint at +2.25% when the frozen TRAIN bound is +3%. The proportional filter still observes unshifted paired risk drift. A fidelity-margin fork changes this setpoint in a separate run with the parent parameters, optimizer moments, PI state, and absolute training clock. The fork uses the parent checkpoint's resolved updates per reporting epoch when the configuration leaves the PI clock implicit.

The optional `field_control_allowance_fractions` mapping overrides that fraction for named fields. For example, `{U_1: 0.5}` gives U₁ a +1.50% PI setpoint after release with a +3% frozen TRAIN bound. Other fields use the global fraction. The optional `epoch_calibrated_pi.field_gain_multipliers` map scales the response for named fields. Use a matched TRAIN panel to justify a field-specific adjustment.

The controller observes changing sampled TRAIN batches. Fixed TRAIN evaluation and VALIDATION use their own matched SOURCE references and must be labeled separately. The current held-out point allowance is a pooled-member RMSE ratio of 1.05, equivalent to a member-MSE ratio of 1.1025 on the same support; it is distinct from the TRAIN target of 1.03. Pool squared errors across conditions, members and physical support before taking the square root. For generators also report ensemble-mean error and member spread. These assessment quantities are not online controller inputs. Soft Lagrangian feedback does not project the model into the feasible set or guarantee every sampled/held-out ratio stays below the allowance. The threshold is not itself an automatic training-stop rule.

## Endpoint-risk definition

The following endpoint-risk, scalar-policy and A/B/T examples document retained legacy routes. For the current physical-member-MSE/PI composition and launch workflow, use the [SSS profile guide](Scalable_Anchored_Coherence.md) and [README](../README.md#4-field-constrained-sss-post-training).

For the older `endpoint_mse_model_units` route, given an already model-normalized prediction and target, the per-field risk pools squared error over valid sample/query entries rather than averaging samplewise ratios:

\[
E_f=\frac{\sum_{bq}m_{bq}(\hat u_{bqf}-u_{bqf})^2}{\sum_{bq}m_{bq}},\qquad
\tau_f=(1+\epsilon)E_f^0+\delta,\qquad
a_f=\max(E_f^0,10^{-8}),\qquad
h_f=(E_f-\tau_f)/a_f.
\]

Here, $E_f^0$ is measured from the original SOURCE on fixed TRAIN calibration batches, $m$ masks valid entries, and $h_f$ is the normalized constraint violation. Defaults are a 5% relative increase and zero absolute allowance for each output field. The denominator floor scales violations; it never raises the accepted bound. A zero SOURCE risk with zero absolute allowance therefore has a zero threshold. TRAIN feedback, validation SOURCE measurements, and held-out assessments remain distinct.

## Scalar external-policy route

The reported scientific coherence sum is $C_{\mathrm{scientific}}=\sum_k s_k w_k L_k$, with the configured family preferences and SOURCE calibration scales. A scalar family policy produces $\Phi$; the external objective uses $\bar C=\Phi/C_0$, where $C_0=\max(C^0_{\mathrm{scientific}},10^{-8})$. With `family_scalarization.method: none`, ordered calibrated family values remain separate until the external policy's explicit `vector_reduction: sum`; this has the same value and gradient as `fixed_sum` for that scalar route.

The Lagrangian policy minimizes $J=\bar C+\sum_f\lambda_f h_f$ and projects each multiplier after a successful model update using the detached pre-update violations. Its optional penalty cadence changes only whether the primal constraint-gradient term is evaluated on that update; risk measurement and dual updates still occur each batch. The `rectify` policy uses the coherence direction when every field is feasible and otherwise uses the direction for the most violated field. The extended log barrier minimizes $J=\bar C+\sum_f b_t(h_f)$, with a continuous value and first derivative across its feasible and infeasible branches.

Without `epoch_calibrated_pi`, multipliers initialize at zero and use $\lambda_f\leftarrow\max(0,\lambda_f+\eta_\lambda\operatorname{stopgrad}(h_f))$, with default dual LR $\eta_\lambda=0.01$. The detached violations are measured before the model update. Rectification chooses the first field in declared field order when maximum violations tie. The barrier is

\[
b_t(h)=\begin{cases}-\log(-h)/t,&h\le-1/t^2,\\th+(2\log t+1)/t,&h>-1/t^2.\end{cases}
\]

Its continuation uses $t=\min(t_{\max},t_0\gamma^{\lfloor k/I\rfloor})$ at completed-update cursor $k$; defaults are $t_0=1$, $\gamma=1.1$, $I=100$, $t_{\max}=100$. The controller restores that cursor on resume. These settings, the source-reference protocol and the budget remain explicit research choices.

These scalar policies use one ordinary model backward and the existing AdamW step. Invalid or nonfinite calculations stop the update; they do not fall back to a different aggregation method. Optional method settings belong only under the selected policy map, and changing methods requires replacing the full map so inactive settings are removed.

## Optional two-member TRAIN dispersion floor

For a structured generative model with fixed scalable queries, two genuine members, the joint selected ConFIG route and epoch-calibrated member-MSE PI, `optimization.multitask.member_dispersion_floor` adds a one-sided dispersion penalty. Declare `fraction` in `(0, 1]`, a positive dimensionless `weight`, and the `path` and `sha256` of the frozen TRAIN reference. The reference identifies the SOURCE checkpoint, model normalization, query support and field order.

For each field, average the area-weighted squared half-difference between the two generated members across the TRAIN batch. Divide by the matching SOURCE dispersion for that field. The penalty is the weighted mean of the per-field positive deficits below the declared fraction. It contributes to the external field gradient through the existing joint selected reverse pass. The three Coherence family gradients, the member-MSE definition, and the PI update equations retain their original roles.

To compare a floor from an existing training age, branch from a complete checkpoint and bind the new reference and configuration to the new run. Extend the child recording definitions at that boundary and retain the preceding history. The trainer records the sampled penalty, per-field dispersion ratios and the actual combined field-gradient action. These diagnostics measure the TRAIN mechanism. Held-out State, Scale, Shape and physical field errors establish whether the new behavior transfers.

## Internal A/B/T TorchJD ConFIG route

The internal route keeps the three calibrated coherence-family gradients separate. In family order $k\in\{A,B,T\}$, let $g_k=\nabla_\theta(s_k w_k L_k)$, and stack rows as $G_{ABT}=[g_A^\top;g_B^\top;g_T^\top]$. TorchJD ConFIG maps this matrix to a parameter direction $d_C=\operatorname{ConFIG}(G_{ABT})$, which is normalized by $C_0=\max(C^0_{\mathrm{scientific}},10^{-8})$. The reported $C_{\mathrm{scientific}}=A+B+T$ remains a scientific diagnostic; it is not a scalar objective whose gradient equals the ConFIG direction.

For Lagrangian and barrier updates, the optimizer direction composes $d_C/C_0$ with the active policy-specific constraint-gradient contribution. In a feasible `rectify` update it uses $d_C/C_0$; in an infeasible `rectify` update it uses the selected worst-field constraint direction. The implementation obtains all three family gradients from the shared reconstruction graph, passes the full-width gradient matrix to TorchJD in FP64 (the Gram matrix is reused only for diagnostics), and fails explicitly on zero or nonfinite family or composed directions.

The internal route requires all three A/B/T families, `family_scalarization: {method: none}`, `coherence_aggregation: {method: torchjd_config}`, one `external_policy`, and `outer_aggregation: null` or omission. Scalar external policies can instead use an allowed family subset and do not set `coherence_aggregation`. Both routes require `vector_reduction: sum` and `objective_scale: source_mean`; the validator rejects contradictory selectors and inactive nested settings.

```yaml
optimization:
  multitask:
    family_scalarization: {method: none}
    outer_aggregation: null
    coherence_aggregation: {method: torchjd_config}
    external_policy:
      method: lagrangian
      vector_reduction: sum
      objective_scale: source_mean
      lagrangian: {dual_lr: 0.01, penalty_interval_updates: 1}
    fidelity_budget:
      metric: endpoint_mse_model_units
      relative_increase: 0.05
      absolute_allowance: 0.0
      denominator_floor: 1.0e-8
```

The route does not compose with native reconstruction retention, endpoint/source-anchor objectives, component constraints, non-full-model trainable scope, legacy gradient balancing, coherence warm-up or interval rescaling, recurring family-gradient diagnostics, or a non-null outer aggregator. See [configuration composition rules](configuration.md#source-relative-external-fidelity-policies) for the complete boundary.

## Reuse SOURCE calibration

The [regional profile](../configs/defaults/regional_increment_sss.yaml) starts with native State and Shape prefit, native Scale units and full-grid field risk. Leave both count settings at `native` for new systems. Switching from selected sites changes the field-risk reference and can change the coherence normalization. Fit both afresh. An incompatible explicitly supplied native prefit is rejected. Historical replay must use its own saved profile.

The scalable profile uses reproducible TRAIN-only panels covering about 10% of the split. Set `coherence.scalable_anchored_coherence.max_samples` to a positive integer to cap only the observer panel. Leave it null or omitted for the original size. `coherence.source_calibration.batch_size` sets the batch for field risk and objective-scale measurement and defaults to 1. The observer prefit uses its own existing forward microbatch. Calibration runs in evaluation mode. Set `coherence.scalable_anchored_coherence.reference_seed` for the prefit and `optimization.multitask.fidelity_budget.calibration_seed` for the risk and objective panels. The observation protocol sets its own seed when provided. Each reporting epoch uses the independent training sampler.

The shared profile sets `coherence.source_calibration.auto_reuse_prefit: true`. Standalone configurations without this key retain manual lookup. The trainer checks prior fit receipts under this case’s `runs/*/*/artifacts/` in descending run-name order and validates the artifact contents and provenance before reuse. Runs requesting SOURCE panel tensors or a common core use their own preparation path. Automatic discovery covers only SSS prefit. Supply `fidelity_artifact` separately to reuse eligible risk and objective measurements.

To pin a particular fit or reuse measurements from another location, declare either or both archive inputs. Keep the files in the originating run's `artifacts/` directory alongside their provenance. Use the file digests from `sha256sum`.

```yaml
coherence:
  source_calibration:
    batch_size: 1
    prefit_artifact:
      path: /absolute/path/to/run/artifacts/scalable_coherence.pt
      sha256: <prefit-file-sha256>
    fidelity_artifact:
      path: /absolute/path/to/run/artifacts/fidelity_budget_reference.json
      sha256: <fidelity-file-sha256>
```

| Measurement | When the trainer fits it again |
|---|---|
| State, Scale and Shape prefit | The SOURCE, selected TRAIN conditions, support, rollout, observation protocol or observer fitting configuration changes. |
| Per-field SOURCE risk | The SOURCE, TRAIN population or field-risk protocol changes. The latter includes the calibration batch size, sensor law, member count, seed and fidelity quadrature. Changing the allowed increase alone derives new limits from the saved risks. |
| Coherence scale $C_0$ | The SOURCE, TRAIN population, coherence scoring protocol or fitted scoring inputs change. A change confined to fidelity quadrature can retain $C_0$. |

With discovery disabled and no archive inputs, the trainer measures all required quantities and saves them under the new run. Remove an incompatible explicit native prefit declaration to refit. Other reusable components are recomputed when their scientific binding differs. A wrong file digest raises an error. Check `artifacts/scalable_fit_cost.json` for prefit reuse and `artifacts/fidelity_budget_reference.json` for the component-level receipt. Each attempt saves local calibration copies for resume.

For a historical run, set the calibration batch size to the old coherence batch size to retain its original grouping and random streams. Historical imports use the archived `resolved_config.yaml` and, for fidelity, `artifacts/split_manifest.json`. Existing resolved configurations without `source_calibration` retain their legacy calibration and resume behavior.

## Checkpoints and interpretation

TRAIN controller risks and fixed validation SOURCE measurements serve different purposes. A successful training update does not certify validation or unseen samples. `last.pt` is the terminal recovery state; `best.pt` follows the configured validation selection rule and can remain a SOURCE fallback when no child checkpoint is eligible; `best_fidelity.pt` tracks aggregate fixed-panel MSE and does not certify that every field meets its guard. Inspect checkpoint selection metadata and its committed update cursor before reporting a checkpoint.

Per-field normalized MSE changes are not physical relative-L2 errors. Report each field and the total endpoint MSE alongside physical relative-L2 when evaluated, and keep raw A/B/T values separate from any scalar diagnostic sum. A passing fixed panel does not prove universal fidelity, method superiority, physical causality, or end-to-end speedup. Keep TEST locked until a separate selection protocol authorizes its use.

## Implementation and verification

The reusable code contracts are in [fidelity_budget.py](../src/phycoflow_reconstruction/training/fidelity_budget.py), [post_training.py](../src/phycoflow_reconstruction/training/post_training.py), and [validate.py](../src/phycoflow_reconstruction/config/validate.py). [Posttraining development](Posttraining_Development.md) maps the shared code boundaries and recovery requirements.

Focused contract coverage is maintained in [test_fidelity_budget.py](../tests/test_fidelity_budget.py), [test_fidelity_budget_config.py](../tests/test_fidelity_budget_config.py), [test_fidelity_budget_config_direction.py](../tests/test_fidelity_budget_config_direction.py), and [test_fidelity_budget_integration.py](../tests/test_fidelity_budget_integration.py). These suites cover pooled masked risk and bounds, policy behavior, selector validation, recovery, and shared trainer execution; they are automated checks, not evidence of long-horizon efficacy.
