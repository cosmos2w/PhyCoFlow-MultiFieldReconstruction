# Round 11 fidelity and optimizer audit

Date: 2026-11-29. Planning evidence for checkout `Coherence_Adaptive_Repair` at `58cf14c`. This audit read completed Round 10 evidence and source code, calculated small CPU summaries and replayed recorded controller inputs. It performed no training, model inference, GPU inspection, ongoing-run monitoring or new population evaluation. Existing tests were inspected, not rerun. This note does not authorize execution or adopt a new model.

**Recommend `Progressive100_MemberMSE05_BaseShape` as the one main candidate, with `Progressive100_MemberMSE03_BaseShape` as one matched budget comparator. Retain the existing three fresh parameter-space ConFIG families, member-MSE Lagrangian PI feedback, LR50 schedule, AdamW, physical quadrature and no replay of the original data loss.** Use the cached 10% Round 10 BaseShape trajectory as a historical reference. Frontload the functional and actual-action checks below; do not add a controller, optimizer or learning-rate matrix. Tighter targets are a useful measured question because the completed online controller holds several fields near its 10% setpoint. They are not a mathematical feasibility guarantee or a promised remedy for held-out Scale.

## What the completed results establish

Both Round 10 trajectories completed 1,000 reporting epochs. The [final report](../../../../../_Reports/Coherence_Adaptive_Repair/_bk/Round_10/report.md) rejects their nomination for additional long training because their complete held-out tradeoffs do not beat the available alternatives. This is compatible with useful PH learning and healthy numerical execution. Base1000 passes the existing 1.10 field point requirements, but its worst field ratio is 1.06776, its PH gain is 11.65% versus incumbent300's 12.95%, and its complete Scale fair score is 2.33682 versus SOURCE 2.20235. That endpoint would fail a prospective all-fields 5% or 3% requirement. Retrospectively tightening that requirement does not show that a prospectively trained tighter-budget model will fail.

The [controller supplement](../../../../../_Reports/Coherence_Adaptive_Repair/_bk/Round_10/Controller_And_Recording.md) reports BaseShape mean online ratios of 1.0652/1.0997/1.0977/1.1018/1.0986 over epochs 991–1,000, in CH4/CO/T/U_1/p order. CO, U_1 and pressure remain near the intended 1.10 target while their multipliers stay active. This is evidence of sustained feedback around its setpoint, rather than evidence that a nominally 10% controller was intended to preserve SOURCE MSE exactly. The online changing-draw B64/J2 estimator and fixed native VALIDATION100/J4 ratio have distinct laws and SOURCE denominators; neither one substitutes for the other. [Methods](../../../../../_Reports/Coherence_Adaptive_Repair/_bk/Round_10/Methods.md) declares those populations.

## Exact controller and action

For field f, let M0f be its frozen TRAIN SOURCE member MSE, df=max(M0f,floor), e the pre-action reporting age, and Mhat the sampled member MSE. With zero absolute allowance, the progressive path is

\[
q_{t,f}=(\widehat M_{t,f}-M_{0f})/d_f,\quad
r_f(e)=\epsilon_f s(e/100)M_{0f}/d_f,\quad
v_{t,f}=q_{t,f}-r_f(e),\qquad s(u)=3u^2-2u^3,
\]

where u is clipped to [0,1]. The stored final violation uses the final bound; the PI integral receives the moving-bound violation above. The measured-drift filter and multiplier recursion are

\[
z_{t+1}=\nu z_t+(1-\nu)q_t,\qquad
\lambda_{t+1}=\left[\lambda_t+k_I\Delta v_t+k_P(z_{t+1}-z_t)\right]_+.
\]

The saved settings give Δ=1/12 reporting epoch, τ=1 epoch, ν=exp(−1/12)=0.9200444146, γ=11.621005062848388, kI=0.0012γ=0.01394520608 and kP=10kI=0.1394520608. `horizon_epochs: 10` is the proportional-to-integral gain ratio; it is neither the training horizon nor the release duration. The alternative `dual_lr` does not tune this PI branch, which writes the multiplier directly instead of taking the SGD dual optimizer's step.

With family parameter gradients gf and fresh ConFIG direction gConfig, the assigned primal direction is

\[
d_t=g_{\mathrm{Config},t}/C_0+\sum_f\lambda_{t,f}\nabla_\theta\widehat M_{t,f}/d_f.
\]

The code clips the combined direction at norm one and passes it to AdamW, with weight decay 1e−6 and default betas (0.9,0.999). AdamW forms an adaptive, momentum-dependent displacement Δθ; it does not execute −LR times the unmodified ConFIG direction. Current multipliers enter this action. Only after a successful model action does PI consume its already measured pre-action risk and advance the accepted-action clock. There is no post-action forward pass inside this feedback commit. At a scheduled fresh SOURCE start, λ0=0 and z0=0, so the first model action has no field correction for any positive final allowance. Finite draws can report nonzero q at SOURCE even though the frozen expectation reference is matched.

The corresponding source locations are `src/phycoflow_reconstruction/training/fidelity_budget.py:394` for initialization, `:627` for C0 scaling, `:629` for the weighted field row, `:670` for composition, `:688` for assignment/clipping, `:704` for the executed-action audit, `:790` for the moving bound and `:850` for PI feedback; AdamW is constructed at `src/phycoflow_reconstruction/training/post_training.py:2220`. These are locators into the inspected checkout, not immutable future line promises.

The proportional filter's half-life is approximately 0.693 epoch and its fixed-input 95% settling time is approximately three epochs. It cannot by itself explain a drift pattern lasting tens of epochs. The initial zero correction, growing integral authority, competing coherence pressure, changing stochastic inputs and Adam moments are plausible contributors; the audit does not identify one as the sole causal explanation.

## Lower allowance changes real feedback, not an instantaneous projection

At fixed current parameters and multipliers, changing epsilon changes neither ∇Mhat/df nor the assigned field-gradient row. It changes signed integral error and therefore subsequent multipliers. It also changes the eventual feasible set being requested. Because the proportional input is measured drift rather than setpoint error, merely moving the allowance creates no proportional setpoint kick.

| Pre-action reporting age | Historical final 10%: current allowance | Main final 5%: current allowance | Comparator final 3%: current allowance |
| ---: | ---: | ---: | ---: |
| 0 | 0% | 0% | 0% |
| 25 | 1.5625% | 0.78125% | 0.46875% |
| 50 | 5% | 2.5% | 1.5% |
| 75 | 8.4375% | 4.21875% | 2.53125% |
| 100 and later | 10% | 5% | 3% |

A CPU replay held all 12,000 historical BaseShape measured-drift inputs fixed and changed only the final allowance. It retained nonnegative projection, SOURCE-centered filtering, the 100-epoch release and the exact action clock. Replaying 10% reproduced stored multipliers to a maximum absolute discrepancy of 2.39e−15. The table shows post-feedback multipliers after the stated number of complete reporting epochs; values are in CH4/CO/T/U_1/p order.

| Completed age | Fixed-input 10% replay | Fixed-input 5% replay | Fixed-input 3% replay |
| ---: | --- | --- | --- |
| 50 | .003404/.036568/.004334/.033234/.056249 | .005423/.043090/.007119/.039671/.062771 | .006231/.045699/.009110/.042246/.065380 |
| 100 | .000586/.042435/.000663/.045318/.048149 | .001371/.077269/.019771/.080067/.082982 | .012500/.091202/.033087/.093967/.096916 |
| 300 | .008086/.048631/.007270/.045903/.039533 | .022213/.222917/.121931/.220104/.213819 | .086747/.292631/.191028/.289784/.283533 |
| 1,000 | .002498/.044949/.004239/.045295/.031215 | .132596/.707317/.545172/.707578/.693583 | .392363/.972264/.809501/.972491/.958530 |

This counterfactual establishes that lower allowance produces materially greater accumulated feedback if the old risks persist. It is not a model-trajectory replay, a gain calibration, a forecast of those multipliers during new learning, or evidence of feasibility. In actual training the increased correction changes the model and subsequent risk sequence. Without the projection and for identical risks, the extra integrated pressure through age 100 is kI×2.5=0.0348630 for 5% versus 10%, and kI×3.5=0.0488082 for 3% versus 10%; projection explains fieldwise differences from those simple numbers.

The completed journal is `cases/turbulent_combustion/runs/coherence_adaptive_repair/round_10/runs/formal/Progressive100_BaseShape/20261128T182254Z_a5d5770d/logs/epoch_calibrated_pi_updates.jsonl`, SHA-256 `19f51b9f606075c462dc796452e84702b1d900d8ae309a9fea5d06dcea9d3423`. Its DATA2 physical campaign is identified in the portable Round 10 [raw evidence manifest](../../../../../_Reports/Coherence_Adaptive_Repair/_bk/Round_10/evidence/raw_evidence_manifest.json). Reproduction reads each row's `field_measured_risk_drift` in saved field order, starts z=λ=0, and applies the equations above at e=(step−1)/12. It never changes the recorded inputs or checkpoints.

## Actual Adam action: completed evidence and a bounded missing check

The same completed journal stores fresh, composed, clipped and actual-displacement family products for every action. For fresh/composed/clipped directions, positive gf·d indicates first-order decrease under a negative gradient step; for the actual displacement, negative gf·Δθ indicates first-order decrease. A new CPU summary found the following over all 12,000 BaseShape actions:

| Recorded quantity | Adverse sign count | Scope |
| --- | ---: | --- |
| Fresh ConFIG family products | 0 for all three families | Before the field row and AdamW |
| Composed/clipped family products | State 0, Scale 0, Shape 1 | The one Shape event occurs during epochs 501–1,000 |
| Actual-displacement family products | State 2, Scale 2, Shape 0 | All four adverse products occur during epochs 101–300; counts do not imply four distinct actions |
| Multiplier-weighted field row · actual displacement | Positive 4, zero 3, negative 11,993 | Combined weighted field row, not five separate field gradients |

There is no general reversal of the realized optimizer action in this evidence. A negative weighted field-row product is also not a guarantee of decrease for every field, a finite-step improvement, independent-draw transfer, or a held-out field cap. The existing action instrumentation deliberately does not compute five individual field VJPs on every production action. Norm ratios alone would miss these distinctions.

Keep the common LR warmup from 5e−6 to 5e−5 over 50 reporting epochs, then constant LR for the initial comparison. The sparse endpoint PH changes and sampled variability do not establish excessive late steps or justify making LR decay another treatment. If a single concrete correction is allowed by the final plan, a predeclared late refinement schedule should be considered only after a bounded TRAIN replay shows material finite-step overshoot at the current LR and benefit from one smaller action. That would be an explicitly changed recipe with preserved parent state, not silent retuning or evidence that lower allowance alone caused the result. No decay arm is recommended by this audit.

Before substantive learning, reuse the completed source/executor qualifications and run these focused checks in the final execution budget:

1. On small CPU fixtures, verify 5%/3% temporary and final bounds at ages 0/25/50/75/100, unchanged risk derivatives at fixed multipliers, setpoint-only integral response, positive denominator floors that do not enlarge bounds, and no PI advance after a failed action. Compare one manual AdamW calculation with the policy action, including current multipliers, global clipping, moments, weight decay and subsequent PI commit. Existing tests in `tests/test_round10_fidelity_schedule.py`, `tests/test_progressive_fidelity_budget.py`, `tests/test_round6_pi.py` and `tests/test_round8_fidelity_contract.py` already cover much of this; add only missing assertions rather than a new test programme.
2. Perform one bounded TRAIN800 mechanism replay using matched condition IDs and the actual random T192–384 observation law at SOURCE and one fixed saved R10 BaseShape epoch-300 checkpoint. At the latter, restore its actual Adam/PI state on disposable clones. Compare its ordinary action with a clone taking the same action with the field feedback disabled; this is a diagnostic intervention, not a learning arm. Record the three family products, five individual field first-order products and finite pre/post field-MSE changes on the action draws. Reuse generated outputs, and assess the same disposable before/after states on one independent latent/complement draw set with matched observations. SOURCE's first-action equality with feedback disabled is expected, because its multipliers are zero. Never append these shadow actions to a production run or reuse an altered RNG stream.
3. Require the analytic/manual action and recorded action to agree, the physical support/member/reference laws to match, and finite field changes to be reported beside fair attraction/separation changes. Do not require every field to decrease on every shadow action: that would invent a hard local constraint absent from the method. A reproducible wrong sign, missing complement contribution or recording/state mismatch is a correction trigger; ordinary stochastic tradeoffs are evidence for the learning decision. Retain gamma unless such evidence identifies a demonstrated defect; there is no automatic gain search.
4. Reuse the real fresh-process saved-config reload, resume-and-append qualification when only tolerance values change. If affected code or recording definitions change, repeat the affected fresh-process check with model, Adam, PI, sampler/RNG, loss accumulation and typed ordered columns compared against uninterrupted execution. Save complete histories and first/ten-epoch/validation/pause/final loss curves in case-owned `logs/`. A permitted runtime GPU change alone does not invalidate scientific qualification.

The existing R9/10 action and reference-law evidence should be reused rather than rebuilt. The new real replay has a narrow purpose: establish that the physically intended feedback survives the executed update and identify which field/spread tradeoffs it causes. It is not an early learning-efficacy ranking or permission for more checkpoints, output sweeps, native-loss replay or a hard-projection implementation.

## Member MSE, ensemble spread and deterministic applicability

For the declared physical norm and one condition, the exact finite-J identity is

\[
\frac1J\sum_j\|X_j-Z\|_w^2
=\|\overline X-Z\|_w^2+\frac{J-1}{J}\widehat V_J,
\qquad
\widehat V_J=\frac1{J-1}\sum_j\|X_j-\overline X\|_w^2.
\]

With independent conditional model draws and paired truth, its expectation is Rmean+Vmodel, whereas the risk of the J-member mean is Rmean+Vmodel/J. Reducing member MSE can therefore reduce mean error, reduce model spread, or do both. Fair represented scores subtract member separation, so the same spread reduction can make Scale worse even when attraction improves. Round 10 already exhibits this in held-out State/Scale. A 3% target may intensify that tension. The report must retain fieldwise mean error, spread contribution and member MSE, and State/complete Scale/PH attraction, positive separation and fair score. No variance floor or different risk definition should be inserted merely to make the tighter target easier.

A useful limiting example clarifies the scope: if SOURCE is exactly the deterministic true conditional mean and truth has conditional variance V, its member risk is V, while an independent exact posterior draw has member risk 2V. A 5% or 3% member-MSE cap then excludes that posterior. This is an algebraic example under stated assumptions, not a description of the actual SOURCE. Consequently, tighter MSE protection and recovery of a full conditional generative law need not be compatible goals. Do not claim the constraints preserve posterior calibration.

The generic estimand is already implemented in `src/phycoflow_reconstruction/coherence/physical_risk.py:42`: genuine J1 deterministic output has ordinary physical MSE and no member-spread term; genuine stochastic J1 also estimates member MSE but cannot estimate the fair pair correction or corrected population-mean risk. A deterministic model must use the paired-distance path, with separation unavailable/zero by definition, rather than duplicated outputs labeled independent members. The standalone conditional-energy-score helper requires J≥2; the scalable route selects its paired scoring path for J1. Existing `tests/test_round8_fidelity_contract.py` covers J1/J2/J4 quadrature values/gradients, structured complement replay and a real small Senseiver SOURCE calibration. This supports portable interfaces, not an unperformed deterministic-model learning claim. Fidelity and coherence still require paired TRAIN reference fields; omitting the original data loss does not make this refinement target-free. Keep R11 learning focused on the current FFM; no second architecture campaign follows from generic applicability.

The spatial estimator keeps all Q4096 selected native sites exactly and draws C512 uniformly without replacement from their complement, using inclusion probabilities 1 and 512/(N−4096), physical masses and the native total mass. Under the declared fixed-parameter sampling law it estimates native physical risk; selected/complement rollout must share observations and conditional realization. Sampling unbiasedness does not guarantee a finite noisy controller action, an adaptively trained parameter trajectory or held-out feasibility. Preserve the existing training-law SOURCE reference; lowering epsilon does not require refitting it. Keep approximately 10% matched condition panels for new model evaluations, native physical field support within selected conditions, and TEST locked.

## Minimum learning comparison and decision

The minimum useful comparison is two fresh SOURCE starts differing only in final epsilon, both reaching 300 reporting epochs. Age 100 is a learning review and action/recording check, not a threshold-triggered elimination rule. Three hundred epochs is justified by the established PH-focused incumbent and the R10 300/500/1,000 behavior; it is not a universal convergence claim. Use one matched approximately-10% VALIDATION panel at the predeclared comparison age, cached SOURCE/10% evidence and one prediction bank per checkpoint/member manifest. If both remain competitive, compare fieldwise 5%/3% retention, PH, complete State/Scale, spread, tasks and cost directly and nominate exactly one. A practical tie favors the 5% main route because it imposes less unnecessary pressure on spread. A 3% win must be a useful measured tradeoff, not simply a smaller configured number.

Only the selected candidate continues to 500 and, for a concrete unresolved question within the authorized ceiling, to at most 1,000 reporting epochs. Two 300-epoch starts plus one selected 300→1,000 continuation is at most 1,300 learning epochs. At the measured R10 82.02–82.47 seconds/epoch this is approximately 29.62–29.78 summed training GPU-hours; the prior conservative 110-second forecast gives 39.72 hours. Preparation, shadow replay, generation/scoring, recovery/failure reserve and CPU queue tail must be added explicitly by the coordinating plan. This audit grants no GPU-hour budget, extra seed or additional comparator. A proposed 48-hour inclusive envelope is a planning option only until the user authorizes the final plan. GPU0 is the main runtime preference, separated from scientific artifacts. A 2,000-epoch extension requires new explicit user permission.

The outcome must answer whether either tighter budget produces a useful accepted field/PH/SSS tradeoff versus the cached 10% alternatives, then adopt or close that route. Passing the code checks, training smoothly, remaining below a chosen MSE point limit, or spending the nominal budget alone is insufficient. Persistent failure after the planned informative comparison closes the tested recipe; it does not prove all constrained generative or deterministic repair impossible. Preserve the repository [monitoring policy](../../../../../../AGENTS.md): any later long-running execution needs a named Luna light monitor with sparse milestone times; this note starts no monitor.

## Primary-source cross-check

The [νPI paper](https://proceedings.mlr.press/v235/sohrabi24a.html) and [author optimizer at commit b61f5aa](https://github.com/motahareh-sohrabi/nuPI/blob/b61f5aa4327815b9dce02d41269f90c114fa3d9e/src/optim/nuPI_optimizer.py) were checked online on 2026-11-29. They motivate explicit proportional/integral/filter/initialization choices; the project retains its documented epoch-calibrated variant rather than importing different defaults. The [ConFIG paper](https://arxiv.org/abs/2408.11104) and [official repository](https://github.com/tum-pbs/ConFIG) support separating the conflict-free gradient construction from its downstream optimizer. Neither source proves that adding a stochastic field row and AdamW gives hard population feasibility or that 5%/3% will improve held-out Scale. These checks support retaining the present method until a concrete failure justifies changing it.
