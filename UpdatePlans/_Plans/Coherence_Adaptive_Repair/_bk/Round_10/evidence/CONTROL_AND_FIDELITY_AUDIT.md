# Round 10 control and fidelity audit

Date: 2026-11-28. Planning only; inspected checkout `Coherence_Adaptive_Repair` at `ded38d3263e532c8ad4dbbdf1667ef9b24b7c3dc` (commit date 2026-11-28T10:33:56-05:00). No training, inference, dataset access, GPU probing, or run monitoring was performed for this note. The numerical work below is small CPU algebra and extraction from the completed Round 9 portable evidence.

**Recommendation: retain the existing PI recursion, zero initial multipliers, measured-drift filtering, member-MSE risk, fresh parameter-space ConFIG, AdamW and executor. Test one explicit 100-epoch allowance release, shared by a BaseShape recipe and one separately justified gradual SpatialShape recipe.** Round 9 establishes useful startup protection, not endpoint superiority. There is no demonstrated controller bug that justifies replacing the optimizer, increasing gains, warming multipliers, enlarging the reference risk, or searching several release horizons.

## What the implementation actually does

The [Round 9 workplan](../../Round_9/PHYCOFLOW_ROUND9_WORKPLAN.md), [completed report](../../../../../_Reports/Coherence_Adaptive_Repair/_bk/Round_9/ROUND9_REPORT.md), and [startup diagnosis](../../../../../_Reports/Coherence_Adaptive_Repair/_bk/Round_9/ROUND9_DIAGNOSIS.md) agree with the inspected implementation. The workplan's earlier current-reading path has been archived; its literal source remains unchanged.

For field f, let M0 be the frozen TRAIN SOURCE member-MSE reference, d the saved positive normalization denominator, e the cumulative reporting age, and Mhat the current sampled member MSE. The implemented progressive path is

\[
q_{t,f}=\frac{\widehat M_{t,f}-M_{0f}}{d_f},\qquad
r_f(e)=\frac{\epsilon_f s(e/H)M_{0f}+\delta_f}{d_f},\qquad
v_{t,f}=q_{t,f}-r_f(e),
\]

where s(u)=3u²−2u³ with u clipped to [0,1]. It filters measured drift rather than the moving error:

\[
z_{t+1}=\nu z_t+(1-\nu)q_t,\qquad
\lambda_{t+1}=\left[\lambda_t+k_I\Delta v_t+k_P(z_{t+1}-z_t)\right]_+.
\]

Here Δ=1/12 reporting epoch, ν=exp(−Δ/τ), kI=0.0012γ, and kP=`horizon_epochs`×kI. The current scientific configuration has γ=11.621005062848388, τ=1 epoch and `horizon_epochs: 10`, giving kI=0.013945206075418064, kP=0.13945206075418065 and ν=0.9200444146293233. The proportional one-action coefficient is kP(1−ν)=0.011149971148747686; the integral one-action coefficient is kIΔ=0.0011621005062848386. These values come from the saved configuration and code, not a new gain fit. Sources: `src/phycoflow_reconstruction/training/fidelity_budget.py:775–807,834–859`; `UpdatePlans/_Reports/Coherence_Adaptive_Repair/Round_9/configs/ProgressiveBudget_BaseShape_Epoch300_Optional.yaml:129–180`.

The primal direction remains fresh three-family parameter-space ConFIG divided by C0 plus one multiplier-weighted field-gradient row. It is clipped and passed to AdamW. Current multipliers enter this action; the already computed pre-action risks update PI state only after the action succeeds. This uses no extra post-action forward pass. The next action sees the updated multipliers. The per-action measurement position and ordering are deliberate algorithm choices; changing to dual-first updates or post-action remeasurement would change the method. Sources: `fidelity_budget.py:612–627,644–715`; `training/post_training.py:3732–3764`.

| Question | Finding | Disposition |
|---|---|---|
| Is the moving bound incorrectly filtered? | No. The scheduled proportional channel filters q; the integral channel receives signed v. Merely releasing tolerance produces no proportional setpoint kick. | Retain. |
| Is controller initialization inconsistent? | Static z begins at the SOURCE final-budget violation; scheduled z begins at zero measured drift. With constant r, z_drift=z_error+r gives identical increments, including the full nonnegative projection. | Retain the explicit state types and existing equivalence test. |
| Does `dual_lr` tune this PI path? | No. It initializes the alternative SGD dual optimizer, but the epoch-calibrated PI branch writes λ directly and does not call that optimizer's step. | Do not propose a `dual_lr` sweep. |
| Does the schedule change the model derivative of the risk? | No. Its bound is constant with respect to parameters; the gradient remains ∇Mhat/d. It affects future action composition through λ. | No additional field row or rollout. |
| Does τ=1 explain a drift lasting tens of epochs? | The filter has a 0.693-epoch half-life and approximately 3-epoch 95% settling for a fixed input. Its presence alone cannot explain a 50-epoch pattern. | Inspect objective pressure, stochastic transfer and optimizer state before attributing long delays to filtering. |
| Does zero initial λ protect SOURCE exactly? | No. The first action has no fidelity correction. Finite conditional draws can also differ from the calibrated SOURCE expectation at the starting parameters. | Describe reduced excursions, not monotone preservation or hard feasibility. |
| Was a reversed actual Adam action established? | No. Existing matched SOURCE and age-100 replays decrease every field on the action's own draws, with mixed transfer on independent draws. | Retain the optimizer; do not reopen an optimizer search without new failure evidence. |

Relevant implementation anchors are `fidelity_budget.py:366–399,449–457,818–859,879–940`. Existing tests explicitly cover moving-setpoint behavior, no PI commit after a failed action, constant-bound equivalence, typed recovery state and fresh-process append (`tests/test_progressive_fidelity_budget.py:39–137,174–193,236–255`). These tests were read, not rerun for this planning note. The completed production qualifications remain execution evidence; they do not establish learning efficacy.

## What Round 9 resolves, and what it leaves useful

The recorded PI journal replay matches z exactly and λ within 1.7e−16; feedback already activates on the first accepted action. In the static BaseShape history, epochs 41–50 average online ratios of approximately 1.139 for CO, U1 and pressure, while field-direction influence continues increasing through epochs 91–100. These are changing-draw observations. The separate fixed TRAIN64 replay establishes real drift, and its source/reference differences are finite-cohort differences rather than a demonstrated reference-law error. Sources: `ROUND9_DIAGNOSIS.md:7–33`.

Progressive BaseShape reduces all five early positive-drift areas in both training seeds. The second seed's fixed TRAIN64 area intervals also favor progressive in every field, although individual age-100 treatment intervals include zero. This supports preserving a progressive option. It does not establish that stronger or longer feedback improves the mature tradeoff. Source: `ROUND9_REPORT.md:29–44`.

At the current release age 50, the temporary bound becomes exactly the original final bound. Later static/progressive differences therefore arise from the learned trajectory and retained model/Adam/dual state, rather than a permanently tighter constraint. An exponentially forgotten filter-state offset cannot be treated as an enduring new tolerance. At age 500, both BaseShape endpoints pass all five 1.10 point limits; both SpatialShape endpoints exceed CO and T. The BaseShape PH gains remain useful, but all terminal complete fair Scale scores are worse than SOURCE because member separation decreases more than attraction improves. The retained static BaseShape age-300 result remains the practical PH reference. Sources: `ROUND9_REPORT.md:35–44,58–86`.

This separates two questions for Round 10: whether a longer protected startup improves the useful PH/field tradeoff, and whether a better internal SpatialShape construction adds positional utility. Longer release is not a remedy for every adverse State/Scale score. Member MSE contains a positive member-variance contribution, while fair represented scores subtract separation; the observed tension is a scientific tradeoff, not evidence of an incorrect fair coefficient or permission to change the risk contract.

## Primary literature and author implementations

The sources below were checked online on 2026-11-28. They motivate bounded hypotheses; none proves the combined stochastic ConFIG/AdamW procedure or the proposed release horizon.

| Primary source and inspected implementation | Relevant comparison |
|---|---|
| Sohrabi et al., ICML 2024, [paper](https://proceedings.mlr.press/v235/sohrabi24a.html), [full text](https://arxiv.org/pdf/2406.04558), Algorithm 1 and §4.5; [author repository](https://github.com/motahareh-sohrabi/nuPI), commit `b61f5aa4327815b9dce02d41269f90c114fa3d9e`, dated 2024-05-17. | The paper treats EMA proportional feedback and integral error as distinct components, with projected nonnegative inequality multipliers. Its practical remarks distinguish deterministic constraints from noisy estimates. Its results support retaining a smoothed PI design, rather than interpreting ordinary momentum or dual Adam as an automatic improvement. They do not nominate a 50- or 100-epoch release. |
| The author's [nuPI optimizer at the pinned commit](https://github.com/motahareh-sohrabi/nuPI/blob/b61f5aa4327815b9dce02d41269f90c114fa3d9e/src/optim/nuPI_optimizer.py), lines 20–31,178–220,285–337; blob `ac716b8396d86d0a5cf16ca0302bd429da25ffc2`. | It exposes Kp, Ki, EMA, initialization and bias-correction choices explicitly. The project implementation is an epoch-calibrated variant with a SOURCE-centered filter and no EMA bias correction; it is not a byte-for-byte use of the author's optimizer defaults. That difference is a documented choice, not proof of a defect. Importing the optimizer would alter initialization and transient behavior unless deliberately configured and qualified. |
| Stooke, Achiam and Abbeel, ICML 2020, [paper and Algorithm 2](https://proceedings.mlr.press/v119/stooke20a/stooke20a.pdf); author-maintained [CPPO-PID implementation](https://github.com/astooke/rlpyt/blob/f04f23db1eb7b5915d88401fca67869968a07a37/rlpyt/projects/safe/cppo_pid.py), commit `f04f23db1eb7b5915d88401fca67869968a07a37`, dated 2020-09-14; blob `3e3c34d761c58a0006b3556560f2e95378352b1d`. | Algorithm 2 projects a separate integral accumulator and then the total PID output. The author code additionally smooths proportional/derivative signals and permits one cost-limit change (lines 62–72,155–179). This is a different projected controller from this repository's projected incremental νPI. It supplies concrete evidence that scheduling and controller dynamics can interact, not a reason to copy its gains, add derivative control, or claim the two projection laws equivalent. The original paper's `safe-rlpy` URL returned 404; the inspected implementation is the surviving author repository. |

## Minimal generic change proposed for implementation

Add one explicit epoch-valued release horizon independent of model LR warmup. Preserve the existing `lr_warmup_smoothstep` declaration and its checkpoint format exactly. A new declaration such as `control_schedule: epoch_smoothstep` with `control_release_epochs: 100` should resolve the same smoothstep function using H=100 and save its resolved kind and horizon with PI state. This is a proposed interface, not an existing accepted config. Validate positive finite epoch values and matching reporting clocks. Do not repurpose `horizon_epochs`, which currently means kP/kI, or lengthen LR warmup to obtain a longer control release. The present coupling is at `fidelity_budget.py:340–351`, `config/validate.py:577–594,796–802`, and `training/post_training.py:2559–2565`.

The sole proposed horizon is 100 epochs: it covers the first full-LR learning interval after the existing 50-epoch warmup and the observed period of increasing feedback influence. It is an evidence-led choice for one comparison, not an optimality claim or a grid. Both new candidates use the same horizon, frozen final tolerance 0.10, absolute allowance 0, LR warmup 50 epochs, gains, physical mask, SOURCE reference, B64/J2 law, Q4096 SSS and C512 risk complement.

| Reporting age | Existing release-50 allowance | Proposed release-100 allowance |
|---:|---:|---:|
| 0 | 0% | 0% |
| 10 | 1.04% | 0.28% |
| 25 | 5% | 1.5625% |
| 50 | 10% | 5% |
| 75 | 10% | 8.4375% |
| 100 and later | 10% | 10% |

On an identical exogenous risk sequence, these two releases have identical drift-filter and proportional increments. Only the signed integral error differs. Without projection, the added integrated multiplier pressure through epoch 100 is 0.0348630151885452 per field when d=M0 and δ=0; a CPU summation over the resolved 12-actions-per-epoch clock reproduces kI×2.5 ratio-epochs. Full projection preserves ordering for the same exogenous sequence, but a trained model changes the risk sequence, so this calculation makes no endpoint or efficiency prediction.

Affected checks should be focused: exact temporary/final bounds and unchanged risk gradients at ages 0,25,50,75,100 and beyond; no proportional response to setpoint-only motion; identical old behavior when the new option is absent; exact reporting-clock recovery; and save/reload immediately before and after age 50 and age 100 on small deterministic CPU fixtures. Extend the existing genuine fresh-process production save/reload/resume-and-append qualification for the new declaration, including model/Adam/PI/RNG state, loss accumulation and saved typed recording order. A few real qualification epochs test recovery; no 100-epoch qualification prefix is necessary solely to exercise an algebraic transition. Preserve the initial and ten-epoch loss-curve cadence. No executor redesign, full regression programme, new inference pass, or new family-gradient rows follows from this scalar schedule change.

## Candidate disposition and bounded learning proposal

1. `Progressive100_BaseShape`: the main fidelity candidate. Ask whether longer startup protection lowers integrated field drift while retaining R9's PH gains and improving at least one material mature field/coherence tradeoff. It starts from original SOURCE with fresh optimizer/PI state; it is not a restart of an R9 age-300/500 child with its clock reset.
2. `Progressive100_PH_Preserving_SpatialShape`: a second candidate after the separate Shape audit specifies its actual internal distance ratio and gradual activation. It shares the entire release-100 controller with the first candidate. Changing Half(PH+location/unit) to PH+location/unit alone doubles a whole family; it does not change that family's internal gradient orientation under unit-row ConFIG. A useful Spatial treatment must change the internal ratio and/or phase timing and retain fair scoring of its declared represented distance. This control audit does not nominate an unmeasured location coefficient.

Reuse the immutable R9 progressive-release-50 and static BaseShape banks at common ages as historical references. The new live pair isolates the new Spatial package under a common controller. The old/new release comparison is a cross-round comparison with disclosed execution differences; do not call it a new replicated causal schedule experiment. Only a specific unresolved effect would justify spending the conditional replication budget on a matched release-50/release-100 pair.

Budget both live recipes for a substantive 500-epoch endpoint, with an informative age-100 review and a mature age-300 review; a weak early batch or unresolved age-100 interval is not an elimination rule. The age-300 review can close persistent field damage or a clear plateau without useful PH/position benefit, or carry an unresolved useful trend to 500. If only one route remains worthwhile, retain it and close the other directly. A close tie favors the simpler BaseShape route unless the positional utility answers a stated use case. Longer training alone is not justified by the fact that Scale remains adverse.

The [authoritative Round 10 workplan](../WORKPLAN.md) uses a conservative planning rate of 110 seconds per epoch. The 1,000 main learning epochs cost 30.56 summed training GPU-hours; four preparation hours, two assessment hours and three failure/recovery reserve hours give a 39.56-hour core forecast. The aggregate cap is 64 occupied GPU-hours. Within the remaining pool, choose one 300-epoch independent seed (9.17 hours) plus one justified primary continuation from 500 to 1,000 (15.28 hours), or two 300-epoch seed confirmations instead (18.33 hours). These are alternatives, not additive entitlements. The largest route forecasts 1,800 learning epochs plus approximately 30 preparation exposures; exposure forecasts and per-stage allocations are not additional early-abort gates. Preserve the completed 100-epoch control/Shape schedules and model/Adam/PI state during an authorized extension, rather than restarting them. Reforecast actual costs and remove optional work first if the whole route no longer fits.

Essential scoring retains matched approximately-10% VALIDATION100/J4 coverage, common sample/member identities, cached SOURCE transforms and one saved prediction bank per required support/checkpoint. The canonical plan additionally budgets TRAIN800 startup and endpoint transfer probes; forecast native/selected generation, CPU scoring and queue tails together before launch. TEST remains locked. Historical startup TRAIN64 is reusable evidence, not automatic authorization for a new smaller-than-default model-evaluation panel.

Runtime GPUs 0 and 1 may run the two independent trajectories in parallel after compatibility/ownership/capacity checks; device selection remains runtime configuration. Use TRAIN evidence for one bounded correction of a demonstrated execution problem, recording a new immutable attempt when scientific semantics change; do not silently retune a live recipe or turn execution adjustments into a hyperparameter sweep. Reuse the valid executor qualification unless the affected seam changes.

The future execution plan must reference [the repository monitoring policy](../../../../../../AGENTS.md) and name `Round10_Luna_RunMonitor` (`gpt-6-luna`, low reasoning). Set sparse checks from the launch receipt: approximately age 100 after 2.3–3.1 hours, age 300 after 6.9–9.2 hours and age 500 after 11.5–15.3 training hours per trajectory, adjusted once from an actual milestone when useful. These are training-only estimates; add declared assessment/tail time. Notify completion or actionable failure without unchanged progress messages. No monitor is launched by this planning note.

## Dated local identities

All SHA-256 values below were read from the identified checkout on 2026-11-28. Production and historical files were not edited.

| Repository-relative artifact | SHA-256 |
|---|---|
| `src/phycoflow_reconstruction/training/fidelity_budget.py` | `c46cd9025b73b29cc00ed576f2fd91d5c7a50918ae677bc970d9ed6f62006d1d` |
| `src/phycoflow_reconstruction/config/validate.py` | `a107089c4fc3f396fe13d945ca2f110ac2591a6a24bd26918d116657eca047cb` |
| `src/phycoflow_reconstruction/training/post_training.py` | `8c912ff15de3fba043c78e2a28183fccead677859e2f1488320fbb7f06ef7cf2` |
| `tests/test_progressive_fidelity_budget.py` | `ce3572ae863a9627c1e66e5b5baa43d3b0bef594463988a9e4c6161ec4aa7e5d` |
| `UpdatePlans/_Plans/Coherence_Adaptive_Repair/_bk/Round_9/PHYCOFLOW_ROUND9_WORKPLAN.md` | `84f8b80db1f1c9d22897065b0dde4a1b90699428b8b43e803be9116d23dfc8f4` |
| `UpdatePlans/_Reports/Coherence_Adaptive_Repair/Round_9/configs/ProgressiveBudget_BaseShape_Epoch300_Optional.yaml` | `065c88c61b33071deafdd9826022c730ccbb82345bee4cf47422264adc6e5b0d` |
| `UpdatePlans/_Reports/Coherence_Adaptive_Repair/Round_9/ROUND9_REPORT.md` | `205bcfe8d0d63d686858074cd96b5c3d4b62e1762d580c5c18d68bdad733d5f3` |
| `UpdatePlans/_Reports/Coherence_Adaptive_Repair/Round_9/ROUND9_DIAGNOSIS.md` | `f919407a8374220be92287da13c0925e81da1ddc5b209ca2a92d4b84fb81726d` |
| `UpdatePlans/_Reports/Coherence_Adaptive_Repair/Round_9/evidence/numerical_summary.json` | `26042b9e2d8dbdcdc4cb3a9dab60e5e5131b7983be44db68e8a58a14eb6d9325` |
