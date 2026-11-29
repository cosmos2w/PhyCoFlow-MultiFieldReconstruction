# Round 10: progressive fidelity protection and gradual positional Shape

28 November 2026. Status: reviewed design for future execution; no Round 10 learning has started. Baseline: branch `Coherence_Adaptive_Repair`, commit `ded38d3263e532c8ad4dbbdf1667ef9b24b7c3dc`. This is the authoritative Round 10 scope, budget and decision document. Supporting audits motivate it; their illustrative proposals do not override it. Read the [review](REVIEW_AND_DECISIONS.md) and [evidence index](README.md) for the scientific argument and literal inputs.

## 1. Outcome and scope

Deliver a qualified implementation and nominate **one or two recipes worth a subsequent long-training study**, if the measured tradeoffs justify them. Test whether extending early fidelity protection improves the retained PH/field tradeoff, and whether a gently introduced positional term improves location while retaining useful PH and field accuracy. Preserve LPC–SSS, member-MSE, fair scoring, fresh parameter-space ConFIG plus Lagrangian PI, and the qualified accelerated executor. Do not add native model-training loss, teacher/student training, a new optimizer, a new Scale definition or combustion-specific constraints.

Two fresh-SOURCE candidates receive a planned **500-epoch primary endpoint**, with informative reviews at 100 and 300. Preparation and the primary pair forecast approximately **40 occupied GPU-hours**; the proposed aggregate cap is **64 occupied GPU-hours**, including failures, preparation, generation and GPU-occupied assessment. Runtime GPUs **0 and 1** run independent workers in parallel. Optional learning is selected from the remaining budget, not launched automatically. TEST stays locked; R8/R9 remain closed.

The established research incumbent is R9 `StaticBudget_BaseShape` at age 300, with approximately 13% PH fair-score improvement in two training seeds and all five member-MSE point limits satisfied. SOURCE/C8 remains the operational reference. A morphology/position nomination is not a claim of complete SSS, conditional-distribution or scientific-task improvement. Aim for useful nominees without inventing one if both new hypotheses lose to the incumbent.

## 2. Two candidates and the questions they answer

| Candidate | Fidelity allowance release | Shape family | Question |
| --- | --- | --- | --- |
| `Progressive100_BaseShape` | Smooth release from zero to the retained 10% excess over 100 epochs | Existing PH family | Does protection through the first full-LR interval improve startup and mature tradeoffs over the old 50-epoch release? |
| `Progressive100_PH_Preserving_SpatialShape` | Identical 100-epoch release | PH plus a smaller TRAIN-calibrated location contribution, ramped over 100 epochs | Does controlled positional influence add useful location quality without losing retained PH/field gains? |

Both start from the literal original SOURCE, with fresh model-optimizer/controller training state appropriate to SOURCE, common training seed 47 and frozen scientific reference seed 47. Do not initialize a new recipe from an R9 child and reset its age. Reuse saved calibration, physical masks, normalization, supports, reference transforms, ConFIG scaling C0, PI gains and field allowances unless a concrete correctness defect is established. Common random streams for observations, members, query draws and risk complements should be independent of optional logging and positional computation. Matched seeds alone are insufficient if enabling a feature consumes a shared RNG differently.

Preserve B64/J2, both optimizer/coherence batch caps, the existing uniform/full-pass sampler, `train_fraction: 1.0` and 12 successful actions per reporting epoch. This is 768 objective-bearing condition visits or 0.096 TRAIN8000 pass equivalents per epoch. These are exposure metadata, not a replacement schedule. Retain the existing model LR of 5e−6 to 5e−5 over **50 epochs**, then the saved schedule; do not lengthen LR warmup to implement fidelity release. Preserve the endpoint/rollout, live-member branches, Q4096 SSS support and rotating C512 field-risk complement with its existing population weights. The complement's rotating purpose remains distinct from the fixed SSS geometry.

Use cached R9 static and 50-epoch-progressive Base results at common ages, and the old Spatial package as a labeled historical reference. The new live pair isolates the new spatial package under common control. The release-100 versus release-50 contrast is a cross-round comparison; verify compatible scientific definitions and disabled-path behavior, disclose execution differences, and do not call it a fresh randomized schedule replication. If an affected common correctness repair invalidates that comparison, fund the smallest necessary fresh control from the optional pool rather than expanding the whole matrix.

## 3. Mathematical and recording contract

### 3.1 Member-MSE and moving allowance

For field f, let M0,f be the frozen TRAIN SOURCE member-MSE reference, d_f its saved positive normalization denominator, Mhat_t,f the current physically weighted estimate, and e_t the cumulative pre-action reporting age. With H=100 and s(u)=3u²−2u³ on clipped u∈[0,1], use

\[
b_f(e)=M_{0,f}[1+0.10s(e/H)],\qquad q_{t,f}=(\widehat M_{t,f}-M_{0,f})/d_f,\qquad r_f(e)=0.10s(e/H)M_{0,f}/d_f,\qquad v_{t,f}=q_{t,f}-r_f(e).
\]

The absolute allowance remains zero. Retain the existing recursion and ordering:

\[
z_{t+1}=\nu z_t+(1-\nu)q_t,\qquad
\lambda_{t+1}=[\lambda_t+k_I\Delta e\,v_t+k_P(z_{t+1}-z_t)]_+.
\]

Here Δe=1/12, τ=1 epoch, ν=exp(−Δe/τ), γ=11.621005062848388, kI=0.0012γ and kP=10kI. Current λ enters the primal action; commit feedback from its pre-action measurement only after success. A rejected/nonfinite action does not advance the accepted-action schedule or controller. Retain clipping, AdamW, zero initial λ and the saved initialization semantics. There is no extra post-action forward, hard projection or guaranteed monotone risk. Do not tune `dual_lr`, which is not the active PI gain.

The schedule changes the bound, not the risk gradient. At ages 0/25/50/75/100, excess allowance is 0/1.5625/5/8.4375/10 percent. The derivative channel sees measured drift only, so changing the bound alone must not create a proportional kick. In validation, retain the corresponding metric: pooled physical member-MSE relative to matched VALIDATION SOURCE, with each point ratio ≤1.10. TRAIN and VALIDATION references estimate their respective populations; aligned definitions do not guarantee generalization. Confidence intervals are uncertainty descriptions, not five additional upper-bound acceptance gates.

### 3.2 Fair PH and location components

For J independent members and a fixed admitted distance d,

\[
A_d=J^{-1}\sum_jd(X_j,Z),\qquad R_d=[J(J-1)]^{-1}\sum_{j<\ell}d(X_j,X_\ell),\qquad S_d=A_d-R_d.
\]

For J1 use the existing paired-distance path with R=0; never manufacture repeated identical members as independent uncertainty. Preserve the current PH distances, finite/essential conventions, self/mutual query weights and fixed location observer. Location uses the existing smooth regional excursion features and frozen TRAIN unit u_loc (approximately 0.0063870914 in this case). Keep all existing physical/prefit factors exactly once.

The two Shape scores are

\[
S_{\mathrm{Base}}=S_{\mathrm{PH}},\qquad
S_{\mathrm{Spatial}}(e)=S_{\mathrm{PH}}+\alpha s(e/100)\,S_{\mathrm{loc}}/u_{\mathrm{loc}}.
\]

The PH coefficient is one. This does not guarantee identical PH influence after family normalization, field-gradient addition, clipping or AdamW. It preserves the component while testing a smaller rotation of the Shape row. Apply the ramp **inside Shape**, not to the whole ConFIG family, and retain three fresh parameter-space family gradients plus the existing weighted constraint gradient. A nonnegative deterministic epoch-weighted sum of the fixed negative-type observer scores remains proper at each epoch under the member/moment assumptions; it is not strictly identifying for the full field law, and ConFIG still has no single optimized scalar objective.

Before new held-out scoring, calibrate alpha once on the existing reproducible TRAIN800 panel under the actual training observation/query/member law. Use 13 batches (12 of 64, one of 32) at SOURCE. For each shared endpoint, obtain parameter gradients g_PH,b and g_loc,b of the unhalved, fully weighted PH and normalized location scores. Define

\[
G_{\mathrm{PH}}=\sum_b n_b\|g_{\mathrm{PH},b}\|_2/800,\qquad
G_{\mathrm{loc}}=\sum_b n_b\|g_{\mathrm{loc},b}\|_2/800,\qquad
\alpha=\min[1,\,0.25G_{\mathrm{PH}}/G_{\mathrm{loc}}].
\]

Record batch norms, cosines, sizes, gradient-zero/nonfinite counts and coefficient inputs. This is 26 parameter VJPs, no optimizer actions, and a condition-weighted mean-norm convention; it is not the norm of a pooled population gradient. The 0.25 target is a conservative design choice and initial average dose, not a per-batch cap, enduring balance or optimality claim. Do not use the single historical B2 example to set alpha. Do not refit common family scales, C0 or PI gains around the new mixture.

If either calibration norm is zero/nonfinite, diagnose the affected feature/gradient route before launching that candidate. Do not hide degeneracy with an arbitrary tiny denominator or discard the baseline. A genuinely zero PH gradient with informative location requires an explicitly documented alternative positive reference scale or fixed coefficient, decided on TRAIN as a named variant; no universal ratio rule exists at that point. The current FFM calibration is expected to be nondegenerate. Freeze alpha and all location geometry/thresholds/units once qualified. A single justified TRAIN-only correction is allowed before freeze; no coefficient grid or VALIDATION-based weight fitting.

### 3.3 Common observers and interpretable logs

Record raw PH/location A, R and S, effective alpha(e), temporary field bounds, q/v/z/λ, existing row/action diagnostics and each weighted component's contribution. Preserve the distinction between raw, normalized and weighted quantities in typed column definitions. Use already computed features/distances and detached accumulators; do not add regular PH evaluations or parameter VJPs for logging. A component sum can reconstruct the Shape family, but it is not a scalar objective for the complete ConFIG update. Base need not compute location during every training action just to fill a log column.

For checkpoint comparison use identical frozen observers on every model: unhalved PH; location/u_loc; the historical half-sum; and, if useful, the **final** alpha mixture. Never compare each checkpoint using its own current ramp weight. State and complete Scale retain their exact full definition and frozen block weights. Save direct A, positive R and S for total and informative self/mutual or signed/joint/auxiliary blocks. Show mean-output field error and unbiased member variance alongside member MSE; no variance floor becomes a training constraint.

## 4. Finish the affected engineering before long learning

The following work is part of future execution. It is deliberately confined to demonstrated seams, not a new framework or broad synthetic-test programme.

| Work item | Code correspondence | Required result and timing |
| --- | --- | --- |
| Decouple fidelity release from LR warmup | `training/fidelity_budget.py`, `config/validate.py`, `training/post_training.py` | Add an explicit epoch release declaration. Preserve absent/static and legacy `lr_warmup_smoothstep` behavior and old checkpoints. Do not repurpose PI `horizon_epochs`. Save resolved scientific schedule and accepted-action clock. |
| Version the Shape mixture | `coherence/shape_compute.py` direct and compiled scoring, `coherence/query_runtime.py`, component adapters | Add explicit PH/location coefficients and epoch-resolved location weight. Preserve historical half-sum when absent. With location weight zero, values and gradients match Base; at full ramp, both paths match the declared mixture. |
| Make component records truthful | Existing scalable runtime, trainer history definitions and plotter | Raw and weighted A/R/S identities hold, units/aggregation order are explicit, no doubled prefit factors, and capture does not alter RNG or the update. Existing logs remain unchanged. |
| Calibrate one generic scalar | Existing TRAIN/source preparation and parameter-row helper | Produce TRAIN800 alpha receipt without modifying model, optimizer, reference seed or RNG state used by production learning. Use field metadata and current interfaces; no field-name special cases. |
| Correct current method documentation | Manuscript guide/evidence and affected computation/post-training descriptions | Parallel closeout deliverable, not a launch prerequisite: distinguish current member-MSE from historical signed mean-risk; record R8/R9 benefits and limitations. Preserve archived scientific sources. |

The first four rows require affected numerical/recording qualification before that arm's substantive learning; documentation proceeds independently. Focused checks should cover schedule values/gradients, setpoint-only changes, wrong/zero horizons, disabled-path value/gradient/action/RNG equality, query-weighted component reconstruction, compiled/direct agreement, and both stochastic J2 and deterministic J1 score paths. Reuse prior translation/mask/periodicity and J3 qualifications if their seams are unchanged. Do not present a tiny J1/J3 mechanics test as general model-learning validation.

Run a genuine fresh-process save, saved-configuration reload, resume and append for each new schedule/mixture path against uninterrupted execution. Compare model, Adam, PI, sampler/RNG, schedule cursor, loss accumulation and typed ordered recording columns. CPU fixtures can exercise ages just before/after 50 and 100 without a 100-epoch qualification run; real short production qualification must still test actual recovery and append. Preserve scientific content checks while treating JSON key order as formatting. Ordinary resume, GPU reassignment and authorized epoch extension must not migrate journals or refit alpha.

Use one bounded actual-action shadow on common tensors/state if needed to check the new mixture against PH-only and the historical half-sum. This is a reset mechanism fixture, not population efficacy evidence. Then measure complete-epoch time and allocated/reserved memory for each actual candidate, including active constraint feedback and mature location weight in a labeled qualification state. Do not confuse a cursor-shifted fixture with a genuinely learned mature model. Use the same device for any performance contrast. Inspect extra PH/VJP calls, checkpoint recomputation and host waits only when a measured regression calls for it.

The new scalar schedules and detached logging should add no regular model backward. Retain the qualified endpoint factoring and static-feature reuse. If GPU memory requires a different VJP chunk/checkpoint boundary, use an already qualified exact option or qualify only that changed execution seam; retain the objective/member/query exposure. Lower memory does not itself establish acceleration. Do not substitute stale gradients, output-space ConFIG, fewer queries/members, reduced constraint frequency or deployment profiling. Finish meaningful affected tests and begin the ready arm; optional accounting or an unrelated failed helper must not block both arms.

## 5. Learning and evaluation schedule

| Age / phase | Learning action | Model evaluation and decision |
| --- | --- | --- |
| Preparation | Implement, calibrate, qualify and freeze the two recipes | Reuse baseline banks/receipts; forecast actual devices and complete assessment path. No efficacy inference from smoke runs. |
| SOURCE / age 0 | Initialize both from the same literal source | Shared matched TRAIN800 startup reference; cached VALIDATION SOURCE if compatible. |
| Age 50 | Continue through retained LR warmup endpoint | Native field-only TRAIN800 startup probe. Save checkpoint; no routine full VALIDATION pass here. |
| Age 100 | Both schedules reach final coefficients | TRAIN800 startup probe and VALIDATION100 full assessment. Diagnose, report and continue valid unresolved learning; do not demand immediate position or Scale success. |
| Age 300 | Mature comparison with strong R9 incumbent | VALIDATION100 full assessment, provisional research nominations and updated cost forecast. A clear persistent damaging/flat route can be dispositioned with reasons; uncertainty alone is not a stop. |
| Age 500 | Planned completion of both valid primary recipes | VALIDATION100 assessment and nominee decision. Fixed TRAIN800 coherence for the transfer question as below. Select optional replication/extension only if informative. |
| Optional seed / extension | One seed to 300 plus one primary to 1,000, or two seeds to 300 instead | Use the specified matched-age endpoints; do not introduce an automatic assessment at every saved checkpoint. |

Default substantive learning completes both valid primary trajectories through 500. The spatial route gets 400 epochs after its ramp. A point limit crossed at 100 or a confidence interval straddling zero does not trigger abort. Preserve checkpoints and histories at 50/100/300/500 and normal recovery cadence. Save initial curves as soon as history exists, then every **10 completed epochs**, plus review/pause/completion. Keep `runtime.plot_every_steps: 10` interpreted in epochs, independent of inference cadence.

### Panels and prediction reuse

Use the existing VALIDATION100 IDs 8000–8099 with J4, fixed T256 observations, native physical field support and the required selected SSS support. This is a repeatedly used development panel, not independent confirmation. Use matched member seeds and frame IDs for every model; generate once for each required support/checkpoint and reuse predictions for all errors, scores, tasks and figures. Cache immutable SOURCE/reference transforms. No amplitude/output sweep or TEST evaluation is included.

For the specific startup question, use reproducible TRAIN800/J2 native member-risk probes at 0/50/100 under the original random T192–384 observation law, with fixed matched draws across models and ages. Add the old R9 release-50 Base checkpoints at 50/100 if compatible banks are absent. The seven banks are shared SOURCE plus six model-age probes. Compare sampled-point drift and piecewise area over these three ages; distinguish that coarse fixed-panel area from the complete changing-draw online 0–100 area. Historical TRAIN64 was a specific R9 exception and does not authorize a new sub-10% panel.

At the selected primary endpoint, obtain a fixed TRAIN800/J4/T256 State/Scale/Shape counterpart for the nominated new recipe(s), SOURCE and one relevant R9 Base benchmark. Prefer age 500; if a predeclared age-300 endpoint is selected instead, use that literal age and disclose the difference. Generate at most four such packages absent a specific substitution within budget. This answers whether apparent fitting gains persist under the same observer/observation law as VALIDATION, not just whether sampled training loss fell. Reuse compatible banks only after checking identities; old TRAIN64 fields are not a replacement. If no new recipe is nominated, one informative rejected endpoint can still complete this transfer diagnosis.

Use paired condition intervals and the retained temporal-block sensitivity where it affects interpretation; reuse the established estimator and saved predictions, not a bootstrap-method tournament. Report one-trajectory limitations and selection use explicitly. New seed 1729 changes training draws, keeps scientific reference seed 47, and is assessed against matched seed-47 endpoints and cached R9 seed references. It tests training repeatability, not a new physical regime.

## 6. Continuation, variants and nomination

There are four separate decisions. Numerical validity protects correct members, physical measures, gradients, state recovery and finite updates. Continuation asks whether more authorized learning can answer a useful question. Nomination asks whether a recipe merits long-training investment. Operational SOURCE replacement requires its broader field/SSS/task case. Do not collapse these into one Boolean gate.

**At 100:** inspect controller engagement, field-drift exposure, PH/location A/R/S, cost and calibration influence. A single fixed TRAIN diagnostic of component parameter norms/cosines is allowed if it resolves suspected imbalance; no recalibration from VALIDATION. An early small field exceedance, adverse Scale or weak location effect is a diagnosis, not automatic termination. A catastrophic numerical failure pauses the affected path for repair. A valid but persistently damaging route can close only with an explanation of why recovery is implausible within the remaining question/budget.

**At 300:** compare the same-age live pair and R9 references. Record whether gains are continuing, plateauing or bought by worsening fields/tasks. Carry an unresolved useful spatial trend to 500. If a known defect or a clearly diagnosed internal-mixture problem warrants one bounded correction, snapshot the old attempt and start a named, documented variant. A scientific change is a new phase/recipe, not an ordinary resume. It may inherit a checkpoint only with inherited age/state and phase exposure stated; it cannot be represented as a fresh matched SOURCE fit. Reallocate optional learning before sacrificing the primary question. No silent moving thresholds, unlogged tuning or open-ended window/temperature grid.

**At 500:** nominate up to two recipes using a compact multidimensional comparison:

- Fidelity: all five matched member-MSE point ratios ≤1.10 at the nominated endpoint. Show margins, startup excursions and later violations; an earlier qualifying endpoint does not erase subsequent drift. Final limits stay fixed, while exploratory training is not terminated by a single crossing.
- Useful morphology: retain a meaningful SOURCE-relative PH improvement. R9's roughly 13% gain and approximately 5–7% worst field increase at 300 are practical benchmarks, not hard new percentage gates. If only PH improves, label the nominee PH-focused.
- Incremental position: spatial nomination needs a practically useful common-observer location fair-score gain over the same-age new Base comparator, with direct distance, physical maps and PH/field costs consistent with that interpretation. If it only partially recovers SOURCE-relative degradation, say so; do not call that SOURCE-relative positional repair. Attraction alone cannot establish distributional location quality.
- Other consequences: state direct and fair State/Scale, unoptimized task changes, mean/spread decomposition and cost separately. Persistent Scale harm prevents a broad SSS claim but does not automatically veto a valuable, explicitly scoped morphology/position research candidate. A clear new task loss can outweigh a tiny position gain.
- Repeatability and value: favor the simpler incumbent on a practical tie. A confidence interval crossing zero is not itself a failure, but a nominal fluctuation with no interpretable benefit is not enough to nominate a new long run. Retain two only for distinct useful tradeoffs.

Use the optional pool first for the question most likely to change the decision. One new second-seed run to 300 is appropriate for a promising nominee; if both distinct nominees matter, confirm both to 300 instead of extending a primary. Extend one primary from 500 to at most 1,000 only if the 300→500 trend leaves a concrete PH/position/field question, its margins are viable and the reforecast fits. Continued Scale failure or a flat curve alone is not a reason to extend. For an authorized extension, preserve model/optimizer/controller state and the completed schedules; assess at 1,000, with 750 only if it can change continuation. No 5,000-epoch run is launched or queued.

## 7. Cost, parallel execution and monitoring

The planning rate is **110 seconds per completed epoch**, covering slower observed R9 production phases rather than promising the best 83-second rate. Reforecast on actual GPU0/1 hardware and current load before launch. The earlier planning-session GPU query did not establish live capability; that does not establish a hardware failure. Verify ownership, compatibility, memory and DATA2 capacity at launch, and keep device selection outside scientific protocols. Current factored evidence includes approximately 37 GiB allocated and 42 GiB reserved in one mature configuration; actual capacity matters.

| Allocation | Epochs / work | Forecast summed occupied GPU-hours |
| --- | --- | ---: |
| Preparation and qualifications | Scalar/mixture checks, TRAIN800 calibration, short real recovery/timing; approximately 30 qualification epoch exposures planned at most | 4.00 |
| Two primary trajectories | 500 + 500 | 30.56 |
| Assessment | Required generation plus any GPU-held scoring/queue time | 2.00 |
| Failures and recovery reserve | Includes real failed attempts and uncertainty | 3.00 |
| Core total | 1,000 learning epochs plus preparation | **39.56** |
| Optional independent-seed confirmation | One recipe to 300 | 9.17 |
| Optional justified primary extension | One recipe 500→1,000 | 15.28 |
| Whole-round proposed maximum | Core plus both optional items, rounded forecast | **64.00** |

Alternatively, two 300-epoch seed confirmations cost approximately 18.33 hours in place of the last two optional items, giving approximately 57.89 total. These are alternative allocations, not an expanding menu. The largest planned route has 1,800 learning epochs plus approximately 30 qualification exposures. Track actual exposures and costs, but do not turn a nominal per-stage allocation or the approximate qualification count into an additional early-abort gate. The aggregate 64-hour cap is binding for future execution under this plan; reallocate or remove optional work first. Do not promise both optional items if actual costs exceed the planning rate.

Two simultaneous 500-epoch workers take approximately 15.3 elapsed training hours at this rate, before preparation and tail. Parallelism reduces elapsed time, not summed GPU usage. Historical receipts forecast approximately 0.9 GPU generation hours and 0.9 CPU scoring wall hours for the core startup, validation and up-to-four TRAIN800 packages, before setup/contention. Conservatively summing those scopes gives about 12% of the primary parallel training makespan. Reserve up to four CPU wall hours for assessment/report tail and explicitly reforecast if needed; this reserve could exceed the usual 20% overhead target and is not permission to shrink the required panels. Optional assessments share the same round budget. Release GPU occupation before CPU-only scoring when supported; use bounded existing CPU concurrency, initially two workers with two threads each. No new scheduler or deployment benchmark is needed.

Follow [AGENTS.md monitoring policy](../../../../../AGENTS.md). Name a monitor `Round10_Luna_RunMonitor`, model `gpt-6-luna`, reasoning `low`. Give it both run identities, launch receipts, expected durations, terminal/failure signals and planned decision times. At 110 seconds/epoch, schedule approximate checks at 100 (~3.1 training hours), 300 (~9.2) and 500 (~15.3), adjusted for each actual start and declared assessment delays. Revise a later check once from a meaningful milestone rather than polling. Send push notifications only for milestones, completion or actionable failure. The primary must not poll logs, GPU state or the monitor. Automatic ten-epoch curves remain active. If Luna is unavailable, report that limitation and preserve the policy; do not substitute primary polling.

## 8. Artifacts, report and closeout

Use [Experiment_Artifacts.md](../../../../../docs/Experiment_Artifacts.md). New generated payloads belong under the existing DATA2 project root and stable case alias `cases/turbulent_combustion/runs/coherence_adaptive_repair/round_10`. Verify storage before launch; no home-storage fallback. Keep one campaign index with configs, operations, sources, named immutable attempts, artifacts, assessment, reports, cache and archive. Do not move/relink active or historical R8/R9 material. Unique evidence, resumable state and required logs cannot live only in `/tmp`.

Freeze resolved scientific configs and compact source/calibration identities after preparation; GPU identity is runtime metadata. Preserve complete losses, ten-epoch curves, accepted/rejected-action counts and cost of failed attempts. Use existing publication tools and a compact evidence index. No new provenance framework, report page target or exhaustive deployment appendix is required.

The final English report should lead with code adoption, candidate nominations, the retained operational endpoint and exact scope. Include fieldwise trajectories and endpoint margins; raw versus weighted PH/location A/R/S; direct/positive-separation/fair Scale blocks; mean/variance decomposition; unoptimized tasks; whole-round cost; and why each recipe does or does not merit long training. Show same-condition SOURCE/GT/child maps with common scales, physical masks and fieldwise RMSE or stated relative L2 on every reconstruction/error panel. Use declared representative cases, including an adverse case; label any diagnostic case selection. Regional excursion residuals and matched persistence/Scale summaries must be connected to those same fields, not decorative diagrams.

Retain PDF figure masters and relative PNG previews in the future report, with separately linked PDFs, unless a new user instruction changes that format. R9's round-specific PDF-only publication does not silently determine R10. Publish the selected ordinary-file report bundle under `UpdatePlans/_Reports/Coherence_Adaptive_Repair/Round_10`; raw render scratch stays DATA2-owned. Validate decoding/rendering, links, portable export and layout using the existing tools. A concise main report with complete histories and a supporting evidence bundle is preferable to another mandatory page count.

At execution closeout, preserve all results and disposition unfinished optional work explicitly. Follow the user's applicable commit/push authorization at that time; this planning task does not launch, commit or push a campaign. This plan itself is plain Markdown and requires no PDF. Its deliverables are the reviewed design, supporting audits and concise [execution prompt](EXECUTION_PROMPT.md).
