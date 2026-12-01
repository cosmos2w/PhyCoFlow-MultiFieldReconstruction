# Round 11 workplan: tighter fidelity and efficient fresh-gradient repair

Proposed on 29 November 2026 for `Coherence_Adaptive_Repair` at `58cf14ca0c7f8bfa9667a0916dc5cad65408e64b`. This is a planning deliverable. A subsequent execution task uses this envelope; this planning turn launches nothing. [Review](REVIEW_AND_DECISIONS.md), [compute audit](evidence/COMPUTE_AND_IMPLEMENTATION_AUDIT.md), [fidelity audit](evidence/FIDELITY_AND_UPDATE_AUDIT.md) and [science audit](evidence/SCIENCE_AND_GENERALITY_AUDIT.md) supply the supporting evidence.

## 1. Outcome, scope and decisions

**Deliver a qualified, simpler execution path and one evidence-based candidate proposal for formal long training.** Test whether progressive 5% or 3% member-MSE protection can retain useful PH coherence improvement with less field degradation than the completed 10% recipe. Measure additional exact training acceleration without changing batch, member, query, integration or exposure definitions. Keep LPC–SSS, three fresh parameter-space family gradients, ConFIG, Lagrangian PI feedback and the absence of native model-training loss.

The default campaign has two fresh-SOURCE BaseShape recipes through epoch 300, followed by one selected continuation through 500 to at most 1000: 1300 learned reporting epochs in total. Epoch 100 is a learning review, not a one-shot elimination gate. The inclusive cap is **48 occupied GPU-hours**, including all prior device costs. Under the user's 30 November 2026 runtime restriction, **physical GPU1 is the only permitted device for every subsequent Round 11 GPU activity until explicitly changed by the user**. GPU0 is reserved for the user's other work; do not use it, reserve it or fall back to it or any other GPU. One final proposal may request a further exact-state 1000→2000 continuation; it requires explicit user authorization and must not be queued automatically.

Keep operational SOURCE/C8, R9 StaticBase300 as the PH research reference, and StaticBase500 as the event-oriented alternative. Rounds 1–10 remain closed. TEST stays locked. Existing source predictions, transforms and completed histories are reused only when their actual panel/member/observable identities match. No deployment benchmark, full-population evaluation, new dataset campaign, third default learning arm, teacher–student path, native-loss restoration or new SSS family is required.

Engineering, tighter-field retention, PH utility, other scientific tradeoffs and formal-run nomination are separate decisions. A rejected speed optimization must not cancel useful learning on the retained executor. A short field exceedance must not cancel the campaign. Conversely, a candidate that misses 1.05 cannot be reported as satisfying its 5% limit merely because it passes 1.10.

## 2. Mathematical contract and implementation correspondence

### 2.1 Physical risk and progressive bounds

For field f and condition c, define member risk as the physical-mask weighted squared error averaged over independent conditional members:

\[
M_f(\theta)=\mathbb E_{c,\xi_{1:J}\mid c}\left[\frac1J\sum_{j=1}^J\frac{\sum_i w_{c,i}(\hat u_{\theta,c,j,i,f}-u_{c,i,f})^2}{\sum_i w_{c,i}}\right].
\]

The expectation includes conditional draw noise; for deterministic J1 that noise is absent. Preserve the current model-unit computation with explicit decoding into dataset-field units for reporting. Physical-unit names are unavailable unless dataset metadata supplies them; do not invent SI labels. Let M0f be the frozen TRAIN SOURCE reference and df=max(M0f, numerical floor). Do not refit M0f, calibration scales, observer banks or C0 because the allowance changes. The final requested bound is `(1+epsilon_f) M0f`, with zero absolute allowance and common final epsilon 0.05 or 0.03 across fields. These are current `physical_member_mse_model_units` experiments, not the older 5% `endpoint_mse_model_units` examples.

Use pre-action reporting age e and the existing smooth release:

\[
s(e)=3u^2-2u^3,\quad u=\min(1,\max(0,e/100)),\quad
q_{t,f}=\frac{\widehat M_{t,f}-M_{0f}}{d_f},\quad
r_f(e)=\frac{\epsilon_f s(e)M_{0f}}{d_f},\quad v_{t,f}=q_{t,f}-r_f(e).
\]

Keep the current SOURCE-centered proportional filter and accepted-action commit:

\[
z_{t+1}=\nu z_t+(1-\nu)q_t,\qquad
\lambda_{t+1}=[\lambda_t+k_I\Delta v_t+k_P(z_{t+1}-z_t)]_+.
\]

Here `Delta=1/12` epoch, `nu=exp(-1/12)`, `kI=0.01394520608` and `kP=0.1394520608` under the current resolved gain calculation. Preserve its computed precision, not these rounded display literals. `horizon_epochs:10` is the proportional/integral gain ratio; it is not a release horizon. Current multipliers enter the current model action; PI commits pre-action measurements only after success. Fresh SOURCE starts retain zero multipliers/filter state, so the first correction is zero. This behavior is measured explicitly, not hidden by a warm-start multiplier guess.

The training risk uses selected S4096 plus rotating complement C512 with the existing physical quadrature/inclusion probabilities. The selected support is fixed under its frozen law; the complement rotates. They are not reinterpreted as a newly sampled 4096-node native estimator. Preserve conditional observations, native masses, complement inclusion probability, member independence and source generators. VALIDATION uses its own matched SOURCE denominator on the native physical mask: the estimator differs, while the risk type and final percentage allowance agree. Never mix TRAIN reference MSE with a signed VALIDATION mean-risk verdict.

### 2.2 Scores, gradients and actual action

For each fixed family representation, preserve the existing fair score convention:

\[
A_k=\frac1J\sum_j d_k(T_k(\hat u_j),T_k(u)),\quad
R_k=\frac1{J(J-1)}\sum_{j<l}d_k(T_k(\hat u_j),T_k(\hat u_l)),\quad S_k=A_k-R_k.
\]

For genuine deterministic J1, use paired distance with R=0. A stochastic one-member draw also has the explicit paired path but is not an unbiased conditional-law fair-score estimator. Freeze transforms, physical units, importance weights, finite/essential PH terms, member coupling and accumulation semantics. A change in norm order or auxiliary weighting is a scientific change, not cleanup.

Let `g_state`, `g_scale`, `g_shape` be fresh parameter gradients from the same action. Keep the installed full FP64 TorchJD ConFIG computation, followed by

\[
d_t=\operatorname{ConFIG}(g_{\rm state},g_{\rm scale},g_{\rm shape})/C_0+h_t,\qquad
h_t=\sum_f\lambda_{t,f}\nabla_\theta\widehat M_{t,f}/d_f.
\]

Clip the composed gradient with the existing stable norm-one operation, then apply existing AdamW moments, learning rate and weight decay. Compare the **actual** parameter displacement, not just the preconditioner input. Preserve `5e-6→5e-5` LR warmup over 50 epochs and constant peak thereafter; weight decay `1e-6` and existing betas remain unchanged. No default decay, PI-gain search, GradNorm substitution or objective reweighting is added.

| Design | Current implementation seam | Proposed change |
| --- | --- | --- |
| Physical member MSE and support feedback | `coherence/physical_risk.py`, `training/fidelity_quadrature.py` | Preserve definitions; configuration changes final allowance only |
| Bound, PI and composed action | `training/fidelity_budget.py::ExternalPolicy` | Preserve control law; consume scheduled exact field row |
| Endpoint chain rule | `training/multitask.py::EndpointBoundary` | Split cotangent construction from scheduled model reversal |
| Family construction/recording | `training/post_training.py::_coherence_objective`, coherence computation modules | Small common reductions; unchanged objective and recording meaning |
| Deterministic context reuse | `training/rollout.py` and CQ core in `models/flows/pointcloud/core/portable_core.py` | Optional within-action, identical-input capability only |

Paths in this table are relative to `src/phycoflow_reconstruction/`; verify symbol locations against the execution checkout. Keep case-specific field names and thresholds in case configuration/reporting. The core field contribution is one weighted scalar row for N fields, not N separate model backwards.

## 3. Frontload one exact compute improvement and bounded cleanup

### 3.1 Primary executor: Joint_Selected_Family_Field_VJP

Build endpoint cotangents for the three families and the active weighted field scalar before traversing the shared model graphs. The selected-model schedule becomes `[State, Scale]` and `[Shape, weighted-field-selected]`, both size-two batched VJPs; compute the complement-only weighted field contribution once, then add its parameter row to the selected field row. Keep the family rows explicit before ConFIG. When all multipliers are zero, keep the current family-only schedule and omit field work.

This removes one selected graph traversal when field feedback is active, while preserving four selected derivative signals. It is not a single-backward equivalent and does not remove the mathematical cost of fresh rows. Do not include complement endpoints in a zero-Shape row simply to make a uniform batch. Preserve current detached-multiplier semantics, parameter ordering, unused zeros, complex flattening and precision conversion. Moving cotangent preparation must not advance samplers/PI, prepare unintended dual updates or alter failure atomicity.

Keep the incumbent path as the qualification reference. A failed numerical check may be diagnosed and repaired within preparation budget. If the candidate remains slower or fails action qualification, retain the incumbent for learning. No speed percentage is a gate on the scientific study. Roughly 5% complete-epoch reduction is a useful engineering target; adopt smaller reproducible gains if their memory/maintenance tradeoff is worthwhile, and label unresolved timing differences as unresolved.

### 3.2 Optional secondary: exact per-action deterministic context reuse

Only after the primary change is qualified or dispositioned, consider sharing deterministic CQ conditioning/query-feature graphs across members within one action. Keep selected and complement calls and their exact query shapes separate. Verify actual condition tensor identity, padding/masks, mode, device/dtype, model version, absence of RNG/buffer mutation and independent member source draws. Use live differentiable tensors; never detach a trainable shared context. Unsupported providers retain the existing implementation. Release shared contexts at action end.

R5 rejected prior context reuse because two post-AdamW tensors failed its fixed action tolerance, despite endpoint/all-gradient checks passing. R9 did not establish native-query invariance for union reuse. Those failures remain evidence; no new reuse is inherited as qualified and no tolerance is relaxed after observing failure. This is an optional second seam, not a required launch dependency or a broad cache framework. Keep checkpointing; the historical uncheckpointed B64/J2 path OOMed.

### 3.3 Generic SSS cleanup with preserved observables

Consolidate the duplicate immutable pair-sign declaration and, where truly identical, fair member-pair denominator/enumeration and Shape direct/compiled endpoint-score reduction. Keep historical accumulation order explicit. Avoid a dense pair matrix, new abstraction hierarchy or changing public interfaces solely to obtain a shorter file. State's core joint root norm and separate projection root norms are different quantities: shared weighted-quantile primitives are optional, but their reductions must not be merged. Keep complete Scale joint/auxiliary definitions, PH finite/essential diagrams and positional observer available without adding a positional learning arm.

Only clean changed seams and demonstrated duplication. Do not replace PH with Betti curves, remove Scale auxiliaries, change fair separation, add a SOURCE-spread constraint, switch to output-space ConFIG, reuse stale gradients, reduce constraint frequency, change rollout stages or introduce AMP/TF32/compiler/kernel projects. These are distinct scientific or engineering studies. Exact within-action common computations may be reused when their graph and RNG contracts are established.

## 4. Functional and numerical checks before long learning

Use existing tests and references first; add tests only for changed or uncovered behavior. The preparation allocation is shared across all changes and failures. A code check is a validity gate only for the code path it qualifies. Historical qualifications are reused where code and contracts are unchanged.

1. **Values and derivatives:** compare old/new family A/R/S, complete losses, every-member endpoint gradients, three parameter rows and the weighted selected+complement field row. Cover zero/active multipliers, unequal/nonuniform masses, masks, unused and complex parameters, and exact support coupling. Test field counts 1, 3 and 7 and member counts 1, 2 and 3 only where the changed seam needs them; reuse existing J4 and large-N indexing coverage. Field permutation must also remap frozen directions, scales, banks, query IDs and artifacts. Do not assert invariance while holding field-indexed observers unchanged.
2. **Real action:** restore SOURCE and one immutable mature R10 Base checkpoint with saved Adam/PI state. Use the same ordinary training batch/draws for incumbent repeats and candidate. Compare FP64 ConFIG, composed/clipped gradients, actual parameter changes, moments, physical risks and next PI state, with per-row absolute/relative-L2 evidence. Establish tolerances from dtype and incumbent repeatability before candidate inspection; preserve existing action contracts and near-zero checks. Cosine agreement alone is insufficient.
3. **Constraint mechanism:** reuse the audited fixed-input PI replay and test the 3%/5% schedule values/configuration. On the existing matched TRAIN800 panel, make independent one-action clones at SOURCE and R10 Base300, **restoring that checkpoint before each batch**. Contrast ordinary feedback and feedback-disabled clones with matched draws; assess finite field-risk changes on the same and one independently drawn latent/complement realization under the same observations. Five individual field-gradient diagnostics are permitted only here, outside regular training. Record why the SOURCE first-action contrast is zero. Do not require every field to improve on every stochastic action, and do not interpret this as a learning trajectory or gain search.
4. **Recovery and recording:** perform a real fresh-process save, saved-configuration reload, resume and append against uninterrupted execution for affected code. Verify model/optimizer/PI/RNG/cursors, loss accumulation order, ordered column definitions/types/units/meanings and appended values. Dictionary/JSON order alone is not a scientific mismatch. Normal device/horizon changes must not rewrite journals. Use the real J2 reconstruction route and reuse the qualified deterministic adapter fixtures; add one actual J1 runtime action if the changed boundary is not covered by them.
5. **Zero-gradient boundary:** current ConFIG fidelity execution deliberately rejects exactly zero family rows before mutation. A perfect deterministic or locally flat PH score can legitimately have a zero gradient. Test score correctness and atomic refusal; do not inject epsilon, drop rows or step only constraints under an “exact” claim. This is an explicit solver domain limitation, not a scoring failure. If it occurs in ordinary eligible learning, diagnose it and document a mathematically explicit local treatment before resuming that path; do not hide it in a generic fallback or claim universal deterministic reliability. This contingency is not a required new solver project absent an observed ordinary-run failure.
6. **Cost:** profile one current-objective action only if needed to confirm traversal/recompute costs or explain a failure. Then measure two independently restored complete epochs per finalist/incumbent in balanced order on the same GPU, same mature state and coupled inputs, retaining all 12 actions, active field feedback, normal callbacks and checkpoints. Report complete epoch/update/wait clocks and allocated/reserved peak memory. Do not time the instrumented trace as the primary speed result. No deployment latency work is required.

All shadow and timing checks use isolated R11-owned attempts that load historical checkpoints read-only; never resume or append a historical R10 run. Benchmark the incumbent and new executor under the same literal saved objective, references, Adam and PI state. The new allowance is a separate learning treatment. At fixed pre-action multipliers, the 3% and 5% bounds produce the same immediate primal field gradient/action; their effects first enter subsequent PI feedback. The feedback-disabled clone diagnoses active correction, not an instantaneous allowance effect. A zero-family solver treatment that changes update semantics must be named and requalified as a scientific phase, rather than presented as exact cleanup.

Separate numerical failures from efficacy. Repair a demonstrated implementation defect, rerun its affected checks and preserve failed receipts. Do not repeatedly rerun unaffected suites, investigate hypothetical edge cases indefinitely, or spend the learning allocation on additional executor variants. The scientific comparison can proceed on the qualified R10 path if acceleration is not adopted.

## 5. Learning design and useful continuation

| Recipe | Final relative member-MSE allowance | Release / LR warmup | Initial horizon | Maximum horizon |
| --- | ---: | --- | ---: | ---: |
| `Progressive100_MemberMSE05_BaseShape` | 5% | 100 / 50 epochs | 300 | 1000 if selected |
| `Progressive100_MemberMSE03_BaseShape` | 3% | 100 / 50 epochs | 300 | 1000 if selected |

Both start from the original SOURCE weights, with fresh optimizer/PI and matched scientific calibration, observation/member seeds and sampling laws. Use seed47/reference47 to align with R10's existing 10% trajectory. The original SOURCE checkpoint hash is `2d1da713538f6e9613560f3a7eb4a9df2a95d1ad1f56dd11a1a8a4f9ef65050c`; resolve its existing source-manifest path rather than inventing a new source copy. Cached R10 comparisons are historical matched-protocol references, not a new randomized concurrent control. Qualifying a mathematically exact executor does not make long floating-point trajectories bitwise identical.

Keep B64 in both optimizer and coherence caps, J2 independent members, selected4096/complement512, four Euler stages, 12 accepted actions/reporting epoch, full TRAIN sampling configuration and fresh family derivatives. One epoch records 768 objective-bearing visits, or 0.096 TRAIN8000 dataset-pass equivalents. These exposure measures are metadata, not schedule units. Do not shorten epochs or alter batch exposure to advertise acceleration.

**Epoch 100:** assess both using the specified panel; check field trends, multiplier activity, PH/Scale A/R/S, actual action diagnostics and costs. Continue to 300 by default. A modest 1.03/1.05 exceedance, absent CI significance, incomplete optional profiling or a failed cache optimization does not stop this comparison. Fix concrete recording/runtime defects locally. If nonfinite values or corrupted state occur, recover the affected attempt; preserve valid independent work.

**Epoch 300:** choose one continuation by field retention and useful PH improvement, with Scale/location/task costs visible. Prefer 5% if 3% does not earn a useful additional accuracy/coherence tradeoff. A reasonable research aspiration is to retain approximately 10% SOURCE-relative PH improvement while materially reducing the R10 field cost; this is a ranking aid, not a hard 10% PH gate. A smaller PH gain may be worthwhile for markedly better fields. Do not require superiority to both StaticBase300 and StaticBase500 on every observable. If both narrowly miss their intended limit but show recovery and sustained PH benefit, select the better recovery question rather than discarding both.

**Epoch 500:** make the planned continuation review for the selected recipe. Continue the unchanged state to 1000 when stricter field/PH tradeoffs or late held-out learning leave a useful unresolved question within budget. R10's recovered Spatial field limits demonstrate why moderate excursions deserve trajectory-based judgment. Persistent worsening in fields and meaningful held-out coherence, with no corrective trend or defensible unresolved question, justifies closing that route after this adequate horizon. State the concrete reason; an arbitrary round number or a single adverse score is insufficient.

**Epoch 1000:** stop learning, complete the assessment and nominate one preferred research candidate/checkpoint, or explicitly recommend no further run if the evidence supplies no useful question. Choose among already assessed ages 300/500/1000; disclose that VALIDATION is used for selection and name the actual checkpoint. An earlier selected checkpoint cannot be relabeled as a 1000-epoch result.

**Last and preferred assessed checkpoints:** report the terminal last checkpoint and the preferred checkpoint among the declared assessed ages side by side on the same VALIDATION100/J4/T256 panel. Reuse each existing bank and its complete metrics. Apply the existing field-retention and useful-PH priorities with the other scientific costs visible; do not invent a scalar ConFIG objective or select from noisy minibatch minima. The current external-assessment configuration does not create an automatic `best.pt`, so call this the preferred or best *assessed* checkpoint, not the best epoch of the entire trajectory. Training resumes from the exact latest state independently of which earlier checkpoint is preferred for research. Review full family and constraint curves, including longer windows and local fluctuations, before interpreting a single endpoint reversal as a reason to close learning.

The executor may make one bounded, evidence-backed scientific refinement if an actual defect in finite-step constraint execution is demonstrated—for example, a saved-state TRAIN comparison shows a smaller parameter action avoids measured overshoot. Keep it a named new phase with unchanged-source evidence, disclose lost like-for-like interpretation and charge all attempts. Do not silently alter gains, release horizon, weights or LR, add a grid, or consume both long continuations. Reallocate reserve within the total cap; obtain direction only if the proposed change cannot fit scope/budget. Mere preference for smoother curves is not evidence for this exception.

## 6. Evaluation that answers the question

Use the established matched approximately 10% panels: VALIDATION100 (the existing IDs8000–8099 manifest) for selection, and TRAIN800 only for the stated startup/mechanism/transfer questions. Verify actual manifests; do not recreate an approximately matching population. Keep native physical-mask/member-MSE reporting and the frozen selected SSS observer with explicit support labels. Preserve J4/T256 assessment member and reconstruction definitions. The campaign uses development data from one correlated trajectory; block intervals address within-panel correlation, not independent training-seed uncertainty.

| Assessment | New prediction requirement | Purpose |
| --- | --- | --- |
| SOURCE, R9 StaticBase300/500, R10 Base300/500/1000 | Reuse compatible existing immutable banks/transforms | Historical field/PH/task/cost references |
| Both new recipes at 100 and 300 | Four VALIDATION100 banks | Learning review and one-candidate selection |
| Selected recipe at 500 and 1000 | Two VALIDATION100 banks | Continuation and final nomination |
| Both recipes at 50 and 100 | TRAIN800 field-only startup banks; SOURCE baseline reused | Risk drift/allowance trajectory on a fixed panel, without PH scoring |
| Selected endpoint at 1000, or its terminal age if closed earlier | One TRAIN800 complete bank | Separate fitting from held-out Scale/PH transfer |

Generate each required bank once, then reuse it for fields, coherence, tasks and figures. Do not add inference for every curve refresh or recovery checkpoint. The preparation mechanism clones are separate, explicitly charged diagnostics. No native/sampled-query or member-count substitution is allowed to fit the evaluation budget. If startup banks can be reused from an already generated exact-identity bank, reuse them; “same checkpoint” alone is not sufficient.

Report every field's native member-MSE ratio, absolute MSE/RMSE in decoded dataset-field units and change from matched SOURCE; also ensemble-mean error and spread to expose the member-MSE tradeoff. Label unknown physical units explicitly. Preserve complete State/Scale/PH fair scores, attraction and separation, raw joint Scale plus its fixed blocks, normalized positional observer, and the existing unoptimized event/regional task metrics. Use raw differences when a SOURCE denominator is near zero. Do not call attraction alone a proper distributional score or equate increased separation with calibrated uncertainty. Complete fair Scale remains visible even if a PH-focused candidate is nominated.

Final comparisons include the selected candidate versus SOURCE, matched-age R10 10% Base, StaticBase300 and StaticBase500, and the 3% versus 5% comparison at 300. Do not launch a frontier/output-blend sweep. Keep paired and existing temporal-block intervals; point limits remain point limits, with uncertainty shown alongside. A formal tighter-retention claim requires all field point ratios ≤1.05 or ≤1.03 for the claimed recipe. No new upper-confidence-bound gate, mandatory all-metric improvement or post-hoc tolerance redefinition is introduced.

The future report should show: complete train/constraint/LR/multiplier histories; startup field curves and cumulative drift; matched held-out field–PH tradeoffs across assessed ages; Scale A/R/S and mean/spread decomposition; unoptimized event/location evidence; and whole-epoch cost/memory. For a few fixed representative conditions selected from SOURCE or predefined error strata, show SOURCE/candidate/reference/error and physically aligned multi-field structure. Every reconstruction/error panel displays fieldwise RMSE or stated relative L2 on its declared mask/units. Use physical error and signed scientific differences, not visually favorable color ranges or cherry-picked examples.

## 7. Inclusive resources and scheduling

Historical complete epochs are approximately 82 seconds. Plan at 95 seconds before claiming any new gain:

| Work | Forecast / allocation |
| --- | ---: |
| Two 300-epoch comparisons plus one further 700 epochs | 1300 × 95 s = 34.306 occupied GPU-hours |
| Shared preparation: numerical/action/recovery checks, mechanism clones, exact-executor timing, failures | Up to 6 GPU-hours |
| Required assessment generation and GPU scoring | 2 GPU-hours forecast |
| Recovery, measured timing/evaluation uncertainty, one justified local refinement | 5.694 GPU-hours reserve |
| Inclusive proposed maximum | **48 occupied GPU-hours** |

These are allocations, not independent failure gates. Reforecast from complete epoch and assessment records before committing the selected extension. At 110 seconds/epoch, learning alone costs 39.722 GPU-hours and only 0.278 hours remains after the full preparation and assessment allocations; reduce optional engineering first and explicitly revise the achievable endpoint if needed. Never silently shrink coverage, change scientific observables, exceed the cap or promise 1000 regardless of measured cost. Unused preparation allocation can support useful learning. The 1300-epoch roster is the default design, not a second administrative counter that forbids a bounded diagnostic within the unchanged total scope.

GPU0 was the original primary runtime device; the 29 November amendment allowed the two initial recipes to complete independently on GPU0/GPU1 through epoch 300. Those completed launches and costs remain historical evidence. The 30 November restriction supersedes all earlier device permissions: preserve the active `Progressive100_MemberMSE03_BaseShape` continuation and its exact recovery state on GPU1, and route all future training, continuation, evaluation, diagnostics and recovery through the GPU1-only runtime policy in [execution commands](EXECUTION_COMMANDS.md#gpu1-only-runtime-policy). If GPU1 is unavailable, preserve state and report immediately; do not select another GPU or start reservation retries. The shared inclusive 48 occupied GPU-hour ledger retains prior GPU0/GPU1 occupation and all failed attempts. The qualified scientific capsule, scientific configurations, protocols, SOURCE/C8 and TEST lock remain unchanged. Keep the device restriction in runtime configuration, outside frozen scientific protocols or UUID allowlists. Check the selected device's compatibility and ownership before launch, record actual hardware/environment, and do not compete with unrelated jobs. This runtime restriction does not require scientific re-freezing or repeated numerical qualification.

Budget the full CPU scoring tail as well as GPU generation. Start with two assessment workers and bounded library threads, reusing the existing scorer; adjust only from measured memory/runtime. Target added assessment wall time ≤20% of planned learning wall time—about 6.9 hours at the conservative forecast—by removing redundant outputs and overlapping independent cached CPU scoring with GPU learning. This is a planning target, not permission to skip required 10% assessments or a model adoption gate. If essential scoring exceeds it, update the forecast before extension and report CPU/GPU costs separately. GPU-enclosed CPU time must not be added again to occupied GPU-hours. Preserve failed attempts and unavailable cost quantities honestly.

## 8. Monitoring, recovery and artifacts

Follow the [mandatory run-monitoring policy in AGENTS.md](../../../../../AGENTS.md#mandatory-run-monitoring-policy). The execution coordinator delegates ongoing monitoring to **Round11_Luna_RunMonitor**, model `gpt-6-luna`, reasoning `low`. Give it literal run identities, terminal signals, the expected epoch rate and receipt paths. At a 95-second forecast, schedule meaningful notifications near epochs100 (~2.64 hours after launch) and300 (~7.92 hours); for the selected continuation schedule500 (~5.28 hours after its age300 restart) and1000 (~18.47 hours after that restart), adjusted for known assessments and latest scheduled observations. If a review changes the horizon, update the next schedule. Use completion/failure push notifications; no short polling loop, per-epoch probes or repeated primary status reads. Luna unavailability must be reported, not replaced by primary polling.

The active continuation's process-exit event activates the Sol coordinator with `collaboration.followup_task`, in addition to notifying the primary agent. The handoff must explicitly retain the GPU1-only restriction for all subsequent GPU actions; GPU1 unavailability means preserve state and report, with no alternate device. Use the current absolute milestone schedule in the operation-owned handoff, not historical initial-run offsets. The coordinator owns prompt evidence-led continuation or closure, never an automatic scientific extension.

Automatic scientific recording remains independent of conversational monitoring. Save first curves as soon as history exists, then **every 10 completed epochs**, plus validation reviews, pauses and completion. Keep `runtime.plot_every_steps:10` with its epoch interpretation, complete histories and curves in the case-owned `logs/`. Use explicit ordered typed recording definitions and loss accumulation order. No scalar aggregate plot may be presented as ConFIG's optimization objective.

Follow [Experiment Artifacts](../../../../../docs/Experiment_Artifacts.md). Raw resumable payloads belong under the existing DATA2 project root in `coherence_adaptive_repair/round_11`, exposed by the verified stable case alias `cases/turbulent_combustion/runs/coherence_adaptive_repair/round_11/`. Verify the actual parent layout/capacity before creation; do not silently fall back to home storage. Use one campaign index with configs, operations, sources, named attempts, artifacts, assessment, reports, cache and `_bk`. Preserve source/config/observer/split/member identities, complete lease/job timers and failed receipts. Do not move active or historical artifacts.

Publish the selected ordinary-file English report under `UpdatePlans/_Reports/Coherence_Adaptive_Repair/Round_11/`, with relative PNG previews, separately linked PDF masters, compact evidence and a concise command index. Keep render scratch/raw versions DATA2-owned. Final report checks include rendered pages/figures, portable links, relocated or clean-export validity and `tools/docs/check_workspace_layout.py`. These are publication checks, not prerequisites for returning already available scientific scores. The planning bundle itself remains plain Markdown without a plan PDF.

## 9. Required endpoint and formal-run proposal

Deliver adopted/rejected executor changes with measured action, speed and memory evidence; a concise code-to-mathematics change ledger; affected test/recovery results; both complete 300-epoch histories and the selected continuation; all required panel results; inclusive cost; and one explicit preferred research candidate/checkpoint. Distinguish newly run checks from historical qualifications reused unchanged. Commit/push completed execution code and publication when execution is authorized, preserve unrelated work and verify remote HEAD under repository conventions. This planning task does not perform those execution actions.

Create `FORMAL_RUN_PROPOSAL.md` in the final R11 bundle. Name the selected recipe/checkpoint/hash, field cap, observations/members, optimizer/PI/RNG state and remaining scientific question. A 1000→2000 continuation at 95 seconds/epoch needs about 26.39 additional training GPU-hours before evaluation, recovery and CPU tail; replace this estimate with measured R11 cost. Preserve the selected final bound, completed release and epoch-valued LR unless the proposal explicitly changes the scientific question. State the exact starting age if an earlier checkpoint is preferred and forecast the corresponding additional horizon. Propose useful midpoint/final assessments and keep TEST locked unless separately authorized.

Nomination requires a concrete value proposition: tighter fields with useful retained PH, better unoptimized relations at an acceptable field cost, or a credible unresolved recovery/generalization question supported by late held-out evidence. It does not require universal SSS superiority or significance on every contrast. If no such case remains after adequate learning, present the best measured checkpoint and recommend against another long run with the concrete tradeoff. Do not fill the requested single-candidate slot with an unsupported success claim. Obtain the user's decision before any training beyond 1000.
