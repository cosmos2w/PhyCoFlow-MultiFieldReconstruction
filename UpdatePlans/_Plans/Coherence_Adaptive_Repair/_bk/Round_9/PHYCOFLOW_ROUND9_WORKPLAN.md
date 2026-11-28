# PhyCoFlow — Round 9: sustained coherence refinement with protected early fidelity

## 0. Executive intent and evidence boundary

**Research objective.** Improve the coherence of pretrained multi-field reconstruction models through the existing LPC–SSS, model-native-loss-free, fresh parameter-space ConFIG plus Lagrangian endpoint-fidelity framework. Preserve the accelerated executor. Determine whether early fidelity deterioration can be reduced and useful Shape improvement can persist over adequate, matched training horizons.

**Reviewed source.** `cosmos2w/PhyCoFlow-MultiFieldReconstruction`, branch `Coherence_Adaptive_Repair`, commit `80752bfeed93c8c5236702a645f28a6c8e6e9412` (Round 8). Verify actual local/remote HEAD and preserve legitimate later changes. This plan is a proposed new experiment; it does not rewrite the Round 8 decisions.

**Inputs.** The attached Round 8 `WORKPLAN.md` and `report.md`; repository source at the pinned revision; the saved Round 8 configurations, SOURCE reference, histories, checkpoints and prediction banks. The planning review inspected source and reports, not the machine-local GPU execution or uncommitted DATA2 artifacts. Resolve exact local artifact identities before work.

**The important change in emphasis.** Round 8 was not a null result. It delivered member-MSE fidelity, real J1/JN execution, a separated structural/fidelity support path, a low-cost positional Shape observer, approximately 39% executor acceleration, and approximately 10% PH-score improvement within all five field allowances. It did not establish broad distributional improvement or the superiority of the positional package. Round 9 must distinguish these outcomes instead of using one binary phrase to summarize the project.

**Do not reopen:** native RF/diffusion/regression losses, SOURCE-parameter penalties, teachers, output blending, a new backbone, a gradient-combiner tournament, new SSS definitions, adaptive projection searching, or data/validation curation to obtain a favorable answer.

**Authorized planning envelope.** Use physical GPUs 0 and 1 for independent paired experiments, not DDP by default. Proposed ceiling: **72 summed occupied GPU-hours**, including preparation, failures, timing, calibration and assessment; **2,630 new reporting-epoch exposures** maximum. Main trajectories have a planned cumulative age of **500 epochs**, with matched reviews rather than automatic closure at 100. No 5,000-epoch or unbounded run is authorized. Earlier stored training is not charged again. The budget is a ceiling, not a target.

## 1. What Round 8 actually completed

Read the report's engineering and scientific results separately.

| Item | Evidence already available | Round 9 disposition |
|---|---|---|
| Expected member-MSE risk | Same-law SOURCE-relative 10% limits; genuine J1; signed mean risk retained separately | Keep this primary risk and its split-specific evaluation semantics |
| JN propagation | Real J3/B32 recovery; position-enabled J3 has only a small actual-action test | Reuse qualified paths; do not advertise untested J3/B64 or general geometry |
| Structural/fidelity support separation | Fixed Q4096 SSS plus fresh complementary field points; matching observations/member seeds; generic risk arithmetic | Already implemented, not a missing feature to rebuild |
| Positional Shape | Existing filtrations reused; frozen TRAIN windows/thresholds; no additional PH calls | Keep optional; expose component histories; test the declared package, not a newly invented metric |
| Factored executor | Same-state separate/factored comparison: 137.210 to 83.499 s/epoch, 39.15%; allocation 17.834 to 36.995 GiB | Retain; qualify only affected seams and measure current hardware |
| Learned fields | All five member-MSE point bounds passed for both epoch-100 children | Positive fidelity result, not “no model works” |
| Learned PH Shape | Fair PH scores improve 10.64%/10.19%; direct PH discrepancy also improves | Positive morphological-refinement result |
| Location and Scale | No clear matched positional benefit; fair Scale worsens about 5.4% despite lower direct discrepancy | Open trade-offs requiring longer histories and mechanism diagnosis |
| Event readout | Spatial minus Base improves the event score; SOURCE-relative benefit is unresolved | Retain as scoped package evidence, not a replacement certificate |

At epoch 100, direct PH discrepancy changes from 3.6315 to approximately 3.4018/3.3987, and fair PH from 2.7571 to 2.4639/2.4763. Complete Scale attraction changes from 2.6972 to approximately 2.6494/2.6500, but positive separation drops from 0.49482 to approximately 0.32813/0.32714. These are raw, observer-specific values, not mutually comparable units.

The report says every sampled family has a favorable first-order actual-displacement product on at least 1,199/1,200 actions. Do **not** begin by declaring AdamW, ConFIG, broken gradients or widespread direction reversal to be the cause of the learning curves. Those hypotheses require additional finite-action evidence.

The report also says separate PH and location histories were not recorded. Do not retrospectively fabricate them. They can be reconstructed only at retained checkpoints through explicit reevaluation, with cost recorded.

## 2. Keep the scientific question stable

### 2.1 Endpoint, data and score contracts

A model endpoint supplies fields, masks, physical masses, observations and either a genuine deterministic prediction or independent conditional members. Targets remain scoring inputs, not conditioning inputs.

For conditional draws, retain the existing fair score for each fixed represented distance:

\[
S_k=A_k-R_k,
\quad A_k=\frac1J\sum_j d_k(X_j,Z),
\quad R_k=\frac1{J(J-1)}\sum_{j<l}d_k(X_j,X_l).
\]

Keep both members differentiable and preserve the coefficient one. J1 uses paired distance without a fabricated second output. Do not replace the fair score by attraction-only training, alter the estimator denominator, or introduce almost-fair scoring during this campaign.

Keep the exact State representation, complete expanded prefit Scale definition, PH definition, projection/raster settings, sampled field/pair law and frozen internal coefficients. “Complete Scale” continues to mean exhaustive declared queries on the frozen selected support, not native full-resolution spatial spectra.

Preserve both Round 8 Shape packages:

- **BaseShape:** existing PH observer.
- **SpatialShape:** the exact existing half-sum of PH and TRAIN-unit-normalized location.

The latter changes the PH coefficient as well as adding location. All contrasts concern this package unless a separate future ablation isolates those changes. Do not tune its relative coefficient on VALIDATION.

### 2.2 Fidelity contract

For condition c and field f:

\[
M_{cf}(\theta)=\frac1J\sum_j\frac{\sum_iw_i(X_{cjif}-Z_{cif})^2}{W}.
\]

Pool conditions under the declared law. The final, unchanged requirement is

\[
M_{f,D}(\theta)\le(1+\epsilon_f)M_{f,D}(\theta_0)+\delta_f,
\qquad\epsilon_f=0.10,\quad\delta_f=0
\]

unless the inherited case already declares a justified physical absolute tolerance. TRAIN controls use TRAIN SOURCE references only. Evaluation uses its own matched same-law SOURCE on each evaluation split. Numerical denominator floors are not scientific allowances.

Retain mean-output risk, signed corrected mean risk, member variance and sensor error as separate diagnostics, not new primary gates. J changes Monte Carlo precision, not expected member risk. An uncertainty-calibration claim does not follow from any of these finite-member comparisons.

**No standalone data loss** means no model-native objective or independently weighted MSE objective. The Lagrangian must still contain field-MSE gradients when its multipliers are active.

### 2.3 What an early rise means

A +10% inequality does not require nonincreasing MSE from SOURCE. Current multipliers start at zero; the reference constraint has slack. The existing PI proportional term can nevertheless activate *before* the population limit is reached. The first epoch already had active feedback on 75% of actions in a qualification. Thus “the controller stays off until 10%” is not an accurate description.

Separate three possibilities:

1. sampled batch/member variability, with little change on a fixed matched panel;
2. intentional consumption of available fidelity slack;
3. excessive transient drift/overshoot or a distributional trade-off that is not justified by useful coherence improvement.

Only the third, or an unnecessarily large second, motivates a startup modification. Perfectly flat training loss is not a general success requirement.

## 3. Bounded mechanism audit before new long training

Use existing artifacts first. Preparation should normally use **at most 4 GPU-hours**, with a hard ceiling of **6 GPU-hours** within the round budget. Avoid a second framework of qualification gates. Spend the remaining budget on substantive trajectories.

### 3.1 Recover the exact risk plotted in the supplied curves

Trace `data_loss`, `endpoint_data_loss`, field-risk logs and the plotted “sampled TRAIN paired-endpoint data diagnostic” to their producers. Document whether the display pools model-normalized field risks, which member and spatial estimator it uses, and which observations are changing.

For SOURCE and retained epochs 25, 50, 75 and 100 where available:

- use a fixed TRAIN diagnostic panel and matched observations/member randomness;
- report per-field member-MSE/SOURCE ratios and absolute margins;
- distinguish the actual training observation law from a fixed T256 panel;
- recompute SOURCE under the same law or reuse an identity-compatible bank;
- do not compare a changing online batch trace with a different fixed SOURCE protocol as though it were a ratio.

A bounded diagnostic TRAIN subset (e.g. 64 conditions selected before candidate readout) can be used for frequent monitoring. The existing TRAIN800 remains the source-calibration/qualification reference. VALIDATION100 remains development evidence; TEST is not opened.

Compute, by epoch, both normalized drift from SOURCE and excess over the final allowance. An unweighted mean over differently scaled physical fields is not a primary fidelity measure.

### 3.2 Align startup, controller and optimizer diagnostics

From existing journals recover the first 100 epochs of:

- model learning rate and its warmup;
- raw and smoothed per-field violations, multipliers and field-row activity;
- coherent direction norm, weighted field-row norm and their relative influence;
- clipping coefficient and actual displacement products already recorded;
- the point at which each field's excess and controller pressure materially change.

Reconstruct the saved PI recursion exactly. In the inspected source:

\[
\lambda_{t+1}=[\lambda_t+k_I\Delta e_t+k_P(z_{t+1}-z_t)]_+,
\quad z_{t+1}=\nu z_t+(1-\nu)e_t.
\]

The plotted family sum is a reporting quantity, not a scalar objective optimized by ConFIG. Positive gradient alignment is a local statement about one sampled objective, not proof that an independently drawn next batch or held-out score must decrease.

At SOURCE and no more than two retained early checkpoints, perform a small, independently reset TRAIN actual-Adam replay. Compare first-order predictions to finite before/after risk and SSS under the same draws and independent diagnostic draws. Restore parameters, optimizer, PI, data and random state for each shadow. If needed, one half-learning-rate shadow distinguishes curvature/overshoot from stochastic transfer; this does not authorize a learning-rate sweep or a new trained arm.

### 3.3 Check the mean/spread mechanism, without declaring collapse

For J members, expose the exact identity

\[
M_\mathrm{member}=M_\mathrm{mean,J}+\frac{J-1}{J}V_\mathrm{unbiased}.
\]

Round 8 has lower field variance and lower State/Scale separation, while several mean errors rise. Member-MSE protection can in principle favor reduced variance, but the observed reduction alone does not establish a badly calibrated or collapsed generator.

On a few fixed TRAIN endpoint tensors, use the already-computed endpoint gradients to probe:

- a shared shift of all members (mean direction);
- a centered spread scaling `X_j(a)=mean(X)+a*(X_j-mean(X))`.

Separate the derivatives of attraction, separation, field risk and the composed direction. Check actual finite changes for one small perturbation. This is an offline mechanism diagnostic, not a SOURCE-spread preservation loss. Do not impose an arbitrary spread floor, duplicate members, or change the fair-score coefficient.

For J4 cached endpoints, the six J2 pair scores average to the J4 fair score under the fixed distance. Verify this identity and report the pair-to-pair variability only if useful; the six pairs are not six independent experiments, and their average ConFIG direction need not equal J4 ConFIG.

### 3.4 Startup intervention decision

Before new validation access, write a short decision choosing **one** startup treatment. The default proposed treatment is the progressive fidelity budget in Section 5, because it tests whether less initial slack gives a better trajectory. It remains a hypothesis.

If the diagnostic shows the apparent rise is only a changing-panel artifact, do not invent a controller problem: complete the long unchanged comparison and correct reporting. If the existing recursion/reference is arithmetically wrong, fix that error consistently first and do not attribute the correction to the schedule. If a source/field-law mismatch is found, apply the corrected protocol to all new comparison arms and rebaseline; do not preserve a known-invalid control to manufacture an advantage.

No broad gamma search, new PI implementation, new optimizer or automatic replacement of member MSE by signed risk is authorized.

## 4. Spatial support: verify and improve the implementation already present

### 4.1 The answer to the owner's question

The current `training/fidelity_quadrature.py` already separates:

- fixed SSS support S;
- a fresh without-replacement complementary support C_t;
- the original observation tensors;
- the per-member random-field realization;
- member-MSE versus signed-risk semantics.

It keeps Q4096 and all structural operators unchanged, resamples the complement using an independent seed/cursor, and estimates field risk by

\[
\widehat M_f=\frac1{WJ}\sum_j\left[
\sum_{i\in S}w_i\ell_{jif}
+\frac{N-|S|}{m}\sum_{i\in C_t}w_i\ell_{jif}\right].
\]

Do not implement this a second time. The remaining questions are whether the endpoint provider is sufficiently query-consistent, whether the risk quadrature is noisy enough to distort feedback, and whether already-computed outputs/context can be reused more cheaply.

### 4.2 Qualify “same generated field” instead of assuming it from the seed

Matching a seed and observations is necessary but not sufficient for an arbitrary query-dependent model. At SOURCE and one mature child, compare identical coordinates evaluated:

1. in S alone;
2. in S union C;
3. as the selected portion of the native endpoint when feasible.

Keep observations, masks/padding, solver, normalization and actual prior/RFF realization aligned. For small batches compare both values and a physically weighted VJP. Distinguish finite precision from material query-set dependence. Use existing banks first, but separately queried outputs must not be represented as a slice of another endpoint without checking.

The stratified estimator is design-unbiased for a fixed pointwise endpoint. If changing query sets changes the endpoint function, state the affected law explicitly; do not claim native-risk unbiasedness from the Horvitz–Thompson weights alone.

### 4.3 One bounded quadrature diagnostic

On fixed cached native fields, compare selected-plus-complement estimates for a few fresh complementary draws, with m=512 and one larger comparison m=1024. Verify expectations/variability with physical masses and native total mass. Do not renormalize selected mass.

Only if this demonstrates a consequential feedback-noise problem may a common risk-sampling correction be proposed before the main matrix. It must be applied consistently to both arms of a treatment comparison and its extra cost measured. Increasing m is not a default training change and does not itself solve generalization.

An optional tiny `fresh_uniform_risk` reference estimator may be implemented in the existing module for diagnostic comparison. This does not require randomizing Scale/Shape geometry. No support-library, native spectral-basis or new raster redesign is part of Round 9.

### 4.4 Safe, potentially useful execution repairs

The inspected `_coherence_objective` gathers structured-grid outputs before placing them in the shared endpoint context. The generic complement path can then invoke another full structured rollout. For a model already producing the native grid, prefer retaining and reusing that native endpoint for exact field risk, gathering SSS only afterward. Qualify against the existing route; do not count a different endpoint law as an exact optimization.

For the current query model, profile observation/context preparation across selected and complementary calls. Reuse immutable observations and valid context only if value/gradient/action equivalence is established. A union-query call is optional only after the query-consistency test and factored-VJP test pass. Never cache live parameter-dependent features across optimizer updates.

Retain the current S+C512 path as the default for the main learning study unless a narrowly qualified improvement is available. Do not discard the existing 39% executor saving to obtain a slightly cleaner support API.

## 5. Proposed minimal startup change: progressively release the fidelity allowance

### 5.1 Why this is a relevant test

SOURCE is feasible. The present final budget allows 10% drift, and zero initial multipliers plus noisy feedback need not preserve the initial error level. A transient tighter budget tests whether protecting the early representation prevents an avoidable excursion before the final permissible trade-off is explored.

This is **not** a new coherence loss, a native-data penalty, or a universal optimal-control claim. It changes the early feasible envelope, with the same final member-MSE constraint. It may slow Shape improvement or worsen the trade-off; that is why there is a matched control.

### 5.2 Concrete, single proposed schedule

Let e be cumulative reporting age from SOURCE, H the existing model-LR warmup horizon read from the resolved config (expected 50 epochs; verify), and

\[
s(u)=3u^2-2u^3,\quad u=\min(1,\max(0,e/H)),
\qquad \epsilon_f^{\mathrm{control}}(e)=\epsilon_f^{\mathrm{final}}s(u).
\]

The control bound is

\[
b_f(e)=[1+\epsilon_f^{\mathrm{control}}(e)]M_{0f}^{\mathrm{TRAIN}}+\delta_f.
\]

Start with no relative slack and release the original 10% smoothly over the existing warmup. Keep LR warmup, AdamW, C0, family coefficients, clipping, PI gains, query/member streams and final validation allowance identical. No additional warmup-duration search. Always log both the temporary control violation and the unchanged final-budget violation.

This schedule will not guarantee monotone MSE or eliminate the first stochastic excursion. It seeks a smaller early integrated fidelity drift and a better longer-run trade-off, not a visually flat trace.

### 5.3 Avoid an artificial PI kick from a moving bound

Use a normalized *measured risk drift*

\[
q_{t,f}=(\widehat M_{t,f}-M_{0f})/s_f,
\quad r_{t,f}=[\epsilon_f^{\mathrm{control}}(e_t)M_{0f}+\delta_f]/s_f,
\quad v_{t,f}=q_{t,f}-r_{t,f}.
\]

For the opt-in scheduled path, smooth q rather than the moving setpoint error:

\[
z_{t+1}=\nu z_t+(1-\nu)q_t,
\qquad
\lambda_{t+1}=[\lambda_t+k_I\Delta v_t+k_P(z_{t+1}-z_t)]_+.
\]

Use the current multiplier in the primal action, and commit smoothing/multiplier state only after the successful action. Initialize the filtered SOURCE drift at zero, not using held-out observations. Preserve all signed errors; project only the complete multiplier update.

For a constant bound this form is algebraically the existing PI recursion after the constant shift `z_q=z_error+r`. Demonstrate this on deterministic fixtures and a real affected recovery test. Keep the old path unchanged by default. New scheduled runs begin from SOURCE; do not silently reinterpret an old checkpoint's PI state or restart its epoch clock.

The model parameter direction remains

\[
d=\operatorname{ConFIG}(\nabla S_\mathrm{State},\nabla S_\mathrm{Scale},\nabla S_\mathrm{Shape})/C_0
+\sum_f\lambda_f\nabla v_f.
\]

The bound's derivative with respect to model parameters is zero, so this change requires no additional parameter-gradient row or rollout.

### 5.4 Reference discrepancy and source initialization

Do not multiply or inflate R0 to make the schedule feasible. Verify the frozen reference against an independent matched TRAIN replay. Finite calibration uncertainty is recorded, not denied. A demonstrated reference-law mismatch is a correctness repair before the comparison, not a reason for an arbitrary multiplier warm-start or further tuning.

Preserve zero initial multipliers for the primary schedule experiment. Do not simultaneously introduce NNLS multiplier initialization, augmented-Lagrangian terms, variance floors or an alternative learning rate. If the proposed schedule has no useful behavior, that is an interpretable negative result.

## 6. Minimal code work and qualification

Use existing files and extension points; avoid new provider/scheduler/provenance frameworks.

| Work | Existing seam | Required evidence |
|---|---|---|
| Scheduled control bound and typed PI state | `training/fidelity_budget.py`, `config/validate.py` | Old static path unchanged; static-equivalence test; no setpoint-only proportional kick; exact epoch clock and recovery |
| Support law/reuse | `training/fidelity_quadrature.py`, `_coherence_objective` and endpoint context | Existing S+C formula retained; true J1/JN; no new geometry; query-law limitations explicit |
| Native-output reuse where already available | Existing endpoint provider and factored boundary | No duplicate native rollout; correct selected/native gradients and masks; measured memory/cost |
| Low-cost component records | `coherence/shape_compute.py`, `positional_shape.py`, `query_runtime.py`, monitoring/history helpers | PH and location A/R/S and unary/mutual decomposition reuse existing features; no extra PH calls |
| Fixed monitoring probes | Existing frozen observer and assessment tools | All models compared with identical conditions, members and observers; no training-state mutation |
| Long matched lineage handling | Existing run store, fork/recovery/checkpoint tooling | Source/parent identity, prior epoch age, optimizer/PI/RNG restoration and append semantics preserved |

Record scalar component values already obtained in forward calculation with detached accumulation. Do not add separate full parameter backward passes per component to ordinary updates. Use a few bounded gradient probes only for mechanism diagnosis.

For position, retain the fixed half-sum. Its PH and position gradient norms need not equal their numerical weights: one Round 8 J3 diagnostic had weighted position norm about three times the PH norm. That is a motivation to report components, not authorization to change the coefficient or declare it causal.

Qualification remains focused: numerical risk/score identities, static-PI equivalence, affected J1/J2 paths, saved-config fresh-process recovery, and one mature active-feedback executor comparison. Do not rerun every historical suite or block learning on an unrelated byte-level difference. Retain source-bound numerical tolerances and distinguish function/gradient agreement from bitwise trajectory identity.

## 7. Main learning matrix: matched long trajectories, not another 100-epoch veto

### 7.1 Primary 2 x 2 comparison

| ID | Shape package | Fidelity budget | Planned final age |
|---|---|---|---:|
| C-B | BaseShape | Existing fixed 10% | 500 epochs |
| C-P | SpatialShape | Existing fixed 10% | 500 epochs |
| S-B | BaseShape | Progressive budget, final 10% | 500 epochs |
| S-P | SpatialShape | Progressive budget, final 10% | 500 epochs |

This separates two questions: the long-horizon Shape-package effect and the startup-control effect. No descriptor weights, model capabilities, training exposure or final fidelity definitions differ within the intended contrasts.

**Economical reuse:** C-B and C-P should start from immutable copies of the already completed Round 8 epoch-100 model/Adam/PI/RNG states, preserving their original scientific configuration and absolute training age. Store continuation in new Round 9 paths. Link the first 100 epochs as historical prefix; never rewrite Round 8. Their extra exposure is 400 epochs each. S-B and S-P start from the same original SOURCE and receive 500 epochs each.

This gives **1,800 new main-study epochs**. Reuse is valid only after the control path is shown scientifically unchanged; observational logging additions must not alter RNG/data streams or gradients. Do not recreate missing early PH/location curves by interpolation.

If a necessary correctness change makes reuse scientifically incompatible, restart the two controls from SOURCE under the corrected common protocol and identify the change. This adds at most 200 new epochs. The fallback requires the budget forecast, not another approval loop or a claim of a matched old/new prefix.

For each completed contrast report equal cumulative age (100/200/300/400/500), consumed conditions and inclusive GPU cost. Do not compare a candidate500 with control100 as a treatment effect.

### 7.2 Learning and review horizon

- Epoch 100 is an observation point, not a scientific admission gate.
- Healthy main arms are planned through 500, with joint reviews at 200 and 300.
- A fair-Scale plateau/regression by itself, an uncertainty interval crossing a point limit, or failure to beat SOURCE at one early checkpoint does not cancel the planned matched comparison.
- The useful long-run question is predeclared: whether continued multiplier adaptation and coherence refinement preserve/improve Shape and field margins after the initial transient, and whether the startup treatment changes that trajectory.
- Numerical corruption, nonfinite values, incorrect gradient/member/measure semantics, or a sustained large field deterioration justifies a pause for diagnosis. A practical emergency review may use >25% matched pooled field-risk increase at two scheduled checks plus worsening trend; this is not a new acceptance threshold, and an isolated noisy batch is insufficient.
- Do not continue an evidently invalid or grossly damaging arm merely to consume budget. Conversely, do not require a new “promising narrative” at each checkpoint to continue the already authorized horizon.

### 7.3 Independent seed confirmation

After the 300-epoch matched review, select one startup-versus-static contrast with the Shape package held fixed, using a short predeclared rule: prefer the pair with the strongest evidence of reduced early fidelity drift and retained useful PH/relational benefit; document an unresolved trade-off rather than choosing only a favorable scalar.

Run both recipes from SOURCE with a second independent training seed to **300 epochs each**. Share the frozen scientific observer and same-law reference within the pair; change training randomness, not the scientific target. This costs **600 new epochs** and confirms the startup contrast. The longer first-seed 500 results are not presented as replicated to 500.

If the main diagnostic did not authorize a startup treatment, use the budget for matched long Base/Spatial learning and one independently seeded Base/Spatial pair instead. Do not invent a substitute optimizer to fill the matrix.

### 7.4 Scope of the GPU 0 + 1 use

Prefer one independent learning worker per physical GPU. For example, pair C-B with S-B, then C-P with S-P, reversing device assignments when useful. Keep batch/member count and learning rule unchanged; DDP would change the batching/optimization contract and is not needed.

Verify capacity: the retained executor needs approximately 37 GiB allocated and about 42 GiB reserved in the measured workload. If a GPU cannot fit, use a qualified lower-memory chunk setting, disclose the execution difference and remeasure speed; do not reduce condition exposure, query support or J to make a misleading speed claim. Never terminate unrelated jobs.

Use the existing monitoring policy from AGENTS.md; report any unavailable monitor rather than inventing a running agent. Independent arms may overlap, but only one writer owns each run. Watch CPU/GUDHI thread and I/O contention; no busy polling.

## 8. Fair scientific evaluation and logging

### 8.1 Separate five outcomes

The report must use a compact, multi-axis result table rather than one blanket verdict:

1. engineering/execution readiness;
2. expected field-MSE preservation;
3. direct and fair PH Shape refinement, including mutual finite structure;
4. positional-observer and unoptimized relationship changes;
5. State/Scale conditional-distribution trade-offs.

A model can achieve **useful bounded-fidelity morphological refinement** while not being a general replacement for SOURCE. A good Shape result should remain a result even when fair Scale regresses. Do not erase the Scale regression or call a reduction in separation good or bad without the direct-score context.

### 8.2 Monitoring cadence and panels

- Every epoch: raw sampled per-field risk, relative margins, multipliers, PI state, LR, clipping and existing action diagnostics; sampled family and available component A/R/S; actual complete-epoch time/memory scope.
- Every 10 epochs: figures from existing records, without new inference. Use causal/trailing summaries for ongoing decisions. A centered display smoother must be labeled and must never drive online decisions.
- Every 25 epochs through age 100, then every 50 epochs: small fixed TRAIN probe, with independent query randomness and matched SOURCE. Keep its cost bounded and observe its separate scientific scope.
- Ages 100, 200, 300, 400, 500: one common VALIDATION100/J4 native bank and selected-support bank per endpoint as actually required by the provider; reuse for all metrics. Existing epoch-100 banks are reused when identical. Disclose separate-query versus sliced-native outputs.
- Reserve the unoptimized event/regional tasks for the declared terminal/300-seed assessments; they are supporting evidence, not controller tuning or a mandatory success gate. Their reused-development status remains explicit.

Retain native full-field risks on 40,300 nodes for admitted frames, not just Q4096. Keep TEST locked. Do not expand to every frame or repeatedly regenerate a bank for each score.

### 8.3 Metrics that answer the two owner's questions

**Fidelity startup:** per-field matched SOURCE ratios; maximum early drift; area under positive drift from SOURCE; area under violation of the final 10% budget; recovery/plateau time; mean-error versus spread decomposition. A reduction in all early movement without retained Shape improvement is not a successful refinement.

**Coherence:** State marginal/mixed direct and fair; Scale signed, joint, log-power, rho and third-order A/R/S; PH self/mutual, finite/essential A/R/S; position A/R/S separately. All candidates use both common Shape observers, not only their own training score.

**Shape priority:** show representative physical maps and the joint region/PH changes that actually improve. Use SOURCE-chosen frame IDs and fixed scales; avoid endpoint-selected attractive examples. Do not equate a correct global diagram with correct spatial placement. Position-package benefit and general PH improvement are different claims.

**Learning horizon:** summarize full raw traces and 50-epoch mature windows; compare equal-age endpoints. On sparse frozen-panel series, use the actual number of evaluations and no pseudo-replication. Online sampled windows are not held-out windows.

**Time-to-quality:** report inclusive time to an observed useful quality level and whether it remains at later scheduled checks. The reference target may be “all five point MSE ratios <=1.10 plus at least 5% PH fair improvement and nonworsening direct PH” as a declared practical benchmark, not a theorem or sole success gate. The statistical and scientific meaning of smaller gains remains reportable. Report morphology-qualified and broader-SSS-qualified times separately. If a target is not reached, report censoring.

### 8.4 Uncertainty and selection

Use paired comparisons on common conditions, masks, members and queries. Frame bootstrap intervals are descriptive on the reused correlated trajectory. Include one temporal-block sensitivity if it changes an important conclusion, without calling blocks independent simulations.

The five field point limits remain the acceptance rule. Do not silently demand that every upper confidence bound pass, nor suppress intervals that cross a limit. Conversely, a point pass is not population noninferiority certification.

Development VALIDATION has been repeatedly examined. Do not claim untouched confirmation. Seed replication tests optimization variability, not cross-physics generalization. Deterministic/JN recovery tests establish engineering scope only.

## 9. Retain acceleration and bound overhead

The factored endpoint VJP with shared static features and checkpointed reconstruction is the default. Keep all three parameter-space family rows fresh. Do not restore separate heavy reverse traversals for ordinary diagnostics or replace them with stale coefficient reuse.

Measure a small balanced current-objective separate/factored complete-epoch comparison on an idle device if the new path touches the executor. Reuse valid Round 8 evidence for untouched parts. Compare active-field-feedback states as well as fresh SOURCE when needed.

For the scheduled budget, no extra forward, PH calculation or family/field parameter row should be required. Scalar logs should reuse existing computed tensors. PH/location decomposition must reuse the same diagram/feature banks.

An optional exact native-output/context reuse optimization can be retained only after affected value/gradient/action and recovery tests. Do not turn a few-percent target into a hard research gate. Report when an execution optimization is rejected, and keep the fast known route.

Timing claims must distinguish:

- 39.15% retained Round 8 separate/factored saving;
- approximately 0.70% changed-Shape-package overhead in mature R8 epochs;
- new matched execution costs on GPUs 0/1;
- total time-to-quality, including calibration, diagnostics, failed attempts and evaluation.

No gain over Round 7/8 is assumed. Do not compare different epoch exposures, devices, checkpoints, descriptor laws or member counts as a pure speedup.

## 10. Budget and storage

### 10.1 Prospective resource envelope

| Component | New epoch allowance | GPU allowance / planning basis |
|---|---:|---|
| Focused diagnosis, recovery and timing | <=30 | Normally <=4 h; hard <=6 h |
| Two unchanged Round 8 continuations, 100 to500 | 800 | About18.4 h at83 s/epoch |
| Two fresh-SOURCE scheduled-budget arms to500 | 1,000 | About23.1 h at83 s/epoch |
| Independent seed static/scheduled pair to300 | 600 | About13.8 h at83 s/epoch |
| Incompatible-control restart reserve | <=200, only if needed | About4.6 h at83 s/epoch |
| Cached assessment and missing admitted banks | No science training | Initially <=4 h including GPU occupation |
| Failures, forecast variation and terminal reserve | Within total ceiling | Remaining allowance |

**Hard aggregate limits: 2,630 new epoch exposures and 72 summed occupied GPU-hours.** Default learning uses 2,400 new epochs when prior controls can be reused. The maximum includes the 200-epoch restart contingency and 30 checks. Budget forecasts use actual measured complete-epoch rates before launching long arms.

At83 s/epoch, default learning is about55.3 summed GPU-hours, not elapsed wall time. Two devices reduce makespan, not the charge. If measured rates are substantially worse, reduce optional seed scope or choose an equally shortened matched endpoint after forecasting; do not keep a long candidate and silently truncate its control. Never increase the cap automatically.

Preparation/qualification failures count. Enclosed CPU wall within an occupied GPU lease is not charged twice. Distinguish summed GPU occupation from elapsed completion time. Limit final scoring/report overhead rather than making a 60-page audit dossier.

### 10.2 Storage and lifecycle

Use a fresh case-owned `coherence_adaptive_repair/round_9/` root backed by the verified `/data2` project tree. Keep safe repository-local aliases. No fallback to home storage; no migration/deletion of Round 7/8 sources, reports or raw evidence.

Maintain one campaign index, the normal run-store manifests, selected references and actual cost ledger. Avoid a new approval/provenance architecture. Use one immutable endpoint bank per declared checkpoint/panel/member law and reuse it.

Retain key checkpoints at ages100/200/300/400/500 plus current recovery and declared best descriptive candidates. Cleanup may remove only task-owned disposable render rasters, duplicated intermediates and genuinely unneeded temporary banks after their required compact summaries are retained. Do not delete historical evidence or the only recovery checkpoint.

Figures are PDF by default. Existing trainer PNGs required by recovery/tests may remain internal compatibility artifacts; do not create a new public PNG gallery. No font files are distributed.

## 11. Deliverables and stopping the round properly

### 11.1 Required outputs

1. `ROUND9_DIAGNOSIS.md`: concise evidence for/against startup slack, reference/observation mismatch, quadrature noise, query dependence, finite-action overshoot and mean/spread effects.
2. Minimal code/config changes with tests and default-off behavior; preserve frozen Round 8 behavior.
3. `ROUND9_RUN_MATRIX.md`: SOURCE/parent identities, scientific differences, cumulative-age accounting, GPU assignment, executed/omitted arms and costs.
4. `ROUND9_REPORT.md`: one-page scientific summary first, then methods, complete histories, matched effects, limitations and performance. Do not lead with only “Retain SOURCE/C8.”
5. Compact tabular/JSON evidence, no redundant prediction exports; at most **five PDF masters**, with a short main report and optional technical appendix rather than dozens of near-duplicate plots.
6. User launch/stop/resume/evaluate commands for the actually tested recipe. Prepare an optional longer formal configuration only with truthful scope and a successful short recovery sibling included in the check budget. **Do not launch or queue a 5,000-epoch run.**

### 11.2 Recommended final summary headings

- What became correct/reusable?
- Did early field drift decrease, at what coherence cost?
- Did PH and mutual Shape benefits persist beyond100 epochs?
- Did position improve relative to the PH-only package?
- Which direct versus fair State/Scale trade-offs remain?
- How much total computation was needed, and what did GPUs0/1 enable?
- Which model is useful for research, and which broader deployment claim is still unsupported?

Source replacement is one possible operational conclusion, not the sole scientific outcome. Equally, the owner's preference for Shape improvement does not authorize hiding an adverse Scale result or changing the score after viewing it.

### 11.3 No surprise expansion

Do not add a fourth family, redefine fair scoring, launch new pretraining, construct teacher targets, search output blends, redesign LPC, run TEST, switch to native loss, or start another optimizer campaign. If the bounded work does not resolve the issue, deliver the useful results and exact remaining hypothesis. Do not transform that outcome into another automatic round.

## 12. Source and literature notes

The following are background, not claims of a guarantee for the proposed schedule:

- Sohrabi et al., *On PI Controllers for Updating Lagrange Multipliers in Constrained Optimization*, ICML2024. Supports treating multiplier dynamics as an optimization/control issue; it does not prove the proposed progressive budget is optimal. https://proceedings.mlr.press/v235/sohrabi24a.html
- Stooke, Achiam and Abbeel, *Responsive Safety in Reinforcement Learning by PID Lagrangian Methods*, ICML2020. Documents oscillation/overshoot and the usefulness of feedback structure in a different domain. https://proceedings.mlr.press/v119/stooke20a.html
- Liu, Chu and Thuerey, *ConFIG: Towards Conflict-free Training of Physics Informed Neural Networks*, ICLR2025. Raw-gradient geometry is not a guarantee of monotone held-out scores after stochastic sampling and AdamW. https://proceedings.iclr.cc/paper_files/paper/2025/hash/94e85561a342de88b559b72c9b29f638-Abstract-Conference.html

The proposed schedule, matched2x2 experiment and risk/dispersion probes are Round9 design recommendations, not methods claimed to have already passed. All factual Round8 results above come from the supplied report and pinned code; machine-local reexecution remains Codex's responsibility.
