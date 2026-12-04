# Round 12 workplan: final FFM study and deterministic portability

## 1. Outcome, scope and scientific question

Deliver a final, defensible branch result: one useful FFM endpoint and one independently assessed deterministic application of the **same coherence-guided, field-constrained post-training procedure**. First repair necessary integration and measured computational duplication, then give learning adequate time, and finish with explicit utility/cost decisions. This is a reviewed plan, not a launch receipt.

The default FFM route is the user-confirmed **exact-state continuation from epoch 1500 to cumulative 2000**, adding 500 epochs. The later user clarification permits **fresh post-training from pretrained SOURCE when a better strategy warrants it**. Continuation is therefore the preferred route, not an immutable requirement. Section 6 defines how to choose a justified variant or restart without automatically running two expensive long trajectories. “Fresh” does not mean retraining the reconstruction backbone from random initialization.

The second route is `Senseiver_Progressive100_MemberMSE03_BaseShape_R12`: genuine deterministic J1, its own native SOURCE and TRAIN calibration, the same mathematical score/control procedure, and primary assessment through the preserved common frozen observer. Use GPU0 primarily for FFM and GPU1 for Senseiver; keep placement in runtime configuration. A permitted swap needs no scientific re-freeze.

Propose **48 new occupied GPU-hours**, inclusive of preparation, qualification, failed attempts, learning and GPU assessment. This is separate from the closed R11 cost of 42.7582 hours; R11's remaining 5.2418 hours cannot fund the proposed FFM extension. The default FFM endpoint is 2000. Senseiver has a 100-epoch learning review and 500-epoch initial endpoint, a provisional 1000-epoch endpoint, and a conditional maximum of 2000 within this envelope. No automatic extension beyond these maxima.

The final questions are:

1. Does another 500 epochs preserve or improve the accepted FFM PH/fidelity tradeoff, and what happens to State, complete Scale, position, tasks and member spread?
2. Does the same method produce useful coherence repair for a real deterministic model at acceptable field and computational cost?
3. Which necessary code improvements are reliable, and do any optional compute changes provide measured complete-epoch benefit?

No universal all-metric improvement is required. Training curves, execution qualification and held-out scientific utility remain distinct evidence. Read [the project review](REVIEW_AND_DECISIONS.md) and the three [audits](README.md) for the detailed retrospective and implementation findings.

## 2. Current evidence and retained method

The later R11 coherence-first disposition accepts `Progressive100_MemberMSE03_BaseShape` at 1500. The current Extension1500 publication, committed during this planning task as `323956f`, now incorporates that disposition. The earlier field-first epoch-300 preference is superseded, not an active R12 selection rule.

| Matched panel | State fair gain | Complete Scale fair gain | PH fair gain | Worst pooled-member RMSE increase |
| --- | ---: | ---: | ---: | ---: |
| TRAIN800 | +24.49% | +8.96% | +29.27% | +3.00% |
| VALIDATION100 | −3.42% | −7.56% | +11.66% | +4.44% |
| Fixed TEST100 | −7.19% | −8.33% | +12.48% | +3.69% |

On TEST, State/Scale attraction improves while separation declines more strongly; PH improves through both attraction and separation. Location and event-task costs persist. This supports PH-focused utility, not broad physical-law recovery or generic SOURCE replacement. Keep SOURCE/C8 and the accepted epoch-1500 checkpoint intact regardless of R12's outcome. The one-trajectory data limitation remains.

Retain LPC as an organization of joint-field questions, and SSS as finite, overlapping observables. The theoretical partition does not make these observables complete or prove the optimizer will generalize. A conditional-mean/Jensen-gap argument explains why good field predictions can still miss nonlinear relationships; it does not prove coherence is useless before pretraining or that post-training always beats joint training. The practical motivation is reusing a competent model and paying expensive relationship gradients during refinement. The existing local research sources `UpdatePlans/Coherence_Manuscript_Foundation/01_Theory/LPC_THEORY.md` and `03_Posttraining/POSTTRAINING_STRATEGY.md` within that collection provide the formal scope. They resolve into the DATA2 research archive and are source locators, not portable publication assets; the necessary R12 equations and boundaries are stated below.

Keep native model-training loss absent from the candidate objective. Dense paired GT remains available for SSS and active field-constraint gradients; this is supervised post-training without replaying the backbone's native objective, not data-free learning. Preserve progressive budget release as the selected startup policy, not a universal optimum.

## 3. Mathematical and statistical contract

Let C denote the number of fields and N the spatial sites. Neither implementation nor new helpers may assume C=5. The combustion field labels and task definitions belong to case configuration. Field order, valid physical mask, normalized masses, observation operator, model normalization and endpoint operator must be explicit.

For a fixed observable distance d and J conditionally independent generated endpoints, retain

\[
A=\frac1J\sum_j d(\Psi(X_j),\Psi(Z)),\qquad
R=\frac{1}{J(J-1)}\sum_{j<k}d(\Psi(X_j),\Psi(X_k)),\qquad S=A-R.
\]

For genuine J1, set R=0 and use the **same distance**: S=A=d. This is the Dirac-forecast limit, not an artificial ensemble. The current scalable State implementation already uses the same weighted Hilbert norm for J1 and JN; no squared-distance repair is needed. Keep the implemented Scale and PH distances, fixed physical coefficients, self/mutual definitions and all complete Scale blocks. The energy-score/fair-ensemble construction is established methodology; its properness and identification claims depend on the distance, moment and representation assumptions. Finite representation agreement is not full-field-law identification. See [Ferro's fair-score work](https://doi.org/10.1002/qj.2270) and [Pic et al.'s transformation/aggregation treatment](https://ascmo.copernicus.org/articles/11/23/2025/index.html).

Protect field f with expected member error under the declared TRAIN law:

\[
M_f(\theta)=\mathbb E_{(Y,Z),\xi}\!\left[\sum_i w_i\big(X_{\theta,f}(Y,\xi)_i-Z_{f,i}\big)^2\right],\quad
g_{f,t}=\frac{\widehat M_{f,t}-(1+\epsilon_e)M^0_f}{\max(M^0_f,\mathrm{floor}_f)}.
\]

The selected recipe has zero absolute allowance and final training allowance 0.03. On a fresh run, reuse the existing progressive schedule releasing this allowance over **100 reporting epochs**, and the inherited **50-epoch LR warmup**. On a 1500 continuation, both are already complete; restore them rather than replaying startup. SOURCE-risk floors condition feedback but do not enlarge the bound. Selected-plus-rotating-complement risk uses its existing inclusion/physical-mass weights; nonlinear SSS remains on the frozen selected geometry. A random condition/member/query draw is not a new frozen support.

The optimizer receives the current implementation's family-scaled fresh parameter-space direction

\[
v_t=\operatorname{ConFIG}(G_{\rm State},G_{\rm Scale},G_{\rm Shape})/C_0+
\sum_f\lambda_{f,t}\nabla_\theta g_{f,t},
\]

then unchanged clipping and AdamW. Projected PI uses existing epoch calibration and commits feedback only after an accepted finite action. It filters measured drift rather than treating movement of the progressive boundary as a physical response. Keep full FP64 ConFIG algebra, the existing family/internal calibration, current multiplier timing, zero-multiplier omission and the qualified exact VJP schedule. ConFIG is not a scalar loss; adding field feedback and AdamW does not inherit a general simultaneous-descent guarantee. The [ConFIG paper](https://arxiv.org/abs/2408.11104) and [νPI paper](https://proceedings.mlr.press/v235/sohrabi24a.html) motivate these components, not hard held-out feasibility.

The accepted **assessment** allowance is separately

\[
\rho_f=\sqrt{M_f^{\rm panel}/M_{0,f}^{\rm panel}}\le1.05
\quad\Longleftrightarrow\quad M_f^{\rm panel}/M_{0,f}^{\rm panel}\le1.1025.
\]

Pool condition/member squared errors on the declared physical measure before taking square roots. Do not average per-case RMSE ratios. A 3% MSE training target corresponds to roughly 1.49% RMSE under identical laws, while the accepted panel allowance is 5% RMSE. This deliberate tight training proxy does not require the two laws or percentages to coincide. Do not silently loosen training to 10.25% MSE. Report ensemble-mean error and spread separately; passing the member guard does not imply either mean-field retention or calibrated uncertainty. Confidence intervals describe uncertainty and do not introduce a new worst-bound rejection gate.

## 4. Sources, adapters and required integration

| Contract | FFM continuation | Senseiver fresh post-training |
| --- | --- | --- |
| Starting state | R11 selected epoch-1500 rolling checkpoint, SHA256 `f62502d67ab28c2c8ffea12cf8530956dbe82dcff26bec2e59c82e4d5dc125f8` | Native completed `tc_senseiver_5000ep/20260828T190145Z_fea0fc25/checkpoints/best.pt`, SHA256 `d587a1a8d087fa0f45a09e0f6392520ffae8b5b12dacb19f7c2c3d747a3307da` |
| Protected SOURCE | Original R11 FFM SOURCE, not epoch 1500 as a new denominator | Selected native Senseiver SOURCE plus declared endpoint operator |
| State restoration | Full model/AdamW/PI/RNG/cursors/calibration/recording; absolute epoch continues | Native model weights; fresh post-training optimizer/PI/streams and own calibration |
| Training endpoint law | Inherited independent J2 and four Euler stages | Genuine J1, no generative rollout |
| Batch and reporting epoch | B64, twelve objective-bearing actions | B64, twelve objective-bearing actions |
| Observation/query law | Inherited T-only random count 192–384, selected4096 plus complement512 | Same physical observation/support recipe and deterministic adapter |
| Learning schedule | Restore LR5e−5 and completed warmup/release | Same 5e−6→5e−5 50-epoch warmup; 100-epoch allowance release |
| Primary panel law | J4, T256, saved native and separately queried selected outputs | J1, matching physical observations and declared native/selected endpoint routes |

Twelve B64 actions mean 768 objective-bearing visits per reporting epoch and 0.096 TRAIN8000 pass equivalents. Record these metadata, but use epochs for every schedule, review and user-facing horizon. The Senseiver native source used a different pretraining clock; do not inherit its 63-action epoch or Adam state. This is procedural portability, not equal optimization difficulty across architectures.

Necessary pre-learning work:

1. **J1-aware evaluation orchestration.** Reuse `evaluation/frozen_coherence.py`, `evaluation/round2_assessment.py::native_risks` and existing cached-bank tooling. Remove demonstrated FFM/J4 assumptions from a narrow new R12 wrapper or shared helper; do not rewrite frozen R7–R11 capsules. J1 member MSE equals mean-field MSE; unbiased stochastic-member variance and signed mean-risk corrections are unavailable, not fake zero-variance ensemble estimates.
2. **SOURCE endpoint consistency.** Senseiver's raw `reconstruct` and the post-training consistency operator differ. Generate both SOURCE and child through the same inherited `endpoint_smooth`/final-clamp law (strength1, sigma0.05). A zero observed-T error due to clamp is an operator property. Do not reuse a raw historical SOURCE bank as a processed baseline.
3. **Own TRAIN artifacts.** Use the existing fitter on Senseiver's matched TRAIN800/J1 outputs for source-conditioned directions, PH scales, source risks, C0 and calibration. Retain strict `source_checkpoint_sha256` compatibility checks. FFM's field denominators, multipliers and pooled source-dependent transforms are not Senseiver calibration. Reuse genuinely compatible GT geometry/reference tensors only through existing qualified interfaces.
4. **Common primary observer.** Assess both architectures with the existing frozen FFM-derived TRAIN observer and label its source-conditioned origin. Compare each child against its own SOURCE; do not rank architectures by raw scores or normalized percentage gains. Own training-observer metrics can be a cheap cached diagnostic, not a substitute for the primary observer. The actual source normalizers have matching digest `50c5e65e563fee03f4c15df336e064753981f8555a06e7465a4722553b3746f1`; confirm actual bank identity. No new differentiable normalization bridge is required. Preserve decoded dataset units without inventing SI labels.
5. **Scientific documentation.** Add a dated current-contract amendment to relevant maintained method documentation when implementing: current member-risk versus historical signed-risk paths, 3% training versus 5% RMSE reporting, J1 semantics, fixed SSS versus rotating fidelity support, and v2 PH-focused outcome. Preserve historical sections. This is a focused correspondence repair, not another theory rewrite.

The local Senseiver adapter is a compact Senseiver-style implementation, not the authors' exact pretrained model. The [paper](https://www.nature.com/articles/s42256-023-00746-x) and [official code](https://github.com/OrchardLANL/Senseiver) support the deterministic observation-encoder/query-decoder design. Local qualified behavior owns this experiment. Missing optional optimization or late documentation polishing must not block an otherwise valid independent lane.

## 5. Bounded code cleanup and functional qualification

Reserve up to six occupied GPU-hours for preparation and qualifications; at most two are for optional speed exploration. CPU edits/tests proceed independently. The minimum priorities are the necessary J1 source/evaluation/calibration path, faithful recovery, and actual complete-epoch timing. No architecture migration, new scheduler, broad compatibility framework or synthetic benchmark suite is needed.

| Change | Reason and implementation boundary | Adoption evidence |
| --- | --- | --- |
| `Scale_Fixed_Invariant_Reuse` | `coherence/scale_compute.py` repeatedly squares fixed filters and prepares floors; reuse once per call, then consider repeated live per-field band powers only if material. Preserve individual contractions, pair order, weights, all complete Scale blocks and all member derivatives. No dense C-squared field matrix. | Existing value/member-gradient/recording fixtures plus actual action; complete-epoch timing for a speed claim |
| `Senseiver_PerAction_Encoder_Reuse`, optional | If a short trace confirms encoder repetition is material, expose encode/decode helpers with unchanged state-dict keys and `forward_batch`. Share one live observation context within an action across separate selected/complement decodes. No detach, cross-step cache, SOURCE sharing or query union. | Actual pretrained J1 action/Adam/PI parity, affected recovery, and complete-epoch cost/memory |
| Assessment cleanup | J1 dispatch, immutable reference reuse, common cached observer scoring and honest unavailable fields | Source/child endpoint parity, exact score arithmetic and matched bank identities |

Retain the incumbent executor selectable. R11's extra balanced complete-epoch gain was **0.978%**, not another 39% gain; the inherited large speedup belongs to earlier matched evidence. Broader FFM context reuse previously failed post-Adam tolerance and is not a default retry. PH banking/reference caching and `need_weights=False` attention already exist. Pseudoinverse/data loading are not established current bottlenecks. Do not promise major speedup from call counts. [PyTorch's autograd documentation](https://docs.pytorch.org/docs/stable/generated/torch.autograd.grad.html) explicitly warns about batched-VJP performance cliffs.

Qualification is proportional to changed seams:

- Reuse unaffected R11 tests. For changed Scale helpers, check values, ordered A/R/S, all-member/shared-parameter gradients, C-generic and J1/J2/J3 cases, masked/nonuniform mass, legitimate zero scores and unchanged RNG behavior using existing fixtures.
- Compare one real restored active-feedback FFM action and one actual pretrained frozen-phase Senseiver action: endpoints, risks, each fresh family row, weighted field row, ConFIG/composed/clipped direction, actual Adam displacement/moments and next PI state. Preserve predeclared action tolerances (`atol=2e−7`, `rtol=2e−5`); diagnose absolute near-zero differences without loosening limits after failure.
- Qualify a real fresh process save, saved-configuration reload, resume and append against uninterrupted execution. Check model/optimizer/PI/RNG/cursors, coefficients, ordered typed recording definitions, loss accumulation order and history prefix. If Senseiver has valid prefitted frozen coefficients from its own fitter, two uninterrupted epochs versus one plus resumed one suffice; do not force an artificial ten-epoch online phase. If the actual route calibrates online, cross its real freeze boundary with the minimum meaningful trial (for example 12 uninterrupted versus pause at 9 and resume through 12). Use existing strict numerical settings before CUDA initialization.
- Include an active field branch; zero initial multipliers alone cannot qualify it. An isolated active-state action fixture can complement the actual fresh trajectory. Actual encountered integration failures receive bounded diagnosis and repair. Hypothetical perfect-J1 zero gradients are not launch blockers. Preserve atomic nonfinite/zero-row refusal; do not mask a real stationary family with epsilon gradients or silently drop it.
- For any adopted speed claim, compare two independently restored full epochs per executor in balanced order on the same device and scientific law. Include ordinary callbacks and record allocated/reserved peaks. An optional profile or a 1%/zero speed result does not decide learning eligibility. Reject unnecessary complexity without rejecting the method.

An exact algebraic change that passes numerical action tolerance is not a guarantee of bitwise identical long trajectories. Ordinary permitted device changes do not require requalification. A real changed computational seam does.

## 6. Training-strategy discretion and the fresh-start option

The latest user instruction is explicit permission to consider restarting post-training if a better training strategy is found. Do not tell the executor that SOURCE restarts are forbidden. Also do not infer that permission selects an unmotivated restart or authorizes unlimited parallel searches.

Current evidence favors unchanged continuation. A CPU audit of all 6,000 recorded actions in epochs1001–1500 found no adverse family actual-Adam first-order products; the multiplier-weighted field product was negative in every action, and displacement scale was stable. This does not establish finite-step descent, but supplies no evidence that an early controller/sign defect requires rebuilding the trajectory. State/Scale separation loss is real and is not automatically cured by smaller LR, more attractive loss, or resetting PI.

One optional late strategy is `Late_HalfLR_MemberMSE03_BaseShape_R12`. If a bounded same-state finite-action TRAIN diagnostic shows meaningful finite SSS/risk deterioration at saved LR5e−5 that half-LR materially reduces, compare one half-LR2.5e−5 child with an unchanged-LR child from the **same complete epoch-1500 state**. Record finite SSS/risk changes on matched draws, not just directional products or smaller displacement norms. Local action qualification establishes only an update mechanism; any model-level diagnostic used to select this optional strategy follows the matched approximately 10% TRAIN800 rule and its full cost is charged to the optional allocation. No full TRAIN8000 assessment is needed. A convincing alternative mechanism may replace this proposal with a short written rationale. A one-action improvement never proves learning efficacy.

If admitted, give both children **100 epochs** with matched streams, assess the declared VALIDATION100 at1600 once each, choose one practical tradeoff, and continue only that child 400 more epochs to2000. A practical tie retains unchanged LR. This costs 600 FFM learning epochs instead of500: approximately2.64 extra training GPU-hours at95s/epoch. Cap the entire optional addition, including replay, extra generation and failures, at **four occupied GPU-hours within the 48-hour envelope**, taken from discretionary Senseiver extension/freed allocations while protecting its initial500. The learning comparison is optional; no weak action diagnostic or missed speed target may force it or block normal continuation.

For a **fresh SOURCE strategy**, record before the learning pilot:

1. The concrete change, supporting code/math evidence and why the effect depends on the early trajectory. Changes only to late LR or exact computation usually do not require a reset.
2. What is reused and what resets: pretrained SOURCE weights and its valid fitted artifacts versus fresh post-training Adam/PI/RNG/epoch state; ordinary startup/release applies. A changed source/operator/calibration law requires only its affected artifacts to be refitted.
3. A meaningful initial100-epoch review and provisional500-epoch learning horizon, an unchanged-method comparator from compatible retained evidence or a necessary matched child, and the exact selection use of VALIDATION. Do not infer failure or success from a smoke trial. Assess unequal learning ages honestly.
4. A complete forecast for the fresh2000 endpoint plus Senseiver, qualification, assessment and failures. Choose this as the main FFM route if justified; do not automatically complete both fresh2000 and resumed2000.

Fresh starts are allowed within the declared campaign cap. However, **fresh FFM2000 alone costs about45.0 hours at the measured80.93s/epoch, or52.78 hours at the conservative95s/epoch**. It therefore does not currently fit the proposed48-hour dual-model envelope. At95s for FFM and60s for Senseiver500, the all-in reservation is approximately73.1GPU-hours including preparation6, assessment2 and reserve4; a 100-epoch separate comparator adds about2.64 more. If the chosen strategy requires this longer route, present that concrete candidate and revised budget before committing the unfunded long trajectory. This is a resource change, not a new permission requirement merely to restart. Keep the default continuation and independent Senseiver work ready; do not silently shorten “fresh2000” to an affordable pilot or call the project aborted.

## 7. Learning schedule, reviews and adaptation

Frontload required code/action/recovery work for each lane before its substantive learning. Independent lanes need not wait for optional work on the other. The default descriptive FFM run name is `FFM_Progressive100_MemberMSE03_BaseShape_Continue1500to2000_R12`.

| Lane | Initial commitment | Useful review | Endpoint/extension decision |
| --- | --- | --- | --- |
| Default FFM | 1500→2000 with complete state retained | Existing1500 baseline; optional1750 history/control review uses recorded logs only | One new expensive VALIDATION100 at2000 and a specific terminal TRAIN800 transfer diagnostic. Keep1500 if2000 adds no worthwhile utility. |
| Optional paired late-LR comparison | Both1500→1600, if Section6 admits it | One matched VALIDATION100 per1600 child | Continue one to2000; retain other immutable. No further LR search. |
| Senseiver | Fresh0→500 | VALIDATION100 at100 | Normally continue through500 despite ordinary early fluctuation. If useful unresolved learning remains, continue to1000 within forecast; otherwise choose/close at500. |
| Senseiver late option | 1000→2000 only with evidence and remaining budget | Use existing1000 assessment and late curves | Answer a named unresolved learning question; no mandatory2000 because FFM has that age. |

Save recovery/checkpoint states using the existing reliable cadence, and preserve checkpoint100 and planned endpoints. Curve refresh is **first history, every ten completed epochs, reviews, pauses and completion**, with `runtime.plot_every_steps: 10` interpreted in epochs. Refresh from history without additional inference. Keep full histories in case-owned `logs/`. Schedule counters must derive from saved epoch definitions. New horizons or allowed GPU changes must not migrate logs.

Early allowance crossings, a single noisy family, absent all-family improvement or low optional speed gain are diagnostic observations, not automatic aborts. At100, inspect actual risks/multipliers/actions, field trends and A/R/S. If learning is numerically valid and the question remains useful, continue through500. After adequate evidence, close a persistently uncompetitive trajectory rather than extending it rhetorically. A broad performance tie is a decision, not an automatic reason for another run.

Nonfinite state, corrupt reference/endpoint law, broken recovery, unauthorized data access or impending budget exhaustion protects a concrete scientific/resource boundary and warrants a pause of the affected work. Preserve the attempt, diagnose the smallest affected seam and resume when repaired within scope. Sustained field runaway with no stabilizing feedback warrants intervention; a marginal transient point-limit crossing does not. A changed scientific recipe starts a descriptive child phase and receives affected checks rather than silently rewriting the parent.

## 8. Evaluation, visualization and final decisions

Use approximately10% of each split actually needed: existing matched VALIDATION100 IDs/physical observations; Senseiver TRAIN800 for source fitting/calibration and terminal fitting/transfer diagnosis; FFM terminal TRAIN800 only for the explicit persistent TRAIN-to-held-out gap question. Preserve the matched panel manifests (current VALIDATION IDs8000–8099). Do not evaluate all TRAIN8000 or all VALIDATION/TEST. Spatial native support within a selected condition is still the declared full physical support.

Generate each checkpoint/panel/member manifest once and reuse its bank for field, SSS, task and figure calculations. FFM native and selected queries remain distinct because query-dependent priors need not commute with slicing. For Senseiver, native-to-selected slicing is usable only if the actual endpoint operator and numerical route qualify; otherwise use the existing separate route. Reuse immutable SOURCE/reference transforms. No blends, amplitude sweeps, best-case search or new model inference for plotting.

Primary readout:

- Fieldwise absolute member MSE, pooled-member RMSE/ratio, ensemble-mean MSE/RMSE, physical sensor consistency and declared spread; interpret unavailable stochastic quantities honestly at J1.
- Frozen State, **complete aligned Scale**, PH and location A/R/S. Show Scale leaf/joint/log-power and key field/self/mutual contributions already available from the scorer. Keep training-objective and held-out-observer labels distinct. Lower attraction with lower separation is not equivalent to better fair score; neither can fair score alone hide direct descriptor quality.
- Existing unoptimized event and regional task utility, with frozen task units and no training adaptation to those outcomes.
- Paired-condition uncertainty plus the existing ten-block sensitivity for trajectory dependence; report raw changes when a score denominator is small. These are development-panel summaries, not population-wide guarantees.
- Complete-epoch seconds, occupied GPU-hours, peak allocated/reserved memory, qualification failures, GPU generation, CPU score work and queue tail. Separate engineering and scientific decisions.

Show a compact decision table, full loss/constraint/component histories, error-versus-PH/Scale tradeoffs across declared ages, A/R/S decompositions and a few deterministic predeclared condition IDs with SOURCE/child/reference fields and PH/location/task overlays. Choose typical/hard conditions using SOURCE-only TRAIN/VALIDATION rules before child outcomes, not flattering child improvements. Every reconstruction/error panel must show fieldwise RMSE or labeled relativeL2 computed from the plotted field/reference, mask and units. Ensemble-mean plots must not be labeled member-error results. Retain PDF figure masters and relative PNG previews in the eventual report; planning needs no PDF.

Decision policy:

| Result | Decision |
| --- | --- |
| Useful PH/other declared relation gain, acceptable per-field5% pooled-member RMSE cost and an acceptable visible task/position/Scale tradeoff | Adopt a scoped research candidate; no all-metric victory required |
| 2000 offers no useful improvement over accepted1500, including a practical tie | Preserve1500 as the final FFM PH candidate and close the extension; do not revert automatically to the superseded epoch300 preference |
| New endpoint is meaningfully worse or outside the accepted field allowance after adequate learning | Reject that endpoint, preserve the prior achievement and SOURCE; explain which costs decide it |
| Senseiver provides useful within-source repair | Adopt that deterministic application and the shared procedure at this scope; no stochastic calibration claim |
| Senseiver is persistently uncompetitive or invalid after bounded repairs and adequate learning | Close that tested application independently; do not infer LPC or all deterministic applications are invalid |

The selected result and the final trained endpoint must both be reported. No unplanned checkpoint sweep. A small interval overlap does not mechanically erase a practical gain, while a statistically resolved narrow gain does not erase material task costs.

The old fixed SOURCE-versus1500 TEST100 comparison is already exposed evidence. **No additional TEST inference or scoring is included in this execution scope.** It may be quoted as historical support, never as untouched confirmation of R12-selected changes. If the user later authorizes one fixed final TEST comparison, specify the endpoint/panel and its prior exposure before running it; do not use it to retune. New TEST is not a prerequisite for completing this branch study.

## 9. Complete budget and parallel operation

| Allocation | Reservation | Basis |
| --- | ---: | --- |
| FFM500 additional epochs | 13.1944GPU-hours | Conservative95s/epoch; observed1500 extension80.93s gives11.24hours |
| Preparation and qualification | 6GPU-hours | Source fitting/generation, necessary J1/action/recovery, timing and failures; optional speed≤2 within this |
| Routine GPU assessment | 2GPU-hours | Cached baseline where valid, named learning reviews/endpoints, terminal TRAIN diagnostics |
| Protected repair/completion reserve | 4GPU-hours | Failures/recovery and essential terminal evidence; not automatic permission for another arm |
| Available Senseiver learning | 22.8056GPU-hours | Residual before any admitted optional late-LR comparison |
| **New campaign ceiling** | **48GPU-hours** | Sum occupied device time across both GPUs, not elapsed wall time |

Senseiver's current method full-batch rate is unmeasured. Historical different-method1000 epochs cost4.10hours (~14.76s/epoch), which is orientation only. Reserve60s/epoch until actual qualification:500=8.33hours,1000=16.67hours. Under the default allocation,2000 fits only around41.05s/epoch or with documented freed cost; the optional late-LR arm reduces that room. Replace the forecast with measured full epochs, include normal callback costs and calibration-freeze costs only if online calibration actually applies, and keep enough for endpoint assessment. Forecast ten-epoch callback costs from compatible records or the first substantive ten epochs; do not create an extra calibration trial for a prefitted run. Do not shrink queries, members or batches to hit the forecast.

At these conservative rates, mandatory FFM500 plus Senseiver500 and all reservations total33.53hours; Senseiver1000 raises this to41.86hours. The maximum four-hour optional strategy addition still fits with Senseiver1000 if rates hold. Typical concurrent training is roughly12–17hours for the default two endpoints, plus preparation/assessment; reserve roughly24–36hours elapsed provisionally rather than promising a duration before measuring Senseiver. CPU fitting can dominate small jobs.

Forecast the **whole assessment path**, including native I/O, GPU generation, CPU State/Scale/PH and final queue tail. Start with no more than two concurrent panel scorers and bounded math/PH threads, then use measured memory/time to avoid oversubscription. Reuse existing scoring tools; build no scheduler. Reserve up to one wall-hour per terminal assessment bundle provisionally; R11 terminal CPU evidence was much shorter (~763s), but do not assign that as an unmeasured Senseiver guarantee. Aim for added assessment wall time≤20% of planned training wall time; if required scoring exceeds it, explicitly budget the tail rather than weakening coverage or blocking available field results.

Use existing DATA2 campaign organization, leases and timers. No hard-coded physical GPU indices/UUIDs in scientific contracts. Check compatibility, free capacity and ownership once before launch, record actual hardware, and compare speed on the same device. Do not interfere with others' jobs. After30continuous minutes of blocked required-GPU reservation, stop only owned waiters, preserve state and request direction; independent permitted work may proceed.

## 10. Monitoring, recovery and artifacts

Follow the [mandatory monitoring policy](../../../../../AGENTS.md#mandatory-run-monitoring-policy). At launch delegate ongoing monitoring to **`Round12_Luna_RunMonitor`**, model `gpt-6-luna`, reasoning `low`; it may cover both lanes. If unavailable, report the limitation rather than substituting primary/sol polling.

Give the monitor literal run identities, exit/failure signals, launch times and measured epoch rates. After the permitted one-time launch check, schedule only decision-bearing observations: FFM expected midpoint if its history review is useful and terminal2000; Senseiver expected100,500 and each admitted terminal. At95s/epoch FFM adds~6.60hours to1750 and13.19hours to2000; at60s/epoch Senseiver reaches100 in~1.67hours and500 in~8.33hours. Recalculate once at a scheduled observation if timing changes. Process-exit notifications may deliver completion/failure earlier. Ten-epoch plotting is automatic recording, not a polling schedule. The primary does useful work or hands off while waiting; no repeated status queries, sleep/check loops or replacement monitor. Monitoring is read-only unless a separate action is authorized.

Raw campaign payloads belong under `/data2/wanglz/PhyCoFlow-MultiFieldReconstruction/cases/turbulent_combustion/runs/coherence_adaptive_repair/round_12/`, with stable case-owned alias `cases/turbulent_combustion/runs/coherence_adaptive_repair/round_12`. Verify capacity/target before launch. Follow [Experiment Artifacts](../../../../../docs/Experiment_Artifacts.md): one index; configs, operations, sources, named immutable attempts, artifacts, assessment, reports, cache and `_bk`; preserve failures and actual code/config/source identities.

Create a separate R12 continuation child without modifying closed R11. Preserve the full1500 history prefix and definitions byte-for-byte, either verified copied prefix or the existing explicit inherited-prefix mechanism, then append only R12 records with cumulative epochs. Restoration must include complete training state, not merely model weights. A half-LR child records its deliberate phase change; a fresh SOURCE child starts epoch0. Do not relabel a restart as a continuation or rewrite prior curves to appear uninterrupted.

At closeout, publish ordinary-file Markdown/PDF and relative figure PNG/PDF pairs under `UpdatePlans/_Reports/Coherence_Adaptive_Repair/Round_12/`; retain raw render/receipts/evidence on DATA2. Include executed commands/configs, endpoint decisions, complete histories, actual checks, cost and a concise method/generalization limit. Verify rendered reports, portable links, a clean relocated Git export and workspace layout. Commit/push only task-owned code/docs after inspecting outgoing changes; preserve concurrent user work/staging. Do not relocate active material or create repository-root report symlinks.

The endpoint is a completed dual-model study and scoped decision, not a promise that all relationships improve. Keep what is useful, reject unnecessary complexity and close the branch's experimental question without automatically opening another round.
