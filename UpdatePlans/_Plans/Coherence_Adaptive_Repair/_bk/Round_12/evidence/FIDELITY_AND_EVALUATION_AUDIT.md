# Round 12 fidelity and evaluation audit

Planning review of working checkout `baebb4c284946f1c6a6ff5c58f26543cb56602c9`. The client planning date is 1 December 2026; the latest terminal assessment records carry 2 December 2026 UTC timestamps. This audit reads existing terminal JSON/CSV/Markdown and current mathematics/code, recomputes small scalar summaries on CPU, and checks primary literature. It runs no training, model inference, new metric evaluation, GPU inspection, or ongoing-run monitoring. The substantial pre-existing R11 closeout/report changes are preserved. Only this new planning note is written.

## Recommendation and authoritative result

Retain `Progressive100_MemberMSE03_BaseShape` as the final R12 method candidate and preserve its literal last@1500 state. R11 establishes a useful PH-focused improvement with acceptable pooled-member field cost under the user's clarified **5% RMSE** allowance. It does not establish broad State/Scale/Shape improvement. The concrete remaining FFM question is whether one bounded continuation improves the useful held-out tradeoff; the deterministic Senseiver application is a separate same-method portability question. No new family, loss, controller, zero-MSE-change requirement, or requirement that every reported metric improve is warranted by this audit.

The latest authority is `cases/turbulent_combustion/runs/coherence_adaptive_repair/round_11/operations/CoherencePriority_TEST100_v1/Scientific_Disposition_v2.json`, whose `supersedes` field names the earlier Extension1500 disposition. It accepts last@1500 under the coherence-first policy and supersedes the old epoch-300 preference. At this audit's initial inspection, the portable Extension1500 `report.md` and `FORMAL_RUN_PROPOSAL.md` still contained the pre-amendment field-first narrative and TEST lock. Those byte identities are retained below as historical inputs. During the later strategy review the report opening had been updated by the concurrent closeout work to reflect the v2 result. R12 must cite the v2 disposition and fixed TEST readout explicitly; an old report snapshot is not current authorization. This audit edits no existing report.

The accepted checkpoint is recorded as `runs/formal/Progressive100_MemberMSE03_BaseShape/20261130T043329Z_d121ec0e/checkpoints/round11_epoch_1500_rolling.pt`, SHA256 `f62502d67ab28c2c8ffea12cf8530956dbe82dcff26bec2e59c82e4d5dc125f8`, relative to the R11 campaign root. This identity comes from the completed authorization/readout/disposition; this audit does not reload or rehash the large checkpoint.

| Panel | State fair-score gain | Complete Scale fair-score gain | PH fair-score gain | Largest pooled-member RMSE increase | Largest ensemble-mean RMSE increase |
| --- | ---: | ---: | ---: | ---: | ---: |
| TRAIN800/J4/T256 | +24.4868% | +8.9618% | +29.2729% | +2.9972% | +11.9419% |
| VALIDATION100/J4/T256 | −3.4222% | −7.5612% | +11.6565% | +4.4379% | +5.4735% |
| TEST100/J4/T256 | −7.1888% | −8.3304% | +12.4847% | +3.6931% | +5.0129% |

Positive gain means lower fair score. TRAIN/VALIDATION values are in `Main_Cached_Arithmetic_v1.json`; TEST values are in `Scientific_Disposition_v2.json` and `assessment/Last1500_TEST100_v1/readout.json`. All five fields pass the clarified pooled-member RMSE point allowance on each panel. SOURCE/C8 remains protected; accepting this PH result does not make it a general SOURCE replacement. The held-out State/Scale losses are substantive costs that constrain the claim, without erasing the measured PH achievement.

## Three percentages with different meanings

For a field and one matched panel, write `M` for the pooled physically weighted individual-member MSE, and `M0` for the matched SOURCE value. The clarified evaluation statistic is

\[
\rho_{\mathrm{RMSE},f}=\sqrt{M_f/M_{0,f}},\qquad
\rho_{\mathrm{RMSE},f}\le 1.05
\quad\Longleftrightarrow\quad M_f/M_{0,f}\le1.1025.
\]

Pooling precedes the square root and ratio; this is not the mean of samplewise RMSE ratios. The word “member” describes the risk averaged over genuine members and conditions. Passing does not assert that every generated member, every frame, or every spatial site individually stays within 5%.

| Quantity | MSE ratio | Equivalent pooled RMSE increase | Role in R12 |
| --- | ---: | ---: | --- |
| Saved 3% training member-MSE allowance | 1.03 | 1.4889% | Preserve the actual PI training target and its completed release history. |
| Historical 5% member-MSE diagnostic | 1.05 | 2.4695% | Preserve historical flags; do not use them as the clarified acceptance rule. |
| User's 5% pooled-member RMSE allowance | 1.1025 | 5.0000% | Use for the declared evaluation retention decision. |

Changing the reporting allowance did not change the saved training configuration. Raising the PI target to 10.25% MSE merely to make these percentages numerically identical would create a new treatment and remove the selected candidate's literal scientific identity. It is unnecessary.

| Field | TRAIN member RMSE change | VALIDATION member RMSE change | TEST member MSE ratio | TEST member RMSE change | TEST ensemble-mean RMSE change |
| --- | ---: | ---: | ---: | ---: | ---: |
| CH4 | +2.0396% | +2.4173% | 1.030278 | +1.5026% | +2.8981% |
| CO | +2.0058% | +3.5795% | 1.059687 | +2.9411% | +5.0129% |
| T | +2.9972% | +4.4379% | 1.075225 | +3.6931% | +4.7008% |
| U_1 | +1.8594% | +1.2729% | 1.040842 | +2.0217% | +2.9017% |
| p | +1.3089% | +0.2767% | 1.032736 | +1.6236% | +1.6694% |

The TEST pressure ten-block RMSE-ratio interval is `[0.986225, 1.053641]`, so the point pass is not a claim that an entire uncertainty interval lies within 1.05. Existing paired and temporal-block intervals are descriptive sensitivity summaries, not retrospective extra gates. TEST CO ensemble-mean RMSE rises 5.0129% even though its member statistic passes. R12 must retain both quantities rather than quietly applying the member guard to the mean field.

Absolute TEST SOURCE→candidate member RMSE values are CH4 `0.00894155→0.00907591`, CO `0.00646522→0.00665536`, T `262.64381→272.34345`, U_1 `26.59683→27.13454`, and p `4831.24523→4909.68516`. Saved field-unit names are `unknown`; these are decoded dataset-field units, and this audit supplies no invented SI labels.

## What the fair scores reveal

For each fixed observer distance, keep attraction, positive separation and fair score distinct:

\[
A=J^{-1}\sum_j d(X_j,Z),\qquad
R=[J(J-1)]^{-1}\sum_{j<\ell}d(X_j,X_\ell),\qquad S=A-R.
\]

Here R is half the average unordered-pair distance. It is not an extra error to minimize independently. Current computation uses each family’s declared fixed physical representation and positive TRAIN-fitted scales consistently for attraction and separation. Fair random-sample ensemble scoring is established methodology; its interpretation requires the stated conditional independence and fixed representation. [Ferro, *Fair scores for ensemble forecasts*](https://empslocal.ex.ac.uk/people/staff/ferro/Publications/ferro2013.pdf).

| TEST observer | SOURCE A / R / S | Last@1500 A / R / S | Candidate−SOURCE S | Ten-block 95% interval for S difference |
| --- | --- | --- | ---: | --- |
| State | 0.345448 / 0.058889 / 0.286558 | 0.337991 / 0.030832 / 0.307159 | +0.020600 | [+0.009630, +0.031108] |
| Complete expanded Scale | 2.397477 / 0.491535 / 1.905942 | 2.328534 / 0.263819 / 2.064715 | +0.158773 | [+0.128482, +0.190466] |
| PH Shape | 2.818321 / 0.795295 / 2.023027 | 2.616220 / 0.845763 / 1.770457 | −0.252570 | [−0.301830, −0.199992] |
| Location / TRAIN unit | 12.672588 / 1.676118 / 10.996470 | 12.624877 / 0.999222 / 11.625656 | +0.629186 | [+0.278327, +0.983822] |

State attraction falls by 0.007457 while separation falls by 0.028057; Scale attraction falls by 0.068943 while separation falls by 0.227716. Separation loss dominates their fair-score changes. PH improves through both lower attraction and greater separation. These are observed decompositions, not an identified causal training mechanism. Direct attraction remains a useful error view, but it cannot replace the fair score merely because it produces a more favorable ordering.

The frozen event task worsens on TEST from raw mean `0.01690979` to `0.02417626`: +0.814855 frozen TRAIN units, ten-block interval `[+0.468912,+1.167358]`. The regional task changes by +0.015136 units, interval `[−0.014766,+0.047363]`. PH therefore does not imply correct event location or universal task improvement. These costs belong beside its accepted benefit. They are not newly optimized features and should not become tuning targets during this final bounded study.

## Matching risk, SOURCE and sampling laws

| Use | Conditions and observations | Members and support | Correct reference |
| --- | --- | --- | --- |
| Online PI feedback | Changing TRAIN batches; random T192–384 observation law | B64/J2; selected4096 plus rotating complement512, native area/inclusion correction | Frozen matching TRAIN-law SOURCE member MSE, model units squared |
| Terminal fitting diagnostic | Existing matched TRAIN800; fixed T256 | J4; all 40,300 valid native physical sites for field risk; separately generated selected observer endpoints | SOURCE assessed on this same panel/member/observation/support contract |
| Development selection | Reused VALIDATION100 IDs 8000–8099; fixed T256 | Same J4/native-field and selected-observer contracts | Matched VALIDATION SOURCE cache |
| Completed fixed TEST | First 100 of actual TEST1000, IDs 9000–9099; fixed T256 | Same J4/native-field and selected-observer contracts | Fixed TEST SOURCE banks from the authorized assessment |

Training uses twelve accepted B64 actions per reporting epoch. The native mask has 40,300 valid sites and area weights. Approximately 10% condition coverage does not mean 10% spatial support inside each selected condition. Selected SSS and native field assessments are separate declared observables; slicing native predictions need not reproduce separately queried selected endpoints for a query-dependent model. Preserve each bank's actual endpoint/support law, observation seeds, member seeds, normalizer, integration and clamp settings.

The completed TEST SOURCE native-bank receipt records checkpoint SHA256 `2d1da713538f6e9613560f3a7eb4a9df2a95d1ad1f56dd11a1a8a4f9ef65050c`, `source_weight_view: ema_materialized`, materialized parameter/buffer digest `5b756a64c56fb11f71f801794edccd12919dd119e8cb1daf9c3cae2a5bc67842`, and TRAIN normalizer SHA256 `50c5e65e563fee03f4c15df336e064753981f8555a06e7465a4722553b3746f1`. The selected recipe retains its four-stage Euler reconstruction and endpoint observation-consistency/clamp contract. These are scientific identities, distinct from the permitted runtime GPU choice.

The saved config selects `physical_member_mse_model_units`, `relative_increase: 0.03`, `absolute_allowance: 0.0`, `reference_law: training_selected_complement_v1`, and `reference_member_mse_from_panel: true`. Its inherited R7 artifact contains historical `mean_risk_difference` state **and** separately saved SOURCE member risks. `training/post_training.py::_load_shared_fidelity_reference` validates the matching law and constructs `FidelityBudget` from `risk_reference_panel.source_member_mse` (`post_training.py:1263–1284` in this checkout). The R11 run does not accidentally control signed mean-risk because an ancestor artifact contains that historical label.

The reused member-MSE reference vector, in CH4/CO/T/U_1/p order, is `0.01048033862/0.06690806789/0.01094127768/0.04293542247/0.01357747626`. Keep this ordered scientific reference and the fixed C0; do not refit them because a reporting allowance or permitted physical GPU changes. A Senseiver application needs its own matching SOURCE member-MSE reference; the FFM numeric vector is not transferable to a different predictor.

Online changing-draw TRAIN ratios and fixed native J4 ratios can differ without a code defect. The observations, conditions, endpoint support/member count and SOURCE estimates differ. At epochs 1451–1500, the saved online ratios are approximately `0.997197/1.027929/1.028643/1.030293/1.028911`, while the native VALIDATION ratios are `1.048931/1.072871/1.090727/1.025620/1.005541`. Use the former to describe feedback and the latter to describe development performance; neither substitutes for the other.

## Controller and executed action

For pre-action reporting age e, SOURCE reference M0f and positive denominator df, the selected recipe uses

\[
q_{t,f}=(\widehat M_{t,f}-M_{0,f})/d_f,\quad
v_{t,f}=q_{t,f}-0.03\,s(e/100)M_{0,f}/d_f,\quad
s(u)=3u^2-2u^3\ \text{on clipped }u\in[0,1],
\]

\[
z_{t+1}=\nu z_t+(1-\nu)q_t,\qquad
\lambda_{t+1}=[\lambda_t+k_I\Delta e\,v_t+k_P(z_{t+1}-z_t)]_+.
\]

The saved settings give `delta_e=1/12`, `tau_epochs=1`, `nu=exp(-1/12)`, `gamma=11.621005062848388`, `kI=0.0012*gamma`, and `kP=10*kI`. The 100-epoch allowance release and 50-epoch LR warmup are complete at epoch 1500. The PI `horizon_epochs: 10` is a gain ratio, not the training horizon or release duration. The legacy `dual_lr` does not tune the active PI branch. The denominator floor scales feedback and never enlarges the bound.

Current detached multipliers contribute to the primal direction

\[
d_t=\operatorname{ConFIG}(g_{\mathrm{State}},g_{\mathrm{Scale}},g_{\mathrm{Shape}})/C_0
+\sum_f\lambda_{t,f}\nabla_\theta\widehat M_{t,f}/d_f.
\]

The implementation clips the combined direction, then applies AdamW with saved moments, LR, decay and parameter state. Only after a successful finite model action does PI commit its already measured **pre-action** risk and advance the accepted-action clock. It does not recompute risk after that action. The true displacement therefore differs from an unmodified negative ConFIG step. The current locations are `fidelity_budget.py:565–610` for fresh selected-family/field rows, `:646–661` for C0 and field composition, `:678–748` for clipping/AdamW/actual-displacement recording, `:811–844` for moving-bound inputs, and `:871–895` for feedback.

The completed R11 TRAIN800 fixed-state mechanism study already addresses whether the field row survives actual optimizer execution. At immutable R10 BaseShape300, ordinary-minus-feedback-disabled finite member-MSE changes on the action draws are negative for every pooled field; the independent latent/complement repeat gives `−0.0001097/−0.0006099/−0.0001031/−0.0002355/−0.0000861` model units squared. Each batch was independently restored, so this is a local action intervention, not an extra learning trajectory or a held-out guarantee. At SOURCE, zero initial multipliers explain the expected equality of the first ordinary and disabled action. Reuse this evidence rather than repeating the intervention for administrative completeness.

The [νPI paper](https://proceedings.mlr.press/v235/sohrabi24a.html) supports treating proportional, integral and filtering choices explicitly; the project retains its epoch-calibrated variant. The [ConFIG paper](https://arxiv.org/abs/2408.11104) concerns its gradient construction and stated optimizer assumptions. Neither gives a hard population cap or a generalization theorem for this sampled field-row/AdamW composition. No demonstrated controller defect here justifies a new gain search, projection, native data-loss replay or automatic LR-decay arm.

## Member error, conditional spread and theoretical correspondence

On the same declared weighted support, the exact finite-J identity is

\[
\frac1J\sum_j\|X_j-Z\|_w^2
=\|\bar X-Z\|_w^2+\frac1J\sum_j\|X_j-\bar X\|_w^2
=\|\bar X-Z\|_w^2+\frac{J-1}{J}\widehat V_J.
\]

This explains why member MSE, ensemble-mean MSE and spread must remain separate. Spread contraction can moderate member risk while mean reconstruction worsens. A fair represented score has its own separation term, so these quantities need not improve together. No field-invariance result or universal incompatibility follows: R11's PH improvement with modest member error is itself a useful measured joint outcome.

Current theory correctly separates conditional predictive laws, population mixtures and within-snapshot spatial occupation (`LPC_THEORY.md` Sections 6–8), and explains finite-query blind spots and finite-error relation tradeoffs. Properness belongs to the declared represented distance with its moment/negative-type conditions, with strict identification requiring more; it does not identify all discarded field information or prove that ConFIG minimizes a scalar score. [Gneiting and Raftery, Sections 4.3 and 5](https://sites.stat.washington.edu/people/raftery/Research/PDF/Gneiting2007jasa.pdf) and [Sejdinovic et al., Sections 2 and 6](https://arxiv.org/html/1207.6076v3) support those boundaries.

One bounded correspondence correction is needed in a later authorized documentation cleanup: `LPC_THEORY.md:464` calls corrected signed mean-risk “current primary feedback”, and `:483` calls its additive mean-risk constraint “the current study”. Those statements describe a historical route, while the R11/R12 candidate uses multiplicative member MSE. Keep the valid derivations and historical identity; label their study scope and point to the actual candidate contract. `POSTTRAINING_STRATEGY.md` already describes member-MSE sampling and ConFIG/AdamW boundaries. This is a wording/source-mapping correction, not a reason to replace the selected risk statistic or reopen the LPC theory.

For a genuine deterministic Senseiver prediction, J1 has zero member-spread term, and member MSE is ordinary physical MSE. Use the existing paired State/Scale/PH paths, with R=0 by definition and A=S. Do not duplicate one deterministic endpoint into J4 and label the copies independent. FFM uses genuine J2 training and J4 assessment. A common frozen observer can display both output types, while each method's improvement is judged against its own SOURCE and its actual output semantics. Stochastic J1 is a different case: one random draw cannot estimate its underlying distribution's pair correction.

## Optional strategy admission after the user's restart clarification

The user permits a fresh post-training start from the completed SOURCE if a better strategy warrants it. That permission does not establish that a reset helps. **Retain the unchanged continuation as the default; admit at most one optional late half-LR refinement on contingent evidence. Do not schedule a fresh SOURCE restart on the current evidence.**

A new CPU summary of the saved selected-arm `logs/epoch_calibrated_pi_updates.jsonl` found 6000 accepted actions during epochs 1001–1500. All three fresh/composed family rows have zero adverse directional signs, and all three families have zero adverse actual-Adam first-order products; the multiplier-weighted field row has negative product with the actual displacement on every one of those actions. Median parameter-displacement norms are 0.025775 and 0.025753 over epochs 1001–1250 and 1251–1500, respectively. The bound journal identity is SHA256 `9dccc14ecf2436ee21c474d74a2a61232f22749ed44b569106a50d55ada3850b`. This is recorded changing-draw TRAIN telemetry, not a fresh finite-step evaluation or proof of descent after each action.

Together with stable late PI ratios around 1.03 and effective fixed-state field feedback, these observations give no demonstrated early-controller/sign defect to repair. Held-out State/Scale attraction improves while separation contracts, even though their sampled TRAIN scores improve. That points to a representation/fidelity/generalization tradeoff, not identified excessive LR. Lower LR could reduce finite-step curvature effects or continued drift, but it is not a proven diversity or generalization remedy. Simply relaxing the member-MSE target to 10.25% is also weakly motivated: the historical 10% MSE route already left held-out State/Scale weak. Keep the selected 3% controller for this bounded candidate.

The only optional strategy proposed here is `Late_HalfLR_MemberMSE03_BaseShape_R12`: restore the actual epoch-1500 model, Adam moments, PI, RNG and cursors into a named child phase and set one constant late LR, `2.5e-5`, instead of `5e-5`; retain all other scientific definitions. This is an explicit optimizer-schedule change, not unchanged resume, and it requires no replay of the early 100-epoch release or SOURCE restart. The original R11 history remains untouched.

Admission can use one bounded TRAIN800 fixed-state action replay, adapting the existing ordinary/disabled-action qualification tool rather than adding a new diagnostic framework. Restore epoch 1500 before each ordinary batch and compare the actual saved-LR action with the half-LR action under identical observations/draws/optimizer state, plus one independent latent/complement draw assessment. Record finite State/Scale/PH A/R/S and field-risk changes beside their first-order products. A credible trigger is repeatable finite-step worsening despite a descent prediction that the half-step materially reduces; broad parameter drift, noise, or a smoother plotted curve is not that evidence. Do not require every field to improve on every action, treat coupled batch outcomes as 800 independent actions, or infer learning efficacy from this replay. If no such useful trigger appears, close this optional strategy and execute the unchanged bounded route.

If admitted, use one substantive 100-epoch comparison before either long continuation: two children of the same epoch-1500 state, savedLR versus halfLR, reach epoch 1600 with matched streams and one matched VALIDATION100 assessment. Select at most one by useful PH/field/State/Scale/task tradeoff and then continue it 400 epochs to 2000. An unresolved practical tie retains the unchanged LR. The local replay establishes a mechanism question; this 100-epoch learning comparison chooses the continuation without demanding an all-family winner or claiming convergence.

This optional design uses 600 FFM learning epochs in total, compared with 500 for the default. At the conservative 95 seconds/epoch, training is 15.8333 versus 13.1944 GPU-hours, an additional 2.6389 hours. Cap the complete optional addition at 4 occupied GPU-hours, with the remaining 1.3611 hours covering the bounded replay, extra generation and failed attempts; budget CPU scoring and result-delivery tail separately. Admit it only through reallocation within the new core budget while preserving an adequate deterministic comparison. It is not a mandatory new arm or permission to expand the campaign automatically.

A mathematically different question about startup release, initialization or TRAIN fitting would require a fresh SOURCE child to identify that changed early trajectory. No current action or generalization evidence selects such a strategy. Fresh 2000 FFM learning alone costs 52.7778 GPU-hours at 95 seconds/epoch, exceeding the proposed 48-hour core. Even a separately proposed 72-hour envelope must include all preparation, strategy selection, Senseiver learning, generation/scoring and failure costs. Permission to consider a restart must not silently create that larger envelope or a base-pretraining campaign.

## Bounded R12 learning and evaluation design

The recommended interpretation of “about 2000 epochs” for the already selected FFM is **continue the exact epoch-1500 state to cumulative epoch 2000**, adding 500 epochs. A fresh 2000-epoch SOURCE run is a different workload and question. The master plan states the cumulative interpretation and its cost explicitly; a later instruction to execute that plan follows it unless the user overrides it. It does not mean another 2000 epochs beyond 1500. The continuation keeps completed warmup/release, Adam/PI/RNG/cursors, references and recording definitions. A real change of mathematical score or optimizer action starts a named phase and loses an “unchanged exact-state continuation” claim. Keep any cleanup small enough that affected values, gradients, complete action and fresh-process save/reload/resume/append can establish the intended correspondence without rebuilding unaffected qualifications.

The measured extension rate is 80.92881 seconds per completed epoch. Another 500 epochs forecasts **11.2401 training GPU-hours**; a conservative 95-second rate gives 13.1944 hours. A fresh 2000 epochs would forecast 44.9605 training GPU-hours before preparation, scoring and failures. The old campaign has only 5.2418 of 48 hours remaining, so neither formal option fits the old balance. The coordinating R12 plan proposes a separate **48 new occupied GPU-hours** for its core scope; it must include cleanup, continuation, deterministic learning, prediction generation, CPU scoring/queue tails and failed attempts. This does not spend the historical R11 balance or launch work. Physical GPU0 and GPU1 are runtime options under the current user preference; the old GPU1-only amendment remains historical. Actual permitted device changes do not alter the scientific contract, and measured hardware differences must be labeled in cost comparisons.

Use cached SOURCE and epoch-1500 evidence as the baseline. Evaluate one predeclared raw output at the endpoint. At most one useful intermediate VALIDATION review, for example epoch 1750, can inspect learning and retention; it must not become a short-horizon universal-efficacy gate. With an otherwise healthy run, reaching the bounded epoch-2000 endpoint answers the authorized question. Loss curves still refresh from recorded history every 10 completed epochs and at review/pause/completion; this adds no prediction or scoring passes.

For each newly assessed checkpoint, generate the matched approximately 10% VALIDATION prediction banks once and reuse them for native physical field errors, complete frozen State/Scale/PH A/R/S, existing location/event/regional diagnostics and figures. Reuse immutable SOURCE transforms and banks when identities match. A terminal TRAIN800 panel is justified by the demonstrated fitting/transfer gap; do not assess TRAIN at every saved checkpoint. Preserve native masks, declared dataset units, selected observer support and all genuine members. Bound CPU concurrency using the existing tools and budget the complete scoring tail; deployment latency/memory studies are outside this decision.

Senseiver should follow as one separately named application of the same scientific method, using its own literal completed SOURCE, genuine J1 paths, matching TRAIN calibration and SOURCE-relative error allowance. Its training schedule and cap belong in the master plan; the FFM epoch-time measurement is not a Senseiver cost forecast. Use a bounded execution/resume check only for the affected J1 path, then an adequate learning horizon. A perfect or locally flat family can yield an exact zero row that current ConFIG refuses atomically: this is a known solver-domain limitation to diagnose if encountered, not permission to add epsilon or silently drop families. Do not launch an extra objective-family or optimizer matrix to establish portability.

Any later long job must follow the [repository monitoring policy](../../../../../../AGENTS.md#mandatory-run-monitoring-policy). A proposed monitor is `Round12_Luna_RunMonitor` with `model: gpt-6-luna` and low reasoning. For the 500-epoch FFM continuation, schedule a useful midpoint observation around 5.62 hours and expected completion around 11.24 hours after launch, revised once from actual permitted observations if needed; prefer process-exit push notification. Do not use per-epoch checks or repeated primary polling. This audit starts no job or monitor.

## TEST exposure and final decision

The completed TEST panel is 100 of 1000 actual TEST frames, `trajectory_000000:9000` through `:9099`, with matched SOURCE/candidate observation/member/query draws and TRAIN-only fitted transforms. Its authorization is explicitly one SOURCE-versus-last@1500 endpoint with `checkpoint_selection:false`, `learning_authorized:false`. It does **not** authorize new TEST checkpoints, fitting, tuning or open-ended access. Preserved older `test_locked:true` artifacts correctly record their older scope; the narrow later authorization supersedes that lock only for the completed fixed assessment.

R12 already knows these TEST results. Do not call the panel untouched, use it to choose between new checkpoints, or promise independent confirmation from rescoring it. Select using declared TRAIN/VALIDATION evidence. One final fixed-endpoint TEST assessment may be proposed as part of a separately authorized execution scope; otherwise stop the new comparison at VALIDATION. If authorized on the same panel, report its exposure and reuse explicitly. No extra TEST work is performed or inferred by this audit.

Use the following decision matrix with field retention as the explicit error allowance and PH as the primary demonstrated utility. State, complete Scale, location, event/regional costs, mean-field error, spread and training cost remain visible components of the judgment. Do not manufacture a scalar objective or require an all-metric winner.

| Measured endpoint outcome | Practical disposition |
| --- | --- |
| Pooled-member RMSE allowance holds; PH benefit is useful; the complete cost/tradeoff vector is acceptable for a PH-focused use | Adopt or retain that scoped candidate and state its remaining State/Scale/task costs. Improvement in all three families is not required. |
| New endpoint offers no worthwhile additional utility over accepted epoch 1500, including an unresolved practical tie | Keep epoch 1500 as the PH reference and close the continuation. A round-number endpoint does not force its adoption or another extension. |
| New endpoint loses acceptable field retention or its PH/task tradeoff is inferior after the adequate bounded horizon | Reject that endpoint/continuation, preserve accepted epoch 1500 and SOURCE, and close the tested route. Do not erase R11's accepted result. |
| Senseiver improves useful observables within its own declared retention/cost allowance | Adopt the deterministic application at that scope; do not claim stochastic uncertainty recovery or universal architecture transfer. |
| Senseiver remains uncompetitive or invalid after its adequate bounded learning/repair allocation | Close that application while preserving the FFM conclusion; one deterministic failure does not invalidate the represented-score framework. |

The master plan should fix its endpoint, maximum cost and practical selection use before launch. This matrix deliberately permits PH-focused success with explicit losses elsewhere and ordinary nonzero field degradation. Additional claims of broad coherence repair require measured support; they are not prerequisites for retaining the already useful candidate.

## Inspectable source identities

Paths below are repository-relative. `cases/turbulent_combustion/runs/coherence_adaptive_repair/round_11` is the existing case-owned alias for raw DATA2 campaign evidence; raw files are not portable publication assets. Hashes identify bytes read in this audit, not a claim that pending working-tree reports are committed at HEAD.

| Input | SHA256 |
| --- | --- |
| `cases/turbulent_combustion/runs/coherence_adaptive_repair/round_11/operations/CoherencePriority_TEST100_v1/Scientific_Disposition_v2.json` | `3675b8bb81e2d75bb04865344d54ffbad2ed26522a38f98eb34cab5185d17ce7` |
| Same operations directory, `authorization.json` | `427ed31be9d4ade6a9e2391fa46f89d4c8ea3b32c3ccfee09c363bbde2d7f167` |
| Same operations directory, `Main_Cached_Arithmetic_v1.json` | `a4f4478c7bd4ffa122bd94f622a10672962a04370e39ab4a2159b0493f73bd7e` |
| `cases/turbulent_combustion/runs/coherence_adaptive_repair/round_11/assessment/Last1500_TEST100_v1/readout.json` | `59a4088e38f84a7b4c7f0aa34d04b25ec677499a9d04c1510fe2550fa2537d4f` |
| Same assessment directory, `panel.json` | `67462c79edc5f10655bbb648cefefc7a055e9f22e94f5e5be8c08f324cb628bc` |
| `cases/turbulent_combustion/runs/coherence_adaptive_repair/round_11/assessment/analysis/Extension1500_LastPreferred_Readout_v1/readout.json` | `41f4148dd667a42fd05aebd839a32b6dc705f681a20d59b5b4dc35eedbe46905` |
| `cases/turbulent_combustion/runs/coherence_adaptive_repair/round_11/assessment/analysis/Extension1500_LastPreferred_v1/transfer.json` | `b598c30c965532444141ccb177903d90bb6fc869cdc30fc129a455d50a948675` |
| `cases/turbulent_combustion/runs/coherence_adaptive_repair/round_11/configs/Progressive100_MemberMSE03_BaseShape.yaml` | `52abd5595270b17763886fd5fe3a55c5932ea625e0f79d769c225b79d549c422` |
| `UpdatePlans/Coherence_Manuscript_Foundation/01_Theory/LPC_THEORY.md` | `0fc1faaa88757d552d3f23800684cb66c7ce6679d9b85e89e8a1102dc17a8de9` |
| `UpdatePlans/Coherence_Manuscript_Foundation/02_Computation/SSS_COMPUTATION.md` | `1eadc7f0e61d8a469d131051900a4eb696662ac557cf92d46b09bb154bd3d9d6` |
| `UpdatePlans/Coherence_Manuscript_Foundation/03_Posttraining/POSTTRAINING_STRATEGY.md` | `f5bb127b3fe9954fb89384216422580a188da5f0e1f6ef873ec983da4bcb82f7` |
| `src/phycoflow_reconstruction/training/fidelity_budget.py` | `d9a63a57b4c4dad2fdd6ad45d59962fcc22613e2281cc0c08dcfd5257efc0bc7` |
| `src/phycoflow_reconstruction/coherence/physical_risk.py` | `8f649c56ab7df36dd027e2b3d1d2da9f566b58540b12d117a3b6044fe528e3e1` |
| Pre-amendment portable `UpdatePlans/_Reports/Coherence_Adaptive_Repair/Round_11_Extension1500/report.md` | `ed97a1785b351a30d200f60015ed2bb1535c16f35d9a239a2ec90822c44ed405` |

Additional inspected inputs are the archived R11 and Extension1500 workplans; `Round_11/evidence/Best_Assessed_Decision_v1.json`; the archived `Round_11_Coherence_Assessment/{WORKPLAN,EXECUTION_STATUS}.md`; Extension1500 portable `engineering_summary.json`, `history_review.json`, `terminal_math_review.json`, `terminal_train_fieldwise_absolute.csv` and `transfer_summary.json`; `docs/{Fidelity_Budget_Posttraining,Coherence_Endpoint_Contracts,Scalable_Anchored_Coherence}.md`; `ModelExplain.md` Sections 7.2–7.4; `training/post_training.py::_load_shared_fidelity_reference`; and `scripts/posttraining/assess_car_round11_test.py`. Primary literature links in the relevant paragraphs were checked during this planning review. No new experiment result is introduced.
