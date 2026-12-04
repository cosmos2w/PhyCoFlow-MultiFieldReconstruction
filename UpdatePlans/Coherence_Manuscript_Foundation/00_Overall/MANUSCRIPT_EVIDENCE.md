# Manuscript evidence, collaborator review and current scientific scope

Current-method status revised 28 November 2026. Companion to [MANUSCRIPT_GUIDE.md](MANUSCRIPT_GUIDE.md). The [theory evidence](../01_Theory/LPC_EVIDENCE.md) contains the annotated primary literature and proof-to-implementation distinctions. Dated intermediate observations below remain historical records; the completed Adaptive Repair Round 7–9 decisions are summarized in Section 5. Current experiment identities are taken from published reports and sealed decisions, rather than planning-page status banners.

## Current release and evidence boundary: Round 13

The completed [Round 12 report](../../_Reports/Coherence_Adaptive_Repair/_bk/Round_12/report.md) supports **scoped PH/event enhancement**, with both epoch 2000 outputs inside the five-field 5% pooled-member RMSE point allowance. FFM improves PH11.97% versus SOURCE and event 36.97% versus its 1500 parent; its complete Scale worsens 7.58% and ensemble-mean costs remain. Genuine-J1 Senseiver improves PH6.05%, Scale 11.10% and event 35.20% versus its own SOURCE, while regional error worsens 10.76%. State's small Senseiver gain and FFM's population-sensitive behavior do not establish broad relational repair. This is a common-observer matched development comparison on one physical trajectory, not an architecture ranking. No new TEST was used in R12; the fixed FFM1500 TEST evidence remains separately scoped.

Retain LPC as an assumption-qualified organizing framework and SSS as finite, complementary physical queries. Retain fresh parameter-space family ConFIG plus member-MSE Lagrangian/PI feedback, with the original backbone loss absent. The current training target is 3% SOURCE-relative member MSE; the evaluation allowance is 5% pooled-member RMSE (MSE ratio 1.1025). These are different populations and thresholds, not competing names for one quantity. PI supplies feedback rather than hard validation feasibility. SOURCE/C8, accepted FFM1500 and the original Senseiver 500 decision remain preserved.

R13 qualifies the shared interface and documentation; passing code tests is not new learning evidence. It retains exact kernels and the factored reference executor. FFM's qualified joint executor did not pass the actual Senseiver Shape/action check; Senseiver uses factored execution. R12 rejected optional Scale invariant reuse at 0.3176% matched epoch improvement. CPU persistence pairing and other setup boundaries remain explicit. A new generative adapter needs its own SOURCE law, calibration and capacity evidence; matching an API is not scientific success.

## 1. Evidence identity and reading rules

The previous four maintained files were consolidated on 6 November. Their pre-revision bytes, the supplied three-page `method.pdf`, extracted text and a hash inventory are retained in the 26 November revision archive (historical local locator: `../_archive/20261126_background_theory_revision/README.md`). The attachment SHA-256 is `9d18198bc35584631be3276f94a54e88b1617605d47ec0c844571732009ec7a6`. Its PDF metadata records 17 November creation; this is a document timestamp, not evidence of experimental completion. All three pages were read as extracted text and inspected as rendered pages.

The 26 November review base was branch `Coherence_Adaptive_Repair`, HEAD `b5bbf8fce710746295853841473596c9832e290a`, with concurrent Round 7 changes. The later current-method update preserves the six pre-edit files in the 28 November archive (historical local locator: `../_archive/20261128_round10_method_status/README.md`); its SHA-256 manifest identifies those bytes. This documentation update changes no model, training configuration, metric definition, run, checkpoint or frozen report.

Repository-relative paths shown in code below are **local evidence locators**, based at the project checkout. They are not portable publication dependencies of this legacy DATA2-backed foundation. Internal chapter, figure and archive links stay relative within this collection. An export/render check verifies the revised reading files and included internal dependencies; it does not turn the whole legacy research collection into a Git publication.

## 2. Review of the collaborator attachment

The attachment is a useful compact mathematical exposition. Its strongest improvement is the chain **conditional field law → fixed feature law → projected event probabilities → trainable proper score**. Its first figure correctly distinguishes pooling columns for State, signed row projections for Scale, and adjacent-site joint excursions for Shape. The six-site example has coefficients $1/6$ and $-1/6$ and two joint components under the stated equal weights and threshold. This is a schematic, not an empirical result.

| Attachment content | Assessment | Decision for the foundation |
| --- | --- | --- |
| Conditional law given sparse observations, with one reference per observed pair | Sound formulation, provided observation and latent/reference independence are explicit. | Retain and connect to the Bayesian inverse-problem context. |
| $K_\nu(\Psi,g)=\log\mathbb E_\nu e^{g^\top\Psi(Z)}$ | Identifies a feature law under its local exponential-moment assumption; nonlinear features are not a linear restriction of the original field CGF. | Retain as an optional description; add characteristic functions and bounded indicators so scoring needs only first feature moments. |
| State vector at finitely many quantile levels | A legitimate fixed observation, with a new level grid and weights. | Describe as an illustrative discretization; do not equate it with current exact integrated weighted-quantile distance. |
| Signed band coefficients and connected-piece means | Fixed transforms are linear and physically interpretable; $K_{A_\#\nu}(g)=K_\nu(A^\top g)$ is correct. | Retain, including units, mass convention, positive scales, omitted modes and piece means. |
| Smoothed Betti values sampled at fixed thresholds | Gives an explicit finite Euclidean vector, but loses birth-death pairing and differs from current sliced-diagram Shape. | Keep as a theoretical alternative; no replacement of current Shape or claim of equivalent information/computation. |
| Integrated projected Brier score equals energy score | Correct with uniform sphere probability, its dimension constant and finite first moments. | Include a complete proof, attribute established scoring/Cramer-Wold foundations, and limit identification to the scored feature law. |
| Fair finite-member estimator | Correct coefficient $1/[J(J-1)]$ for unordered pairs; both endpoints need gradients. | Retain genuine conditional member independence and attraction/separation recording. |
| One reference per observation proposition | Correct for fixed parameters/features, integrability and IID pairs or independent state clusters. | Retain; distinguish actual trajectory dependence, reused panels and fitted-parameter generalization. |
| Positive weighted sum of three scores | A valid scalar alternative, with agreement of individual feature laws as its zero-excess target. | Explain cross-family dependence blind spots; do not claim it is the current ConFIG update. |
| Optional velocity supervision and empirical-minimizer inequality | Define a different training recipe and a conditional empirical-risk argument. | Do not add native supervision or assert convergence of current ConFIG/AdamW/PI from that argument. |

Two mathematical points deserve emphasis. The first derivative of an **indicator's** generating function is an event probability; it can encode nonlinear information about the original field despite being first order in that new observable. The second is that separate family-law agreement does not imply agreement of their joint feature coupling. The attachment correctly notes this; the formal chapter now gives a concrete witness.

The smoothed-Betti distinction is material. Barcodes $\{[0,2),[1,3)\}$ and $\{[0,3),[1,2)\}$ have the same entire smoothed Betti curve for every smoothing width, although their diagrams differ. This is already a loss before finite threshold sampling. It is a valid simplification only when that retained information is the intended scientific question.

The attachment's uniform empirical-risk bound is algebraically valid if the fitted parameter is an approximate minimizer of its declared scalar objective. Uniform convergence, optimization error and attainable target laws are additional assumptions. Current training has neither that scalar objective nor a demonstrated optimization/generalization theorem. The exposition should not turn those assumptions into a claimed result.

## 3. Claim-to-evidence ledger

| Claim | Current support | Practical scope |
| --- | --- | --- |
| Field-error magnitudes leave some relationship errors undetermined at finite distortion | Exact residual-Gram identity, equal-error/equal-marginal construction and strict-order reversal; protected premise examples | A possibility and mechanism, not a prevalence estimate or necessary accuracy-coherence conflict. |
| LPC organizes mixed field statistics exactly | Finite-grid disjoint partition under local exponential moments and absolute convergence | Organization of a local expansion; no automatic SSS sufficiency, continuum remainder or PDE certificate. |
| Fixed feature scores can target conditional distributions | Energy-score proof and fair estimator; one-reference population argument under stated sampling assumptions | Identifies the represented target, not omitted field information or every posterior from a finite panel. |
| SSS is physically useful and complementary | Controlled sensitivities, known invariances and frozen learned premise examples | Requires actual task utility; scalar or represented-law improvement alone is insufficient. |
| Current primary fidelity feedback is meaningful | Expected physical member-MSE contract and matched training-law SOURCE reference | Separate from historical signed mean-risk, finite ensemble-mean MSE, native assessment and conditional spread. |
| Adaptive Repair yields useful morphology under a field allowance | R9 two-seed PH gains; R11 fixed 1500 TEST support; R12 FFM and genuine-J1 Senseiver PH/event gains at 2000 under the 5% RMSE point allowance | Scoped PH/event research selections; no all-family, posterior-calibration, cross-system or SOURCE-replacement claim. |
| Reorganized backward computation can be cheaper | Round 7 balanced restored mature-epoch comparison and Round 8 matched first-epoch check | Adopt the qualified factored package where memory permits; its speed and memory figures are not cumulative and floating-point trajectories need not match bitwise. |
| The framework is broadly effective | Generic metadata/provider mechanics and multiple scoped historical implementations | Interface reuse is established more strongly than cross-system efficacy. |

## 4. Current mathematical and implementation correspondence

| Object | Repository-relative source | Current interpretation |
| --- | --- | --- |
| State | `src/phycoflow_reconstruction/coherence/state_compute.py` | Physical-mass weighted occupation quantiles, conditional fair distance and fixed marginal/mixed directions; no spatial positions. |
| Joint signed Scale | `src/phycoflow_reconstruction/coherence/families/multiscale_spectrum/losses.py` and `coherence/query_runtime.py` | Fixed weighted retained coefficient/mean embedding; Euclidean joint score and explicitly separate auxiliary blocks. |
| Current fair Shape | `src/phycoflow_reconstruction/coherence/shape_compute.py` and `coherence/families/topology/persistence.py` | Pooled fixed transform/scales; finite-angle cross-diagonal SW1 and fixed-count essential births; differs from legacy target-normalized paired Shape and finite Betti vectors. |
| Member risk and quadrature | `src/phycoflow_reconstruction/coherence/physical_risk.py` and `training/fidelity_quadrature.py` | Current member MSE and historical signed independent-member correction are distinct; selected/complement inclusion weights and endpoint identity are part of the declared training law. |
| Actual parameter update | `src/phycoflow_reconstruction/training/fidelity_budget.py`, `multitask.py` and `scalable_runtime.py` | Three fresh parameter rows, pinned ConFIG, separate weighted field row, clipping/AdamW and projected PI. |
| Endpoint differentiation | `src/phycoflow_reconstruction/training/post_training.py` and `rollout.py` | Live reconstruction endpoints/adjoints, structural zero branches and exact derivative factoring at the declared boundary. |

Within the last four table rows, shortened paths inherit `src/phycoflow_reconstruction/`; all full identities are in the revision receipt. The attachment's scalar optimizer and smoothed-Betti Shape are mathematical options, not descriptions of these implementation files. This revision adds the SW1 absolute-feature derivation in theory Section 8.9 without changing runtime behavior.

The original `858f7cd` implementation inventory remains in the preserved pre-revision companions. It describes that historical code, including equal-node State and older Shape variants. The old **CoherenceComputeEnhancement Round 1** admission trial launched no learning; the later **Coherence Adaptive Repair Round 1** completed trained trajectories. Campaign names must accompany ambiguous round numbers.

<a id="5-saved-learning-evidence-through-the-round-7-matched 100-review"></a>

## 5. Saved learning evidence and completed Adaptive Repair decisions

The following locators refer to ordinary selected reports under `UpdatePlans/_Reports/Coherence_Adaptive_Repair/`, except where the raw case-owned assessment is explicitly named. They are existing evidence, not measurements performed for this documentation task.

| Campaign | Decisive result | Retained interpretation |
| --- | --- | --- |
| Adaptive Repair Round 1 | Expanded observables improved raw event-area CRPS by 24.69% versus C8 but raw Scale worsened 6.25% versus SOURCE | Specific scientific gain with an uncompetitive overall tradeoff; no promotion. Locator: `_bk/Round_1/report.md`. |
| Adaptive Repair Round 2 | A Senseiver residual passed field safeguards and improved SSS, yet worsened regional and event utility | SSS improvement does not determine downstream usefulness. Locator: `_bk/Round_2/report.md`. |
| Adaptive Repair Round 3 | SOURCE-scaled feedback improved State/Shape and pressure retention, while four field conditions, Scale and the regional task failed | Better scaling did not solve joint repair. Locator: `_bk/Round_3/report.md`. |
| Adaptive Repair Round 4 | A feasible finite teacher worsened all independent TRAIN replay scores; students were not launched | Feasibility alone does not imply effective optimization. Locator: `_bk/Round_4/report.md`. |
| Adaptive Repair Round 5 | Native-plus-SSS/local-filter recipes failed field and Scale retention at the 100-epoch substantive review | Rejected those recipes, not the repaired SSS-only constrained mainline. Locator: `Round_5/report.md`. |
| Adaptive Repair Round 6 | At epoch 500, Shape changed by -0.31061 units, Scale by +0.22354, regional utility by -0.60547; four native signed-field allowances failed | Learned component gains, no acceptable replacement. Locator: `Round_6/report.md`. |
| Round 6 Scale supplement | Complete Scale improved TRAIN but deteriorated VALIDATION under aligned definitions; complement feedback gave local field gains, selected phase epoch 225 still failed | Definition mismatch and immediate wrong-way Adam actions do not explain away transfer failure. Locator: `Round_6/Scale_Alignment_Followup/report.md`. |

The previous Scale decomposition also showed a within-TRAIN tradeoff: log-power improvement compensated for joint/signed/correlation deterioration. This motivates the new joint-anchor objective, without proving an individual auxiliary caused the failure or that the replacement geometry will generalize. The complete block audit is `UpdatePlans/_Plans/Coherence_Adaptive_Repair/Round_7/evidence/SCALE_AND_COST_AUDIT.md`.

At Round 7 matched 100, both arms share the corrected training-law reference and matched streams. The reused VALIDATION100 differences versus SOURCE below use frozen TRAIN units; negative score changes favor the child:

| Arm | State | Complete expanded Scale | Raw joint Scale | Shape |
| --- | ---: | ---: | ---: | ---: |
| Composite Scale control | -0.1051 | +0.1918 | +0.3529 | -0.2794 |
| Joint Anchor Scale | +0.07553 | +0.1526 | +0.3049 | -0.2923 |

At the historical matched 100 review, the joint arm's relative Scale/Shape advantages have paired intervals spanning zero and its State is worse; all five native signed-field allowances fail. Its member-MSE point ratios remain within 1.10 and observed-temperature sensors are preserved. The sealed decision continued unchanged Joint Anchor from 100 to 500 to test active-feedback recovery while Composite closed at 100. Joint 500 versus Composite 100 is unequal exposure, so it is not a matched 500-epoch treatment effect.

Raw local locators: `cases/turbulent_combustion/runs/coherence_adaptive_repair/round_7/assessment/Matched100_Decision_Readout_v1/readout.md`, `assessment/Matched100_Continuation_Diagnosis_v1/diagnosis.md`, and `operations/learning_review_epoch_100.md`; shortened paths inherit that campaign root. Unoptimized tasks were withheld from this continuation choice. VALIDATION is repeatedly used for development/selection; condition-bootstrap intervals do not provide independent training-trajectory confirmation.

The completed Adaptive Repair Round 7 continuation rejected the tested joint-anchor recipe as a useful Scale/field repair: at age 500 complete expanded Scale changed +0.06386 and raw joint Scale +0.32345 versus SOURCE in frozen TRAIN units, while four of five historical signed-field allowances failed. Shape and the reserved event score improved, but SOURCE/C8 remained the operational reference. This is a bounded result for the tested recipe and signed-risk contract, not a universal failure of joint energy scores. Evidence locator: `UpdatePlans/_Reports/Coherence_Adaptive_Repair/Round_7/report.md`.

Adaptive Repair Round 8 compared two fresh-SOURCE member-MSE recipes at age 100. Both passed all five native member-MSE point limits, PH fair scores improved 10.64% and 10.19%, and complete fair Scale worsened 5.40% and 5.47%. The positional half-sum package had no clear location advantage, and both learning arms closed at 100; the prior signed-risk verdict was not rewritten. The qualified member-MSE/J1/JN and spatial-support interfaces and optional positional observer were retained. Evidence locator: `UpdatePlans/_Reports/Coherence_Adaptive_Repair/Round_8/report.md`.

Adaptive Repair Round 9 retained StaticBudget BaseShape at age 300 as a PH-focused research recipe: fair PH improved 12.95% and 13.36% across two training seeds while all five member-MSE point limits passed. Progressive allowance release reduced early field-drift area in both seeds but did not establish consistent mature superiority. Complete fair Scale was adverse at terminal endpoints, positional advantage was inconsistent, and unoptimized task outcomes did not establish broad utility. SOURCE/C8 remains operational; TEST remained locked. The fixed VALIDATION100 panel is reused development data from one correlated trajectory, and the second training seed is not a second physical regime. Evidence locator: `UpdatePlans/_Reports/Coherence_Adaptive_Repair/Round_9/ROUND9_REPORT.md`.

### R10–R13 completed synthesis

| Round | Question answered | Retained finding and limit |
|---|---|---|
| R10 | Do progressive/positional recipes improve with 1000 epochs? | Both field point limits passed; positional gains remained unestablished. Adopt qualified scheduling/recording changes, preserve the scoped earlier selection. |
| R11 and authorized 1500 extension | Can tighter TRAIN feedback sustain useful PH gains? | CO recovered late; fixed 1500 PH gain was supported on TEST with every field within the later accepted 5% pooled-member RMSE allowance. Old 3%/5% MSE rejection is preserved as a superseded interpretation, not erased. |
| R12 | Does the constrained method retain useful behavior at 2000 and transfer to genuine deterministic J1? | Both selected for scoped PH/event research; FFM Scale/mean costs and Senseiver regional cost remain. The two models have own SOURCE references and a common fixed observer. |
| R13 | Can collaborators use/test the actual shared contracts without combustion-specific assumptions? | Portable 3% profile, resolved PI clock, C-field/geometry/CUDA regression tests, cached visualization, current manuscript publication and historical reading archive. These are implementation results, not additional learning. |

All R1–R12 reviewed publications are indexed under the [closed report collection](../../_Reports/Coherence_Adaptive_Repair/README.md). Original raw evidence and decisions remain fixed; R13 changes navigational reading paths only.

## 6. Current fidelity-reference and computation evidence

Round 7 refitted SOURCE $R_0/M_0$ on reproducible TRAIN800 conditions under training observations, independent J2 members, Q4096 selected support and the rotating 512-point complement. It separately retains native J4/T256 assessment denominators. The fixed joint-gradient magnitude fit gives kappa = 1.058431995668058. A single real-input fixture found selected/native and complement/native common-point errors within declared tolerance; that is a bounded operator check, not a population support-invariance theorem. An inherited old scale defect was corrected before formal learning, with attempts retained.

Local locators within the Round 7 campaign: `assessment/TrainingLaw_Reference_Readout_v1/calibration_readout.json`, `runs/qualification/Support_Consistency_v1/receipt.json`, and `operations/Reference_Scale_Correction_v1.json`. The framework now distinguishes the corrected training reference from the prior supplement's mismatched reference law; that old issue must not be reported as still unaddressed or asserted to be the cause of held-out failure.

Four balanced, separately restored mature composite-objective epochs with active field feedback measured mean epoch spans 143.273 s for separate execution and 86.011 s for the factored chunk-two/static-feature-cache/checkpoint package, a 39.967% reduction. Peak allocation rose 17.85 to 37.02 GiB and reservation 21.76 to 41.97 GiB on the same RTX 6000 Ada device. The result supports a useful execution option where capacity permits; it does not isolate factoring alone. Same-state gradients are close, but separately executed 12-action trajectories diverged, so trajectory identity is unestablished.

The two objective paths also passed real fresh-process one-epoch save plus one-epoch resume scientific-state/history checks in the saved preparation receipt. The completed Round 7 report records inclusive occupied cost, failures and assessment scope. Round 8's separate matched J2/B64 first-epoch check measured 137.210 versus 83.499 seconds per epoch, with allocated memory increasing from 17.834 to 36.995 GiB. It supports retention of the package and is not an additional gain over the Round 7 mature-state measurement. Earlier batched-VJP and grouped-query results have their own scopes; lower query variance or a faster isolated callback is not an end-to-end acceleration claim.

Local locators: `assessment/Balanced_Mature_Executor_Engineering_Readout_v1/ENGINEERING_READOUT.md` and `assessment/Terminal_Preparation_Readout_v2/preparation.md` under the same campaign. No active-run monitoring was performed for this documentation revision.

## 7. Protected premise evidence and scientific claim priorities

The existing V5.1 report (historical local locator: `../Premise_Visualization_Study/V5_1/REPORT.md`), metric definitions (historical local locator: `../Premise_Visualization_Study/V5_1/METRIC_DEFINITIONS.md`) and stored cohort outcomes (historical local locator: `../Premise_Visualization_Study/V5_1/analysis/cohort_outcomes.json`) retain their original estimators, endpoints and exposed cohort. Their overlapping comparisons are descriptive premise evidence. Their equal-node occupation, conditional curves, own-rank histograms, native spectral diagnostics and threshold components cannot be relabeled as the current conditional score or independent confirmation. This revision preserves their files.

For an effective-repair paper, use the completed native field, complete relational and unoptimized-task effects to present the bounded PH-focused result and its adverse tradeoffs. The qualified executor is retained where its memory cost is acceptable; the tested joint-anchor Scale recipe was closed, and SOURCE/C8 remains operational. Generic adapters, properness and passed recovery checks cannot substitute for a broader scientific-utility result.

If a worthwhile intervention is established, select the minimum additional comparisons needed for attribution and portability: a relevant native-continuation or same-start alternative for a concrete mechanism claim, and an actually different physical/model setting for breadth. These are future claim-driven studies, not new launches authorized by this document. Full-population evaluation and TEST access are not inferred from manuscript preparation; the project's matched approximately 10% per-needed-split rule remains in force.

## 8. Revision and validation record

The 26 November revision archive (historical local locator: `../_archive/20261126_background_theory_revision/README.md`) and its manifest preserve the four input files and collaborator attachment. Its validation receipt under `_validation/20261126_background_theory_revision/` records hashes, two-file chapter structure, mathematical arithmetic checks, local links/fragments, math rendering and inherited PNG/PDF decoding. The 28 November archive (historical local locator: `../_archive/20261128_round10_method_status/README.md`) preserves the six files preceding the current-method correction. This source revision does not create a formal research-report PDF or alter the protected premise library.

The 6 November archive and its receipts remain historical records. Its validator hard-codes the old output/date, so it is not rerun in a way that overwrites those receipts. The present checks use a separate dated validation directory. No runtime source or experiment state is changed, and the foundation remains local research material under its established maintenance convention.
