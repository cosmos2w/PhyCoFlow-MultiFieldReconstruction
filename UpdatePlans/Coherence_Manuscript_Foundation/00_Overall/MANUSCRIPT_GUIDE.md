# Reconstructing coupled physical states: background, foundations and manuscript argument

Revised through Round 13; the 26 November conceptual foundation is retained. This is the maintained conceptual guide. Mathematical statements and proofs are in [LPC theory](../01_Theory/LPC_THEORY.md); the attachment review, dated experiment status and implementation identities are in [overall evidence](MANUSCRIPT_EVIDENCE.md); checked primary literature is in [theory evidence](../01_Theory/LPC_EVIDENCE.md). Experimental protocols own their particular observations, risks and budgets.

## Current release and evidence boundary: Round 13

The completed [Round 12 report](../../_Reports/Coherence_Adaptive_Repair/_bk/Round_12/report.md) supports **scoped PH/event enhancement**, with both epoch 2000 outputs inside the five-field 5% pooled-member RMSE point allowance. FFM improves PH11.97% versus SOURCE and event 36.97% versus its 1500 parent; its complete Scale worsens 7.58% and ensemble-mean costs remain. Genuine-J1 Senseiver improves PH6.05%, Scale 11.10% and event 35.20% versus its own SOURCE, while regional error worsens 10.76%. State's small Senseiver gain and FFM's population-sensitive behavior do not establish broad relational repair. This is a common-observer matched development comparison on one physical trajectory, not an architecture ranking. No new TEST was used in R12; the fixed FFM1500 TEST evidence remains separately scoped.

Retain LPC as an assumption-qualified organizing framework and SSS as finite, complementary physical queries. Retain fresh parameter-space family ConFIG plus member-MSE Lagrangian/PI feedback, with the original backbone loss absent. The current training target is 3% SOURCE-relative member MSE; the evaluation allowance is 5% pooled-member RMSE (MSE ratio 1.1025). These are different populations and thresholds, not competing names for one quantity. PI supplies feedback rather than hard validation feasibility. SOURCE/C8, accepted FFM1500 and the original Senseiver 500 decision remain preserved.

R13 qualifies the shared interface and documentation; passing code tests is not new learning evidence. It retains exact kernels and the factored reference executor. FFM's qualified joint executor did not pass the actual Senseiver Shape/action check; Senseiver uses factored execution. R12 rejected optional Scale invariant reuse at 0.3176% matched epoch improvement. CPU persistence pairing and other setup boundaries remain explicit. A new generative adapter needs its own SOURCE law, calibration and capacity evidence; matching an API is not scientific success.

## 1. Scientific background: reconstruct a state that can be used jointly

Sparse measurements constrain only part of a coupled physical state. Temperature, composition, velocity and pressure are nevertheless used together to identify reaction regions, compare spatial scales, locate joint excursions and evaluate field-derived scientific quantities. A reconstruction is useful when these operations remain meaningful on its outputs. Reporting a separate error magnitude for each channel answers an essential accuracy question, but leaves some of these joint questions unresolved at finite error.

The starting point is therefore **finite-error relational ambiguity**. If residuals are $\Delta_a=\widehat z_a-z_a$ and $G_{ac}=\sum_iw_i\Delta_{ai}\Delta_{ci}$, fieldwise squared errors specify $G_{aa}$, whereas a linear coupled-query error is $c^\top Gc$. Off-diagonal residual alignment remains unspecified. For two comparable fields, residuals $(E,E)$ and $(E,-E)$ with $E^2=a^2$ have identical field errors $a^2$, but errors zero and $4a^2$ in the difference query. Nonlinear products, correlations and threshold events introduce their own dependence on alignment, amplitudes and margins. The [finite-error results](../01_Theory/LPC_THEORY.md#7-finite-error-results-for-relationship-queries) give both constructive ambiguity and useful consistency bounds.

This premise is compatible with the value of field accuracy. Fixed Lipschitz queries become accurate as their underlying fields converge; event queries additionally require threshold-margin and support conditions. The scientific opportunity lies in how a finite reconstruction budget is used, rather than in a universal opposition between accuracy and relationships.

Bayesian inverse problems provide a second perspective: sparse observations define a conditional law of possible states, while squared-error-optimal point prediction returns its conditional mean. Nonlinear realization-level relations need not survive conditional averaging. A deterministic endpoint, a conditional sample and the spatial occupation of one snapshot are consequently different objects. [Stuart (2010)](https://doi.org/10.1017/S0962492910000061) supplies the inverse-problem foundation; the present method studies finite scientific observables of reconstruction endpoints.

The central research question is: **can a capable pretrained reconstruction model be refined to improve scientifically useful joint-state observables, while preserving each field under an explicit SOURCE-relative risk allowance and an affordable training cost?** A positive answer requires measured SOURCE-to-child improvement. The premise and the existence of a feasible SOURCE do not establish that a better feasible child exists.

## 2. Positioning across inverse problems, perception and statistical synthesis

[Blau and Michaeli (2018)](https://arxiv.org/abs/1711.06077) provide a useful conceptual precedent: expected distortion and fidelity of the output distribution are distinct criteria. Their perception-distortion function optimizes a full **marginal** distribution discrepancy under one scalar distortion budget. Our question concerns observation-conditioned, finite relational observables under multiple fieldwise SOURCE-relative constraints. Their theorem does not prove a necessary tradeoff in our problem, and a method away from an unknown frontier can improve both quantities.

Conditional perception and posterior-sampling work sharpens the distinction between plausible population outputs and outputs appropriate for the supplied observations. Conditional quality has already been formulated explicitly, for example by [Xu et al. (2023)](https://arxiv.org/abs/2308.08154). Exact full marginal matching together with exact consistency for a deterministic noiseless observation map can even imply the correct posterior; finite SSS agreement and empirical field-risk bounds do not supply those exact premises. The field-law target, represented target and measurement contract must each be named.

Finite statistical reconstruction also has substantial precedent. [Yeong and Torquato (1998)](https://doi.org/10.1103/PhysRevE.57.495) reconstructed random media from morphology statistics; [Jiao, Stillinger and Torquato (2010)](https://doi.org/10.1103/PhysRevE.82.011106) demonstrated geometrical ambiguity of two-point statistics. These works motivate interpretable spatial summaries and their limitations. They preclude a generic novelty claim for reconstructing structures through multiple statistics.

The closest scoring antecedent is [Pic et al. (2025)](https://ascmo.copernicus.org/articles/11/23/2025/): transformation and aggregation of proper scores provide interpretable multivariate verification. This reinforces a central distinction: a score can have a correct population target while providing weak finite-sample sensitivity to a particular scientific error. Our contribution must be the particular physically specified observation design, its connection to coupled reconstruction and the measured constrained intervention, rather than the invention of transformed scoring.

## 3. From a random-field law to finite observations

Let $U$ be a coupled random field, $Y=\mathcal M(U)+\varepsilon$ its measurements, and $Z=\mathcal P U$ the declared grid or cell state. Write

$$
\mu_y^U=\mathcal L(U\mid Y=y),\qquad \mu_y=\mathcal P_\#\mu_y^U,\qquad q_{\theta,y}=\mathcal L(\widehat Z_\theta(y,\xi)).
$$

The continuum law can be described by a law-determining family of linear probes in an appropriate function space; on a finite grid its characteristic function determines the entire grid law. These complete descriptions are conceptual references. The implemented method fixes physically interpretable measurements $\Psi_k$ and compares their pushforward laws $(\Psi_k)_\#q_{\theta,y}$ and $(\Psi_k)_\#\mu_y$, or explicitly declared paired discrepancies. The reduction is

$$
\text{conditional field law}\ \longrightarrow\ \text{declared discretization}\ \longrightarrow\ \text{selected physical measurements}\ \longrightarrow\ \text{trainable scores}.
$$

This is a structured finite observation of random-field agreement. A controlled approximation to a complete consistency functional would additionally require a chosen functional discrepancy and a truncation/error theorem. The current SSS design supplies selected estimands, exact computational identities where available and task-specific bounds; it supplies no general remainder bound for the infinite mixed-statistic hierarchy.

Keep three probability operations separate: conditional variation at fixed observations; variation across observations or snapshots; and spatial pooling within one realized snapshot. Proper conditional scoring averages over representative observation-state pairs. Spatial occupation itself samples locations, not alternative physical states at a fixed observation.

## 4. The role of LPC and the choice of SSS

Under a local exponential-moment assumption, mixed cumulants on a finite grid partition exactly by order, spatial support and participating fields:

$$
K_\nu^\times=K_{\nu,\mathsf L}^\times+K_{\nu,\mathsf P}^\times+K_{\nu,\mathsf C}^\times.
$$

Local contains mixed terms at one site at every admissible order; Pair contains second-order mixed terms at two sites; Collective contains the remaining higher-order mixed terms at multiple sites. Self-field statistics remain separate. The classification gives an orderly way to ask what a chosen observation retains. Its short proof is an exact index partition, rather than a new probability-law uniqueness theorem.

| View | Physical question and retained object | Main limitation |
| --- | --- | --- |
| State | Which values of the different fields occupy the domain together? Use physical-mass occupation quantiles in fixed marginal and mixed directions. | Spatial labels and unqueried dependence directions are lost. |
| Scale | How do signed patterns align in retained spatial bands? Use fixed weighted coefficients and connected-piece means, with declared auxiliary relations. | Excluded modes/support remain unobserved; metric emphasis can hide weak but useful features. |
| Shape | How do selected unary and joint excursions connect, merge or form holes? Use the declared filtration and persistence construction. | Position and unqueried geometry are not determined; raster, boundaries and pairing matter. |

The views overlap. Spectral covariance mixes same-site and distinct-site contributions; signed joint coefficient scores retain more than covariance. Gaussian fields can have rich excursion topology despite having no higher-order cumulants. Thus Shape is not the Collective sector in alternative coordinates. Nonlinear feature generating functions also are not obtained by simply restricting the original linear cumulant source.

The meaningful design principle is the **smallest physically useful observation set with known sensitivities and blind spots**. Its usefulness is assessed through field errors and scientific queries outside optimization. This justifies a finite framework without claiming that three names compress every physical relationship losslessly.

![Three connected layers: finite-error premise and LPC organization, finite SSS computation, and constrained endpoint refinement.](../assets/00_Overall/01_manuscript_architecture.png)

*Figure 1. The three layers have distinct evidence requirements. The LPC-to-SSS arrows represent motivated observable selection; they do not assert sector equality, a complete hierarchy approximation or convergence of the optimizer.* [PDF master](../assets/00_Overall/01_manuscript_architecture.pdf).

## 5. What the conditional feature score establishes

For a fixed finite vector $\Psi$ and its Euclidean distance, the conditional energy score is

$$
S_\Psi(q_y,z)=\mathbb E\|\Psi(X)-\Psi(z)\|_2-\tfrac12\mathbb E\|\Psi(X)-\Psi(X')\|_2,
\qquad X,X'\overset{\mathrm{iid}}\sim q_y.
$$

With finite first feature moments, its expected excess is nonnegative and vanishes exactly when the two **feature laws** agree. The [theory chapter](../01_Theory/LPC_THEORY.md#85-from-feature-generating-functions-to-a-score) derives this through projected indicator probabilities and integrated binary squared error, following the useful organization in the collaborator's attachment. The result is established proper-scoring theory, applied to a declared representation.

Independent members give the fair estimator with attraction $A=J^{-1}\sum_jd(X_j,z)$ and positive separation $R=[J(J-1)]^{-1}\sum_{j<\ell}d(X_j,X_\ell)$; the score is $A-R$. One reference per observation can estimate population conditional performance under appropriate sampling assumptions. It does not reveal each individual posterior, prove generalization of fitted weights or remove dependence between neighboring frames.

Three qualifications directly affect this project. First, strictly proper feature scores identify their respective laws, leaving cross-family dependence unchecked; merely proper scores can leave further equivalences. Second, the current State uses integrated weighted quantiles, while the attachment illustrates finite quantile levels. Third, current Shape uses a finite-angle sliced-diagram SW1 construction and essential births, not the attachment's smoothed Betti vector. Its proper-score interpretation follows the relevant negative-type distance argument, with no blanket strict identification of a joint diagram law. The [attachment review](MANUSCRIPT_EVIDENCE.md#2-review-of-the-collaborator-attachment) records the distinctions.

## 6. Fidelity contract and post-training mechanism

An endpoint includes field normalization, reconstruction solver, latent construction, observation operation and live/EMA choice. A differentiable reconstruction-provider interface allows compatible models to expose this endpoint. Current training updates full model parameters; the provider interface does not imply parameter-efficient adapter tuning. Paired full-state references enter the scores and risk feedback even when the original model-specific training loss is disabled.

Distinguish three population quantities for each field. With conditionally independent model members and reference, let $m_\theta(Y)=\mathbb E[X\mid Y]$ and

$$
\mathcal R_f^{\mathrm{mean}}=\mathbb E\|m_{\theta,f}(Y)-Z_f\|_w^2,\qquad
V_{\theta,f}=\mathbb E\|X_f-m_{\theta,f}(Y)\|_w^2,\qquad
M_f=\mathcal R_f^{\mathrm{mean}}+V_{\theta,f}.
$$

The current primary contract protects expected physical member MSE $M_f$. Its TRAIN estimate averages the squared error over the actual independent members and sampled physical measure; the SOURCE reference $M_{0,f}$ uses the same training law. The field bound is $M_f\le(1+\epsilon_f)M_{0,f}+\delta_f$, with $\epsilon_f=0.03$ and $\delta_f=0$ in the current training profile. R8–9 used 0.10 under their preserved historical protocol. The current held-out point rule is instead $\sqrt{M_f/M_{0,f}}\le1.05$, i.e. an MSE ratio of 1.1025. The positive denominator used to normalize controller feedback does not alter this bound. Matched native VALIDATION uses its own SOURCE reference, physical mask, support and member law. A genuine deterministic provider uses J1; no identical replicas are presented as independent members.

The historical Adaptive Repair Round 7 signed-mean alternative estimates $\mathcal R_f^{\mathrm{mean}}$ with the independent-member correction

$$
\widehat R_f=\|\overline X_f-Z_f\|_w^2-\frac1{J(J-1)}\sum_j\|X_{j,f}-\overline X_f\|_w^2.
$$

For J2 this is the weighted error product; its finite realization can be negative. Round 7 used the additive allowance $R_f-R_{0,f}\le0.10M_{0,f}$ and assessed member MSE separately. This historical signed-risk verdict remains unchanged. Member MSE also penalizes generated variance, as the identity above shows; the conditional-mean versus posterior-draw counterexample in the strategy chapter illustrates a possible tension, not proof that the actual SOURCE is the conditional mean or that the observed spread change has one cause.

The conceptual target is a vector of relational improvements subject to declared field risks. The current solver computes fresh full-parameter State, Scale and Shape gradients, combines them with ConFIG, adds one multiplier-weighted field gradient, and applies clipping and AdamW. Projected PI feedback updates multipliers from the signed difference between measured member risk and its allowance after a successful action; a signed violation is not the historical signed mean-risk estimator. The progressive option filters measured SOURCE-relative drift while its temporary allowance enters the integral error. This construction is generally not the gradient of one scalar loss. Proper family scores, the ConFIG direction and the actual optimizer displacement have different guarantees.

The original native velocity/regression/diffusion loss can define a different experiment, but restoring it is not implicit in this framework or in a theoretical scalar example. Current protocols, metric versions and controller constants are owned by their frozen workplans and receipts. The dated computation/training chapters retain their own historical scope; current status is centralized in [overall evidence](MANUSCRIPT_EVIDENCE.md).

Post-training is motivated by reuse of a capable source and the substantial cost of repeated relationship feedback. The conditional-mean/Jensen example explains why field error and nonlinear relations can differ; it does not prove relationship supervision is useless before a particular accuracy threshold. Earlier from-scratch difficulties are empirical optimization evidence, not a theorem of inevitable local minima. The manuscript should state this distinction explicitly.

## 7. Computation is an independent contribution to assess

Physical measures, fixed geometry, reference transforms and shared spectral statistics should be computed once where their contracts match. Weighted coefficient-space identities can avoid synthesizing node fields without changing a score. Persistence pairing can be shared within an endpoint/query, while live critical values retain gradients. Prediction banks are generated once per required checkpoint/panel/member/support contract and reused across metrics and figures.

Endpoint-adjoint factoring computes descriptor cotangents first and parameter rows through the model second. It preserves parameter-space ConFIG when all dependencies and member branches are included. VJP chunking, within-rollout static-feature caching and activation checkpointing trade memory for recomputation. This differs from stale gradients, reduced scientific exposure or output-space ConFIG.

The Adaptive Repair Round 7 package has measured mature-epoch execution savings with a substantial memory increase, and Round 8 separately measured a matched first-epoch retention check. These are qualified package-level results with finite-precision trajectory differences, not two cumulative speedups. Such a result can justify an execution option independently of model replacement. A total post-training efficiency claim still needs all preparation, failures, training, generation and CPU scoring costs; a speedup over training the source from scratch requires a separate matched comparison.

## 8. Contribution and manuscript sequence

The strongest candidate contribution is an observation-conditioned framework that makes relational reconstruction targets explicit, organizes their design through LPC, gives each finite observation a mathematically defined score, and tests whether an existing model can improve useful relations under per-field SOURCE-relative safeguards. The precise query construction, differentiable implementation, measured compute tradeoff and successful scientific intervention can each contribute at their demonstrated scope.

The evidence requirements are correspondingly distinct. Exact classification and score results remain valid independently of learning efficacy. Physical usefulness of the chosen SSS package requires complementary sensitivity and withheld-task evidence. A model-enhancement claim requires acceptable native-field retention and worthwhile held-out utility. Cross-model interfaces do not establish cross-system scientific success. If the bounded candidate fails, retain the valid mathematics and execution findings while closing its replacement claim; those findings alone cannot support an abstract promising effective repair.

| Paper part | Main question | Minimum useful evidence |
| --- | --- | --- |
| Background | What scientific information is missing from finite field-error summaries? | Residual alignment construction and a clearly labeled learned example with field errors visible. |
| Foundations | What is exact, and what is selected for computation? | LPC assumptions/partition, conditional pushforwards, score derivation, consistency and blind spots. |
| Method | How do fixed physical measurements affect a pretrained endpoint while protecting fields? | Actual score/risk definitions, live-member derivatives, solver composition and frozen references. |
| Results | Does the intervention deliver useful repair? | Matched SOURCE/child fieldwise, relational and unoptimized-task effects, learning ages and uncertainty. |
| Cost and scope | What benefit is worth its expense, and where does it apply? | Complete execution/package costs, memory, negative outcomes and tested portability. |

Concentrate the main paper on this chain. Put extended mathematical proofs, source identities, estimator details and unsuccessful alternatives in the supporting material. Additional controls should resolve an explicit attribution or applicability claim, rather than form a mandatory optimizer tournament.

## 9. Central wording and reading contract

Suggested central statement: “At finite reconstruction error, fieldwise error magnitudes leave specified joint-state query errors undetermined. We organize coupled statistics through an assumption-qualified Local–Pair–Collective hierarchy, construct complementary finite State, Scale and Shape observations, and study constrained post-training that improves their scientific utility while preserving each reconstructed field.”

The abstract can now report PH/event improvements under a declared field-error allowance for FFM and Senseiver, while stating the remaining Scale, ensemble-mean and regional costs. It should not claim all-family improvement, general posterior recovery, or cross-system validation. The eventual abstract should append only completed and qualified outcomes. Use “physically interpretable relational consistency” with the actual observable stated. Governing-equation, conservation, causal and temporal claims require their own independent measurements. The current background establishes a useful scientific question; experiments decide whether this particular computational answer succeeds.

Figure index: Figure 1, manuscript architecture, `assets/00_Overall/01_manuscript_architecture.png` and its separately linked PDF master. Existing figure bytes are preserved by this revision.
