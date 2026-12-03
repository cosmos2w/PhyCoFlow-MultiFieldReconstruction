# Coherence-guided post-training

## Current release and evidence boundary: Round 13

The completed [Round 12 report](../../_Reports/Coherence_Adaptive_Repair/_bk/Round_12/report.md) supports **scoped PH/event enhancement**, with both epoch 2000 outputs inside the five-field 5% pooled-member RMSE point allowance. FFM improves PH11.97% versus SOURCE and event 36.97% versus its 1500 parent; its complete Scale worsens 7.58% and ensemble-mean costs remain. Genuine-J1 Senseiver improves PH6.05%, Scale 11.10% and event 35.20% versus its own SOURCE, while regional error worsens 10.76%. State's small Senseiver gain and FFM's population-sensitive behavior do not establish broad relational repair. This is a common-observer matched development comparison on one physical trajectory, not an architecture ranking. No new TEST was used in R12; the fixed FFM1500 TEST evidence remains separately scoped.

Retain LPC as an assumption-qualified organizing framework and SSS as finite, complementary physical queries. Retain fresh parameter-space family ConFIG plus member-MSE Lagrangian/PI feedback, with the original backbone loss absent. The current training target is 3% SOURCE-relative member MSE; the evaluation allowance is 5% pooled-member RMSE (MSE ratio 1.1025). These are different populations and thresholds, not competing names for one quantity. PI supplies feedback rather than hard validation feasibility. SOURCE/C8, accepted FFM1500 and the original Senseiver 500 decision remain preserved.

R13 qualifies the shared interface and documentation; passing code tests is not new learning evidence. It retains exact kernels and the factored reference executor. FFM's qualified joint executor did not pass the actual Senseiver Shape/action check; Senseiver uses factored execution. R12 rejected optional Scale invariant reuse at 0.3176% matched epoch improvement. CPU persistence pairing and other setup boundaries remain explicit. A new generative adapter needs its own SOURCE law, calibration and capacity evidence; matching an API is not scientific success.

The protected field risk averages member squared errors on the declared physical measure and then pools conditions. Each source supplies its own matched TRAIN reference and source-dependent calibration. Selected SSS support and fresh fidelity complement are separate; support weighting, member law, masks and decoded units are scientific definitions. A fixed observer permits comparison without candidate-specific refitting. Genuine J1 uses the same descriptor distance with separation zero, not duplicated stochastic members.

Progressive allowance release remains optional startup protection; it is not universally best. BaseShape is the R12 selected package. Positional Shape remains an explicit research option inside the Shape row, with its original query/raster semantics and mixed utility evidence. No fourth family or new native loss is added.

**Purpose.** Refine a pretrained multi-field reconstruction model so that its outputs better reproduce scientifically meaningful relationships while retaining a declared level of fieldwise accuracy. This chapter formulates the scientific problem and the implemented optimization interface. The [evidence companion](POSTTRAINING_EVIDENCE.md) records implementation boundaries, completed results, the planned evaluation, and open questions. It should be read together with the [LPC theory](../01_Theory/LPC_THEORY.md) and [SSS computation](../02_Computation/SSS_COMPUTATION.md).

## 1. From a joint-state question to a refinement problem

Sparse observations rarely determine every feature of a coupled physical state. A reconstruction may have useful pointwise accuracy yet miss the combinations, spatial scales, or structures by which fields organize together. The Local–Pair–Collective (LPC) framework motivates examining the joint state at several levels; State, Scale and Shape (SSS) provide finite, computable views of that information. These views overlap and leave information out: they are useful scientific queries, not an exact implementation of the LPC cumulant sectors or a complete description of a conditional field law.

A pretrained model supplies a capable starting point. Post-training asks whether it can improve selected SSS queries without an unacceptable loss of reconstruction fidelity in any field. This produces an interpretable trade-off: scientists specify what they want to improve and how much fieldwise error they will tolerate; the optimization method supplies adaptive feedback. Pretraining reuse is a practical hypothesis, not a proof that post-training is better than training from scratch or that a satisfactory solution lies near the starting model.

The interface is **data-derived and does not require explicit PDE residuals**. The choice of states, scales, geometry and structures is still physically motivated. Agreement with finite descriptors does not establish a governing equation, causality, temporal validity or correct behavior outside the reference regime. The proposed contribution is the coupled-field query and fidelity interface, not Lagrangian optimization by itself.

![A pretrained reconstruction endpoint supplies SSS descriptors and per-field risks, which provide feedback to the child while SOURCE remains fixed.](../assets/03_Posttraining/01_feedback_interface.png)

*Figure 1. Observations feed a common reconstruction endpoint; paired targets enter only the subsequent feedback. The trainer uses sampled model-unit risk violations, while separate native assessment checks the scientific per-field risk bounds. Adaptive feedback does not enforce those bounds at every optimizer update.* [PDF master](../assets/03_Posttraining/01_feedback_interface.pdf).

## 2. Reconstruction, observables and the reason for a separate constraint

Use the shared [theory notation](../01_Theory/LPC_THEORY.md): $U=(U_a)_{a=1}^{C}$ is the coupled field on $\Omega$; $Z=\mathcal{P} U$ is its finite-grid representation; and $Y=\mathcal{M}(U)+\varepsilon$ is the partial observation. At an observed value $Y=y$, the target conditional law is $\mu_y=\mathcal{L}(Z\mid Y=y)$. A differentiable model produces $\widehat{Z}_\theta(y,\xi)$ with conditional law $q_{\theta,y}$; deterministic models ignore $\xi$. The immutable starting parameters are $\theta_0$. Here $C$ is the number of fields, $B$ the number of conditions in a minibatch, $J$ the number of conditional draws and $M$ the number of retained spectral modes. Bold $\mathbf{M}$ denotes a mass matrix and $Q=\operatorname{diag}(w_i)$ a normalized quadrature matrix; neither is a draw or mode count.

A conditional-mean example explains why a separate relationship query can matter. For $m_y=\mathbb{E}[Z\mid Y=y]$ and a deterministic estimator $v(y)$ with finite second moment,

$$
\mathbb{E}[\|Z-v(y)\|^2\mid Y=y]
=\mathbb{E}[\|Z-m_y\|^2\mid Y=y]+\|m_y-v(y)\|^2.
$$

Thus the best squared-error point estimate is the conditional mean. But a nonlinear descriptor generally satisfies $\Psi_k(m_y)\ne\mathbb{E}[\Psi_k(Z)\mid Y=y]$. For example, if equally likely states are $(S,S^2)$ with $S=\pm1$, their mean $(0,1)$ violates the relation $Z_2=Z_1^2$ followed by each realization. A signed Jensen inequality needs a convex scalar function; arbitrary nonlinear or vector-valued descriptors have no universal sign. The example motivates measuring relationships separately; it neither proves every mean reconstruction is incoherent nor guarantees a refinement will repair it.

For a generative reconstruction $X\sim q_{\theta,y}$ independently paired with $Z\sim\mu_y$ conditional on $y$,

$$
\mathbb{E}[\|X-Z\|^2\mid y]
=\|\mathbb{E}[X\mid y]-m_y\|^2
+\operatorname{tr}\operatorname{Cov}(X\mid y)
+\operatorname{tr}\operatorname{Cov}(Z\mid y).
$$

Independent-sample paired MSE therefore penalizes predictive variance, even if the conditional law is correct. The consequence can be exact. Define the weighted conditional variance of field $a$ as $V_a(y)=\mathbb{E}[\|Z_a-m_{a,y}\|_w^2\mid y]$. For a hypothetical deterministic SOURCE equal to the true conditional mean, its field risk is $V_a(y)$. An independent calibrated draw $X\sim\mu_y$ instead has paired risk $2V_a(y)$. If $V_a(y)>0$, a bound $(1+\epsilon)V_a(y)$ with $\epsilon<1$—including 10%—excludes that correct conditional law. The same result holds after averaging over conditions whenever $\mathbb{E}_Y V_a(Y)>0$ and SOURCE is the conditional mean on the evaluated population. This is a consequence of the identity above, not a claim that the actual SOURCE is the true mean.

A fidelity constraint based on paired MSE protects a useful reconstruction-error contract but can oppose conditional diversity. A proper represented-Scale score cannot resolve that logical conflict on its own: this program seeks scientific-query repair subject to paired fidelity, not guaranteed conditional calibration or full posterior recovery. Diversity, calibration and relational recovery require their own evaluation; more draws do not by themselves remove the paired-MSE incentive. The identity assumes conditional independence and needs a covariance term for another coupling.

## 3. Three finite physical queries

Let $\Psi_k$ denote a chosen State, Scale or Shape observable and $\mathcal{D}_k$ a corresponding discrepancy. Their exact definitions, calibration and geometry are part of the scientific question; the separate [computation chapter](../02_Computation/SSS_COMPUTATION.md) specifies their measurable versions.

**State — which values occur together?** For nonnegative spatial weights $w_i$ summing to one, the occupation measure of a realization is $\eta_Z=\sum_i w_i\delta_{Z_{\cdot i}}$. Marginal and mixed projections compare single-field values and joint combinations. Occupation loses spatial location: a common permutation can preserve State while moving structures. Equal sampled-node weights and physical-area weights represent different measures on a nonuniform mesh.

**Scale — how do fields align across represented scales?** A common geometry-dependent basis produces a finite embedding $\Psi_{\mathrm{scale}}(Z)$ of retained spatial coefficients and, in the newer signed definition, piece means. Signed bands can retain alignment and amplitude that magnitude-squared coherence alone can miss. The basis, spatial measure, boundaries, mode cutoff, calibration and physical units must be declared. Truncation and removed support remain unobserved; a graph spectrum is not automatically a physical wavelength or an energy-transfer law.

For $J\ge2$ independent draws within the same condition, one represented-Scale component can use the fair, lower-is-better energy-score estimate

$$
\widehat{S}_J=\frac{1}{J}\sum_{j=1}^{J}d(\Psi_{\mathrm{scale}}(X_j),\Psi_{\mathrm{scale}}(Z))
-\frac{1}{J(J-1)}\sum_{j<\ell}d(\Psi_{\mathrm{scale}}(X_j),\Psi_{\mathrm{scale}}(X_\ell)).
$$

The first term rewards agreement with the reference; the second accounts for predictive spread. For an appropriate norm and fixed embedding, its expected score is proper for the represented conditional law, with strict identification in the represented joint coordinates under the usual moment conditions. It does **not** identify what the finite map discards. The completed stochastic Adaptive Repair paths also use finite conditional State and Shape fair scores; their deterministic J1 paths use paired distances. The ConFIG route below need not minimize a scalar score, so it is not asserted to be a proper score for the complete conditional field law. See [Gneiting and Raftery](https://sites.stat.washington.edu/people/raftery/Research/PDF/Gneiting2007jasa.pdf).

**Shape — which structures and joint events exist?** Thresholded unary and multi-field excursions expose structures such as connected regions and holes. Persistence-based discrepancies compare finite summaries across thresholds and chosen sign/line banks. The filtration, domain, mask, raster and normalization change the query; persistence agreement does not establish that an event is in the correct location. Differentiable persistence constructions have established mathematical precedents under specific assumptions, not an automatic convergence guarantee for the complete sampled trainer. [Carrière et al.](https://proceedings.mlr.press/v139/carriere21a.html)

## 4. The scientific fidelity contract

Let $w_i$ describe the intended native physical measure on the valid domain and let the reconstructed and target values below be in the same decoded dataset units. For a declared population $\mathbb{P}$ over paired conditions and targets,

$$
\mathcal{R}_a(\theta;\mathbb{P})
=\mathbb{E}_{(Y,Z)\sim\mathbb{P},\xi}
 \left[\sum_i w_i\left|\widehat{Z}^{\mathrm{phys}}_{\theta,ai}(Y,\xi)
 -Z^{\mathrm{phys}}_{ai}\right|^2\right],
\qquad
\mathcal{R}_a^0=\mathcal{R}_a(\theta_0;\mathbb{P}).
$$

When units are unavailable they must be identified as unknown rather than invented. For allowed relative and absolute changes $\epsilon_a,\delta_a\ge0$, define

$$
b_a=(1+\epsilon_a)\mathcal{R}_a^0+\delta_a,
\qquad
\text{improve }(\mathcal{D}_{\mathrm{state}},\mathcal{D}_{\mathrm{scale}},\mathcal{D}_{\mathrm{shape}})
\quad\text{subject to}\quad \mathcal{R}_a(\theta;\mathbb{P})\le b_a\quad\forall a.
$$

This is a vector scientific problem: an implementation must state how it balances the families. Every field retains its own bound, preventing an average gain from concealing a large regression in a less-dominant field. SOURCE satisfies its own matching reference contract, but that fact neither establishes a strictly improved feasible child nor guarantees feasibility on new observations. The current TRAIN +3% MSE target corresponds to about +1.49% pooledRMSE under an identical measure. The distinct evaluation +5% pooledRMSE allowance corresponds to +10.25% MSE. Historical +10% MSE is about +4.88% RMSE. None of these conversions equates different support, weighting or population contracts.

The controller estimates rather than directly evaluates this native physical population risk. The current member-MSE path computes differentiable member MSE on sampled TRAIN conditions and the physically weighted selected-plus-complement support, comparing it with the fixed same-law SOURCE TRAIN reference. Its sampled conditions, members and support differ from the native VALIDATION assessment. The selected/complement inclusion weights preserve the declared physical quadrature; this is not an equal-node approximation. A fieldwise ratio can cancel fixed affine unit rescaling under matching definitions, but does not make sampled TRAIN risk identical to full-native risk on each selected VALIDATION condition.

## 5. Scalar and ConFIG implementations

For a scalar route, let $\mathcal{C}(\theta)=\sum_k \alpha_k\mathcal{D}_k(\theta)$ be the declared family-scaled scientific combination, with fixed preferences $\alpha_k$ and SOURCE scale $C_0>0$. On a TRAIN batch define

$$
\widehat{b}_a=(1+\widehat{\epsilon})r_a^0+\widehat{\delta},\qquad
g_{a,t}=\frac{r_{a,t}-\widehat{b}_a}{\max(r_a^0,\varepsilon_R)},
\qquad
\mathcal{L}_t=\frac{\mathcal{C}_t}{C_0}+\sum_a\lambda_{a,t}g_{a,t}.
$$

Here $\widehat{\epsilon},\widehat{\delta}\ge0$ are explicitly chosen proxy allowances: the absolute proxy allowance has model-unit MSE units and is not automatically the physical $\delta_a$. At the audited implementation these two settings are shared scalars across fields; field-indexed scientific allowances above describe the more general mathematical problem. With both absolute allowances zero, no conversion is needed for those terms, but the TRAIN and assessment risks still differ. The positive denominator floor scales feedback; it does not enlarge the bound. The scalar route sends $\nabla_\theta\mathcal{L}_t$ to the model optimizer. One historical SGD-dual alternative updates nonnegative multipliers after a successful model action from the detached **pre-update** batch violation:

$$
\lambda_{a,t+1}=\max\{0,\lambda_{a,t}+\eta_\lambda g_{a,t}\}.
$$

The current path instead uses the declared epoch-calibrated projected PI recursion. For its progressive option, the filter tracks measured SOURCE-relative drift while the integral uses drift minus the moving allowance; current multipliers affect the action and feedback commits after success. The supplied optimizer uses AdamW and optional gradient clipping, so the supplied gradient is not an exact plain-gradient parameter step. Stochastic dual feedback is neither a hard feasibility projection at every step nor a validation guarantee. Constrained statistical learning has extensive precedent, for example [Chamon et al.](https://arxiv.org/abs/2103.05134); those results do not by themselves establish convergence for this nonconvex sampled implementation.

The recommended internal ConFIG option keeps the three family gradients separate. On a dense update, with $G_t$ formed from the family-scaled State, Scale and Shape gradients, it supplies

$$
v_t=\frac{\operatorname{ConFIG}(G_t)}{C_0}
+\sum_a\lambda_{a,t}\nabla_\theta g_{a,t}
$$

to the model optimizer before clipping. ConFIG was developed for multi-objective gradient conflict; see [Liu, Chu and Thuerey](https://arxiv.org/abs/2408.11104). Its aggregate is generally **not** the gradient of the reported $\mathcal{C}$, and the added fidelity direction, clipping, AdamW preconditioning and finite steps mean no general simultaneous-descent or hard-feasibility claim follows. The scientific sum is a diagnostic; it must not be plotted or described as the scalar ConFIG objective.

The broader framework also supports scalarization, other outer multitask aggregators and alternative external fidelity policies. Their supported combinations have explicit configuration limits; they are solver options, not demonstrated superiority claims. The recommended case profile uses the existing internal ConFIG plus dense Lagrangian route, choosing State, one Scale implementation, and Shape. The [evidence companion](POSTTRAINING_EVIDENCE.md) gives the exact code/version boundaries and distinguishes the legacy and newer Scale definitions.

### Epoch-calibrated PI and execution contract

Let $u_{a,t}=(r_{a,t}-r_a^0)/\max(r_a^0,\varepsilon_R)$ and $a_a(e)=(\widehat\epsilon(e)r_a^0+\widehat\delta)/\max(r_a^0,\varepsilon_R)$. For $K$ accepted updates per reporting epoch, set $\Delta e=1/K$, $\nu=\exp(-\Delta e/\tau)$ and $k_I=0.0012\gamma$. The implemented projected update is

$$
z^+=\nu z+(1-\nu)f_t,\qquad
\lambda_a^+=\max\{0,\lambda_a+k_I\Delta e[u_{a,t}-a_a(e)]+h k_I[z_a^+-z_a]\}.
$$

With an active control schedule $f_t=u_t$: the filter follows measured drift and allowance motion enters integral error, not a fictitious proportional event. The static unscheduled PI path instead uses $f_t=u_t-a(e)$, its normalized violation. Both integrate violation; the new fragment leaves progressive release disabled by default. The current multipliers supply the primal direction, then pre-action detached feedback commits after success. The portable fragment transfers $\gamma=11.621005062848388$, $\tau=1$epoch and $h=10$epochs from the studied FFM/Senseiver setting. These are starting settings, not universally optimal gains. The update clock is derived only when absent; explicit clocks retain strict validation. Total learning horizon, response horizon, LR warmup and progressive release remain independent. [νPI](https://proceedings.mlr.press/v235/sohrabi24a.html) is the optimization antecedent; neither it nor ConFIG proves convergence for this complete nonconvex stochastic composition.

Factor descriptor cotangents and model VJPs only when all branches/dependencies are preserved. Exact static geometry/features may be reused within an update. Batched VJPs still propagate distinct rows and can trade more memory for modest time savings. The joint FFM executor is an actually qualified option, not the portable default for every model. Keep factored execution for a new source until parameter gradients, actual optimizer actions and fresh-process recovery support another route.

### Fixed family preference and actual-step diagnostics

An opt-in ConFIG preference acts on the ordered State, Scale and Shape direction rows with vector (1, 1.2, 1) and norm matching; it changes the combined direction and does not create a scalar objective or change the fidelity bounds or frozen SOURCE C0. Actual optimizer-step diagnostics use the realized AdamW parameter displacement, including its optimizer state and regularization, rather than equating that displacement with the supplied ConFIG direction. A matched one-step Scale-only shadow from the same pre-step state is a local counterfactual with additional cost; it does not establish sustained improvement, independently trained performance or causal attribution.

The separate earlier CoherenceComputeEnhancement Round 7 fixed 500-epoch decision (historical local locator: `../../../cases/turbulent_combustion/runs/coherence_compute_round7/comparison/decision_500.json`) retained SOURCE after the efficacy, fidelity and research-trend gates; no 1000-epoch continuation or extension followed. The preference, fixed-transform fair Shape and actual-step/shadow diagnostics remain qualified opt-in research tools, not an automatic deployment or default change. This bounded outcome does not establish that complete Scale is invalid. Its final report (historical local locator: `../../../cases/turbulent_combustion/runs/coherence_compute_round7/comparison/postprocess/REPORT.md`) records the completed SOURCE-only TEST100 on Q4096 and full native spatial support; no candidate TEST was performed. Its evidence audit (historical local locator: `../../../cases/turbulent_combustion/runs/coherence_compute_round7/artifacts/final_evidence_audit.json`) records 13.84 occupied GPU hours and 19,549 attempts. These are not Adaptive Repair Round 7 results.

## 6. What the model sees and what a useful result means

The external-policy route does not replay the native flow, diffusion or regression training objective. It does use paired dense targets after reconstruction to score coherence and endpoint fidelity; active fidelity multipliers supply gradients derived from paired MSE. It is therefore supervised, data-dependent refinement—not data-free post-training. Before differentiable reconstruction, the trainer removes dense targets from the model's inference batch. Observation consistency uses the supplied measurements, while the paired target is reserved for subsequent feedback.

A meaningful child must be identified under a fixed endpoint contract: SOURCE/checkpoint and normalization, observed sensors, geometry, model weights, solver, generative draws, family definitions and evaluation reference. Report fieldwise fidelity and each family separately, as well as the selected and final checkpoints. The selection panel is validation, not TEST; a disjoint validation audit strengthens the within-case assessment without becoming an independent system or an untouched TEST result. Full-field evaluation preserves the physical support even when training uses sparse queries; retained spectral modes and raster definitions are still finite approximations.

A concrete study fixes its fieldwise allowances, native assessment panels, training horizon and stability/selection rule before interpreting its results. Those execution details and completed-versus-planned evidence belong in the [evidence companion](POSTTRAINING_EVIDENCE.md). A successful selected child and a stable final training trajectory are separate scientific outcomes.
