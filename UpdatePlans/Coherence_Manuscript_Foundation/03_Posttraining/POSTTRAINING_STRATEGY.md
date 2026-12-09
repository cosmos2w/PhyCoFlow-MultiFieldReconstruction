# Repairing the physical relationships of a pretrained multi-field reconstructor

For a system with $C$ physical fields, the intervention starts from a pretrained backbone and updates its parameters so that jointly reconstructed fields better answer physically meaningful queries. The same backbone architecture and post-training rule can be used by collaborators on different systems. Each system supplies the field meanings, sensor law, geometry, physical integration measure, paired reference data and its own trained starting checkpoint. The acronym SOURCE identifies this baseline for a before/after comparison. Any claimed improvement is a property of the resulting reconstructions on that system.

## 1. What a paired snapshot can teach

A sparse observation $Y=y$ can be consistent with several dense states. Let $P_y=\mathcal L(Z\mid Y=y)$ and let $X=\widehat Z_\theta(y,\xi)$ be the endpoint of a pretrained reconstruction model, with law $q_{\theta,y}$. Here $P_y$ denotes the conditional law also written $\mu_y$. The additional supervision comes from dense reference snapshots. The model receives only its observations and query geometry during reconstruction. After reconstruction, the observer measures the same State, Scale and Shape properties in each predicted member and its paired reference. This interface works with a stochastic flow, a native-grid denoising sampler or a deterministic query model. Each retains its own observation operator, solver, normalization and member law. [Source and reconstruction interfaces](../../../ModelExplain.md).

Equations (3)–(4) in the [original three-page collaborator draft](../00_Overall/method.pdf) explain why one reference per observation can contribute to training. For a fixed feature map with Euclidean distance, the score rewards closeness to the reference and credits the expected separation of two independent predictions at the same observation. Its population excess identifies the distribution of that feature under the moment and sampling assumptions in the [theory chapter](../01_Theory/LPC_THEORY.md). Each observation supplies one noisy contribution to the integrated risk. Multiple masks of a single state share a reference. Where the data consist of trajectories, nearby times also share physical history. The uncertainty calculation should respect the independent realization or trajectory units available on each dataset.

For a declared family distance $d_k$, the practical quantities for a paired condition are

$$
A_k=\frac1J\sum_{j=1}^{J}d_k(X_j,Z),\qquad
R_k=\frac1{J(J-1)}\sum_{j<\ell}d_k(X_j,X_\ell),\qquad
\widehat S_k=A_k-R_k.
$$

For stochastic $J\ge2$, fresh latents are conditionally independent given the shared observation. The coefficient on the unordered pairs estimates one half of the independent-draw separation. For genuine deterministic $J=1$, the point-mass model has zero population separation and its score is its observed distance to the target. With Euclidean feature distance and an unrestricted single prediction in feature space, minimizing this expected distance targets a geometric median. A better J1 score thus supports a more useful point prediction even when the observed feature varies at fixed $y$. Duplicating one stochastic draw would bias the separation estimate. The computation chapter identifies the implemented distances, including within-family mixtures, and the law or component each one can distinguish. Attraction alone can improve as members become more alike, so the assessment retains all three terms. [Observable definitions](../02_Computation/SSS_COMPUTATION.md).

## 2. Why the method needs a separate field-risk signal

A finite feature can discard coordinates. A measure of which field values occur together can be stable after structures move, and persistent homology (PH) can be stable when a connected event changes location. A child with lower feature scores may therefore have a larger physical error. The scientific objective is to improve the reconstructed relationships measured through the three families, subject to a separate error allowance for **each field**. A dataset-specific scientific quantity outside the objective tests whether an observed change matters on that system. For physical site weights $w_i\ge0$ normalized over valid native support, define the matched member risk for field $a$ on population $D$ by

$$
\mathcal R_a^D(\theta)=\mathbb E_{(Y,Z)\sim D,\,X\sim q_{\theta,Y}}\!\left[\sum_i w_i\lvert X_{ai}-Z_{ai}\rvert^2\right].
$$

A second reason to measure both quantities is that paired error can reward contraction. Conditional on $y$, let $m_y=\mathbb E[Z\mid y]$. For independently paired $X,Z\mid y$ with finite second moments, the expected squared distance of one field equals

$$
\|\mathbb E[X\mid y]-m_y\|_w^2
+\mathbb E[\|X-\mathbb E[X\mid y]\|_w^2\mid y]
+\mathbb E[\|Z-m_y\|_w^2\mid y].
$$

Here all terms refer to the same field and physical measure. A deterministic conditional-mean SOURCE incurs only the last term. An independent draw from the true conditional law incurs twice that term. A tight paired-MSE allowance around such a mean can therefore exclude a calibrated generative solution whenever the conditional variance is positive. This counterexample explains why average member fidelity and the represented-law score have separate roles. On cached finite ensembles one can also decompose observed member MSE exactly into ensemble-mean MSE plus the mean squared member deviation from that ensemble mean.

## 3. The update used by the reported experiments

The earlier collaborator draft captures the central intervention. Full references supervise physically interpretable measurements of reconstructions conditioned on sparse sensors. Its Eq. (5) illustrates a scalar combination of three feature scores. Positive weights preserve their individual optimality if all minima are simultaneously attainable. The current algorithm acts on the same endpoint and the same three physical questions. It uses separate family gradients and explicit per-field feedback because improvements can conflict and each field has its own units and acceptable cost.

Let $L_k$ be the sampled score with the case's fixed within-family calibration, and $C_0>0$ the SOURCE objective scale. Let $r_{a,t}$ denote the sampled TRAIN member MSE in model units, $r_a^0$ its fixed own-SOURCE reference and $b_{a,t}$ its budget. With a positive numerical floor $\varepsilon_R$, the implemented direction is

$$
g_{a,t}=\frac{r_{a,t}-b_{a,t}}{\max(r_a^0,\varepsilon_R)},\qquad
v_t=\frac{\operatorname{ConFIG}(\nabla_\theta L_{\mathrm{State}},\nabla_\theta L_{\mathrm{Scale}},\nabla_\theta L_{\mathrm{Shape}})}{C_0}
+\sum_a \lambda_{a,t}\nabla_\theta g_{a,t}.
$$

The three fresh parameter-gradient rows enter ConFIG in full-width FP64 arithmetic. Current nonnegative field multipliers weight the fidelity gradient. The trainer clips the resulting direction as configured and passes it to AdamW. After an accepted action, the projected proportional–integral (PI) controller uses detached pre-action feedback to set the next multipliers. The integral term responds to accumulated violation. The proportional term responds to the change in filtered feedback. The reporting epoch defines the control clock. The portable profile targets $b_a=1.03r_a^0$ with zero absolute allowance. The optional startup schedule gradually releases that allowance and filters measured drift. The measured field error comes from a separate native assessment. [Portable profile](../../../configs/defaults/field_constrained_sss.yaml) · [implemented action and feedback](../../../src/phycoflow_reconstruction/training/fidelity_budget.py).

The action uses dense targets for its descriptors and active field penalties. A native velocity, denoising or regression loss is absent in this profile. The collaborator draft's optional velocity term following Eq. (5) describes another possible procedure. The logged sum of family scores summarizes sampled training. ConFIG's nonlinear combination, field feedback and adaptive optimizer preclude interpreting that sum as the scalar whose gradient generated the action. Consequently the empirical-minimization bound in that draft does not establish convergence of the reported optimizer. [ConFIG](https://arxiv.org/abs/2408.11104) · [PI multiplier updates](https://proceedings.mlr.press/v235/sohrabi24a.html).

![An observation-only reconstruction supplies the three family scores and sampled fieldwise risks, while a separate native assessment measures the retained fidelity.](assets/01_feedback_interface.png)

Figure 1. SOURCE supplies a fixed calibration for the TRAIN feedback. The scalar and ConFIG boxes show two supported routes. The reported constrained experiments use ConFIG and assess every field on the native validation panel. [PDF master](assets/01_feedback_interface.pdf).

## 4. Which simplifications preserve the scientific question

- **Reuse generated endpoints across families.** State, Scale and Shape see the same observation and members. Shared generation preserves their coupling. For a query model the selected sites can be generated directly. A native-grid model still executes its native reconstruction before gathering selected sites.
- **Sample the complementary sites only for field fidelity.** On the combustion application, SSS uses a fixed selected support. The linear field integral includes this support and a fresh uniform sample from its complement, using inverse inclusion probabilities and the known total native mass. This avoids evaluating every site for a query model while retaining the intended field integral in expectation for fixed field values. Applying those linear weights after an arbitrary nonlinear SSS transform would define a different observable. [Quadrature implementation](../../../src/phycoflow_reconstruction/training/fidelity_quadrature.py).
- **Factor the derivative, preserve its location.** Writing $x=F_\theta(y,\xi)$, a family contributes $\nabla_\theta L_k=(D_\theta F)^\top\nabla_x L_k$, summed over all members and dependencies. One may build endpoint cotangents once and batch their reverse products. Parameter-space ConFIG still needs the three complete rows. Applying ConFIG before the pullback would change the row norms and angles and generally the update. The FFM and Senseiver studies illustrate how different executors can implement the same mathematical update with backbone-specific numerical qualification. [Execution evidence](POSTTRAINING_EVIDENCE.md).
- **Assess the learned change against the same backbone before repair.** Field errors use decoded units, declared native support and the physical mass. The local protocol sets a 1.05 ratio of pooled member RMSE for each field, equivalent to a 1.1025 ratio of member MSE on that panel. The shared TRAIN profile uses a 3% member-MSE target on a different population and support estimate. Observer calibration, member counts, sensor inputs and split are fixed for each comparison. Mean-field errors, spread, individual SSS scores and unoptimized task results answer different questions. [Matched outcomes and training cost](POSTTRAINING_EVIDENCE.md).

## 5. The comparison to repeat on a new system

For each collaborator dataset, pair the pretrained and post-trained versions of the same backbone on the same held-out conditions, masks, query geometry, member law and output policy. Fit observer transforms and SOURCE scales on that system's TRAIN data and freeze them before comparing endpoints. Choose a physically interpretable external task before inspecting the child. Its definition can change with the system. An area occupied by simultaneous excursions and a region-integrated transport quantity test different relationships and require different field metadata. Record the units, support, coupling and reason for the chosen task.

Report the changes in every field error, each full State/Scale/Shape score and the external task, together with the training cost. For a stochastic backbone include attraction, separation, sample spread and ensemble-mean accuracy. For a deterministic backbone use its single output. Reading these within-dataset changes across systems with the backbone held fixed tests whether the repair transfers and where its benefit depends on the physics or sampling law. The [development evidence](POSTTRAINING_EVIDENCE.md) shows how the same readout detects an unresolved failure on a native diffusion sampler.
