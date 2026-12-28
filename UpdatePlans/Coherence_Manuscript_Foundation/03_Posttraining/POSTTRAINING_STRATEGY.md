# Repairing the physical relationships of a pretrained multi-field reconstructor

For a system with $C$ physical fields, the intervention starts from a pretrained backbone and updates its parameters so that jointly reconstructed fields better answer physically meaningful queries. The same backbone architecture and post-training rule can be used by collaborators on different systems. Each system supplies the field meanings, sensor law, geometry, physical integration measure, paired reference data and its own trained starting checkpoint. The acronym SOURCE identifies this baseline for a before/after comparison. Any claimed improvement is a property of the resulting reconstructions on that system.

**The intervention.** Starting from a pretrained model, measure each decoded state and its reference at co-located sites, across displacements and on connected regions. Adjust the model from these three discrepancies under one accuracy allowance per field. This requires paired dense TRAIN states already used in pretraining. It introduces no new solver labels, downstream targets or equation residuals. The [full-domain profile](../../../configs/defaults/regional_increment_sss.yaml) activates increment Scale. Earlier comparisons in the [evidence chapter](POSTTRAINING_EVIDENCE.md) retain their original spectral definitions and controllers.

**Current candidate.** Scale coherence measures the regional organization of multiscale increment statistics and their cross-field coupling. Exact spatial correspondence remains a complementary reconstruction criterion. Freeze $\alpha=1$ for every field and field pair. The global increment is a projection of the same vector. One conditional score supplies one Scale gradient to ConFIG. Keep filtered Spatial Scale independent and defer signed projections.

For new runs the [regional profile](../../../configs/defaults/regional_increment_sss.yaml) uses the native grid for TRAIN prefit, online observation, field feedback and matched assessment. Draw about $10\%$ of TRAIN for the fixed prefit panel and redraw $10\%$ independently per epoch. State uses the full mass distribution for direction selection. Scale freezes its existing native reference RMS. Shape uses the same physical overlap or periodic block projection for fitting and scoring. A fixed raster still limits topological resolution. Earlier fitted units retain their original support.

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

The same three physical questions guide the historical and current procedures. This section gives the calibration and controller for new full-domain runs.

The earlier collaborator draft captures the central intervention. Full references supervise physically interpretable measurements of reconstructions conditioned on sparse sensors. Its Eq. (5) illustrates a scalar combination of three feature scores. Positive weights preserve their individual optimality if all minima are simultaneously attainable. The current algorithm acts on the same endpoint and the same three physical questions. It uses separate family gradients and explicit per-field feedback because improvements can conflict and each field has its own units and acceptable cost.

### How the reference and feedback are calibrated

1. **Measurement units.** Freeze field normalization, retained State directions and Shape calibration. Fit the increment units from reference TRAIN states at fixed physical displacements. The spectral bank used for historical Scale does not enter the new Scale loss. [Observer definitions](../02_Computation/SSS_COMPUTATION.md)
2. **Fixed SOURCE reference.** Estimate the member risk $r_a^0$ of each field and a positive coherence scale $C_0$ on separately seeded TRAIN panels, each about $10\%$ of TRAIN. The panels can overlap. The latter scale is the SOURCE mean of the configured core score sum with a $10^{-8}$ floor. The calibration batch size defaults to one, independently of the learning batch. The two references are bound separately. A change of observer requires a compatible new $C_0$. An unchanged field-risk reference can be retained if its own sampling, geometry, member and model identities match. [Calibration settings](../../../configs/defaults/scalable_anchored_coherence.yaml) · [Separate component bindings](../../../src/phycoflow_reconstruction/training/source_calibration.py)
3. **Matched feedback.** Evaluate the frozen SOURCE on the same action batch as the trainable model for the field controller. Paired drift compares two risks on the same conditions. It suppresses variation due solely to how difficult the batch is. The frozen reference still sets the denominator and final recorded budget. [Paired risk calculation](../../../src/phycoflow_reconstruction/training/fidelity_quadrature.py)

**Internal score weights.** Fixed physical units and directions still allow the trainer to balance the gradient contributions of State marginal and mixed blocks, and of Shape unary and paired blocks. In the online path it probes those blocks in reporting epochs 1, 3, 6, 8 and 10. It freezes their bounded multipliers after epoch 10. A compatible common prefit can replace these probes. Increment Scale skips the block probes and retains its fixed group weights. For evaluation, use a common frozen observer across the endpoints under comparison. [Probe routing](../../../src/phycoflow_reconstruction/training/scalable_runtime.py) · [Coefficient fitting](../../../src/phycoflow_reconstruction/training/internal_calibration.py)

### Parameter update and field retention

Let $r_{a,t}$ and $r^{\rm pair}_{a,t}$ be the learner and matched SOURCE member MSEs in model units. The fixed TRAIN bound is $1.03r_a^0$. With reporting age $e_t$ in epochs, write $u_t=\min(1,e_t/250)$ and $h_t=u_t^2(3-2u_t)$. The default controller releases $75\%$ of the relative allowance smoothly, leaving headroom. Its feedback residual is

$$
b_{a,t}^{\rm control}=(1+0.03\cdot0.75h_t)r^{\rm pair}_{a,t},\qquad
g_{a,t}=\frac{r_{a,t}-b_{a,t}^{\rm control}}{\max(r_a^0,\varepsilon_R)}.
$$

The maximum relative allowance in this feedback signal is $2.25\%$ against the paired SOURCE. The recorded violation uses the separate fixed bound. Neither is a per-batch guarantee. Let $L_k$ denote a sampled family score with its active calibration. The direction before clipping is

$$
v_t=\frac{\operatorname{ConFIG}(\nabla_\theta L_{\mathrm{State}},\nabla_\theta L_{\mathrm{Scale}},\nabla_\theta L_{\mathrm{Shape}})}{C_0}
+\sum_a \lambda_{a,t}\nabla_\theta g_{a,t}.
$$

The parameter-gradient rows enter ConFIG in FP64. Increment Self and Mutual share the same lag and region norm and contribute to one Scale row. Refit SOURCE coherence calibration after changing the observer. Refit the risk reference if its estimator changes. Active nonnegative multipliers weight the field gradients. The trainer clips the combined direction as configured and passes it to AdamW. After an accepted action the projected proportional–integral controller uses detached pre-action values. The integral tracks the normalized control excess. The proportional part responds to changes in filtered paired drift $(r_{a,t}-r^{\rm pair}_{a,t})/\max(r_a^0,\varepsilon_R)$. The frozen SOURCE has no gradient. [Portable profile](../../../configs/defaults/field_constrained_sss.yaml) · [Action and feedback](../../../src/phycoflow_reconstruction/training/fidelity_budget.py)

The action uses dense targets for its descriptors and active field penalties. A native velocity, denoising or regression loss is absent in this profile. The collaborator draft's optional velocity term following Eq. (5) describes another possible procedure. The logged sum of family scores summarizes sampled training. ConFIG's nonlinear combination, field feedback and adaptive optimizer preclude interpreting that sum as the scalar whose gradient generated the action. Consequently the empirical-minimization bound in that draft does not establish convergence of the reported optimizer. [ConFIG](https://arxiv.org/abs/2408.11104) · [PI multiplier updates](https://proceedings.mlr.press/v235/sohrabi24a.html).

![An observation-only reconstruction supplies the three family scores and sampled fieldwise risks, while a separate native assessment measures the retained fidelity.](assets/01_feedback_interface.png)

Figure 1. Historical interface. In the current profile SOURCE supplies both a fixed calibration and a matched field-risk measurement. The scalar and ConFIG boxes show two supported routes. The reported constrained experiments use ConFIG and assess every field on the native validation panel. [PDF master](assets/01_feedback_interface.pdf).

## 4. Which simplifications preserve the scientific question

- **Share the native endpoint.** The new profile decodes the native state for both query and grid models. Each observer acts on the same realization. Spatial fraction, field-query sampling, TRAIN frame sampling and the number of independent members are separate choices. The full-domain default preserves all valid sites even when only some field pairs are drawn. [Spatial design](../../../docs/SSS_Spatial_Support.md)
- **Keep the field estimator separate.** The template uses the exact full-domain field integral. On [structured domains](../../../docs/Structured_Domain_SSS.md), point models request all valid sites and grid models gather those sites after decoding. TRAIN prefit, online observation and independent assessment share the same physical mask. A fractional State and Scale observation keeps the native masked Shape complex and field support fixed. The existing combustion runs used $4{,}096$ sites for prefit and field feedback. DeepONet and MIMONet added $512$ rotating field sites. LatentFM used the selected sites alone. Inverse inclusion probabilities and the known total mass preserve the linear integral in expectation for fixed field values. Applying the same reasoning to a nonlinear quantile norm or persistence diagram can change its target. The historical selected-support SSS protocol used a different spatial observation. [Case settings](../../../cases/turbulent_combustion/configs/posttrain/field_constrained_sss.yaml) · [Quadrature](../../../src/phycoflow_reconstruction/training/fidelity_quadrature.py)
- **Factor the derivative, preserve its location.** Writing $x=F_\theta(y,\xi)$, a family contributes $\nabla_\theta L_k=(D_\theta F)^\top\nabla_x L_k$, summed over all members and dependencies. One may build endpoint cotangents once and batch their reverse products. Parameter-space ConFIG still needs the three complete rows. Applying ConFIG before the pullback would change the row norms and angles and generally the update. The FFM and Senseiver studies illustrate how different executors can implement the same mathematical update with backbone-specific numerical qualification. [Execution evidence](POSTTRAINING_EVIDENCE.md).
- **Assess the learned change against the same backbone before repair.** Field errors use decoded units, declared native support and the physical mass. The local protocol sets a 1.05 ratio of pooled member RMSE for each field, equivalent to a 1.1025 ratio of member MSE on that panel. The shared TRAIN profile uses a 3% member-MSE target on a different population and support estimate. Observer calibration, member counts, sensor inputs and split are fixed for each comparison. Mean-field errors, spread, individual SSS scores and unoptimized task results answer different questions. [Matched outcomes and training cost](POSTTRAINING_EVIDENCE.md).

## 5. The comparison to repeat on a new system

For each collaborator dataset, pair the pretrained and post-trained versions of the same backbone on the same held-out conditions, masks, query geometry, member law and output policy. Fit observer transforms and SOURCE scales on that system's TRAIN data and freeze them before comparing endpoints. Choose a physically interpretable external task before inspecting the child. Its definition can change with the system. An area occupied by simultaneous excursions and a region-integrated transport quantity test different relationships and require different field metadata. Record the units, support, coupling and reason for the chosen task.

Report the changes in every field error, each full State/Scale/Shape score and the external task, together with the training cost. For a stochastic backbone include attraction, separation, sample spread and ensemble-mean accuracy. For a deterministic backbone use its single output. Reading these within-dataset changes across systems with the backbone held fixed tests whether the repair transfers and where its benefit depends on the physics or sampling law. The [development evidence](POSTTRAINING_EVIDENCE.md) shows how the earlier spectral assessment detected an unresolved failure on a native diffusion sampler.

## 6. What would isolate mixed supervision?

An improved joint calculation can follow from better marginals, a change of pairing, or both. A useful control removes the joint information supplied by the **loss** while preserving the multi-output network, shared observations, dense labels and field feedback. It can still learn dependence through common weights and inputs. The following comparison is a proposed experiment. The archived results do not contain its matched arms.

| Family | Fieldwise control | Additional mixed supervision |
| --- | --- | --- |
| State | Score each field's weighted quantile curve separately, including its own norm and member separation, then average. | Add a score on frozen mixed directions while keeping the same marginal terms. |
| Scale | Average the full-lag Self scores. | Add the unordered signed Mutual group on the same geometry and frozen units. |
| Shape | Score signed unary filtrations and keep their diagram calibration. | Add paired intersections with matched sign, line, dimension and raster conventions. |

**Why the State control matters.** A common Euclidean root over all marginal quantile coordinates still scores their joint vector law in a stochastic model. For a fixed point prediction it also couples gradients through the denominator. Dropping the mixed directions alone therefore leaves a different experiment. Use the same additive unary block in the two mechanistic arms. Compare the deployed common-root State separately when its aggregation differs. The [current Scale reducer](../../../src/phycoflow_reconstruction/coherence/increment_scale.py) expects both query groups when multiple fields exist. This control needs an explicit reduction of the selected Self block. Omitting draws or setting their probabilities to zero breaks the original sampling contract.

**Compare informative contrasts.** First compare continued native training and the deployed repair from the same parent. For mechanism, compare the fieldwise and matched mixed objectives above with the same parent, members, frame and field draws where shared, calibration panels, tolerance, controller and optimizer. Keep the three family gradients in both variants. Record each variant's own $C_0$, effective gradient norms and angles, actual TRAIN visits and coverage, time per completed epoch and occupied GPU hours. Match exposure and separately show effect versus cost. Check that field accuracy and single-field structural changes are comparable before attributing extra gain to the mixed terms.

**Return to the scientific question.** On frozen predictions measure each field's occupation, increment energies and excursion structure beside joint quantities. Choose an independent physical task on a different operator, location or support. A signed increment at a trained displacement tests a fitted distinction. A new displacement tests interpolation or extrapolation within that family. A flux through an oriented section asks an additional physical question. Show matched changes and uncertainty for each, including cases where single-field improvement explains the result. For ensembles, independently permuting member identities across fields at the same observation preserves each field's empirical conditional distribution and can expose reliance on pairing. It may introduce unphysical combinations. For a direct map use field substitutions at fixed conditions, which answer a different question. Neither manipulation by itself identifies the cause of a training gain.
