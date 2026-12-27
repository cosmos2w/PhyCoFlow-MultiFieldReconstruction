# Scale from changes across physical separations

**Physical coherence is measured on individual reconstructed states. Conditional scoring determines how these measurements are compared across deterministic and stochastic reconstruction models.**

Scale coherence measures the regional organization of multiscale increment statistics and their cross-field coupling. Exact spatial correspondence remains a complementary reconstruction criterion. The [current profile](../configs/defaults/regional_increment_sss.yaml) fixes $\alpha=1$. The [global curve](../configs/defaults/full_domain_sss.yaml) is its projection. State measures co-located values. Shape measures the connectivity of excursions. The three observers see the same generated states. Each supplies one gradient to ConFIG before the existing field-risk feedback and optimizer. The update has no equivalent logged scalar objective.

## A single observation operator

First define the global projection $\psi$ used to set units and interpret results. For spacing vector $b$, let $B_b$ take endpoint minus origin using fixed interpolants of unit row sum. Let $W_b$ give nonnegative physical mass normalized over supported origins. For one state $z$ define

$$
D_b^{ac}(z)=(B_b z_a)^\top W_b(B_b z_c),\qquad
s_{ba}^2=\mathbb E_{\rm TRAIN}D_b^{aa}(Z)+\tau_{ba}^2,
\qquad
\psi_{ac}(z)=\left(\frac{\sqrt{\lambda_b} D_b^{ac}(z)}
{s_{ba}s_{bc}}\right)_b .
$$

The lag weights sum to one. The diagonal gives Self, a field's increment energy. The off-diagonal gives Mutual, signed co-variation. Both are entries in one positive semidefinite Gram matrix on common support. Prediction amplitudes remain observable because the denominator is frozen from TRAIN. Constant offsets and simultaneous sign reversal disappear. Replacing one field by its negative flips its mixed entries while leaving all diagonal entries intact. For a single displacement the derivative with respect to $z_a$ is $2B_b^\top W_b B_b z_a$ on the diagonal and $B_b^\top W_b B_b z_c$ off the diagonal. Both can vanish on flat states.

For the LPC comparison between the reference law and the product of its conditional whole-field marginals, Self has the same distribution in both. Write $K^{ac}_{ij}=\operatorname{Cov}(Z_{ia},Z_{jc}\mid Y=y)$. For distinct fields and direct endpoint pairs the conditional expectation difference is

$$
\sum_{ij}\pi_{b,ij}(K^{ac}_{ii}+K^{ac}_{jj}-K^{ac}_{ij}-K^{ac}_{ji}).
$$

Thus Mutual tests a Local and symmetric Pair contrast. With interpolation use the same bilinear expansion on both endpoint interpolants. A measured product on one realization cannot identify a conditional covariance. In a model comparison marginal errors can also change this product. Higher-order Collective dependence, directed asymmetry, registration and the joint law across queries remain open.

## Conditional scoring

Use the [lag and region vector](#position-sensitive-increment-scale) $\Phi_q=\Phi^{ac}_1$ for query $q=(a,c)$. Its global limit is isometric to $\psi_q$. For nonempty groups $G$ among Self and Mutual, with group collection $\mathcal G$, define

$$
d(x,z)=\sum_{G\in\mathcal G}\frac{1}{|\mathcal G|\,|G|}
\sum_{q\in G}\|\Phi_q(x)-\Phi_q(z)\|_2,
\qquad
S(Q_y,z)=\mathbb E d(X,z)-\tfrac12\mathbb E d(X,X').
$$

A deterministic model contributes its paired distance. With $J\ge2$ independent members conditional on the same sensors, use the mean attraction minus $\sum_{j<k}d(X_j,X_k)/[J(J-1)]$. Observe each member before scoring. The Euclidean energy score identifies each query's conditional curve law given finite first feature moments. It does not identify the full physical law or guarantee that field RMSE improves. The deterministic decision is a constrained geometric median across realizable curves.

The existing shared sampler draws one Self and three unordered Mutual IDs with replacement per group when both exist. Shape shares those IDs. Its inner sign and line draws are private to Shape. The new profile selects the uniform proposal. For multiplicity $n_q$, draw count $K_G$ and pre-draw probability $p_G(q)$, apply the existing `Draw.weight` equal to $n_q/(K_G |G|p_G(q))$ once. Never normalize by the realized weight sum. This estimates the score and its raw gradient, with no unbiasedness claim after ConFIG or AdamW. With one field all mass goes to Self. A five-field exact assessment has five Self and ten Mutual queries. Three uniform pair draws miss any specified pair with probability $0.9^3=0.729$.

## Computation and scope

* [Increment operator](../src/phycoflow_reconstruction/coherence/increment_scale.py) forms differences before interpolation and multiplication, uses at least FP32, and keeps every lag of each requested curve. Explicit differences and vector norms give a zero subgradient at coincidence. Work scales with selected fields and pairs. No dense pair matrix is required for training.
* [TRAIN fitting](../src/phycoflow_reconstruction/training/increment_observer.py) streams every tenth TRAIN state in FP64. The stored identity includes physical weights, stencil tensors, field order, normalizer and sample IDs. The full-domain increment RMS already used native origins in the selected-site prefit runs. New native prefit also uses all sites for State and the same physical projection as online Shape. The [structured domain provider](Structured_Domain_SSS.md#physical-construction-and-limits) restricts each lag to origins whose complete segment is covered by valid elements. It uses physical endpoint interpolation and freezes the eligible stencil and regional masses. Empty regions carry zero weight. An unsupported lag fails before training. Existing complete rectilinear and periodic operators retain their boundary rules.
* Set `coherence.scalable_anchored_coherence.scale_objective` to `increment` with `increment_displacements` in raw coordinate units. The current trainer accepts point and grid decoders on the supported physical domain and uses external assessment. It retains the historical family slot `multiscale_spectrum` for checkpoint compatibility. Its signed projections, alignment, joint coefficients and means, and log power are excluded from the new training and gradient calibration. The original profile remains available for replay. Frozen field-risk references can be reused independently. The SOURCE coherence scale must bind the new observer.
* [Trainer](../src/phycoflow_reconstruction/training/post_training.py) shares native endpoint leaves across the three gradients. Fresh increment runs use full physical State, Scale and Shape support by default. The optional `spatial_fraction` redraws observations each reporting epoch. Field feedback retains its own support. [Runtime](../src/phycoflow_reconstruction/training/scalable_runtime.py) retains the shared query and calibration cursors. The self and mutual histories decompose one family score with fixed group mass.
* [CPU assessment](../scripts/posttraining/assess_latentfm_increment_scale.py) uses the archived combustion panel and artifacts. [Training entry point](../scripts/posttraining/train_latentfm_increment_scale.py) dispatches asynchronous checkpoint assessments. Both require the local case catalog. [Matched first-action probe](../scripts/posttraining/probe_increment_update.py) tests gradient routing using the archived common controller reference. It cannot predict long-term learning.

For signed Self and Mutual curves, see the [cross-dataset increment assessment and visualization guide](Increment_Scale_Postprocessing.md).

The [spatial support study](SSS_Spatial_Support.md) compares native and rotating point and edge quadrature under a common physical topology grid.

## Historical Latent FM development comparison

The original run used native Scale with selected State and Shape sites. It was stopped during the spatial-support review. The following describes its original protocol.

Start from live guarded Stage 1 epoch 5000 with the fixed Stage 0 epoch 2000 codec. Preserve eight Euler stages, two independent training members and the existing fieldwise $3\%$ TRAIN member-MSE allowance. The native output already exists, so Scale uses all $40{,}300$ sites before cropping at each displacement. Both axes use $4\%$, $8\%$ and $16\%$ of the raw transverse span with equal lag mass and $\tau=10^{-4}$ in model units. This removes the proposed sparse interpolation approximation. No solver rollout is added. Inspect the historical global transverse $5\%$ product and the withheld transverse $12\%$ product separately on either side of the raw axial midpoint.

Continuous training targets epoch 2000. Keep snapshots at epochs 100, 500, 1000 and 2000. Each reporting epoch redraws 800 distinct TRAIN conditions. Batch caps are 67, with 12 updates per epoch. Compare against cached SOURCE and spectral Train10pct epoch 2000 on the original 100 VALIDATION frames with four matched members. The historical child used 20 updates at cap 40 and normalized-square spectral geometry. Early comparisons differ in age. Treat the results as development evidence for the combined intervention. Isolating representation would require a matched geometry and optimization control. TEST remains locked.

Report both groups, each query, attraction, separation, the five native field RMSEs, independent State and Shape readouts, four spectral diagnostics and the signed tasks. Inspect paired intervals from ten contiguous blocks of ten frames. A lower balanced score alone cannot establish signed repair. Record regressions even when other pairs improve. This previously inspected trajectory supplies no independent replication.

## Position-sensitive Increment Scale

Use a common origin partition to ask whether changes occur in the same part of the domain. A shift can preserve every global increment curve. For one state, lag and query write $q_i=(B_bz_a)_i(B_bz_c)_i/(s_{ba}s_{bc})$, $p_r=\sum_{i\in r}w_{bi}$ and $L_r=\sum_{i\in r}w_{bi}q_i/\sqrt{p_r}$. Ignore zero-mass regions. With $u_r=\sqrt{p_r}$ the global value is $G=u^\top L$. The single vector for the query is

$$
\Phi^{ac}_\alpha(z)=
\left(\sqrt{\lambda_b}\left[uG+\sqrt\alpha(L-uG)\right]\right)_b .
$$

The two directions are orthogonal. The global projection always has unit gain. Locality $\alpha$ scales **squared** differences in the remaining directions. Each coordinate remains a weighted increment product with nonnegative weights. The [derivation and identities](../UpdatePlans/Coherence_Manuscript_Foundation/02_Computation/SSS_COMPUTATION.md#one-window-family-for-global-and-regional-increments) apply to Self and Mutual. Take one norm across all lags and regions before the shared conditional score. Keep the same field sampler, query probabilities and group weights. The trainer still exposes only Self and Mutual and sends one Scale gradient to ConFIG.

The combustion case resolves the following settings. Choose physical bins per dataset and keep the same locality for Self and Mutual.

```yaml
coherence:
  scalable_anchored_coherence:
    increment_position:
      bins: [16, 4]
      locality: 1.0
```

* Omission, $\alpha=0$ or a single bin uses the original global calculation. With $\alpha=1$ the vector contains the regional products weighted by square roots of regional masses. Choose a partition from physical resolution and a fixed coordinate frame before comparing models. A partition can miss motion within cells, and its alignment matters. The [matched development results](../UpdatePlans/Coherence_Manuscript_Foundation/02_Computation/SSS_EVIDENCE.md#regional-training-on-the-combustion-panel) support this choice for regional structure on one trajectory. They leave cross-system efficacy and registration open.
* Bins follow raw coordinate columns, span the native extent and include the final nonperiodic boundary. Periodic bins use the full declared period from the first lattice coordinate. An edge belongs to its origin. The [window builder](../src/phycoflow_reconstruction/coherence/increment_position.py) reuses the global edge stencils and frozen TRAIN units. The observed sums use the current draw. The normalizing masses always use all valid origins at that lag. Fractional quadrature can miss small regions and bias a rooted score. Compare endpoints with full spatial support.
* The profile is bound to the spatial checkpoint and SOURCE calibration. Changing it requires a fresh comparison. Existing runs and the default random TRAIN exposure are unchanged. The [TRAIN gradient diagnostic](../src/phycoflow_reconstruction/training/increment_calibration.py) accepts batches of condition IDs and the per-condition scores at zero and chosen locality on identical SOURCE maps and query draws. It reports the RMS ratio, gradient cosine and a hypothetical matching gain. No mixing coefficient or gain is applied in training.

### Evaluation from saved members

Use the [existing panel inputs](Increment_Scale_Postprocessing.md) with a fixed native geometry, ordered field list, fitted scales, matched sample IDs and member manifests. The reference shape is $[B,P,C]$ and each prediction is $[B,J,P,C]$. Supply raw native coordinates and the same settings as the run. For periodic support pass the raw periods to the window builder. The following example uses a nonperiodic plane.

```python
from phycoflow_reconstruction.coherence.increment_position import IncrementPosition
from phycoflow_reconstruction.evaluation.position_scale import measure_position_scores

plan = IncrementPosition.build(coordinates_raw, geometry, settings["increment_position"])
rows = measure_position_scores(spec, plan, scales, reference, models, chunk_size=4)
per_condition = rows[model_name]["increment"]["score"]
```

For the primary comparison use `measure_increment_panel(..., position=plan)`. Recover the original curves with `panel.global_projection()`. The [position assessment](../src/phycoflow_reconstruction/evaluation/position_scale.py) supplies per-condition attraction, separation and score for the resolved increment, Self and available Mutual groups. Plot paired changes beside global changes. Label the two localities, partition, lag weights and support. The extra signed diagnostic has one column per field. Products miss simultaneous sign reversal. Signed residuals can detect it, but squared distances identify only the conditional feature mean and include registration and amplitude effects.

The [collaborator's Spatial Scale](https://github.com/cosmos2w/PhyCoFlow-MultiFieldReconstruction/blob/b4778722e2c59cfc6dcc0df4303d259a57aed77d/docs/Spatial_Scale.md) motivates two independent filtered residual controls. Both accept members in $[J,B,P,C]$ order and return squared terms per condition and field. For independent members the fair estimate averages inner products between distinct residuals. A negative single estimate is possible.

* Use `fitted_band_terms` on the saved analysis support with its exact fitted coordinate order. Select filter rows and retain the fitted field subset and units. For the normalized diagnostic supply the TRAIN RMS of the target band power averaged over selected fields per state. The default denominator of one gives raw squared units.
* For complete, uniform periodic lattices use [PeriodicBandDiagnostic](../src/phycoflow_reconstruction/coherence/periodic_filter.py) with `dataset.periodic_lattice` and an open interval `wavelength_cells=(lower, upper)`. Frequencies are in cycles per cell. Unequal physical pitches make a radial cell band anisotropic in physical space. The batched real FFT retains phase and corrects packed-axis multiplicities. Use `components(..., mode="conditional", field_indices=...)` to select fields. Compare only like bands, supports and units.

Neither control enters training. The [ring and gradient tests](../tests/test_increment_position.py) cover translation, reversal, regional means, unequal query probabilities and one Scale gradient. The [FFT tests](../tests/test_periodic_filter.py) compare against explicit spatial filtering.
