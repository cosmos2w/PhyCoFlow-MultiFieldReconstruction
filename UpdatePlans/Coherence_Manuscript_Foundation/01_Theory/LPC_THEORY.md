# Physical coherence in multi-field reconstruction

## 1. Scientific scope and central claim

How much of a dissolved substance crosses a section of a flow? If the inflow and outflow balance, the entire advective transport can come from the association between concentration and velocity. A complete physical state is useful because it lets a scientist combine several fields on the same support.

Sparse observations can admit many such states. **Physical coherence in multi-field reconstruction** concerns the structures within and between fields that sustain physical calculations. We focus on the cross-field part. At a given error in each field, the relative arrangement of residuals can change the inferred transport. At a given law for each entire field, how the fields are coupled can still change the distribution of transport. These are distinct ambiguities (§§4–7).

Local–Pair–Collective (LPC) organizes the second question for any finite field count. State, Scale and Shape (SSS) measure observable consequences on each realized state. The [collaborator's draft](../00_Overall/method.pdf) explains how to compare their laws with one dense reference per observation. The [field-constrained update](../03_Posttraining/POSTTRAINING_STRATEGY.md) uses the original paired training states to refine pretrained models. Success requires measuring an independently chosen physical quantity and checking each constituent field. The same principle applies when the fields, units and geometry change.

A physical domain is part of the observation. For a common support $V$, State observes colocated values with normalized physical masses, Scale observes admissible displaced products and Shape observes excursions on the declared connectivity. The LPC interpretation holds conditional on that geometry. Removing land can change each observable even when every retained field value stays fixed. Full-domain SSS uses every admissible site or element of its respective measure. Each realization is measured before conditional scoring. If the domain changes, its identity and the meaning of comparisons across supports must be specified.

## 2. Common notation

| Symbol | Meaning |
| --- | --- |
| $U,\ Z=\mathcal P U\in\mathbb R^{C\times N}$ | Physical snapshot and its discrete representation. For an arbitrary multi-field system, $C$ counts physical fields and $N$ counts spatial sites. Scientific notation puts field $a$ before site $i$. Single-endpoint runtime batches use $[B,N,C]$. |
| $Y,\ \mu_y,\ X,\ q_{\theta,y}$ | Sensor observation including its layout, $\mu_y=\mathcal L(Z\mid Y=y)$, generated endpoint $X=\widehat Z_\theta(y,\xi)$ with fresh latent $\xi$, and its conditional law. Deterministic endpoints have a Dirac law. |
| $\theta_0,\ \nu,\ h,\ K_\nu$ | Pretrained SOURCE parameters, a specified field law, a probe in $\mathbb R^{C\times N}$, and the log moment-generating function. |
| $n,s,m$ | Number of factors, distinct sites, and distinct physical fields in one cumulant. |
| $w_i,\ Q,\ B_b,\ W_b$ | Normalized physical site weights, $Q=\operatorname{diag}(w_i)$, increment operator at displacement $b$ and diagonal matrix of normalized edge weights. Shape uses a declared complex and mask. |
| $s_a,\ \Delta_a,\ E_a,\ G$ | Positive scale of field $a$, prediction-minus-reference residual, its physical weighted mean square, and the residual Gram matrix. Joint queries specify units or use fixed normalized coordinates. |
| $\eta_z,\ \Psi_k,\ d_k,\ \mathcal D_k$ | Occupation of a snapshot, a fixed observation map for family $k$, its endpoint distance, and its forecast discrepancy or score as specified. |
| $B,J$ | Minibatch size and members sharing one observation. $N$ counts sites throughout this chapter. |
| $\mathcal R_f,\ b_f,\ M_f,\ V_{\theta,f}$ | Field-risk functional and its bound, member paired-MSE and conditional model spread on the declared physical measure. |
| State, Scale, Shape | Runtime families named `global_distribution`, `multiscale_spectrum` and `topology`. |

## 3. Conditional field and feature laws

Write the physical state as a multivariate random field $U=(U_1,\ldots,U_C)$ on a domain $\Omega$. At fixed sensor data $y$, a test function $g$ probes a weighted sum of its values. When defined, the conditional log moment-generating functional is

$$
\mathcal K_y[g]=\log\mathbb E\!\left[
\exp\!\left(\sum_{a=1}^C\int_\Omega g_a(r)U_a(r)\,d\omega(r)\right)\,\middle|\,Y=y\right].
$$

For discretized fields, take cell averages or resolved samples and absorb quadrature weights into the probe. We use this finite-dimensional formulation below. It allows irregular grids and spatially varying statistics, and avoids assuming that a continuum law has point values or an analytic functional. [Multivariate random fields](https://doi.org/10.1214/14-STS487) · [Correlation hierarchies](https://doi.org/10.1007/s00205-017-1145-9).

Fix the physical support shared by reference and prediction within one system and take a standard Borel observation space, so $\mu_y$ is defined for almost every sensor observation. The finite-dimensional law is determined by $\mathbb E_\nu e^{i\langle h,Z\rangle}$ over all probes $h$. For a measurable family map $\Psi_k$, the immediate scientific target is its **pushforward** $(\Psi_k)_\#\mu_y$, the law of a specified measurement across compatible snapshots. In the supplied formulation $P_y=\mu_y$ and $\Phi_k=\Psi_k$. [Collaborator method, pp. 1–2](../00_Overall/method.pdf).

If the sampled geometry varies between examples, include its description in the conditioning or project each pair to a declared common representation. State needs comparable physical mass and co-located field values. Scale needs a spatial operator and boundary convention. Shape needs a domain on which connectivity has the intended meaning. The current 2D cubical observer measures topology on its declared raster. An application requiring native 3D connectivity would need a different Shape observer with its own definition and validation. [Field count and domain support](../02_Computation/SSS_EVIDENCE.md#field-count-and-domain-support-on-main).

Where local exponential moments exist, $K_\nu(\Psi_k,g)=\log\mathbb E_\nu\exp(g^\top\Psi_k(Z))$ also describes a finite feature law. For a linear map $A$, $K_\nu(A,g)=K_\nu(A^\top g)$ exactly. Quantiles and excursion geometry are nonlinear. Their generating functions describe transformed fields. This distinction explains why the next classification motivates features and why the conditional score in §8 can be used without estimating a cumulant tensor.

## 4. The exact LPC partition on a grid

**Two ways of reading a hierarchy.** Hold $y$ fixed. For a list of field–site labels $\alpha_j=(a_j,i_j)$, the joint cumulant $\kappa_\nu(\alpha_1,\ldots,\alpha_n)$ is the corresponding mixed derivative of $K_\nu$ at the origin when that function is analytic. Its expansion is

$$
K_\nu(h)=\sum_{n\ge1}\frac{1}{n!}
\sum_{\alpha_1,\ldots,\alpha_n}
\kappa_\nu(\alpha_1,\ldots,\alpha_n)\prod_{j=1}^n h_{\alpha_j}.
$$

Grouping by **order** asks how many factors enter. A second-order closure of a dynamical hierarchy follows means and covariances and neglects or models higher-order contributions. [Marston et al.](https://doi.org/10.1175/2007JAS2510.1) compared such a closure with direct simulations of a barotropic jet. [Grima](https://doi.org/10.1063/1.3702848) compared second- and third-order closures for stochastic chemical kinetics. Those studies approximate the evolution of statistics. Here the task is to select measurements of a reconstructed state.

Grouping by **spatial support** asks which sites must be read together. A product of density, velocity and mass fraction at a single site can contribute to transport. Its third cumulant belongs with other local interactions. A third cumulant that spans an interface has the same order and different support. LPC uses both labels. Support counts distinct sites. Physical length enters later, when a measurement selects a displacement or a region.

**Proposition 1.** Suppose $\mathbb E_\nu e^{\langle h,Z\rangle}$ is finite on a neighborhood of zero. Then $K_\nu(h)=\log\mathbb E_\nu e^{\langle h,Z\rangle}$ has an absolutely convergent Taylor series in a smaller neighborhood. Let $\nu_a$ be the marginal law of the **whole** field $a$ and $\Pi_\nu=\bigotimes_a\nu_a$. Independent pairing preserves each field's internal organization. Since $K_{\Pi_\nu}=\sum_a K_{\nu_a}$, the remainder is

$$
K_\nu^\times(h)=K_\nu(h)-\sum_{a=1}^C K_{\nu_a}(h_a)
=K^\times_{\nu,\mathsf L}(h)+K^\times_{\nu,\mathsf P}(h)+K^\times_{\nu,\mathsf C}(h).
$$

**Proof.** Subtraction leaves exactly the tuples with $m\ge2$. Every such tuple satisfies exactly one of the following conditions. Local has $s=1$ and any $n\ge2$. Pair has $s=2$ and $n=2$, hence $m=2$. Collective has $s\ge2$ and $n\ge3$. Absolute convergence permits regrouping. At any finite order for which cumulants exist, classification of the finite list of coefficients is algebraic. $\square$

For example, $\operatorname{Cov}(Z_{ai},Z_{bi})$ with $a\ne b$ is Local, while $\operatorname{Cov}(Z_{ai},Z_{bj})$ with $i\ne j$ is Pair. A third cumulant of $Z_{ai},Z_{aj},Z_{bj}$ is Collective even though it involves just two sites. Whole-field self terms include all orders of single-field spatial organization. With one field the mixed partition is empty and the self observations still apply. Keeping the self terms and all three mixed groups preserves the entire expansion. The groups are signed and carry no intrinsic ranking.

**Which terms matter to a particular calculation?** Write $M_\nu=\exp K_\nu$. For any polynomial observable $F$, substitute derivatives with respect to the matching field and site for its factors. The definition of moments then gives

$$
\mathbb E_\nu F-\mathbb E_{\Pi_\nu} F
=\left.F(\partial_h)\left\{M_{\Pi_\nu}(h)
\left[\exp K_\nu^\times(h)-1\right]\right\}\right|_{h=0}.
$$

For $F=Z_{ai}Z_{cj}$ with $a\ne c$ this selects a mixed covariance. For a product at many sites the difference can contain products of lower-order contributions as well as a higher cumulant. This distinction matters for interpreting connected regions. The identity holds through any finite polynomial degree with the corresponding moments by formal series algebra. [Cumulants of polynomials](https://doi.org/10.1093/biomet/71.3.461).

![Local, Pair and Collective terms classified by field multiplicity, order and site count.](assets/01_lpc_partition.png)

*Figure 1. The upper panel groups mixed cumulants of a conditional law. The lower panel shows measurements of individual realizations. Loss of information enters when choosing and pooling measurements. Each family can respond to both single-field structure and cross-field relationships.* [PDF master](assets/01_lpc_partition.pdf).

## 5. Why State, Scale and Shape are useful reductions

| Question about one snapshot | Reduction and its mathematical justification | Information lost or mixed |
| --- | --- | --- |
| Which values occupy the same physical location? | **State** pools $\eta_z=\sum_i w_i\delta_{z_{\cdot i}}$. Axial projections track individual fields. Mixed directions track simultaneous field values. One-dimensional quantiles compare their occupations on a common probability axis. | A common measure-preserving permutation of all sites leaves State unchanged. Raw joint discrepancies can respond to unary errors as well as changes in dependence. |
| How strongly and in which direction do fields vary together? | **Scale** compares increment energies and signed increment products on shared edges, in fixed regions across physical displacements. | Offsets disappear. Regional pooling loses within-region location. Reversing both increments preserves their product, so its sign indicates co-variation and cannot determine the direction of advective transport. |
| How do selected combinations connect across sites? | **Shape** constructs unary and signed joint excursions on a declared 2D complex. A pair of simultaneous inequalities can be encoded by a maximum of the two signed, scaled fields. Persistence records when connected components and holes appear and disappear as the threshold varies. | Diagrams can agree after spatial relocation. A Gaussian field can have rich excursions with all cumulants above order two equal to zero. Thus topology can respond to several LPC sectors. |

**What a displacement measures.** In the [increment profile](../../../docs/Increment_Scale.md), each row of $B_b$ subtracts an origin from a unit-sum interpolation at displacement $b$. Let $H_b=B_b^\top W_b B_b$. For one state $z$ the matrix across fields is

$$
D_b^{ac}=z_a^\top H_b z_c,\qquad D_b=zH_bz^\top\succeq0 .
$$

Here $z_a$ is field $a$ written as a column. All entries use the same geometric support. The diagonal is individual increment energy. An off-diagonal entry is a signed inner product. It is related to a cross-variogram, with explicit spatial weights and no stationarity assumption. To see its link to LPC, write $\Gamma^{ac}_{ij}=\operatorname{Cov}_\nu(Z_{ai},Z_{cj})$ for $a\ne c$. The difference in expected products at fixed marginal laws is exactly

$$
\mathbb E_\nu D_b^{ac}-\mathbb E_{\Pi_\nu}D_b^{ac}
=\sum_{ij}(H_b)_{ij}\Gamma_{ij}^{ac}.
$$

A single edge from $i$ to $j$ contributes $\Gamma^{ac}_{ii}+\Gamma^{ac}_{jj}-\Gamma^{ac}_{ij}-\Gamma^{ac}_{ji}$ before weighting. The first two terms are Local, the last two Pair. A symmetric $H_b$ cannot see the antisymmetric part of the cross-covariance. For Shape, membership along a path is a product of site indicators. Its probability can depend on all orders up to the number of indicators involved. A persistence diagram further compresses this information. A topological change alone cannot isolate a higher cumulant of the original field.

**Transfer to an untrained calculation.** Specify a task $\chi$. If $\chi=g\circ\Psi+r$ with $g$ $L$-Lipschitz and $|r|\le\epsilon$ on both supports, coupling the feature laws gives

$$
|\mathbb E_q\chi-\mathbb E_\mu\chi|\le L\,W_1(\Psi_\#q,\Psi_\#\mu)+2\epsilon .
$$

The remainder must be justified for that task. For a concrete example, the spatial mean of a normalized product of two fields depends on their joint occupation, while an oriented flux through a particular boundary depends also on boundary location and normal. A pooled State measurement can discard precisely that information. A collaborator with collocated density and velocity and a known boundary quadrature could use mass flux as an independent task. This example specifies what evidence the task needs. It supplies no universal value of $\epsilon$ for SSS. The sign, support, mask, means, windows and scales define which question each implementation answers. The energy score in §8 and the Wasserstein bound above address different discrepancies. A decrease in that score need not tighten this bound. [Computation chapter](../02_Computation/SSS_COMPUTATION.md).

### Where does the variation occur?

Translate a pulse and a second, proportional field together on a uniform periodic ring. Global increment products at every lag, joint occupation and periodic excursion persistence are unchanged. A detector at a fixed section can nevertheless register a different event. The [Spatial Scale proposal](https://github.com/cosmos2w/PhyCoFlow-MultiFieldReconstruction/blob/b4778722e2c59cfc6dcc0df4303d259a57aed77d/docs/Spatial_Scale.md) motivates asking where the change occurs. Two measurements distinguish different failures.

Let $B_b$ take increments at displacement $b$ and $W_b$ be the normalized diagonal mass on its valid origins. Choose nonnegative windows $\omega_r$ on physical origins summing to one. Set $W_{br}=W_b\operatorname{diag}(\omega_r)$, $p_{br}=\operatorname{tr}W_{br}$ and $H_{br}=B_b^\top W_{br}B_b$. Then

$$
D_{br}^{ac}(z)=z_a^\top H_{br}z_c,\qquad
D_b^{ac}=\sum_r D_{br}^{ac},\qquad
\mathbb E_\nu D_{br}^{ac}-\mathbb E_{\Pi_\nu}D_{br}^{ac}
=\langle H_{br},\Gamma^{ac}\rangle_F\quad(a\ne c).
$$

Here $\Gamma^{ac}_{ij}=\operatorname{Cov}_\nu(Z_{ia},Z_{jc})$ at fixed observations, and $\Pi_\nu$ preserves each conditional whole-field marginal independently. Each regional matrix across fields remains a Gram matrix. The LPC contrast follows by expanding the quadratic form with whole-field marginals held fixed. Region weights change which diagonal and displaced covariance entries contribute. Self remains a marginal measurement. Spatial localization is distinct from the Local sector of LPC, which concerns coincident sites. Even a single-edge product is unchanged by simultaneous sign reversal. A signed increment $B_bz_a$ retains this orientation, while a location-sensitive residual can also reflect amplitude and smoothing errors. Neither measurement uniquely estimates geometric displacement.

For $p_{br}>0$, the candidate scales this contrast by $\sqrt{\lambda_b/p_{br}}/(s_{ba}s_{bc})$. With interpolated endpoints the same matrix identity includes all cross terms between interpolation sites. Because $H_{br}$ is symmetric and kills constants, the mean contrast cannot identify antisymmetric transport or every Pair term. The feature law can depend on higher moments without identifying the Collective sector. A change in a model's Mutual score can also arise from changes in marginal amplitudes. Neither the fitted Gram entry nor its improvement alone isolates a change in coupling.

## 6. Which randomness is being measured?

At fixed $z$, a random site $I$ with $\Pr(I=i)=w_i$ samples the spatial occupation $\eta_z$. At fixed $y$, independent latents produce different endpoints with law $q_{\theta,y}$. Across pairs $(Y,Z)$, the outer expectation averages performance over observations. As a simple example, two deterministic fields equal to $(-1,1)$ at two equally weighted sites have spatial covariance one and zero model variance at each site given $y$.

**How a deterministic result can improve.** Write $m=\mathbb E_{\mu_y}Z$ and $F_H(Z)=Z_a^\top H Z_c$ for a fixed operator $H$. The minimum-risk estimate under squared task error is

$$
\mathbb E_{\mu_y} F_H = F_H(m)+\langle H,\Gamma^{ac}\rangle_F .
$$

Thus even the optimal fieldwise mean can miss the task estimate. A deterministic model may adjust amplitudes or relative positions to move $F_H(x)$ closer to the target while keeping field errors within their allowances. All of its own conditional mixed cumulants remain zero. A single map can match every such mean product only if the conditional matrix $\mathbb E_{\mu_y}[Z_a Z_c^\top]$ has rank at most one. An ensemble can represent higher rank when measurements are taken on each member before averaging.

Averaging across different sensor observations mixes between-condition mean variation with average within-condition covariance by the law of total covariance. Similarly, mixing site-labelled field laws loses position. Consequently, a within-frame curve of CO conditional on temperature in the premise study and a law of reconstructions conditional on sensor values answer different physical questions.

## 7. Finite-error results for relationship queries

**Residual alignment.** Put $\Delta_{ai}=\widehat z_{ai}-z_{ai}$ and $G_{ab}=\sum_iw_i\Delta_{ai}\Delta_{bi}$ with $\sum_iw_i=1$. The fieldwise MSE is $E_a=G_{aa}$. Expanding the square gives joint-query MSE $c^\top Gc$ for a linear field combination $c^\top z$. Since $|G_{12}|\le\sqrt{E_1E_2}$, its sharp two-field range is

$$
\left(|c_1|\sqrt{E_1}-|c_2|\sqrt{E_2}\right)^2
\le c^\top Gc\le
\left(|c_1|\sqrt{E_1}+|c_2|\sqrt{E_2}\right)^2 .
$$

The endpoints follow from aligned and opposing residuals. Let $S$ be independent of a centered symmetric perturbation $D$ of variance $\sigma^2>0$. For truth $(S,S)$ compare $(S+D,S+D)$ with $(S+D,S-D)$. Both have MSE $\sigma^2$ in each field and identical predicted one-field marginals. Their difference-query errors are zero and $4\sigma^2$. Even strict fieldwise dominance can reverse the relation ranking. Against truth $(1,1)$, residuals $(e,-e)$ are smaller in both fields than $(2e,2e)$ for $e\ne0$, but only the latter preserve equality.

**Occupation consistency.** Pair each prediction site with the same reference site. This is a valid transport plan for the occupations, so $W_{2,d_s}^2(\eta_{\widehat z},\eta_z)\le\sum_a E_a/s_a^2$, where $d_s$ is Euclidean distance in fixed scaled coordinates. Projecting this plan onto a unit vector gives the same trace bound. Accurate fields therefore control the absolute size of these discrepancies even when the ranking at a finite error is ambiguous.

**Threshold and support sensitivity.** Let a joint event be a conjunction of unary threshold tests $j$ on field $a_j$ with cut $\tau_j$, reference mass $p_\star>0$ and spatial measure $\omega$. For any margins $t_j>0$, define

$$
\delta=\sum_j\left[\omega\{|z_{a_j}-\tau_j|\le t_j\}+E_{a_j}/t_j^2\right].
$$

A changed membership requires a value near a cut or a residual of magnitude at least $t_j$. The union bound and Markov's inequality give symmetric-difference mass at most $\delta$ and $\operatorname{IoU}\ge\max(0,1-\delta/p_\star)$. Small support and near-threshold mass can weaken this bound. Unary crossings can also explain a joint change. Report the reference support and unary controls when interpreting an event. For fixed-complex persistence, bottleneck stability instead uses a uniform filtration error. Translating that bound to a native field requires control of the intervening raster and normalization maps. [Persistence stability theorem](https://doi.org/10.1007/s00454-006-1276-5).

![Difference-query error at fixed individual error, and the effect of event size on its IoU bound.](assets/02_fidelity_query_bounds.png)

*Figure 2. With unit residual MSEs the difference-query MSE spans zero to four as the residual angle varies. For the same bound on symmetric-difference mass, smaller reference support gives a weaker IoU bound. The supports of 3.69% and 8.83% come from the premise study. The curves are analytical.* [PDF master](assets/02_fidelity_query_bounds.pdf).

## 8. From one reference to a conditional feature score

### 8.1 Fidelity and conditional spread

For almost every fixed $y$, take $X\sim q_{\theta,y}$ independently of $Z\sim\mu_y$. For a field $f$ of finite second moment, write $m_f(Y)=\mathbb E[X_f\mid Y]$. Conditional centering and averaging over $Y$ give

$$
M_f=\mathbb E\|X_f-Z_f\|_w^2
=\mathbb E\|m_f(Y)-Z_f\|_w^2
+\mathbb E\|X_f-m_f(Y)\|_w^2
=\mathcal R_f^{\mathrm{mean}}+V_{\theta,f}.
$$

Independent paired MSE favors the conditional mean when unconstrained. For truth $(S,S^2)$ with equiprobable $S=\pm1$ unobserved, the mean $(0,1)$ violates the realization-level identity. Conversely, an independent draw of the true conditional law has twice the paired MSE of its exact conditional mean when the mean conditional variance is positive. This is an idealized distortion comparison. The actual SOURCE need not be a conditional mean. Member-MSE protection can penalize spread, so held-out mean error and spread have separate interpretations. [Field-risk implementation](../../../src/phycoflow_reconstruction/coherence/physical_risk.py).

### 8.2 Why the separation term enters

For a fixed feature distance $d$, expected paired attraction $\mathbb E_{X,Z}d(X,Z)$ is linear in the forecast law. A point concentrated at a minimizer of $x\mapsto\mathbb E_Z d(x,Z)$ can minimize it. For a fixed Euclidean feature and norm this point is a geometric median in unconstrained feature space. Squaring the norm would instead favor its mean. To evaluate a distribution of represented properties, use independent same-condition draws $X,X'$ to score

$$
S_d(q_y,z)=\mathbb E d(X,z)-\tfrac12\mathbb E d(X,X').
$$

The second term gives credit for spread in the chosen representation. The difference between expected forecast score and truth score is half the energy distance expression $2\mathbb E d(X,Z)-\mathbb E d(X,X')-\mathbb E d(Z,Z')$. Nonnegativity and the conditions for zero excess depend on $d$. [Proper scoring rules](https://sites.stat.washington.edu/people/raftery/Research/PDF/Gneiting2007jasa.pdf).

### 8.3 Estimation with one reference and independent members

Given one observed pair $(y,z)$ and $J\ge2$ IID conditional draws independent of $Z$ given $Y$, the fair estimate is

$$
\widehat S_d=\frac{1}{J}\sum_jd(X_j,z)
-\frac{1}{J(J-1)}\sum_{j<l}d(X_j,X_l).
$$

Unordered distinct pairs number $J(J-1)/2$, which explains the half separation and conditional unbiasedness. With fixed parameters, frozen features, integrable distances and independent observation-state pairs with fresh simulation randomness, averaging these estimates consistently estimates population conditional risk. A fixed number of masks per independent state can be averaged within the state before applying the same argument to independent state clusters. Neighboring frames from the same trajectory require a dependence argument for population inference. One paired reference per observation suffices for *comparing* risks in population. It supplies one realized outcome for that observation's forecast. [Fair ensemble scores](https://doi.org/10.1002/qj.2270).

For a genuine deterministic forecast $q_y=\delta_x$, separation is known to be zero and $d(x,z)$ is its exact score. A single draw from a stochastic forecast gives no estimate of its separation. The explicit fair U estimator above and the empirical score of an equally weighted ensemble, which uses $J^2$ in the unordered-pair divisor, correspond to different forecast objects. [Maintained pair reduction](../../../src/phycoflow_reconstruction/coherence/member_pairs.py).

### 8.4 Which population law does each distance identify?

* **State.** Let $Q_{z,r}(u)$ be the weighted quantile of the normalized field projected onto retained physical direction $r$. The one-root State distance is the norm between $(\sqrt{\beta_r}Q_{z,r})_r$ in the direct sum of $L^2(0,1)$ spaces with active weights $\beta_r>0$. The union of two or more endpoints' CDF breakpoints partitions the quantile integral exactly for finite empirical occupations, even if their site masses differ. This endpoint-dependent quadrature evaluates a fixed distance. Because a separable Hilbert space with its norm has strong negative type, zero population energy excess identifies the law of the **retained quantile functions** under finite expected feature norm. A site permutation can preserve the entire observation. [Implementation](../../../src/phycoflow_reconstruction/coherence/state_compute.py), [Lyons, Theorem 3.16](https://rdlyons.pages.iu.edu/pdf/dcov-published.pdf#page=17).
* **Scale.** In the regional profile at $\alpha=1$ the feature for one query $(a,c)$ is $\Phi_{ac}(z)=(\sqrt{\lambda_b/p_{br}}D_{br}^{ac}(z)/(s_{ba}s_{bc}))_{b,r:p_{br}>0}$ with positive lag weights and frozen positive TRAIN scales. The score compares each vector by its own Euclidean norm, then averages within and across the available self and mutual groups. Under finite first feature moments, zero population excess identifies each retained lag and region vector’s conditional law (§8.5). Dependencies between curves can still differ. Geometry and calibration are fixed in this statement. A random support requires conditioning on the sampled design and comparing like supports. [Increment implementation](../../../src/phycoflow_reconstruction/coherence/increment_scale.py). The [earlier spectral comparison](LPC_EVIDENCE.md#4-local-development-evidence-and-the-cross-system-test) used a joint norm on retained coefficients and piece means. It tested a different feature law.
* **Shape.** The fixed BaseShape distance compares persistence diagrams after diagonal augmentation. For a diagram $D$ and projection direction $u$, let $T_{u,t}(D)$ be the cumulative count of projected finite points up to $t$ minus the cumulative count of their diagonal projections. The one-dimensional transport identity writes each cross-augmented SW1 term as a fixed multiple of $\int |T_{u,t}(D)-T_{u,t}(E)|\,dt$. Fixed-count essential births add absolute differences of sorted births. Each scalar absolute difference is of negative type, as are fixed nonnegative sums and integrals of them. With common frozen scales, domain and integrable distances, the resulting score is proper. Its excess controls the scalar distributions seen by those terms. Strict identification of the joint diagram law requires a stronger property. The collaborator draft's Euclidean smoothed-Betti vector sums births and deaths separately and can lose their pairing. [Worked barcode example](../02_Computation/SSS_COMPUTATION.md#4-shape-measures-excursion-connectivity). [Implemented diagram distance](../../../src/phycoflow_reconstruction/coherence/families/topology/persistence.py), [sliced persistence construction](https://proceedings.mlr.press/v70/carriere17a.html).

**Position and the choice of distance.** For a fixed linear observation $T$ such as a band filter or a standardized signed increment field, use the squared distance $d_T(x,z)=\|T(x-z)\|_M^2$. With $e_j=T(X_j-z)$ the fair score is

$$
\widehat S_T=A_T-R_T
=\frac{2}{J(J-1)}\sum_{j<k}\langle e_j,e_k\rangle_M .
$$

For $J=2$ this is the collaborator's residual product. Its expectation given $(y,z)$ is $\|\mathbb E_q[TX\mid y]-Tz\|_M^2$ under independent draws with finite second moments. Averaging over the reference adds its irreducible conditional variance to the squared difference of conditional feature means. The excess over the true forecast therefore identifies the mean on the measured support, even though an individual estimate can be negative. A deterministic forecast uses its one squared residual. Ordinary mean member MSE also charges the generator's variance. Keep that distinction explicit when interpreting field feedback.

The Euclidean norm on a fixed vector of regional increment products instead tests its conditional **law**. Resolve the regional vector along the square roots of the regional masses and their orthogonal complement. The first projection is the global increment. Applying a gain $\sqrt\alpha$ only to the orthogonal complement preserves that projection. One Euclidean norm then measures both at once. The signed squared residual is an independent diagnostic. Agreement need not extend to the joint law across different queries or to unresolved positions.

### 8.5 From feature generating functions to a score

For a finite Euclidean feature $\Psi(z)\in\mathbb R^{m_\Psi}$ and unit $u$, set $H_{u,t}(z)=\mathbf1\{u^\top\Psi(z)\le t\}$ and $F_q(u,t)=\mathbb E_q H_{u,t}$. The bounded indicator has $\log\mathbb E_q e^{\lambda H}=\log[1+(e^\lambda-1)F_q]$. The derivative at zero gives $F_q$. This recovers the collaborator's generating-function interpretation for every field tail law. The following direct derivation also explains the exact norm used in the score.

With independent $X,X'\sim q$, the binary identity $(F_q-H(z))^2=\mathbb E|H(X)-H(z)|-\frac12\mathbb E|H(X)-H(X')|$ holds at each $(u,t)$. Integrating over $t$ converts an indicator difference into absolute projected separation. Averaging over uniform sphere measure $\sigma$ and multiplying by $c_{m_\Psi}=1/\mathbb E_\sigma|u_1|$ converts that separation to the Euclidean norm. Thus

$$
S_d(q,z)=c_{m_\Psi}\int\!\!\int (F_q-H_{u,t}(z))^2\,dt\,d\sigma(u),
\qquad d(x,z)=\|\Psi(x)-\Psi(z)\|_2 .
$$

With finite first feature moments, averaging over the true law at this observation and subtracting its own expected score yields $c_{m_\Psi}\int\!\int (F_q-F_{\mu_y})^2$. At zero excess the projected CDFs agree at all thresholds for almost every direction by right continuity. These directions are dense, so characteristic-function continuity and Cramér–Wold uniqueness give $\Psi_\# q=\Psi_\#\mu_y$. Integrating the nonnegative conditional excess over $Y$ gives agreement for almost every $y$ precisely when the population score attains the true-law value. A restricted model class can have a larger minimum. The outer sphere here is a proof device. The finite physical directions used inside State define the observation itself. [Collaborator method, Eqs. (1)–(4)](../00_Overall/method.pdf), [energy score](https://sites.stat.washington.edu/people/raftery/Research/PDF/Gneiting2007jasa.pdf).

Each strictly proper component identifies its own feature law, and a positive sum preserves that property. The dependence **between** components can still differ. For example, $(S,S)$ and $(S,-S)$ with equiprobable $S=\pm1$ have the same two coordinate marginals but opposite products. This general example bounds what follows from separate marginal identities. The current endpoint update also includes nonlinearly combined gradients and field constraints. A strong law for a fixed predictor does not establish uniform convergence for a learned network or convergence of this constrained optimizer.

## 9. From score to measured intervention

Given the observation contract and pretrained weights for a system, the design problem is to improve its declared SSS measurements subject to $\mathcal R_f\le b_f$ for every field. In the shared training profile three fresh family gradients enter a parameter-space ConFIG direction normalized by a scalar fitted to the application's own SOURCE. A PI controller sets multipliers on physical member-MSE errors. Clipping and AdamW apply the combined direction. Both the endpoint scores and the active fidelity constraint use paired dense references during training. This design extends the same reconstruction interface to a conditional generator and a genuine deterministic model. The standalone native data objective is disabled in the [shared profile](../../../configs/defaults/scalable_anchored_coherence.yaml). An active field constraint still contributes a data-dependent gradient. [Post-training strategy](../03_Posttraining/POSTTRAINING_STRATEGY.md).

### Separating single-field changes from changes in alignment

A better mixed product can arise from better individual amplitudes alone. At a lag with nonzero individual energies, write $A=\sqrt{D_b^{aa}D_b^{cc}}$ and $\rho=D_b^{ac}/A$. This $\rho$ is a cosine of weighted increment vectors. It is a diagnostic, distinct from the TRAIN-normalized product used in the loss. For paired maps indexed by $0$ and $1$,

$$
D_{b,1}^{ac}-D_{b,0}^{ac}
=\tfrac12(\rho_1+\rho_0)(A_1-A_0)
+\tfrac12(A_1+A_0)(\rho_1-\rho_0).
$$

This exact split describes a change in a signed product. Assess benefit separately against the true value. With $*$ denoting the reference, compare $A_j\rho_*$ and $A_*\rho_j$ with $A_*\rho_*$, for each $j$. The first comparison isolates amplitude error in that product. The second removes changes in amplitude. Prespecify energy floors, report excluded mass and retain the raw product on the full support. Compute products on the matched maps before the specified ensemble reduction.

For an intervention test, compare matched training with individual measurements alone and with mixed measurements restored. Use a common held-out task and compare the individual structures alongside the mixed quantity. For a strict individual-only control, score each field separately before averaging. One norm of a concatenation of individual quantile functions can still reward the joint law of those functions in a generator. Removing mixed projection directions alone therefore tests a narrower change. Shared model parameters can transmit information in either comparison. A gain in the alignment comparison and an independent physical task under mixed supervision support the role of the added information. They do not identify conditional cumulants from one reference.

### A coupling check using saved independent members

For an ensemble with $J\ge2$, partition the fields into complementary blocks $A,B$. Retain each complete map and its observation. For a physical quantity $F$, compare the original pairing with the average over **distinct** member indices,

$$
\widehat C_F=\frac1J\sum_j F(A_j,B_j)
-\frac{1}{J(J-1)}\sum_{j\ne k}F(A_j,B_k).
$$

Independence of members at fixed $y$ gives $\mathbb E[\widehat C_F\mid y]=\mathbb E_q F-\mathbb E_{q_A\otimes q_B} F$. Each block keeps the same empirical weight in both terms. This is the product-law contrast of §4 for two blocks of any size. Including all $J^2$ combinations shrinks its expectation by $1-1/J$. For bilinear $F$, the contrast is the contraction of the unbiased sample cross-covariance with the task weights.

The contrast measures how much the model's answer depends on pairing. Judge usefulness by comparing the original and decoupled answers to matched physical references across conditions. Report the signed contrast alongside the errors. Nonlinear errors of finite ensembles also depend on estimator variance. One truth per condition cannot determine the true conditional contrast. A deterministic map supplies no such re-pairing experiment.

### The same-backbone comparison across physical systems

Let $s$ index a system, with joint data law $P_s$ for sensor observations and dense states, and let $\Psi_{s,k}$ and $d_{s,k}$ specify its frozen observations and distances. Keep the backbone family and definition of the intervention fixed across systems. Within each system compare a pretrained checkpoint $\theta_{s,0}$ with its post-trained descendant $\theta_{s,1}$. For each family measure the paired change in expected score

$$
\Delta_{s,k}
=\mathbb E_{(Y,Z)\sim P_s}
 \left[S_{d_{s,k}}(q_{\theta_{s,1},Y},Z)
      -S_{d_{s,k}}(q_{\theta_{s,0},Y},Z)\right].
$$

A negative change improves that observer in its own units. The field fidelity vector and an independently specified, physically meaningful task determine whether that improvement is useful in system $s$. Use matched held-out conditions within each system and keep its sensor law, physical support, fitted observer and endpoint sampling fixed across the pair. Across systems, report the pattern of gains and losses alongside the field allowances and the scientific tasks they affect. Different quadratures and fields can change the scale and meaning of $\Delta_{s,k}$, so interpretation starts with each paired comparison. This defines a transferable *question* for the collaborator studies even when the relevant physical queries differ. [Theory evidence](LPC_EVIDENCE.md) · [Manuscript design](../00_Overall/MANUSCRIPT_GUIDE.md).
