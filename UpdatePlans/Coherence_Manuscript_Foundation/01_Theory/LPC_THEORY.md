# A theory of relational consistency for multi-field reconstruction

## 1. Scientific scope and central claim

Consider a physical system with $C$ interacting fields, sparse sensors, and a pretrained model that reconstructs all fields together. A scientist may use this reconstruction to locate an interface, calculate a joint flux, or identify spatial scales on which two fields vary together. Equal fieldwise errors can give different answers to any query that is sensitive to residual alignment. For a weighted linear combination this dependence is exact (§7). The question for post-training is whether the same backbone can give a better account of specified physical relationships within an allowance for each field's error.

The construction applies to any finite field count. Local–Pair–Collective (LPC) classifies mixed statistics by where and between which fields dependence occurs. State, Scale and Shape (SSS) turn that classification into questions one can ask of a single realized state. A conditional score uses a paired dense reference to teach the model how those measurements vary across endpoints compatible with the sensors. Each system supplies the field identities, units, measure, geometry and scientific meaning of its queries. The common backbone and learning principle can therefore be evaluated on other physical systems with different fields and spatial structures.

The earlier collaborator draft captured this central idea by moving from a conditional field law to a measurement law and then to a score that can be estimated with one reference. The fieldwise constraints address the complementary question raised by that reduction: a finite measurement leaves directions in which the reconstruction can change without penalty. Separate measurements of physical field error and scientific utility make those changes visible. [Collaborator method](../00_Overall/method.pdf) · [Field-constrained update](../03_Posttraining/POSTTRAINING_STRATEGY.md).

## 2. Common notation

| Symbol | Meaning |
| --- | --- |
| $U,\ Z=\mathcal P U\in\mathbb R^{C\times N}$ | Physical snapshot and its discrete representation. For an arbitrary multi-field system, $C$ counts physical fields and $N$ counts spatial sites. Scientific notation puts field $a$ before site $i$. Single-endpoint runtime batches use $[B,N,C]$. |
| $Y,\ \mu_y,\ X,\ q_{\theta,y}$ | Sensor observation including its layout, $\mu_y=\mathcal L(Z\mid Y=y)$, generated endpoint $X=\widehat Z_\theta(y,\xi)$ with fresh latent $\xi$, and its conditional law. Deterministic endpoints have a Dirac law. |
| $\theta_0,\ \nu,\ h,\ K_\nu$ | Pretrained SOURCE parameters, a specified field law, a probe in $\mathbb R^{C\times N}$, and the log moment-generating function. |
| $n,s,m$ | Number of factors, distinct sites, and distinct physical fields in one cumulant. |
| $w_i,\ Q,\ \mathbf M,\ \Phi$ | Normalized physical site weights, $Q=\operatorname{diag}(w_i)$, spectral mass matrix, and a retained mass-orthonormal spatial basis. Shape has a separately declared raster and mask. |
| $s_a,\ \Delta_a,\ E_a,\ G$ | Positive scale of field $a$, prediction-minus-reference residual, its physical weighted mean square, and the residual Gram matrix. Joint queries specify units or use fixed normalized coordinates. |
| $\eta_z,\ \Psi_k,\ d_k,\ \mathcal D_k$ | Occupation of a snapshot, a fixed observation map for family $k$, its endpoint distance, and its forecast discrepancy or score as specified. |
| $B,J,M$ | Minibatch size, members sharing one observation, and retained spectral modes. $N$ counts sites throughout this chapter. |
| $\mathcal R_f,\ b_f,\ M_f,\ V_{\theta,f}$ | Field-risk functional and its bound, member paired-MSE and conditional model spread on the declared physical measure. |
| State, Scale, Shape | Runtime families named `global_distribution`, `multiscale_spectrum` and `topology`. |

## 3. Conditional field and feature laws

Fix the physical support shared by reference and prediction within one system, and take a standard Borel observation space, so $\mu_y$ is defined for almost every sensor observation. A full-grid law is determined by $\mathbb E_\nu e^{i\langle h,Z\rangle}$ over all probes $h$. For a measurable family map $\Psi_k$, the immediate scientific target is its **pushforward** $(\Psi_k)_\#\mu_y$, the law of a specified measurement across compatible snapshots. In the supplied formulation $P_y=\mu_y$ and $\Phi_k=\Psi_k$. The physical basis $\Phi$ in this chapter is a different object. [Collaborator method, pp. 1–2](../00_Overall/method.pdf).

If the sampled geometry varies between examples, include its description in the conditioning or project each pair to a declared common representation. State needs comparable physical mass and co-located field values. Scale needs a spatial operator and boundary convention. Shape needs a domain on which connectivity has the intended meaning. The current 2D cubical observer measures topology on its declared raster. An application requiring native 3D connectivity would need a different Shape observer with its own definition and validation. [Field count and domain support on main](../02_Computation/SSS_EVIDENCE.md#field-count-and-domain-support-on-main).

Where local exponential moments exist, $K_\nu(\Psi_k,g)=\log\mathbb E_\nu\exp(g^\top\Psi_k(Z))$ also describes a finite feature law. For a linear map $A$, $K_\nu(A,g)=K_\nu(A^\top g)$ exactly. Quantiles and excursion geometry are nonlinear. Their generating functions describe transformed fields. This distinction explains why the next classification motivates features and why the conditional score in §8 can be used without estimating a cumulant tensor.

## 4. The exact LPC partition on a grid

**Proposition 1.** Suppose $\mathbb E_\nu e^{\langle h,Z\rangle}$ is finite on a neighborhood of zero. Then $K_\nu(h)=\log\mathbb E_\nu e^{\langle h,Z\rangle}$ has an absolutely convergent Taylor series in a smaller neighborhood. The coefficient of an ordered list of $n$ field-site indices is its joint cumulant divided by $n!$ when all ordered lists are summed. Subtract the whole-field marginal terms to obtain

$$
K_\nu^\times(h)=K_\nu(h)-\sum_{a=1}^C K_{\nu_a}(h_a)
=K^\times_{\nu,\mathsf L}(h)+K^\times_{\nu,\mathsf P}(h)+K^\times_{\nu,\mathsf C}(h).
$$

**Proof.** Subtraction leaves exactly the tuples with $m\ge2$. Every such tuple satisfies exactly one of the following conditions. Local has $s=1$ and any $n\ge2$. Pair has $s=2$ and $n=2$, hence $m=2$. Collective has $s\ge2$ and $n\ge3$. Absolute convergence permits regrouping. At any finite order for which cumulants exist, classification of the finite list of coefficients is algebraic. $\square$

For example, $\operatorname{Cov}(Z_{ai},Z_{bi})$ with $a\ne b$ is Local, while $\operatorname{Cov}(Z_{ai},Z_{bj})$ with $i\ne j$ is Pair. A third cumulant of $Z_{ai},Z_{aj},Z_{bj}$ is Collective even though it involves just two sites. Whole-field self terms include all orders of single-field spatial organization. With one field the mixed partition is empty and the self observations still apply. The three sector contributions are signed. This partition assigns each coefficient once and supplies no ordering of physical importance or weights for a loss function.

![Local, Pair and Collective terms classified by field multiplicity, order and site count.](assets/01_lpc_partition.png)

*Figure 1. LPC classifies mixed cumulants exactly under local exponential moments. Each arrow to a computational family selects one way to observe the corresponding physical structure. Each family can also respond to self-field structure.* [PDF master](assets/01_lpc_partition.pdf).

## 5. Why State, Scale and Shape are useful reductions

| Question about one snapshot | Reduction and its mathematical justification | Information lost or mixed |
| --- | --- | --- |
| Which values occupy the same physical location? | **State** pools $\eta_z=\sum_i w_i\delta_{z_{\cdot i}}$. Axial projections track individual fields. Mixed directions track simultaneous field values. One-dimensional quantiles compare their occupations on a common probability axis. | A common measure-preserving permutation of all sites leaves State unchanged. Raw joint discrepancies can respond to unary errors as well as changes in dependence. |
| Where and over what displacement do fields vary together? | **Increment Scale** uses diagonal and off-diagonal entries of one weighted increment Gram matrix. The [window family](../02_Computation/SSS_COMPUTATION.md#one-window-family-for-global-and-regional-increments) retains a global projection and controls the sensitivity to its regional residual. | Products are unchanged by simultaneous sign reversal. Mutual measures a contrast of coincident and displaced covariances in the LPC comparison. |
| Which signed spatial patterns do fields share? | **Historical spectral Scale** removes and retains each connected piece's mean, transforms the residual into fixed signed modal coordinates and groups them by scale. For a full quadrature-orthonormal basis $V$, coefficient cross-covariance equals $V^\top Q\Gamma_{ab}QV$, where $\Gamma_{ab}$ is the spatial cross-covariance of the fields passed to the projection (piece-centered residuals for the centered coefficients). Retaining a fixed set of coefficients gives a finite observation of this structure. | Truncation omits spatial detail. Mixed spectral statistics generally include both the coincident and distinct-site parts of $\Gamma_{ab}$. Per-snapshot signed coefficients are observable with one state. A conditional covariance needs an ensemble or population law. |
| How do selected combinations connect across sites? | **Shape** constructs unary and signed joint excursions on a declared 2D complex. A pair of simultaneous inequalities can be encoded by a maximum of the two signed, scaled fields. Persistence records when connected components and holes appear and disappear as the threshold varies. | Diagrams can agree after spatial relocation. A Gaussian field can have rich excursions with all cumulants above order two equal to zero. Thus topology can respond to several LPC sectors. |

The order reflects the physical information retained by each measurement. State discards position, Increment Scale retains signed products on physical displacements with optional regional resolution, and Shape tests connectivity on the declared raster. None implies a requirement that every downstream task depend on all three. A way to justify any particular reduction is to specify the task $\chi$. If $\chi=g\circ\Psi+r$ with $g$ $L$-Lipschitz and $|r|\le\epsilon$ on both supports, coupling the feature laws gives

$$
|\mathbb E_q\chi-\mathbb E_\mu\chi|\le L\,W_1(\Psi_\#q,\Psi_\#\mu)+2\epsilon .
$$

The remainder must be justified for that task. For a concrete example, the spatial mean of a normalized product of two fields depends on their joint occupation, while an oriented flux through a particular boundary depends also on boundary location and normal. A pooled State measurement can discard precisely that information. A collaborator with collocated density and velocity and a known boundary quadrature could use mass flux as an independent task. This example specifies what evidence the task needs. It supplies no universal value of $\epsilon$ for SSS. The sign, support, mask, means, windows and scales define which question each implementation answers. [Computation chapter](../02_Computation/SSS_COMPUTATION.md).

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

## 6. Which randomness is being measured?

At fixed $z$, a random site $I$ with $\Pr(I=i)=w_i$ samples the spatial occupation $\eta_z$. At fixed $y$, independent latents produce different endpoints with law $q_{\theta,y}$. Across pairs $(Y,Z)$, the outer expectation averages performance over observations. As a simple example, two deterministic fields equal to $(-1,1)$ at two equally weighted sites have spatial covariance one and zero model variance at each site given $y$.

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

At fixed $y$, take $X\sim q_{\theta,y}$ independently of $Z\sim\mu_y$. For a field $f$ of finite second moment, write $m_f(Y)=\mathbb E[X_f\mid Y]$. Conditional centering gives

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
* **Scale.** The positive full-joint norm anchor identifies the conditional law of the retained signed coefficients and connected-piece means, under finite first moments. Fixed nonnegative proper auxiliary scores preserve that conclusion provided each is minimized at the truth. Signed-pair, log-power, correlation and regional queries alter sensitivity and gradients. The empirical effect of retaining a joint anchor alone is an ablation question. [Computation chapter](../02_Computation/SSS_COMPUTATION.md), [Round 7 joint-anchor comparison](LPC_EVIDENCE.md#4-local-development-evidence-and-the-cross-system-test).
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

Given the observation contract and pretrained weights for a system, the design problem is to improve its declared SSS measurements subject to $\mathcal R_f\le b_f$ for every field. In the shared training profile three fresh family gradients enter a parameter-space ConFIG direction normalized by a scalar fitted to the application's own SOURCE. A PI controller sets multipliers on physical member-MSE errors. Clipping and AdamW apply the combined direction. Both the endpoint scores and active fidelity constraint use paired dense references during training. This design extends the same reconstruction interface to a conditional generator and a genuine deterministic model. A velocity pretraining loss belongs to its source architecture. [Post-training strategy](../03_Posttraining/POSTTRAINING_STRATEGY.md).

### The same-backbone comparison across physical systems

Let $s$ index a system, with joint data law $P_s$ for sensor observations and dense states, and let $\Psi_{s,k}$ and $d_{s,k}$ specify its frozen observations and distances. Keep the backbone family and definition of the intervention fixed across systems. Within each system compare a pretrained checkpoint $\theta_{s,0}$ with its post-trained descendant $\theta_{s,1}$. For each family measure the paired change in expected score

$$
\Delta_{s,k}
=\mathbb E_{(Y,Z)\sim P_s}
 \left[S_{d_{s,k}}(q_{\theta_{s,1},Y},Z)
      -S_{d_{s,k}}(q_{\theta_{s,0},Y},Z)\right].
$$

A negative change improves that observer in its own units. The field fidelity vector and an independently specified, physically meaningful task determine whether that improvement is useful in system $s$. Use matched held-out conditions within each system and keep its sensor law, physical support, fitted observer and endpoint sampling fixed across the pair. Across systems, report the pattern of gains and losses alongside the field allowances and the scientific tasks they affect. Different quadratures and fields can change the scale and meaning of $\Delta_{s,k}$, so interpretation starts with each paired comparison. This defines a transferable *question* for the collaborator studies even when the relevant physical queries differ. [Theory evidence](LPC_EVIDENCE.md) · [Manuscript design](../00_Overall/MANUSCRIPT_GUIDE.md).
