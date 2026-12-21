# A theory of relational consistency for multi-field reconstruction

## 1. Scientific scope and central claim

Suppose a monitoring instrument measures temperature at scattered sites, while a downstream calculation needs the amount of a species in hot fluid or the material transported across a section. A reference simulation can supply such a quantity even when the instrument cannot observe it directly. The locations, units and fields in that calculation define the application. The scientific question is whether the same observations and training states can yield a more useful joint reconstruction at an acceptable error in each field.

Sparse inversion and image super-resolution both leave ambiguity whenever different admissible states produce the same observation. In a multi-field application the physically defined readout can involve products of fields, simultaneous threshold crossings or a balance over a control volume. Known-equation methods can impose an available differential operator, its coefficients and boundary information directly. The present approach uses measurements of paired dense states to supervise relationships expressible on the recorded fields. A computable equation residual could also serve as an external test. The two approaches can be used in the same study. [Image reconstruction and distortion](https://arxiv.org/abs/1711.06077) · [Physics-informed solutions and discovery](https://maziarraissi.github.io/PINNs/)

For any finite number of fields, Local–Pair–Collective (LPC) organizes mixed statistics by where and between which fields dependence occurs. State, Scale and Shape (SSS) provide computable observations of a realized state. Following the collaborator's formulation, the target is the distribution of a specified observation of the reconstructed state given the sensors. Finite field errors leave several such distributions possible. A relation score supplies a preference among predictions within fieldwise risk allowances. Whether the backbone can realize an improvement, and whether that improvement helps an unoptimized physical readout, are measured questions. [Collaborator method](../00_Overall/method.pdf) · [Field-constrained update](../03_Posttraining/POSTTRAINING_STRATEGY.md)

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

**Observation ambiguity and learning error.** Write the data supplied at inference as $Y=(M,H_M(Z)+\varepsilon)$, including the realized mask or sensor layout $M$. Under the intended deployment law let $m^\star(Y)=\mathbb E[Z\mid Y]$. For a fixed deterministic predictor $f$, assume a finite second moment and fixed positive field scales. Use $\|v\|^2=\sum_{a,i}w_i(v_{ai}/s_a)^2$. Conditional centering gives

$$
R(f)=\mathbb E\|f(Y)-Z\|^2
=\underbrace{\mathbb E\|Z-m^\star(Y)\|^2}_{R^\star}
+\mathbb E\|f(Y)-m^\star(Y)\|^2 .
$$

The cross term vanishes upon conditioning on $Y$. The first term is positive precisely when the target varies at fixed sensor information on a set of positive probability and measured mass. A sparse observation can determine a state exactly on a sufficiently restricted data manifold. An application readout $H$ has its own irreducible squared error $\mathbb E\,\operatorname{Var}(H(Z)\mid Y)$ for scalar prediction. It can be small even when much of the full field is uncertain. For a fitted $f_{\mathcal D}$ in a backbone class $\mathcal F$, the excess above $R^\star$ splits into $\inf_{g\in\mathcal F}R(g)-R^\star$ and $R(f_{\mathcal D})-\inf_{g\in\mathcal F}R(g)$. The former concerns approximation capacity. Finite sampling, fitting choices and optimization enter the latter. Risk here evaluates the fitted rule on the deployment law. A dense-input autoencoder provides a comparison specific to its bottleneck and decoder. An ordering of optimal errors requires nested information and compatible predictor classes. One trained autoencoder's observed error gives no lower bound for another architecture. [Conditional expectation as orthogonal projection](https://link.springer.com/article/10.1186/s40323-016-0075-7)

**What training coverage can determine.** Consider two possible data laws with identical sensor-input distributions and the same scalar target everywhere except in one identifiable regime of probability $p$. On that regime the target is identically $+a$ under one law and $-a$ under the other. Both laws have zero Bayes error. A training set of $n$ independent conditions misses the regime with probability $(1-p)^n$. Given that event the two sets of training observations have the same distribution. For any prediction $t$ at such a test input, the average of its two possible squared errors is $t^2+a^2$. Hence at least one law has expected prediction risk of at least $p(1-p)^n a^2$, averaging over both training and test draws. Coverage can therefore limit what is learnable without assumptions linking regimes. The bound belongs to this two-law example. Test error for an actual dataset depends on its distribution, observation process, model and assumptions tying regimes together. Consecutive frames or new masks on one state do not supply the independent regimes used in this calculation.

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
| Which signed spatial patterns do fields share? | **Scale** removes and retains each connected piece's mean, transforms the residual into fixed signed modal coordinates and groups them by scale. For a full quadrature-orthonormal basis $V$, coefficient cross-covariance equals $V^\top Q\Gamma_{ab}QV$, where $\Gamma_{ab}$ is the spatial cross-covariance of the fields passed to the projection (piece-centered residuals for the centered coefficients). Retaining a fixed set of coefficients gives a finite observation of this structure. | Truncation omits spatial detail. Mixed spectral statistics generally include both the coincident and distinct-site parts of $\Gamma_{ab}$. Per-snapshot signed coefficients are observable with one state. A conditional covariance needs an ensemble or population law. |
| How do selected combinations connect across sites? | **Shape** constructs unary and signed joint excursions on a declared 2D complex. A pair of simultaneous inequalities can be encoded by a maximum of the two signed, scaled fields. Persistence records when connected components and holes appear and disappear as the threshold varies. | Diagrams can agree after spatial relocation. A Gaussian field can have rich excursions with all cumulants above order two equal to zero. Thus topology can respond to several LPC sectors. |

The order reflects the physical information retained by each measurement. State discards position, Scale restores signed position-dependent coefficients on selected modes, and Shape tests connectivity on the declared raster. None implies a requirement that every downstream task depend on all three. A way to justify any particular reduction is to specify the task $\chi$. If $\chi=g\circ\Psi+r$ with $g$ $L$-Lipschitz and $|r|\le\epsilon$ on both supports, coupling the feature laws gives

$$
|\mathbb E_q\chi-\mathbb E_\mu\chi|\le L\,W_1(\Psi_\#q,\Psi_\#\mu)+2\epsilon .
$$

Applying this inequality to a trained model requires a transport bound in the specified feature space and an approximation error for the chosen task. A measured decrease in one finite-sample SSS score alone supplies neither value. For a concrete example, the spatial mean of a normalized product of two fields depends on their joint occupation, while an oriented flux through a particular boundary depends also on boundary location and normal. A pooled State measurement can discard precisely that information. A collaborator with collocated density and velocity and a known boundary quadrature could use mass flux as an independent task. This example specifies what evidence the task needs. It supplies no universal value of $\epsilon$ for SSS. The sign, support, mask, means, windows and scales define which question each implementation answers. [Computation chapter](../02_Computation/SSS_COMPUTATION.md).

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

**An endpoint comparison follows directly.** Fix one checkpoint per model and a readout $q$ with constituent fields $A_q$. For models $m$ and $n$ on a common panel, ask whether $E_{ma}<E_{na}$ for every $a\in A_q$ still allows $L_q(m)>L_q(n)$, where $L_q$ is the measured readout error. For a scalar query the panel loss can be the mean of per-snapshot absolute errors. The field MSE in this comparison averages native spatial MSE over the same snapshots. A second estimand applies both comparisons within each snapshot and counts the reversals among eligible model pairs. Aggregating before ordering and ordering before counting can yield different results. Both comparisons use fixed model weights. [Combustion endpoint evidence](LPC_EVIDENCE.md#2-evidence-for-the-finite-error-premise)

The Gram matrix above describes paired residuals for a given prediction and truth. The cumulants in §4 describe a field law. Equal Gram diagonals leave ambiguity in the linear query error even with exact arithmetic. To turn this into *reachable* room for improvement, take a feasible pretrained parameter $\theta_0$, a scalar relation risk $L(\theta)$, and field bounds $R_a(\theta)\le b_a$. For differentiable risks, one sufficient local condition is a parameter direction $v$ with $\nabla L(\theta_0)^\top v<0$ and $\nabla R_a(\theta_0)^\top v<0$ for each active field bound. Every sufficiently small positive step along $v$ then reduces $L$ and remains feasible, by differentiability for the active bounds and continuity for slack ones. A restricted backbone or a constrained optimum can exclude such improvement. The empirical test is the paired change in the chosen score together with all field errors. The Gram result alone supplies neither a parameter direction nor a guarantee for post-training.

**Occupation consistency.** Pair each prediction site with the same reference site. This is a valid transport plan for the occupations, so $W_{2,d_s}^2(\eta_{\widehat z},\eta_z)\le\sum_a E_a/s_a^2$, where $d_s$ is Euclidean distance in fixed scaled coordinates. Projecting this plan onto a unit vector gives the same trace bound. Accurate fields therefore control the absolute size of these discrepancies even when the ranking at a finite error is ambiguous.

**Threshold and support sensitivity.** Let a joint event be a conjunction of unary threshold tests $j$ on field $a_j$ with cut $\tau_j$, reference mass $p_\star>0$ and spatial measure $\omega$. For any margins $t_j>0$, define

$$
\delta=\sum_j\left[\omega\{|z_{a_j}-\tau_j|\le t_j\}+E_{a_j}/t_j^2\right].
$$

A changed membership requires a value near a cut or a residual of magnitude at least $t_j$. The union bound and Markov's inequality give symmetric-difference mass at most $\delta$ and $\operatorname{IoU}\ge\max(0,1-\delta/p_\star)$. Small support and near-threshold mass can weaken this bound. Unary crossings can also explain a joint change. Report the reference support and unary controls when interpreting an event. For fixed-complex persistence, bottleneck stability instead uses a uniform filtration error. Translating that bound to a native field requires control of the intervening raster and normalization maps. [Persistence stability theorem](https://doi.org/10.1007/s00454-006-1276-5).

For the actual CO monitor let $S$ denote the species mass fraction, $B=1[T>\tau]$, and $H=\sum_i w_i S_iB_i$. Let $\widehat B$ be the predicted hot mask, $\widehat p=\sum_iw_i\widehat B_i$, and $C_S=\|S\|_\infty$ for the reference snapshot. Expanding $\widehat S\widehat B-SB=(\widehat S-S)\widehat B+S(\widehat B-B)$ gives, for each $t>0$,

$$
|\widehat H-H|\le \sqrt{\widehat p E_S}
+C_S\left[\omega\{|T-\tau|\le t\}+E_T/t^2\right].
$$

A wrong alert at the condition-level cut $h$ requires $|\widehat H-H|\ge |H-h|$. Two margins enter this calculation. The temperature margin measures the area that can change hot membership. The burden margin measures how far the reference lies from a decision boundary.

For hot backflow let $J=\{T>\tau,\, U_1<0\}$ and $A=\omega(J)$. Apply the joint-event bound above with cuts $\tau$ and zero. Then $|\widehat A-A|\le\omega(\widehat J\mathbin{\triangle}J)\le\delta$. More precisely, the signed area error equals false area minus missed area. Their sum is the mass of the symmetric difference. For nonempty union it equals $(1-\operatorname{IoU})\,\omega(\widehat J\cup J)$. A small net area error can therefore coexist with poor localization. On TEST frame 9433 the repaired Senseiver misses less hot backflow and declares more false area. Both changes are visible on the same map. [Measured areas and mask errors](../Premise_Visualization_Study/Manuscript_Background/evidence/test_hot_backflow_repair.csv)

A downstream temperature imposes an additional support condition. Write $u=\max(U_1,0)$, $T_f=\langle uT\rangle_y/\langle u\rangle_y$, with transverse quadrature on the fixed section. When both forward weights have positive means, the exact identity
$$
\widehat T_f-T_f =
\frac{\langle \widehat u(\widehat T-T)\rangle_y
+\langle(\widehat u-u)(T-T_f)\rangle_y}
{\langle\widehat u\rangle_y}
$$
separates the local temperature error from misplacing the forward-flow weights. A small predicted denominator makes this ratio sensitive, and plane-averaged MSE can conceal errors concentrated on the downstream line. With zero denominator the temperature is undefined. The six-model comparison scores this query on 95 common TEST frames. [Physical definitions and support counts](../Premise_Visualization_Study/Manuscript_Background/evidence/engineering_response_protocol.md)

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

Applying the projection identity in §3 to $m_f$ separates the physical conditional variance, the error of the forecast mean relative to the conditional mean, and the forecast spread. Write $R_f^\star=\mathbb E\|Z_f-m_f^\star(Y)\|_w^2$ for the first term in physical field units squared. An independent draw of the true conditional law incurs $2R_f^\star$ in paired MSE. Preserving a member-MSE budget can therefore exert pressure on spread. Both mean error and spread should be reported.

A further issue arises even for the exact conditional mean. For a co-located product readout $H(z)=\sum_i w_i z_{ai}z_{bi}$, conditional centering gives

$$
\mathbb E[H(Z)\mid Y]-H(m^\star(Y))
=\sum_i w_i\operatorname{Cov}(Z_{ai},Z_{bi}\mid Y).
$$

Thus substitution of the MSE-optimal fields into an advective product can omit a covariance contribution. For linear $H$, the substitution is exact. A deterministic repair can assign priority to such a nonlinear readout within its field allowances, subject to feasibility in §7. A stochastic output can also express conditional dependence. A single stochastic draw still experiences the physical ambiguity at that sensor input. [Field-risk implementation](../../../src/phycoflow_reconstruction/coherence/physical_risk.py).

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
