# Local–Pair–Collective theory for coupled-field reconstruction

Revised 3 December 2026 to align the finite-score and risk contracts with completed Adaptive Repair R12 and the R13 implementation audit. The 26 November collaborator `method.pdf` review, valid proofs, source attribution and dated evidence are preserved in the [evidence companion](LPC_EVIDENCE.md). This revision corrects the current J1/norm, physical member-MSE and frozen-observer interpretation without changing the LPC proof or claiming a new convergence theorem.

## 1. Scientific scope and central claim

This document gives the common mathematical notation and theory behind the State, Scale and Shape (SSS) computation. Its central result is that **at finite reconstruction error, fieldwise error magnitudes do not generally determine the errors of specified joint-state queries**. It proves that statement and complementary consistency bounds. Local–Pair–Collective (LPC) classifies mixed cumulants exactly under an explicit analytic assumption. The SSS observables are finite, interpretable questions motivated by that classification; they are neither equal to nor a lossless implementation of the LPC sectors.

The target is a conditional joint field given sparse observations. The objective is to improve declared within-state relationships while preserving separately measured fieldwise fidelity. That objective is testable, not guaranteed by the classification. A deterministic endpoint is a point estimate; a generative endpoint also raises conditional-distribution questions. Both require the observation contract, reference, measure and units to be stated.

This is a static-field/snapshot formulation. It does not establish temporal coherence, identify causal interactions, derive governing equations or turn empirical statistical agreement into a certificate of physical validity. Applications to dynamics require an additional temporal observation space. Source interpretation, literature, implementation mappings and current evidence live in [LPC_EVIDENCE.md](LPC_EVIDENCE.md); finite score definitions and optimization details live in [SSS computation](../02_Computation/SSS_COMPUTATION.md) and [post-training strategy](../03_Posttraining/POSTTRAINING_STRATEGY.md).

## 2. Common notation

| Symbol | Definition and convention |
| --- | --- |
| $U=(U_a)_{a=1}^{C}$ | Random multi-field state on $\Omega\subset\mathbb{R}^d$; $C$ is the number of physical fields |
| $x_i$, $N$ | Spatial sites and their number; $i,j$ index sites |
| $Z=\mathcal{P} U$ | Measurable finite-grid or finite-cell state in $\mathbb{R}^{C\times N}$; $Z_{ai}=U_a(x_i)$ when point evaluation is defined |
| $w_i$ | Declared spatial weights, $w_i\geq0$, $\sum_iw_i=1$; equal node weights are a numerical choice |
| $Y=\mathcal{M}(U)+\varepsilon$ | Partial, sparse observations, including the measurement operator and optional noise |
| $\mu_y^U$, $\mu_y$ | Continuum conditional law and its grid pushforward: $\mu_y=\mathcal{P}_\#\mu_y^U=\mathcal{L}(Z\mid Y=y)$ |
| $\widehat{Z}_\theta(y,\xi)$, $q_{\theta,y}$ | Model endpoint and its law; $\xi\sim\rho$ is a latent sampling variable and is omitted for deterministic models |
| $\theta_0$ | Immutable pretrained SOURCE parameters |
| $\nu$ | A generic specified law, such as a fixed-$y$ conditional law or a declared population mixture |
| $h=(h_{ai})$, $K_\nu(h)$ | Formal cumulant source and cumulant-generating function |
| $n,s,m$ | Cumulant order, number of distinct spatial sites, and number of distinct physical fields |
| $\mathsf{L},\mathsf{P},\mathsf{C}$ | Local, Pair, and Collective sectors; $\mathsf{C}$ is not the field count $C$ |
| $\Psi_k$, $\mathcal{D}_k$ | Selected observable and computational discrepancy, $k\in\{\mathrm{state},\mathrm{scale},\mathrm{shape}\}$ |
| $s_a>0$, $\|\Delta_a\|_w^2$ | Declared field scale and weighted field error $\sum_iw_i \Delta_{ai}^2$ |
| $B,J,M$ | Batch size, independent conditional draws per observation, and number of retained spectral modes |
| $\eta_Z$, $\widetilde{\eta}_Z$ | Raw occupation and its fixed field-normalized pushforward; $A_s(v)_a=(v_a-o_a)/s_a$ |
| $Q$, $\mathbf{M}$, $\Phi$ | Normalized quadrature matrix, spectral mass matrix, and a mass-orthonormal retained spatial basis |
| $r_{a,t}$, $r_a^0$, $\widehat{b}_a$ | Scalar sampled TRAIN risk, its SOURCE reference, and proxy bound; distinct from residual vector $\Delta_a$ |
| $K$ | Number of mixed State projection directions; $K_\nu$ remains the cumulant-generating function |
| $L$ | Number of one-sided tests in a joint event; distinct from Local sector $\mathsf{L}$ |
| $\mathcal{R}_a$, $\mathcal{R}_a^0$, $b_a$ | Field-$a$ endpoint risk, SOURCE risk, and accepted bound; defined in the training document |
| State / Scale / Shape | Runtime families `global_distribution` / `multiscale_spectrum` / `topology`; scientific views, not exact LPC sectors |
| $\chi_\nu$ | Characteristic function or functional of a declared field law; unlike a moment-generating function it requires no exponential moments |
| $\Psi$, $m_\Psi$, $\sigma$ | A fixed generic feature map, its finite output dimension, and uniform probability on the corresponding unit sphere |
| $n_{\mathrm{obs}}$ | Number of independent observation-state pairs or state clusters in the statistical argument |
| $M_f$, $V_{\theta,f}$ | Positive member paired-MSE risk and conditional model spread; distinct from signed corrected mean-risk $\mathcal R_f^{\mathrm{mean}}$ |

For source-level tensors, the implementation uses batch/query/field order $[B,N,C]$. The scientific notation $Z_{ai}$ puts the field first. Every adapter or extraction script must declare the transpose; field order is a physical contract, not a plotting convention. Field count is general, $C\ge1$; $(\mathrm{CH4},\mathrm{CO},T,U_1,p)$ is the combustion case's configured order, not a premise of the theory. State occupation weights, Scale operator masses and Shape raster masks are separately declared geometry objects. General field count does not imply arbitrary spatial topology: current Shape is 2D cubical H0/H1, while graph Scale has graph-scale semantics in general coordinate dimension.

## 3. Reconstruction as conditional joint-state inference

Assume standard Borel state and observation spaces and a measurable discretization $\mathcal{P}$. Conditional laws are interpreted for $P_Y$-almost every $y$; a version can be changed on a null set. All finite-grid law comparisons below use the same sites, ordering, mask and field units. The target and model law are

$$
\mu_y=\mathcal{P}_\#\mu_y^U=\mathcal{L}(\mathcal{P} U\mid Y=y),\qquad
q_{\theta,y}=\mathcal{L}\bigl(\widehat{Z}_\theta(y,\xi)\bigr).
$$

A deterministic model provides a point estimate and therefore a Dirac law at fixed $y$. A generative model provides a conditional sample law. Neither a low pointwise error nor a plausible unobserved field alone establishes that all reconstructed fields belong together for the measured realization. Observation compatibility, fieldwise distortion, within-state relationships, and conditional uncertainty are distinct evaluation questions.

### 3.1 A complete law description and its finite observation

For a finite grid, the characteristic function

$$
\varphi_\nu(t)=\mathbb{E}_\nu\exp\!\left(\mathrm{i}\sum_{a=1}^{C}\sum_{i=1}^{N}t_{ai}Z_{ai}\right),\qquad t\in\mathbb{R}^{CN},
$$

determines the complete finite-dimensional law. This statement does not require exponential moments. Equality at a finite collection of probes does not have that implication.

For a continuum formulation, one may use

$$
\Phi_\nu[\zeta]=\mathbb{E}_\nu\exp\!\left(\mathrm{i}\sum_{a=1}^{C}\int_\Omega \zeta_a(x)U_a(x)\,\mathrm{d}x\right).
$$

The state space, Borel structure, integrability, and a law-determining class of admissible probes must be specified before claiming continuum-law identification. In $L^p$, individual point values are only defined almost everywhere; finite-cell measurements or correlation measures provide a cleaner formulation than unrestricted point evaluation. The correlation-measure correspondence of Fjordholm, Lanthaler and Mishra supplies a rigorous precedent under its consistency, moment, symmetry, and diagonal-continuity hypotheses. It does not imply that a finite collection of SSS statistics determines an $L^p$ law. [Primary paper](https://arxiv.org/abs/1605.05960).

The manuscript can introduce the random-field viewpoint in the continuum, then state and prove LPC on a finite discretization. A continuum limit is a separate theoretical question, not a prerequisite for a sound finite-grid method.

One precise continuum option is a separable Hilbert space $\mathcal H=L^2(\Omega,\omega;\mathbb R^C)$ with its Borel sigma algebra. For a Borel law $\nu$ on $\mathcal H$, its characteristic functional is $\chi_\nu(h)=\mathbb E_\nu\exp(i\langle h,U\rangle_{\mathcal H})$, $h\in\mathcal H$. Equality for every $h$ determines the law: linear combinations of finitely many orthonormal-basis coordinates determine their joint laws by finite-dimensional characteristic-function uniqueness, and those coordinates generate the Borel sigma algebra of a separable Hilbert space. This description concerns equivalence classes of functions; point evaluation still needs additional regularity or cell measurements.

For a fixed measurable observation map $\Psi_k$, define $\nu_k=(\Psi_k)_\#\nu$. Comparing $\nu_k$ is a well-defined observation of the field law, including when $\Psi_k$ is nonlinear. If its local exponential moments exist, one may write $K_{\nu_k}(g)=\log\mathbb E_\nu e^{g^\top\Psi_k(Z)}$. A linear map $A$ satisfies $K_{A_\#\nu}(g)=K_\nu(A^\top g)$ on the common domain. A nonlinear quantile or topology map has no such general identity: its cumulants describe the feature law, rather than a selected original LPC sector. Exponential moments of nonlinear features require their own justification; characteristic functions and the energy-score result below avoid this requirement.

### 3.2 What reduction means in this manuscript

The framework selects computable, physically interpreted measurements of a much richer conditional law. It does not yet define an operator-norm approximation to a complete random-field consistency functional. Such a claim would require a chosen full-law discrepancy, an approximating sequence of observations, and assumptions controlling the unobserved remainder. LPC supplies organization; the actual discretization, observable bank, quadrature and scoring rule supply separate approximations. Section 8.8 gives a narrower, task-specific factorization criterion under which an observation can control a declared scientific functional.

## 4. An exact LPC partition of the mixed cumulant expansion

### 4.1 Assumption and generating function

Assume that $\mathbb{E}_\nu e^{\langle h,Z\rangle}<\infty$ in an open neighborhood of $h=0$ in $\mathbb{R}^{CN}$. The assumption concerns the specific law $\nu$ being expanded. Then

$$
K_\nu(h)=\log\mathbb{E}_\nu e^{\langle h,Z\rangle}
$$

has a convergent analytic expansion in a sufficiently small neighborhood of zero. The joint cumulant of an ordered list of field-site indices is

$$
\kappa^{(n)}_{\nu;a_1\cdots a_n}(i_1,\ldots,i_n)
=\left.\frac{\partial^nK_\nu}{\partial h_{a_1i_1}\cdots\partial h_{a_ni_n}}\right|_{h=0}.
$$

Repeated indices are allowed. The order $n$ counts factors in the cumulant, not the number of distinct factors. Consequently $s\leq\min(n,N)$ and $m\leq\min(n,C)$.

For fixed $n,s,m$, let $\mathcal{I}_{n,s,m}$ be the set of ordered $n$-tuples $((a_1,i_1),\ldots,(a_n,i_n))$ having exactly $s$ distinct site labels and $m$ distinct field labels. Define

$$
K_\nu^{(n,s,m)}(h)
=\frac{1}{n!}\sum_{\mathcal{I}_{n,s,m}}
\kappa^{(n)}_{\nu;a_1\cdots a_n}(i_1,\ldots,i_n)
\prod_{r=1}^{n}h_{a_ri_r}.
$$

The ordered-tuple convention and the factor $1/n!$ must be retained together. A sum over unordered multisets requires different multiplicity factors.

For completeness, local analyticity follows by choosing $\delta>0$ with every corner $\delta\epsilon$, $\epsilon\in\{-1,1\}^{CN}$, inside the MGF domain. Then $\mathbb{E} e^{\delta\sum_j|Z_j|}\le\sum_\epsilon\mathbb{E} e^{\delta\epsilon^\top Z}<\infty$. This dominates the complex power series in a smaller polydisc. Since the MGF equals one at zero, it has a nonvanishing neighborhood there, and its analytic logarithm has an absolutely convergent Taylor expansion. This is the finite-dimensional extension of the standard MGF argument; see [Geng, Theorem 1.1 and Lemma 1.1](https://researchers.ms.unimelb.edu.au/~xgge%40unimelb/Files/Notes/The%20Mathematical%20Theory%20of%20Moment%20Generating%20Functions.pdf).

### 4.2 Single-field and mixed-field parts

Let $\nu_a$ be the marginal law of the entire spatial field $Z_{a\cdot}$, and let $h_a=(h_{ai})_{i=1}^N$. Define

$$
K_{\nu,\mathrm{self}}(h)=\sum_{a=1}^{C}K_{\nu_a}(h_a),\qquad
K_\nu^\times(h)=K_\nu(h)-K_{\nu,\mathrm{self}}(h).
$$

The self part contains every $m=1$ term, including nonlocal and arbitrarily high-order statistics within each field. The mixed part contains precisely the terms with $m\geq2$:

$$
K_\nu^\times(h)=\sum_{n=2}^{\infty}
\sum_{s=1}^{\min(n,N)}\sum_{m=2}^{\min(n,C)}K_\nu^{(n,s,m)}(h).
$$

Thus self/mutual refers to field-label participation. It is independent of whether a statistic is local or spatially distributed. Pairwise across fields is also distinct from Pair in LPC: two different fields at one site belong to Local.

### 4.3 Sector definitions

The Local sector contains all mixed terms supported at one spatial site:

$$
K^\times_{\nu,\mathsf{L}}(h)
=\sum_{n=2}^{\infty}\sum_{m=2}^{\min(n,C)}K_\nu^{(n,1,m)}(h).
$$

The Pair sector contains mixed second-order terms supported at two sites:

$$
K^\times_{\nu,\mathsf{P}}(h)=K_\nu^{(2,2,2)}(h).
$$

The Collective sector contains every mixed term with at least three factors and at least two spatial sites:

$$
K^\times_{\nu,\mathsf{C}}(h)
=\sum_{n=3}^{\infty}\sum_{s=2}^{\min(n,N)}
\sum_{m=2}^{\min(n,C)}K_\nu^{(n,s,m)}(h).
$$

For $N=1$, the Pair and Collective sectors are empty. For $C=1$, the entire mixed hierarchy is empty while single-field coherence remains meaningful.

### 4.4 Proposition and proof

**Proposition 1 (LPC partition).** Under the exponential-moment assumption, in a neighborhood where the cumulant expansion converges absolutely,

$$
\boxed{K_\nu=K_{\nu,\mathrm{self}}+K_\nu^\times,\qquad
K_\nu^\times=K^\times_{\nu,\mathsf{L}}+K^\times_{\nu,\mathsf{P}}+K^\times_{\nu,\mathsf{C}}.}
$$

**Proof.** Every mixed term has $n\geq2$ and $m\geq2$. If $s=1$, it belongs to Local. If $s\geq2$ and $n=2$, then $s=m=2$, so it belongs to Pair. The remaining case is $s\geq2$ and $n\geq3$, which belongs to Collective. These cases are disjoint and exhaustive. Absolute convergence permits regrouping across the infinite series. At every finite order, the classification is also a finite algebraic partition without an infinite-series interchange. $\square$

Examples are $\kappa(Z_{1i},Z_{2i})$ and $\kappa(Z_{1i},Z_{1i},Z_{2i})$ in Local; $\kappa(Z_{1i},Z_{2j})$ for $i\ne j$ in Pair; and $\kappa(Z_{1i},Z_{1j},Z_{2j})$ for $i\ne j$ in Collective. The final example uses only two sites: Collective does not require three sites or a macroscopic spatial extent.

### 4.5 What the proposition establishes

The proposition organizes mixed interactions by their mathematical structure. In particular, Local retains high-order same-site relationships rather than discarding them under a uniform second-order truncation. This is useful for nonlinear constitutive or thermochemical state relationships. Pair isolates the linear nonlocal cross-field covariance structure. Collective identifies the remaining nonlocal mixed cumulants.

The sector functions are signed generating-function contributions. They are not nonnegative losses, additive distances, orthogonal projections, causal interactions, or independently realizable probability laws. Truncating $K_\nu$ need not produce a valid cumulant-generating function. The order and site-count organization alone does not rank terms by scientific importance or optimization priority.

If all mixed cumulants vanish under the analytic assumption, the joint moment-generating function factorizes locally into the product of whole-field marginal moment-generating functions, implying independence of the fields. Zero selected mixed statistics is a much weaker statement. For heavy-tailed laws without local exponential moments, the characteristic-function formulation still exists; a finite set of moments may also exist, but the infinite LPC identity cannot be claimed as an analytic representation of the law without additional assumptions.

The assumption does not transfer automatically between probability operations. For example, $Z=e^Y$ with Gaussian $Y$ is deterministic at each fixed $y$, but its population mixture is lognormal and has no finite positive MGF. Conversely, a finite stored empirical law has bounded support and an entire MGF; this does not verify population tails or global convergence of the cumulant Taylor series. The classification also depends on the declared physical channels and spatial discretization; it is not invariant under arbitrary field mixing or a theorem about mesh refinement.

## 5. From LPC to SSS: three justified approximations

![Exact mixed-cumulant partition and its approximate connection to State, Scale and Shape observables.](../assets/shared/01_lpc_partition.png)

*Figure 1. The finite-grid cumulant classification is exact under the stated analyticity assumption. Dashed arrows denote a motivated selection of observables, not equalities. Each SSS view also has self-field statistics; the exact LPC partition shown here concerns the mixed-field hierarchy.* [PDF master](../assets/shared/01_lpc_partition.pdf).

### 5.1 Local to State: local joint values and spatial pooling

At a specified site $x_i$, the full local joint law $\mathcal{L}_\nu(Z_{\cdot i})$ carries all same-site mixed cumulants when these exist. A computationally convenient summary of a realized field is its occupation measure

$$
\eta_Z=\sum_{i=1}^{N}w_i\delta_{Z_{\cdot i}}.
$$

Sampling an independent site index $I$ with $\Pr(I=i)=w_i$ and a random field $Z\sim\nu$ gives $\mathcal{L}(Z_{\cdot I})=\mathbb{E}_\nu\eta_Z$. This mixture discards location labels. It is not the collection of site-conditioned laws, and its cumulants are not obtained simply by averaging the original site-conditioned cumulants. Per-realization occupation matching, matching the mean occupation law, and matching the distribution of random occupation measures are different objectives.

This approximation is reasonable when local combinations of field values have scientific meaning and pooled or regional state statistics are meaningful for the task. It is testable: matched state occupations can coexist with incorrect spatial arrangement. On a strongly inhomogeneous domain, regional or coordinate-conditioned occupations are a possible refinement. For nonuniform meshes, the weights must represent the intended area, volume, or acquisition measure.

Marginal matching establishes single-field value statistics. Matching local joint distributions additionally constrains cross-field combinations. Raw joint discrepancies still respond to marginal errors; a separate dependence diagnostic, for example a correctly defined copula comparison, is needed to attribute a gain specifically to repaired dependence.

### 5.2 Pair to Scale: covariance represented in a spatial basis

Let $m_a=\mathbb{E}_\nu Z_{a\cdot}$ and let

$$
\Gamma_{ac}(i,j)=\mathbb{E}_\nu[(Z_{ai}-m_a(i))(Z_{cj}-m_c(j))].
$$

For a common complete orthonormal basis $V\in\mathbb{R}^{N\times N}$ and raw coefficients $A_a=V^\top Z_{a\cdot}$ with centered coefficients $\widetilde{A}_a=A_a-\mathbb{E}_\nu A_a$,

$$
\Sigma_{ac}=\mathbb{E}_\nu[\widetilde{A}_a\widetilde{A}_c^*]=V^\top\Gamma_{ac}V,\qquad
\Gamma_{ac}=V\Sigma_{ac}V^\top.
$$

This is an exact basis change for the full covariance. For $a\ne c$, the spatial diagonal $i=j$ belongs to second-order Local and the off-diagonal part belongs to Pair; $a=c$ remains self-field at every spatial index. Ordinary cross-field spectral covariance blocks generally contain both Local and Pair. Recovering a pure Pair block requires treating the spatial diagonal explicitly; a spectral label alone does not perform that separation.

Selecting modes, grouping bands, normalizing powers, or retaining only a few covariance blocks creates a finite approximation. Fourier stationarity can justify frequency-diagonal structure in suitable homogeneous periodic settings; an arbitrary graph does not automatically supply stationarity or physical wavenumbers. Off-diagonal frequency covariance in an inhomogeneous field describes covariance organization, not nonlinear energy-transfer dynamics.

The physical interpretation is scale-dependent amplitude and alignment between fields. A meaningful implementation must specify the basis, geometry, centering, retained modes, uncertainty of the estimator, and treatment of sign or complex phase. This basis-change argument supports spectral computation; it does not justify every statistic currently called spectral coherence.

Here orthonormality is Euclidean. If all $w_i>0$ and $Q=\operatorname{diag}(w_i)$, a quadrature-orthonormal basis instead satisfies $V^\top QV=I$, with coefficients $A_a=V^\top QZ_a$ and covariance $\Sigma_{ac}=V^\top Q\Gamma_{ac}QV$. Weighted graph edges alone do not create this quadrature transform. The historical `cross_spectrum` graph basis is Euclidean; the distinct inherited `multiscale_spectrum` FEM basis is orthonormal under its lumped mass matrix. The two scores are not interchangeable. Magnitude-squared coherence has a concrete blind spot: negating one field changes signed cross-spectrum but preserves its squared magnitude and both unary powers. A signed or complex cross-statistic distinguishes the sign reversal on adequately supported modes. The signed-band score discussed below retains a different represented object, while V5.1's native-coordinate spectral diagnostic is yet another estimator.

### 5.3 Collective to Shape: nonlinear many-site observables

For threshold vector $\tau$, a joint excursion region may be written as

$$
E_{ac}(\tau_a,\tau_c;Z)
=\{x:U_a(x)\leq\tau_a\}\cap\{x:U_c(x)\leq\tau_c\}.
$$

Connectivity, holes, containment, interfacial association, and persistent homology of these regions depend on arrangements across sites. Such nonlinear observables can reveal differences invisible to selected marginal and second-order statistics. This motivates Shape as an efficient way to probe some organization that a limited lower-order closure misses.

Shape is not the Collective sector expressed in different coordinates. A Gaussian field has no cumulants above second order yet can have rich excursion topology determined by its mean and covariance. Conversely, different non-Gaussian fields can share the same finite persistence summaries. Shape observables therefore mix information from several LPC sectors and can miss parts of Collective. Finite line restrictions of a multiparameter filtration add another declared approximation.

Persistent homology provides established stability and almost-everywhere differentiability results in appropriate settings. These support a computational choice; they do not establish physical completeness, differentiability at every pairing change, or a guarantee for a rasterized approximation to an unobserved continuum state. [Persistence stability](https://pub.ista.ac.at/~edels/Papers/2007-01-StabilityPersistenceDiagrams.pdf), [optimization of persistent-homology functions](https://proceedings.mlr.press/v139/carriere21a.html), [multiparameter optimization](https://proceedings.mlr.press/v235/scoccola24a.html).

### 5.4 The resulting framework statement

The mathematical and computational relationship is

$$
\underbrace{K_\nu^\times=K^\times_{\nu,\mathsf{L}}+K^\times_{\nu,\mathsf{P}}+K^\times_{\nu,\mathsf{C}}}_{\text{exact organization under the expansion assumptions}}
\quad\rightsquigarrow\quad
(\Psi_{\mathrm{state}},\Psi_{\mathrm{scale}},\Psi_{\mathrm{shape}})
\quad\rightsquigarrow\quad
(\mathcal{D}_{\mathrm{state}},\mathcal{D}_{\mathrm{scale}},\mathcal{D}_{\mathrm{shape}}).
$$

The first arrow is a physically motivated observable closure; the second chooses finite estimators and discrepancies. Here “closure” means selecting tractable observations of a much richer law, not deriving a closed evolution equation or a controlled truncation of the full generating functional. The three discrepancies can overlap in information and conflict in parameter gradients. Their practical adequacy must be demonstrated through complementary responses, controlled failures, and scientific diagnostics not included in training. Standard transformation/aggregation of scores is relevant prior art; the particular physical observation design and its useful constrained intervention must earn the methodological contribution.

## 6. Conditional laws, population mixtures and spatial occupation

There are three probability operations, with distinct estimands.

| Operation | Randomness and object | Interpretation |
| --- | --- | --- |
| Fixed observation | $Z\sim\mu_y$ or $\widehat{Z}\sim q_{\theta,y}$, with $y$ fixed | Conditional uncertainty of the full grid state |
| Population mixture | $Y\sim P_Y$, then a state conditional on $Y$ | Variation across conditions and any within-condition randomness |
| Spatial occupation | A realized $z$ is fixed and site $I$ has probabilities $w_i$ | Within-snapshot field values and their co-location |

The population laws are $\overline{q}_\theta=\int q_{\theta,y}P_Y(dy)$ and $\overline\mu=\int\mu_yP_Y(dy)$. For square-integrable fields, total covariance gives

$$
\operatorname{Cov}(Z_{ai},Z_{cj})
=\mathbb{E}_Y\operatorname{Cov}(Z_{ai},Z_{cj}\mid Y)
+\operatorname{Cov}_Y(\mathbb{E}[Z_{ai}\mid Y],\mathbb{E}[Z_{cj}\mid Y]).
$$

A spectral batch across different snapshots therefore combines within-condition and between-condition variation. It is not a direct estimate of posterior covariance at one fixed observation.

Spatial pooling has an analogous identity. Let $I$ be independent of $Z$ conditional on $y$, with probabilities $w_i$, and set $m_a(i\mid y)=\mathbb{E}[Z_{ai}\mid y]$. Then

$$
\operatorname{Cov}(Z_{aI},Z_{cI}\mid y)
=\sum_iw_i\operatorname{Cov}(Z_{ai},Z_{ci}\mid y)
+\operatorname{Cov}_I(m_a(I\mid y),m_c(I\mid y)).
$$

Both identities follow by expanding covariance and applying conditional expectation. A deterministic two-site predictor with both fields equal to $(-1,+1)$ has zero fixed-site model conditional covariance but spatial covariance one under equal weights. Thus a deterministic predictor can have meaningful spatial association although its fixed-$y$ law is a Dirac mass; this says nothing about the spread of the true posterior.

V5.1's own-X conditional means describe spatial occupation of a realized frame. They do not estimate $\mathbb{E}[U\mid\text{sensors}]$. A paired target preserves a connection to the measured realization; one target at one observation does not reveal that observation's entire posterior. Population conditional scoring remains possible under the separate contract in Section 8.3.

## 7. Finite-error results for relationship queries

Use identical sites, mask and normalized nonnegative weights $\sum_iw_i=1$ for prediction and reference. Value scales must be fixed explicitly. The following propositions are elementary task-specific derivations, rather than claims of new general probability or transport theorems.

### 7.1 Residual magnitudes do not determine residual alignment

**Proposition 2 (residual Gram matrix).** In comparable coordinates, put $\Delta_{ai}=\widehat{z}_{ai}-z_{ai}$ and $G_{ac}=\sum_iw_i \Delta_{ai}\Delta_{ci}$. Then the fieldwise squared errors and any linear joint-query error satisfy

$$
E_a=G_{aa},\qquad
\sum_iw_i\big[c^\top(\widehat{z}_{\cdot i}-z_{\cdot i})\big]^2=c^\top Gc.
$$

For two fields,

$$
\left(|c_1|\sqrt{E_1}-|c_2|\sqrt{E_2}\right)^2
\le c^\top Gc\le
\left(|c_1|\sqrt{E_1}+|c_2|\sqrt{E_2}\right)^2.
$$

**Proof.** Expanding the query's squared residual gives $c^\top Gc$. The matrix $G$ is positive semidefinite, and Cauchy–Schwarz gives $|G_{12}|\le\sqrt{E_1E_2}$. Substitution proves both bounds. Aligned and opposite residuals attain the endpoints. Intermediate angles can be realized when there are at least two positive-weight sites. $\square$

For physical fields with different units, first divide by declared scales $s_a$, or let $c$ carry the corresponding conversion units. The proposition says that field errors fix the diagonal, while a joint query depends on off-diagonal residual alignment. It is an exact possibility result; a nonlinear conditional or rank score need not be a quadratic form in this matrix.

**Strict fieldwise dominance can reverse a relation ordering.** For truth $(1,1)$, predictions $z^{(A)}=(1+\varepsilon,1-\varepsilon)$ and $z^{(B)}=(1+2\varepsilon,1+2\varepsilon)$ have per-field MSEs $\varepsilon^2$ and $4\varepsilon^2$, respectively. Yet their squared errors in the query $z_1-z_2$ are $4\varepsilon^2$ and zero. This example also reverses relative-L2 ordering because both reference norms are nonzero. Every error tends to zero as $\varepsilon\to0$.

### 7.2 Equal field errors and equal marginal laws can coexist with different relations

Let $S$ and $E$ be independent centered Gaussian variables with $\operatorname{Var}(E)=\sigma_E^2>0$. For truth $U=(S,S)$, compare

$$
\widehat{U}^{(1)}=(S+E,S+E),\qquad
\widehat{U}^{(2)}=(S+E,S-E).
$$

Each field has MSE $\sigma_E^2$, and the corresponding predicted marginal laws coincide between predictors. The squared relation errors are zero and $4\sigma_E^2$. Symmetry of $E$ establishes the equal marginals. Preserving the equality relation in the first predictor does not imply it recovers the entire true joint law. Together with Proposition 2, this separates mathematical non-identification from empirical frequency of the phenomenon.

### 7.3 Paired accuracy controls joint occupation in a declared metric

Define $d_s(u,v)^2=\sum_a(u_a-v_a)^2/s_a^2$, with fixed $s_a>0$, and occupations $\eta_z=\sum_iw_i\delta_{z_{\cdot i}}$.

**Proposition 3 (occupation and projection consistency).** On the common grid,

$$
W_{2,d_s}^2(\eta_{\widehat{z}},\eta_z)
\le\sum_a\frac{E_a}{s_a^2}
=\sum_a e_a^2\frac{\|z_a\|_w^2}{s_a^2},
\qquad e_a=\frac{\|\widehat{z}_a-z_a\|_w}{\|z_a\|_w}.
$$

The expression using $e_a$ requires $\|z_a\|_w>0$; otherwise use absolute error. If $G^{(s)}$ is the Gram matrix of scaled residuals, a unit projection $v$ further satisfies

$$
W_2^2\big((v^\top D_s^{-1})_\#\eta_{\widehat{z}},
             (v^\top D_s^{-1})_\#\eta_z\big)
\le v^\top G^{(s)}v\le\operatorname{tr}G^{(s)},
\qquad D_s=\operatorname{diag}(s_a).
$$

**Proof.** The plan $\sum_iw_i\delta_{(\widehat{z}_{\cdot i},z_{\cdot i})}$ couples the two occupations. Its transport cost is the stated upper bound; projecting that plan gives $v^\top G^{(s)}v$. Positivity of the Gram matrix and $\|v\|_2=1$ bound this by its trace. $\square$

An average, or hard top-fraction average, of finitely many unit-projection costs obeys the same upper bound. Thus these State quantities vanish with paired field error in the matching units and measure. The historical equal-node sorted State losses use equal empirical node weights; this general weighted result applies to those definitions only when the weights and units coincide. Standard transport and one-dimensional sorting facts are described in [Peyré and Cuturi, Sections 2.3–2.4 and Remark 2.28](https://arxiv.org/abs/1803.00567).

Fixed TRAIN-derived or physical scales support comparison across frames. Choosing $s_a=\|z_a\|_w$ gives a bound by $\sum_a e_a^2$ for that frame, but changes the metric across frames. Neither version uniformly bounds discontinuous bin/rank TV or hard threshold geometry: $W_2(\delta_0,\delta_\varepsilon)=|\varepsilon|$ while distributional TV is one for every $\varepsilon\ne0$.

### 7.4 Threshold margins and support control joint-event IoU

Write $\omega(A)=\sum_iw_i\mathbf1_{i\in A}$ for spatial mass. Let a reference event $\mathcal{E}$ be a conjunction of $L$ fixed one-sided field tests, and $\widehat{\mathcal{E}}$ the identical query on the prediction. Test $j$ uses field $a_j$, finite threshold $\tau_j$, and the same comparison operator on both states. A bounded interval can use two tests on one field.

**Proposition 4 (threshold-margin bound).** Suppose $p_\star=\omega(\mathcal{E})>0$. For any positive margins $t_j$, set

$$
\mathcal{B}(t)=\sum_{j=1}^{L}\left[
\omega\big(\{i:|z_{a_ji}-\tau_j|\le t_j\}\big)
+\frac{E_{a_j}}{t_j^2}\right].
$$

Then

$$
\omega(\widehat{\mathcal{E}}\triangle\mathcal{E})\le \mathcal{B}(t),\qquad
\operatorname{IoU}(\widehat{\mathcal{E}},\mathcal{E})
\ge\max\{0,1-\mathcal{B}(t)/p_\star\}.
$$

**Proof.** A change of the conjunction requires a change in at least one unary membership. A unary crossing requires either a reference value within $t_j$ of its threshold or a residual with absolute value at least $t_j$. The union bound and $\omega(|\Delta_{a_j}|\ge t_j)\le E_{a_j}/t_j^2$ prove the first inequality. Finally,

$$
1-\operatorname{IoU}
=\frac{\omega(\widehat{\mathcal{E}}\triangle\mathcal{E})}
       {\omega(\widehat{\mathcal{E}}\cup\mathcal{E})}
\le\frac{\mathcal{B}(t)}{p_\star}.
$$

The trivial zero lower bound completes the result. $\square$

The bound is useful when little reference mass lies near the chosen cuts and the event has appreciable support. A small event can have a large IoU error even for a small absolute symmetric difference. This explains why support and threshold sensitivity are part of V5.1's region protocol. The 3.69%-area example does not have a computed numerical certificate here; calculating $\mathcal{B}(t)$ would require its actual matched weighted errors and margins.

With a fixed finite grid and no positive-weight reference node exactly at a cut, vanishing errors eventually preserve each membership. On a general spatial measure, fix the reference, thresholds and measure and assume no reference atom at any cut. First take prediction errors to zero at fixed margins, then let the margins decrease to zero; the bound gives set-mass consistency. Sequences with changing references, thresholds or measures need uniform margin control for a uniform conclusion. Positive event support is still required for the IoU conclusion. If the reference event is empty, report that case and its empty-union convention separately.

At a threshold atom, field-error convergence alone is insufficient. For reference $(1,1)$ and event $z_1\ge1,\ z_2\ge1/2$, predictions $(1+\varepsilon,1+\varepsilon/2)$ and $(1-\varepsilon,1+\varepsilon/2)$ have identical vanishing field MSEs, but event IoUs one and zero for $0<\varepsilon<1$. This is a discontinuity of the declared query, rather than a contradiction of Proposition 3.

![Residual-angle freedom at fixed field error and the support-dependent lower bound for joint-event IoU.](../assets/01_Theory/02_fidelity_query_bounds.png)

*Figure 2. Left: for two unit-MSE residuals at angle $\alpha$, difference-query error is $2-2\cos\alpha$. Right: the analytic bound $\max(0,1-\delta/p_\star)$ is shown for three event supports, with $\delta$ an upper bound on symmetric-difference mass. The 3.69% and 8.83% labels approximate reference supports in V5.1; the curves do not calculate their empirical error bounds. These are mathematical illustrations, not learning curves.* [PDF master](../assets/01_Theory/02_fidelity_query_bounds.pdf).

Joint-region gains also need a unary control because

$$
(A\cap B)\triangle(A'\cap B')
\subseteq(A\triangle A')\cup(B\triangle B').
$$

A joint gain may be inherited from unary improvement. Oracle hybrids inspect this inheritance without defining an additive or causal decomposition.

### 7.5 Persistence stability uses a different norm

For continuous tame functions $f,g$ on the same triangulable space, persistence stability bounds bottleneck distance by $\|f-g\|_\infty$; see the [stability theorem](https://pub.ista.ac.at/~edels/Papers/2007-01-StabilityPersistenceDiagrams.pdf), Section 3.1. On a fixed finite triangulation with positive vertex weights $w_{\min}>0$, PL interpolation of a scaled projection gives the particular consequence

$$
d_B(\operatorname{Dgm}f_{\widehat{z}},\operatorname{Dgm}f_z)
\le\sqrt{v^\top G^{(s)}v/w_{\min}}.
$$

The nodal maximum is bounded by weighted squared error divided by $w_{\min}$, and linear interpolation does not increase that maximum. This finite-grid result can deteriorate under refinement. It is not a bound for the repository's normalized rasterization and sliced-diagram objective without controlling those additional maps. Differentiability and stochastic convergence results for suitable parameterized persistence functions also have their own hypotheses; [Carrière et al.](https://proceedings.mlr.press/v139/carriere21a.html) and [Scoccola et al.](https://proceedings.mlr.press/v235/scoccola24a.html) do not supply a convergence theorem for the composed sampled AdamW/ConFIG update.

## 8. Finite observables and conditional predictive laws

### 8.1 Observable agreement has explicit blind spots

A law-level target can be written as

$$
\mathfrak D_k(q_{\theta,y},\mu_y)
=d_k\big((\Psi_k)_\#q_{\theta,y},(\Psi_k)_\#\mu_y\big).
$$

An implemented paired descriptor loss, a difference of mean features, and a distance between feature laws are different objects. Each must declare what it estimates. Where defined, data processing gives $D_{\mathrm{KL}}(\Psi_\#q\Vert\Psi_\#\mu)\le D_{\mathrm{KL}}(q\Vert\mu)$, but that inequality alone does not prove non-identification: a finite-dimensional identity map is injective. The relevant evidence is an actual blind spot of the chosen observables.

For occupation, a common measure-preserving spatial permutation keeps every joint value occupation unchanged while it can change the coordinatewise state. Independent field permutations preserve unary histograms while potentially changing co-location. A finite histogram has a further blind spot even without ties. For an integer $b\ge1$ and $0<\epsilon<1$, consider copula **densities** on $[0,1]^2$,

$$
c_0(u,v)=1,\qquad
c_\epsilon(u,v)=1+\epsilon\cos(2\pi bu)\cos(2\pi bv).
$$

Both are nonnegative, have uniform marginals and satisfy both exact conditional-mean curves $\mathbb{E}[V\mid U=u]=\mathbb{E}[U\mid V=v]=1/2$. Each cell of the equal $b\times b$ grid has mass $1/b^2$ under both laws. Nevertheless their CDFs differ by

$$
C_\epsilon(u,v)-C_0(u,v)
=\frac{\epsilon\sin(2\pi bu)\sin(2\pi bv)}{4\pi^2b^2},
$$

and their full-law TV is $2\epsilon/\pi^2>0$. Integration of a cosine over each bin and of $v\cos(2\pi bv)$ over $[0,1]$ proves these statements. At $b=12$, a population rank histogram and even complete conditional means therefore do not identify the joint law. This is a population construction, not a claim of exact equality of finite empirical V5.1 counts.

A joint blind spot for one **historical descriptor set** is possible under explicit symmetry. On an equal-weight reflection-symmetric grid/graph, suppose the reflection commutes with the graph Laplacian and the rasterization, and use a common eigenbasis of reflection and Laplacian. Reflect every field in every snapshot together. Occupations are unchanged; each mode coefficient acquires the same sign in every field, preserving legacy magnitude-squared coherence, unary powers and band energies; and a cubical-complex reflection preserves unary and joint persistence diagrams. Thus these selected descriptors can agree while the coordinatewise field differs. This does not establish invariance of the newer signed-field discrepancy against a fixed unreflected target, which can detect that change on represented modes. The assumptions are an existence witness, not an assertion of symmetry or observation compatibility for the combustion grid. Fidelity and sensor constraints add information beyond these descriptors.

### 8.2 Conditional means and paired costs

Let $S$ take values $\pm1$ equiprobably and let the observation $Y$ be constant or independent of $S$. True states $(S,S^2)$ satisfy $z_2=z_1^2$, while their conditional mean $(0,1)$ violates it. The squared-error-optimal deterministic point estimate can therefore fail a nonlinear realization-level relation. Its Jensen gap for $g(s)=s^2$ is $\operatorname{Var}(S\mid Y)=1$. Convexity gives a nonnegative scalar Jensen gap under the usual integrability assumptions; arbitrary nonlinear functions have no universal sign, and vector descriptors have no universal Jensen order. This motivates additional evaluation without proving that post-training is necessary or sufficient.

There is a second issue for generative models. At fixed $y$, let $X\sim q_y$ and $Z\sim\mu_y$ be conditionally independent with finite second moments. Expansion gives

$$
\mathbb{E}[\|X-Z\|^2\mid y]
=\|\mathbb{E}[X\mid y]-\mathbb{E}[Z\mid y]\|^2
+\operatorname{tr}\operatorname{Cov}(X\mid y)
+\operatorname{tr}\operatorname{Cov}(Z\mid y).
$$

Thus unrestricted independent-sample paired MSE is minimized by a point mass at the conditional mean.

**Corollary (paired fidelity and conditional spread).** Fix a condition $y$ and one declared field/weighted squared norm. Write $m_y=\mathbb{E}[Z\mid y]$ and $V_y=\mathbb{E}[\|Z-m_y\|_w^2\mid y]>0$. If SOURCE is the deterministic conditional mean, its paired risk is $V_y$. If a model has the exact true conditional law and draws independently of the reference given $y$, its paired risk is $2V_y$. A fidelity limit $(1+\epsilon)V_y$ with $0\le\epsilon<1$ therefore excludes this exact conditional law; for a 10% MSE allowance the limit is $1.1V_y$. Averaging over conditions yields the same conclusion for an ideal mean SOURCE and population-averaged $V=\mathbb{E}_YV_Y>0$.

**Proof.** Apply the displayed identity with $X=m_y$ for SOURCE, and with independent $X,Z\sim\mu_y$ for the exact-law model. Their mean discrepancy vanishes; the two conditional variance contributions are respectively $(0,V_y)$ and $(V_y,V_y)$. Integrate over $Y$ for the population statement. $\square$

This is an incompatibility under its idealized SOURCE, independent-draw and member paired-MSE conditions. It does not establish that an actual pretrained generative SOURCE is the conditional mean, that its empirical bound excludes the true posterior, or that every repair loses calibration. It is relevant to the current member-MSE feedback's spread penalty, but the idealized obstruction is not itself an empirical diagnosis. Historical Adaptive Repair studies used signed corrected mean-risk instead; the two constraints must remain distinct.

Write $m_{\theta,f}(y)=\mathbb E[X_f\mid y]$ and let all expectations below include the declared condition/reference distribution. Conditional independence gives

$$
M_f=\mathbb E\|X_f-Z_f\|_w^2
=\underbrace{\mathbb E\|m_{\theta,f}(Y)-Z_f\|_w^2}_{\mathcal R_f^{\mathrm{mean}}}
+\underbrace{\mathbb E\|X_f-m_{\theta,f}(Y)\|_w^2}_{V_{\theta,f}}.
$$

For $J\ge2$ independent members conditional on $(Y,Z)$, define

$$
\widehat R_f=\|\overline X_f-Z_f\|_w^2
-\frac{1}{J(J-1)}\sum_j\|X_{j,f}-\overline X_f\|_w^2.
$$

The expectation of the first term is $\mathcal R_f^{\mathrm{mean}}+V_{\theta,f}/J$ and of the correction is $V_{\theta,f}/J$; hence $\mathbb E\widehat R_f=\mathcal R_f^{\mathrm{mean}}$. For J2 it is $\langle X_{1,f}-Z_f,X_{2,f}-Z_f\rangle_w$. Finite realizations can be negative even though the population mean-risk is nonnegative. At a deterministic true-mean SOURCE and at an independent exact posterior generator, corrected risk is $\mathbb E_YV_f(Y)$ for both. The factor-two obstruction disappears from that corrected statistic; it remains a different constraint from positive member-MSE protection. Neither establishes full conditional calibration.

The earlier signed-risk studies used $R_f-R_{0,f}\le0.10M_{0,f}$ with a positive SOURCE member-MSE allowance. R11/R12 instead use physical member-MSE in saved model-field units, a 3% SOURCE-relative training MSE target and selected-plus-complement physical quadrature. R12's separate held-out point allowance is 5% in pooled-member RMSE, equivalent to member-MSE ratio 1.1025 on the same panel. These are experiment-specific contracts, not constants in LPC or a guarantee of population feasibility. Reference, denominator, observation/member law, mask and unit conversion must remain matched.

For a saved J>=2 ensemble, the exact per-condition decomposition is

$$\widehat M_f^{\mathrm{member}}=\|\overline X_f-Z_f\|_w^2+\frac{J-1}{J}\widehat V_f,\qquad \widehat V_f=\frac1{J-1}\sum_j\|X_{j,f}-\overline X_f\|_w^2.$$

Thus a member-MSE change can combine mean-error and spread changes. Genuine deterministic J1 has identical member and mean error; its unbiased member-variance estimator and signed finite-ensemble correction are unavailable. Duplicating its output supplies neither a variance estimate nor independent conditional draws.

More generally, for an integrable paired cost $\ell$, define $r_y(x)=\mathbb{E}_{Z\sim\mu_y}\ell(x,Z)$. Then

$$
\mathbb{E}[\ell(X,Z)\mid Y=y]=\int r_y(x)q_y(dx).
$$

If a point minimizer exists, its Dirac law is an optimizer. There may be other optimizers; this statement does not describe every batch-coupled loss, constrained network or native denoising objective. It shows why paired structural agreement alone does not establish recovered conditional diversity. The [perception–distortion literature](https://arxiv.org/abs/1711.06077) supplies related distribution-versus-distortion context, with its own assumptions.

Current deterministic J1 coherence uses true norm/absolute-distance limits of the fixed SSS observations, not the preceding squared-error objective. An unconstrained Euclidean feature-norm point risk is minimized by a geometric median when one exists, rather than generally by the conditional mean; a realizable field-to-feature map can further restrict that optimum. J1 is exactly the energy score of a declared Dirac forecast, with zero separation, but it cannot estimate the conditional-law separation of a stochastic forecast from one member. The maintained member-MSE constraint and norm-based coherence terms consequently serve different purposes.

### 8.3 Population conditional scoring does not require repeated truth at every condition

Direct repeated draws at the same $y$ are valuable for examining posterior spread. They are not strictly necessary to compare conditional predictive laws in population. For finite-dimensional laws with finite first moments, define the lower-is-better energy score

$$
S(q_y,z)=\mathbb{E}\|X-z\|-\frac12\mathbb{E}\|X-X'\|,
\qquad X,X'\overset{\mathrm{iid}}{\sim}q_y.
$$

For independent $Z,Z'\sim\mu_y$, define the nonnegative energy-distance expression

$$
\mathcal{E}(q_y,\mu_y)=2\mathbb{E}\|X-Z\|
-\mathbb{E}\|X-X'\|-\mathbb{E}\|Z-Z'\|.
$$

All draws here are independent conditional on $y$. In Euclidean coordinates, $\mathcal{E}=0$ exactly when the laws agree, and subtraction gives

$$
\mathbb{E}_{Z\sim\mu_y}[S(q_y,Z)-S(\mu_y,Z)]
=\frac12\mathcal{E}(q_y,\mu_y)\ge0.
$$

If the corresponding joint first moments are integrable, the population expected score excess over the true conditional law is zero exactly when $q_y=\mu_y$ for $P_Y$-almost every $y$. A restricted forecast class may have a best-in-class optimum with positive excess; attaining the Bayes optimum requires that the class admit the true kernel. Representative held-out $(Y,Z)$ pairs can estimate this score even when each observation has one target. For $J\ge2$ independent generated draws, an unbiased estimator is

$$
\widehat{S}=\frac{1}{J}\sum_{j=1}^J\|X_j-z\|
-\frac{1}{J(J-1)}\sum_{j<k}\|X_j-X_k\|.
$$

This is an established scoring result: [Gneiting and Raftery, Section 4.3 and Theorem 5](https://sites.stat.washington.edu/people/raftery/Research/PDF/Gneiting2007jasa.pdf) use the opposite, higher-is-better sign; [Székely and Rizzo, Definition 1 and Proposition 1](https://pages.stat.wisc.edu/~wahba/stat860public/pdf4/Energy/JSPI5102.pdf) give the energy-distance characterization. An invertible fixed value rescaling preserves identification; scoring a noninjective descriptor identifies only its pushforward law. A finite correlated cohort does not certify each individual posterior, calibration, or full-law equality. This section specifies an evaluation option, not an evaluation already performed in V5.1.


### 8.4 The represented Scale law and its finite ensemble

For a fixed mass-orthonormal basis $\Phi$ on declared support, Scale centers each connected piece, retains selected modes, applies fixed windows and divides by positive TRAIN field/band scales. Its full-joint embedding includes mass-normalized signed coefficients and separately scaled physical piece means. Positive joint and piece-mean weights retain that vector within the score. The maintained composite also keeps sampled signed/rho observations and a complete normalized log-power-vector anchor; an active expanded bank adds its fixed regional triples. Their distinct weights remain part of the metric. The joint norm observes the retained vector, not excluded support or modes. See [SSS computation](../02_Computation/SSS_COMPUTATION.md) for normalization, complete anchors, query weights and versions.

For a fixed representation with finite first moment, the declared fair energy score with fair coefficient $\alpha=1$ is strictly proper for the law of the **represented joint vector**. A positive weighted sum with separately proper scores of functions of that vector preserves this conclusion for the represented vector, provided every auxiliary score has finite expectation under the laws being compared. The conclusion relies on independent latent draws conditional on the same observation, fixed target-independent geometry/scales, and a positive joint weight. It does not identify the original full field law if the representation is noninjective. A deterministic paired objective is a different contract. Adding proper family scores remains proper for their individual targets, but does not automatically identify their joint feature coupling; nonlinear gradient composition itself is not a scoring rule.

For any metric or norm distance $d$, the realized fair estimator is nonnegative in exact arithmetic. Indeed, $d(X_j,X_k)\le d(X_j,z)+d(X_k,z)$ and hence

$$
\sum_{j<k}d(X_j,X_k)\le(J-1)\sum_jd(X_j,z).
$$

Substitution into $\widehat{S}$ proves $\widehat{S}\ge0$. It can equal or approach zero even with nonidentical finite draws, so a relative denominator based on it may be unstable. Floating-point cancellation can produce a tiny negative number; do not silently clip the optimized score. This pointwise statement depends on using a metric/norm distance and does not automatically hold for an arbitrary dissimilarity or squared Euclidean distance.

### 8.5 From feature generating functions to a score

Fix a condition $y$ and a measurable map $\Psi:\mathbb R^{C\times N}\to\mathbb R^{m_\Psi}$, $m_\Psi\ge1$, including its geometry, units and calibration. The local feature MGF, where finite, is $K_\nu(\Psi,g)=\log\mathbb E_\nu e^{g^\top\Psi(Z)}$. Equality in a neighborhood of zero identifies the feature law under that assumption. It is often simpler to describe the same target through projected indicator probabilities

$$
H_{u,t}(z)=\mathbf1\{u^\top\Psi(z)\le t\},\qquad
F_\nu(u,t)=\mathbb E_\nu H_{u,t}(Z),\qquad u\in\mathbb S^{m_\Psi-1}.
$$

Because $H$ is bounded, its MGF exists for every real $\lambda$, irrespective of field tails:

$$
K_\nu(H,\lambda)=\log\{1+(e^\lambda-1)F_\nu(u,t)\},\qquad
\partial_\lambda K_\nu(H,0)=F_\nu(u,t).
$$

Thus comparison of these first derivatives is comparison of probabilities for an entire family of events in feature space. This does not mean only the original field's first cumulant is being matched: the indicators are nonlinear functions of its selected features. Cramer-Wold uniqueness uses every feature-space direction and threshold. This outer set of directions is distinct from the finite physical projection bank used to construct State.

**Proposition 5 (integrated projected probability score).** Suppose $\mathbb E_q\|\Psi(X)\|_2$ and $\mathbb E_P\|\Psi(Z)\|_2$ are finite. Let $\sigma$ be uniform probability on the unit sphere, and $c_{m_\Psi}=1/\mathbb E_\sigma|u_1|$. For independent $X,X'\sim q$, define $d_\Psi(x,z)=\|\Psi(x)-\Psi(z)\|_2$. Then

$$
S_\Psi(q,z)=c_{m_\Psi}\int_{\mathbb S^{m_\Psi-1}}\int_{\mathbb R}
\big[F_q(u,t)-H_{u,t}(z)\big]^2\,dt\,d\sigma(u)
=\mathbb E d_\Psi(X,z)-\tfrac12\mathbb E d_\Psi(X,X').
$$

Its population excess is

$$
\mathbb E_{Z\sim P}\big[S_\Psi(q,Z)-S_\Psi(P,Z)\big]
=c_{m_\Psi}\int\!\int\big[F_q(u,t)-F_P(u,t)\big]^2\,dt\,d\sigma(u)\ge0,
$$

and is zero exactly when $\Psi_\#q=\Psi_\#P$.

**Proof.** For Bernoulli indicators of probability $p=F_q(u,t)$, independence gives $\mathbb E|H(X)-H(z)|-\tfrac12\mathbb E|H(X)-H(X')|=(p-H(z))^2$. Integration in $t$ converts the absolute indicator difference into $|u^\top(\Psi(x)-\Psi(z))|$. Rotational symmetry gives $c_{m_\Psi}\mathbb E_\sigma|u^\top v|=\|v\|_2$, proving the score identity. For a true Bernoulli probability $r$, the excess expected squared score is $(p-r)^2$; integrate to obtain the displayed excess. At zero excess, Fubini and CDF right continuity give equality for all thresholds on a full-measure set of directions. That set is dense; continuity of characteristic functions extends equality to all directions, and projection uniqueness gives equality of feature laws. Conversely equal laws give zero excess. Finite first moments justify the distance expectations and integrations. $\square$

This is the established energy-score/CRPS construction, transparently expressed in the attachment through generating functions of indicators. It requires no exponential moments for $\Psi$. It does not optimize the original full $K_\nu(h)$ or claim a new proper-scoring theorem. The Euclidean norm already evaluates the integrated expression; an additional numerical outer-direction sweep is unnecessary.

### 8.6 Fair estimation, one reference and fitted parameters

For $J\ge2$ conditionally independent members, independent of the reference given $Y$, the estimator

$$
\widehat S_\Psi=\frac1J\sum_jd_\Psi(X_j,Z)-\frac1{J(J-1)}\sum_{j<\ell}d_\Psi(X_j,X_\ell)
$$

is unbiased conditional on $(Y,Z)$. Both members of every separation pair retain gradients. For fixed parameters and representation, IID observation-state pairs, fresh independent simulation randomness across those pairs, and integrable feature moments give almost-sure convergence of their average to $\mathbb E_{Y,Z}S_\Psi(q_{\theta,Y},Z)$ by the strong law. Its excess over the true conditional feature law is nonnegative and vanishes exactly at agreement for $P_Y$-almost every condition. A fixed number of masks per independent state can instead be averaged within state, applying the strong law to independent state clusters. Reweighting states by different mask counts changes the target unless corrected.

These are sufficient population-sampling conditions. They do not assert that neighboring trajectory frames are IID, that conditioning on a reused finite panel provides independent confirmation, or that one target reveals an individual posterior. For data-fitted representations, the statement applies conditional on a frozen independent calibration or under separately justified dependence/uniform laws. For fitted $\widehat\theta_{n_{\mathrm{obs}}}$, fixed-parameter consistency alone is insufficient.

The attachment's empirical-risk inequality, written with $n_{\mathrm{obs}}$ statistical units, $L(\widehat\theta_{n_{\mathrm{obs}}})-\inf_\theta L(\theta)\le2\sup_\theta|\widehat L_{n_{\mathrm{obs}}}(\theta)-L(\theta)|+\delta_{n_{\mathrm{obs}}}$ is a valid add-and-subtract argument for a specified scalar empirical approximate minimizer. A vanishing uniform error and optimization gap are additional hypotheses; neither follows from the one-reference proposition. The actual constrained ConFIG/AdamW/PI update has not been shown to minimize that scalar or satisfy those hypotheses. No new generalization or optimizer-convergence theorem is claimed here.

### 8.7 Separate family laws and observation sufficiency

If $S_k$ is proper for the feature law $(\Psi_k)_\#q$ and each $\alpha_k>0$ is fixed, then $\sum_k\alpha_kS_k$ is proper for the set of those marginal feature laws. Zero summed population excess implies zero excess for each component. For strictly proper components this identifies their respective feature laws; a merely proper component identifies only its own zero-excess equivalence class. Even agreement of every individual feature law does not establish the joint law of $(\Psi_{\mathrm{state}},\Psi_{\mathrm{scale}},\Psi_{\mathrm{shape}})$. For example, laws on $(V_1,V_2)$ supported equally on $(1,1),(-1,-1)$ and on $(1,-1),(-1,1)$ have the same two coordinate marginals and different product $V_1V_2$. This is a generic feature-coupling witness, not an asserted collision for the actual SSS implementation. A strict energy score on a concatenated vector would ask a different question and change the current update; it is not added by this documentation.

The represented full-joint Scale score already identifies the law of its retained signed coefficient/mean vector in population. Auxiliaries computed deterministically from that vector add no represented-law identifiability; they change finite-sample sensitivity and parameter-gradient geometry. Removing them changes the scientific metric and training problem even when retained information is unchanged. Adaptive Repair Round 7 tested that changed emphasis and closed without a broad replacement; R12 retained the complete aligned expanded Scale assessment. Its FFM Scale cost and Senseiver Scale gain are distinct empirical outcomes under that observer, not consequences of the identification result.

### 8.8 A task-specific criterion for a useful finite observation

Let $\chi$ be a scalar scientific functional. Suppose that on the union of the reference and prediction supports it admits $\chi(z)=g(\Psi(z))+r(z)$, where $g$ is $L$-Lipschitz and $|r(z)|\le\epsilon$. With finite first feature moments, the Wasserstein-1 coupling bound yields

$$
|\mathbb E_q\chi-\mathbb E_P\chi|
\le L\,W_1(\Psi_\#q,\Psi_\#P)+2\epsilon.
$$

**Proof.** The residual expectations differ by at most $2\epsilon$. Under any coupling of the two feature laws, the difference of expected $g$ is bounded by $L$ times its mean feature separation. Take the infimum over couplings. $\square$

If $\epsilon=0$, exact feature-law agreement preserves every functional that factors measurably through $\Psi$, provided its expectation exists. Conversely, if two states with the same feature vector have different $\chi$, the feature alone cannot determine that task. The bound is a task-factorization criterion, not a known small remainder for current SSS. A small finite energy-score excess is not automatically a quantitative $W_1$ bound without additional support, moment or regularity assumptions. For a declared retained spectral projection, omitted energy can sometimes control a task residual; such a bound must include that task's actual continuity constants and omitted modes.

### 8.9 Current Shape and the attachment's finite Betti alternative

The attachment defines a fixed Euclidean vector of smoothed Betti values. Proposition 5 applies directly to that vector with finite first moment. It is a legitimate alternative representation, but not the current persistence score. For example, barcodes $\{[0,2),[1,3)\}$ and $\{[0,3),[1,2)\}$ have identical Betti curves and identical sigmoid-smoothed Betti curves at every threshold: the sums depend on birth and death multisets, not their pairing. The persistence diagrams differ. Finite threshold sampling loses additional information. No substitution is made in the implementation.

The current finite Shape term uses a positive weighted finite-angle SW1 distance with cross-diagonal augmentation; essential births use sorted absolute differences with fixed class counts. The following representation explains its properness without identifying it with a Euclidean norm of the attachment's vector. For a finite diagram $D$, let $\nu_D$ be its counting measure, $\pi_\Delta$ projection onto the diagonal, and, for direction $u$, define the signed cumulative feature

$$
T_{u,t}(D)=(u^\top)_\#\nu_D(({-\infty},t])-(u^\top)_\#(\pi_\Delta)_\#\nu_D(({-\infty},t]).
$$

Cross-augmentation compares equal-mass measures $\nu_D+(\pi_\Delta)_\#\nu_E$ and $\nu_E+(\pi_\Delta)_\#\nu_D$. The one-dimensional unnormalized W1 identity gives, for fixed projection weights $a_u\ge0$ and fixed normalization $n_\Omega>0$,

$$
d_{\mathrm{finite}}(D,E)=\frac1{n_\Omega}\sum_u a_u\int_{\mathbb R}|T_{u,t}(D)-T_{u,t}(E)|\,dt.
$$

Fixed-count essential births add a weighted sum of $|b_j(D)-b_j(E)|$. Hence the declared complete distance is a positive integral/sum of scalar absolute differences of fixed features. For coefficients $c_i$ with $\sum_ic_i=0$, each scalar term satisfies $\sum_{i,j}c_ic_j|x_i-x_j|=-2\int(\sum_ic_i\mathbf1\{x_i\le s\})^2ds\le0$. Integrating preserves this negative-type property. Under integrability and the fixed transform/domain/scales, its fair score is consequently proper. Its population excess integrates scalar CDF differences of these features; strict identification of their complete joint law does not follow.

This derivation covers the declared p=1 construction, fixed positive leaf aggregation and essential-count convention. It does not certify an arbitrary diagram distance, p>1 cross-augmentation, target-dependent normalization or changing calibration. It agrees with [Carriere, Cuturi and Oudot (2017)](https://proceedings.mlr.press/v70/carriere17a.html); a [4 November 2026 preprint](https://arxiv.org/abs/2611.06619) further distinguishes p=1 negative-type properties from failures for higher orders. The maintained implementation uses fixed TRAIN field transforms and pooled SOURCE/reference scales; historical per-reference normalized paired Shape has a different contract. A fixed 2D raster is required: an unstructured IDW raster does not identify native holes/connectivity, and masked periodic PH is unsupported. GUDHI's CPU pairing followed by live critical-value gathers preserves tested GPU gradients without making the nonsmooth construction pure-GPU or proving optimizer convergence. The code map and qualification are in [theory evidence](LPC_EVIDENCE.md).

## 9. Model design and the empirical question

The method separates three choices. First, freeze the observation, spatial support, masks, field order, units and a pretrained endpoint $\theta_0$. Second, select and calibrate the State, Scale and Shape queries on an allowed reference set; a finite family, projection bank and geometry define specific estimands. Third, update the endpoint using selected reference-dependent coherence quantities while checking fieldwise risks. If $\mathcal{R}_a$ is a declared risk on field $a$ and $b_a$ its accepted bound, the scientific design is the constrained vector problem

$$
\text{improve }(\mathcal{D}_{\mathrm{state}},\mathcal{D}_{\mathrm{scale}},\mathcal{D}_{\mathrm{shape}})
\quad\text{subject to}\quad \mathcal{R}_a\le b_a\quad(a=1,\ldots,C).
$$

The chosen optimization rule, reference availability, stochastic draws and evaluation distribution must be specified separately. A paired target used for coherence or a fidelity constraint is supervised information even when the original training loss is disabled. SOURCE feasibility under its empirical calibration protocol does not prove a better feasible endpoint exists, guarantee population feasibility or establish optimizer convergence. A scalar Lagrangian and a ConFIG-composed update direction are distinct algorithms; LPC proves convergence for neither.

The retained R12 mechanism computes three fresh full-parameter family rows, a pinned parameter-space ConFIG direction $d_C$, and the multiplier-weighted member-MSE row $h=\sum_f\lambda_f\nabla e_f$, then submits $d=d_C/C_0+h$ to clipping and AdamW. Fixed component/prefit coefficients, dataset field normalization, descriptor scales and the application's own immutable SOURCE scalar $C_0$ are separate choices. PI uses signed pre-action constraint errors, current multipliers in the primal action and commits controller state after success. FFM uses its qualified joint selected-family/field executor; Senseiver retains factored execution because the joint action missed its unchanged tolerance. No scalar SSS objective or native backbone loss is substituted. Proper scores and a constrained nonlinear update do not imply posterior recovery or simultaneous actual-optimizer descent.

Differentiable reconstruction-provider interfaces permit compatible deterministic or stochastic endpoints; they do not restrict learning to adapter parameters. Exact endpoint-adjoint factoring changes execution of the same parameter derivatives when every dependency is retained. Current measured savings, memory costs and finite-precision differences belong in the evidence companion, independently of learned model efficacy.

The intended scientific story is a sequence of falsifiable steps: (1) fieldwise errors leave some relationship-query errors undetermined; (2) the selected SSS queries provide useful and complementary finite descriptions for the physical task; (3) a reference-dependent refinement improves independently assessed queries within declared per-field fidelity limits. The first is established by the propositions above. The second requires geometry, invariance and estimator validation. The third requires matched SOURCE and child evaluation, distinct from the evidence that motivates the premise.

## 10. Reading the evidence

The [evidence companion](LPC_EVIDENCE.md) distinguishes mathematical results, external precedents, source-code behavior, observed premise examples, and pending validation. In particular, exact constructions are not trained-model results; comparisons of different pretrained models are not a SOURCE-to-child intervention; a native-field diagnostic is not automatically the same estimand as a sparse training score; and a computational mechanics check is not proof of improved reconstruction or speed. The finite cohort and all previously exposed observations retain their actual data-use history.

Use the short LPC proof and finite-error results to state what is established. Introduce SSS as a motivated finite design with explicit blind spots, and report observation, discretization, weights, normalization, version and uncertainty behind each empirical statement. The candidate contribution is the observation-conditioned formulation, physically specified query design, qualified computation and measured corrections at their demonstrated scopes. R12 supplies scoped development-panel PH/event utility; it is not new independent TEST confirmation or broad physical-law recovery. The law-uniqueness, proper-scoring and statistical-synthesis foundations require attribution. Unsuccessful repairs remain informative evidence without invalidating the finite-error premise.

Figure index: Figure 1, `assets/shared/01_lpc_partition.png` and its linked PDF master; Figure 2, `assets/01_Theory/02_fidelity_query_bounds.png` and its linked PDF master. Existing figure bytes are preserved by this revision. Additional numeric illustrations in Sections 8.2, 8.7 and 8.9 are analytic constructions, not model evaluations.
