# Physical observers for reconstruction of a coupled system

The method takes a reconstructed snapshot with $C$ named physical fields on $N$ sites. Here $C$ is the number of fields in the general multi-field problem. An **observer** maps this snapshot to a measurement that can also be made on its paired reference. State reads the vector of fields at each site and asks which values occupy the domain together. Scale asks how strongly each field changes across a physical displacement and whether different fields change together or in opposition. Shape uses adjacency to ask where joint excursions connect or form holes in the chosen geometry. The six-site example in the collaborator's earlier method draft illustrates all three operations on one array. This interpretation carries across datasets and backbones. [Original three-page draft, Figure 1](../00_Overall/method.pdf) · [LPC and finite physical observations](../01_Theory/LPC_THEORY.md)

**Which definition applies?** The [full-domain profile](../../../configs/defaults/regional_increment_sss.yaml) uses the regional increment vector $\Phi$ at $\alpha=1$. Scale coherence measures the regional organization of multiscale increment statistics and their cross-field coupling. Exact spatial correspondence remains a complementary reconstruction criterion. The historical seven-model training recipes used earlier spectral observers. Their common diagnostic and their full fitted scores also differ. Their results retain those definitions. The two distances answer different questions even though they occupy the same family slot in the software. [Observer evidence](SSS_EVIDENCE.md) · [Implementation and lag choices](../../../docs/Increment_Scale.md)

## Defining the observer for a new system

Collaborators can hold a backbone architecture and its reconstruction rule fixed across datasets. Within each dataset, both its own pretrained model and the post-trained model are measured by **one frozen observer**. The learned weights, channel dimensions, sensor layout and observer calibration belong to that dataset. For example, the mass attached to a nonuniform grid site determines how strongly its field values contribute to State. The same mass also has a physical meaning when reporting native field MSE. A topology comparison additionally needs a specified boundary and adjacency. Reusing only a tensor shape would leave those choices undefined.

| Dataset declaration | How it enters the comparison |
| --- | --- |
| Ordered field names, units, and TRAIN-derived offsets and positive scales | Each site supplies a $C$-vector in common model coordinates. Mixed directions have interpretable weights after normalization. Decode individual fields to their original units for error reporting. |
| Shared sites, physical coordinates, valid domain and masses | Co-occurrence requires simultaneous values at the same physical site. For staggered channels or different field masks, the case must define collocation and a jointly valid support for each mixed measurement. The shared training path consumes aligned values and one validity mask on its selected sites. Fieldwise assessment can use its declared native support. |
| Displacements, raster or complex, and boundary convention | Each Scale displacement needs admissible origins, endpoint interpolation and a physical measure. A periodic seam and a coastline produce different admissible edges. State needs masses, while Shape additionally needs adjacency. A slice, projection or raster defines the domain on which a measured component or hole exists. |
| Sparse observation law, member law and scientific task | Use matched observations for the pretrained and post-trained models. Evaluate the three observers and at least one meaningful coupled quantity outside the fitted scores. Fit observer constants using TRAIN and the case's own pretrained predictions as required by the selected profile. Freeze them before comparing predictions. |

The snapshot input path accepts named, ordered channels with common coordinates and a physical measure. The available geometry operators and their tested boundaries are summarized in the evidence companion. [Dataset and observation contract](../../../README.md#2-dataset-and-observation-contract) · [Support and geometry evidence](SSS_EVIDENCE.md#field-count-and-domain-support-on-main)

For new runs the [regional profile](../../../configs/defaults/regional_increment_sss.yaml) uses the native grid for TRAIN prefit, online observation, field feedback and matched assessment. Draw about $10\%$ of TRAIN for the fixed prefit panel and redraw $10\%$ independently per epoch. State uses the full mass distribution for direction selection. Scale freezes its existing native reference RMS. Shape uses the same physical overlap or periodic block projection for fitting and scoring. A fixed raster still limits topological resolution. Earlier fitted units retain their original support.

The [implementation](../../../src/phycoflow_reconstruction/training/scalable_prefit.py) binds the full native State quadrature and the Shape projection to the TRAIN artifact. Reuse the projected and smoothed TRAIN and SOURCE rasters for normalization, persistence calibration and internal Shape units. The incremental path needs no spectral basis for this fit. Use the [support check](../../../docs/SSS_Spatial_Support.md#bring-a-new-dataset) before model execution.

## 1. What is sampled

Let $Z$ denote a complete reference state, $Y$ its sparse measurements and $\mu_y=\mathcal L(Z\mid Y=y)$. A stochastic endpoint is $X_j=F_\theta(y,\xi_j)$, with conditional law $q_{\theta,y}$. There are three measures here. The physical masses $w_i$ average **sites within one state**. Independent latents sample **alternative endpoints at the same observation**. Averaging over examples samples **conditions in a split**. Across-condition variation includes changes in $y$ and cannot estimate fixed-$y$ spread on its own.

For a fixed distance $d$, the fair estimate on one pair $(y,z)$ and $J\ge2$ independent members is

$$
A_d=\frac1J\sum_{j=1}^J d(X_j,z),\qquad
R_d=\frac{1}{J(J-1)}\sum_{j<\ell} d(X_j,X_\ell),\qquad
\widehat S_d=A_d-R_d.
$$

$R_d$ is half the mean unordered-pair distance. Conditional independence of the generated members from one another and the reference gives an unbiased estimate of the corresponding population score. If $d$ is the norm distance of a fixed Euclidean or separable Hilbert representation with finite first moment, minimizing the population score identifies that representation's law. Scores on separate families can leave their joint dependence undetermined. A deterministic backbone supplies one prediction, giving $A_d=d(X_1,z)$ and known separation $R_d=0$. For a stochastic backbone, a single draw cannot estimate its model's separation. [Member-pair reduction](../../../src/phycoflow_reconstruction/coherence/member_pairs.py) · [Hilbert-space result](https://arxiv.org/abs/1106.5758)

### Spatial support and field queries answer different questions

A full-domain observation uses every valid site for State, every admissible origin at every declared displacement for Scale and the declared projection or native masked complex for Shape. The [combustion template](../../../cases/turbulent_combustion/configs/posttrain/field_constrained_sss.yaml) uses $40{,}300$ native sites and a $32\times128$ Shape raster. The raster limits topological resolution even when every native cell contributes. Reference, generated members and member pairs share the same observation plan. Full spatial support says nothing about the fraction of TRAIN conditions or the number of field combinations scored.

The automatic trainer supports complete rectilinear planes, verified doubly periodic uniform planes and static [masked or curvilinear structured planes](../../../docs/Structured_Domain_SSS.md). Let $V$ be the valid sites and $K(V)$ their four-neighbor complex, including a face only when all four corners are valid. On the structured path the physical interpolation domain is the realization of $K(V)$. Require $[x_i,x_i+b]\subseteq K(V)$ and locate $x_i+b$ by affine interpolation on its declared triangle or channel edge. With $V_b$ the eligible origins, use

$$
\mu_i=\frac{m_i}{\sum_{j\in V}m_j},\qquad
w_{bi}=\frac{m_i}{\sum_{j\in V_b}m_j},\qquad
p_{br}=\sum_{i\in V_b\cap r} w_{bi}.
$$

The displacement measure conditions on visibility. Regions refer to physical origins and retain frozen masses even when sampled. A missing region contributes zero. Shape uses finite lower-star filtrations on valid vertices. Classes surviving through a fixed domain hole or a disconnected component are essential. Their birth values can depend on the field. Fractional training redraws State sites and lag-specific origins each epoch and includes their endpoint stencils. Structured domains retain exact native Shape and full field feedback. Complete-grid paths retain their existing sparse projection rules. Changing masks require a separate comparability rule. Rerun comparisons on matched full spatial support. Nonlinear norms and topology need not be unbiased under spatial subsampling. [Spatial support and tested boundaries](../../../docs/SSS_Spatial_Support.md) · [Training selection](../../../src/phycoflow_reconstruction/training/spatial_observation.py)

## 2. State measures occupation

Let $\tilde z_i\in\mathbb R^C$ be the vector of fields at site $i$ in the fixed model units. Project $\sum_i w_i\delta_{\tilde z_i}$, with normalized nonnegative physical masses, onto direction $v_r$. Write $Q_{z,r}$ for the resulting scalar quantile function. In the core distance the channel weights $a_r>0$ include the fixed marginal/mixed normalization and fitted coefficients on the active directions:

$$
d_{\mathrm{State}}(x,z)^2=\sum_r a_r\int_0^1\!\left|Q_{x,r}(u)-Q_{z,r}(u)\right|^2\,du.
$$

Axes retain individual field occupations. Mixed directions test simultaneous field values that marginal scores can miss. For three fields, even- and odd-parity binary triples have the same one- and two-field occupations but differ along the sum of the three fields. The finite mixed bank gives sensitivity to some such alternatives. Any common rearrangement preserving the weighted occupation leaves this distance unchanged, even when it moves a physically important feature.

Sorting projected values together with their masses gives step quantile functions. Between successive endpoints of their cumulative-mass intervals these functions are constant. The runtime merges those intervals once across the members and reference, so each integral is an exact weighted one-dimensional $W_2^2$ on the declared support. One square root **after** summing directions gives the Hilbert norm used in both $A$ and $R$. A fixed quantile grid, mean of rooted distances or legacy mean of squared distances changes the observable. The scalable bank selects up to four angularly diverse directions and four more by a TRAIN/SOURCE hardness rank penalized for directional overlap, then freezes the bank. One field uses only its marginal. Historical expanded profiles could also score group projections with separate weights. The increment profile uses the core State bank. Even an axes-only joint norm can couple fields through the common root. Scoring each field separately gives a different control, discussed in the [post-training chapter](../03_Posttraining/POSTTRAINING_STRATEGY.md#6-what-would-isolate-mixed-supervision). [State kernel](../../../src/phycoflow_reconstruction/coherence/state_compute.py) · [Physical measures](../../../src/phycoflow_reconstruction/coherence/measures.py)

## 3. Scale measures signed spatial organization

### A common measurement of individual and joint variation

A warm front and a concentration front may have the right sharpness while facing in opposite directions. A product of their changes across the same displacement distinguishes these arrangements. For displacement vector $b$, let $B_b$ take the interpolated endpoint minus the origin for each admissible edge. Each endpoint interpolation has unit weight sum. Let $W_b$ be diagonal with nonnegative origin masses normalized over those edges. For a state $z$ in the fixed model coordinates, write

$$
D_b^{ac}(z)=(B_b z_a)^\top W_b(B_b z_c),\qquad
s_{ba}^2=\mathbb E_{\rm TRAIN}D_b^{aa}(Z)+\tau_{ba}^2,\qquad
\psi_{ac}(z)=\left(\frac{\sqrt{\lambda_b}D_b^{ac}(z)}{s_{ba}s_{bc}}\right)_b .
$$

Here $\psi$ is the global projection for interpretation. The lag masses are positive and sum to one. The matrix $D_b$ is a Gram matrix. Its **Self** entries $D_b^{aa}$ measure increment energy. Its **Mutual** entries $D_b^{ac}$ for $a<c$ retain signed co-variation. They obey $(D_b^{ac})^2\le D_b^{aa}D_b^{cc}$. Freeze the normalization on reference fields so that a wrong amplitude still changes the measurement. The [TRAIN fit](../../../src/phycoflow_reconstruction/training/increment_observer.py) streams every tenth TRAIN state, adds the squared resolution tolerance and checks that each field and lag is resolved. The combustion template uses six equal-mass displacements, at $4\%$, $8\%$ and $16\%$ of the transverse span along each of the two raw coordinate axes. The default tolerance is $10^{-4}$ in model units. Crop unsupported origins and interpolate in physical coordinates on the nonuniform plane.

**Connection to LPC.** Fix an observation and compare the conditional law $P_y$ with the product $\Pi_y$ of its whole-field marginals. For $a\ne c$, set $\Gamma^{ac}_{ij}=\operatorname{Cov}(Z_{ia},Z_{jc}\mid y)$. The means cancel in the difference, giving

$$
\mathbb E_{P_y}D_b^{ac}-\mathbb E_{\Pi_y}D_b^{ac}
=\left\langle B_b^\top W_b B_b,\Gamma^{ac}\right\rangle_F .
$$

For a direct edge $i\to j$ the contribution before weighting is $\Gamma^{ac}_{ii}+\Gamma^{ac}_{jj}-\Gamma^{ac}_{ij}-\Gamma^{ac}_{ji}$. Diagonal terms are Local and displaced terms are Pair. The symmetric matrix selects only the symmetric part of the cross-covariance. A directed transport question can require additional information. The entire Self distribution is unchanged in this comparison. For an actual model both marginal structure and pairing may change. On a single realized map, reversing one field flips its Mutual entries and preserves every Self entry. Adding a constant to any field leaves all increments unchanged. State retains information about levels.

### One Scale score across any number of fields

Use the single regional vector $\Phi$ defined below for the current score. Let $\mathcal G$ contain the nonempty groups among the $C$ Self queries and $\binom C2$ unordered Mutual queries. Define

$$
d_{\rm Scale}(x,z)=\frac1{|\mathcal G|}\sum_{G\in\mathcal G}
\frac1{|G|}\sum_{q\in G}\|\Phi_q(x)-\Phi_q(z)\|_2 .
$$

Take the norm over all lag and region coordinates **before** averaging queries. Both groups have equal mass when $C>1$. For one field, Self receives all the mass. Apply the attraction and separation formula in section 1 to this single distance. Under its assumptions the population score identifies each query's curve law, while differing dependencies between query curves can remain invisible. Report Self and Mutual separately to expose compensation. They contribute one Scale gradient to post-training. [Increment operator and score](../../../src/phycoflow_reconstruction/coherence/increment_scale.py) · [Comparison on saved fields](../../../docs/Increment_Scale_Postprocessing.md)

The current training sampler draws one Self ID and three Mutual IDs uniformly with replacement when both groups exist. Shape shares the outer IDs. A separate random stream picks one unary sign with equal probabilities, or one of four equiprobable pair polarities and a line with weights proportional to $(1/\sqrt{2},1/\sqrt{5},1/\sqrt{5})$. Repeated outer IDs share the same inner draw. The default uses one query group across conditions. An optional eight-group policy partitions the conditions and gives each group independent field draws. For multiplicity $n_q$ in $K_G$ draws with pre-draw probability $p_G(q)>0$, weight each unique query once by $n_q/(K_G|G|p_G(q))$ inside its group. Preserve those weights without a second normalization. This estimates an additive score and its raw gradient under the sampling law. ConFIG and optimizer updates are nonlinear in those gradients. Five fields permit exact reporting of all five Self and ten Mutual curves. Three uniform pair draws omit any given pair with probability $0.9^3=0.729$. A pooled gain can coexist with a persistent signed error on one pair. [Sampler](../../../src/phycoflow_reconstruction/coherence/query_sampling.py) · [Runtime](../../../src/phycoflow_reconstruction/training/scalable_runtime.py)

### One window family for global and regional increments

The [increment profile](../../../docs/Increment_Scale.md) uses $B_b$ for fixed endpoint minus origin and $w_{bi}$ for normalized valid origin mass. Define $q_{bi}^{ac}=(B_bz_a)_i(B_bz_c)_i/(s_{ba}s_{bc})$ using the same frozen TRAIN RMS factors at every position. Index **all** queries by $a\le c$. Self uses $a=c$ and Mutual uses $a<c$. Historical spectral blocks remain separate diagnostics.

Fix nonnegative origin windows $\omega_{ir}$ summing to one over $r$. For each lag set $p_{br}=\sum_i w_{bi}\omega_{ir}$ and choose a common locality $0\le\alpha\le1$. The entire Scale measurement for a query on one state is

$$
\widetilde\omega_{bir}=(1-\sqrt\alpha)p_{br}+\sqrt\alpha\,\omega_{ir},\qquad
\Phi^{ac}_{br}(z)=\sqrt{\lambda_b/p_{br}}\sum_i w_{bi}\widetilde\omega_{bir} q^{ac}_{bi}(z).
$$

Omit zero-mass entries. The windows still sum to one and retain their masses. Every coordinate is a positive scaling of a weighted Gram entry. Use one Euclidean distance on the flattened lag and region vector per query. Apply the same conditional attraction and separation rule once to this distance. Use the shared field query draw and its inverse sampling weight once. Average the two groups equally when both exist. Self has full weight in a one-field problem. ConFIG receives one Scale gradient.

**Why the global component is counted once.** At a fixed lag write $G=\sum_i w_iq_i$, $L_r=\sum_i w_i\omega_{ir}q_i/\sqrt{p_r}$ and $u_r=\sqrt{p_r}$. Since $u^\top L=G$ and $u^\top u=1$, the vector before lag weighting is $uG+\sqrt\alpha(I-uu^\top)L$. With $\delta$ denoting the difference between any two states and $m_r=\delta L_r/\sqrt{p_r}$,

$$
\|\delta\Phi_b\|^2=\lambda_b\left[(\delta G)^2+\alpha\sum_r p_r(m_r-\delta G)^2\right].
$$

The identity holds for prediction against reference and for member against member. The square root comes **after** summing the squared coordinates over lags and regions. Adding separately rooted losses would change the score. At $\alpha=0$ or with a single window the implementation uses the original global curve. The frozen candidate $\alpha=1$ gives $\widetilde\omega_{bir}=\omega_{ir}$ and unit gain in both subspaces. For every $\alpha>0$ the transform is invertible on occupied regions, so it changes sensitivity while preserving the per-query regional law identified by an ideal Euclidean energy score. A displaced pattern within a region may still be invisible. The conditional score difference need not increase monotonically with locality because separation also changes.

The [implementation](../../../src/phycoflow_reconstruction/coherence/increment_position.py) uses fixed physical bins. Assign a crossing edge by its origin. Keep its endpoint stencil, freeze $p_{br}$ from full support and share the spatial draw between members and target. The [configuration guide](../../../docs/Increment_Scale.md#position-sensitive-increment-scale) describes periodic support, sampling and diagnostics. Signed increment residuals and band-filtered errors remain independent checks of location and orientation.

### Earlier spectral observer for interpreting archived results

The following definition identifies the spectral measurements used in earlier studies. The increment objective uses none of the following spectral blocks, including during its Scale gradient calibration. Preserve the fitted basis and selected blocks when reading a historical comparison.

On a fixed geometry let $\mathbf M=\operatorname{diag}(m_i)$, $m_\Omega=\sum_i m_i$, and let $\Phi$ contain the retained modes with $\Phi^\top\mathbf M\Phi=I$. Subtract each connected piece's mass-weighted field mean $\bar z_{ap}$ before computing $c_a=\Phi^\top\mathbf M(z_a-\bar z_a)$. Filter mode $k$ in band $b$ by $g_{bk}$ and divide by the frozen positive field/band scale $s_{ba}$. The signed coordinates are $g_{bk}c_{ka}/(s_{ba}\sqrt{m_\Omega})$. The joint anchor appends the piece means in their fixed units with weights proportional to the square roots of piece-mass fractions. A constant offset on one piece has zero centered coefficients and survives in its mean. A sign reversal, invisible in power alone, changes the signed coordinates.

The mass-orthonormal basis makes the Euclidean norm of coefficient differences equal to the mass-weighted norm of their reconstructed **retained** bands. Even the joint anchor needs no full band synthesis: summing squares over bands lets the code use one factor $\sqrt{\sum_b g_{bk}^2/s_{ba}^2}/\sqrt{m_\Omega}$ per mode and field. The distance is unchanged for every member–reference and member–member pair. A different geometry, truncated spectrum or altered field scales define a different comparison. [Joint and projected spectral losses](../../../src/phycoflow_reconstruction/coherence/families/multiscale_spectrum/losses.py)

The complete spectral observer keeps four distinct blocks, plus an optional expansion. Each block answers a question that is visible in the published per-block readouts.

| Block | What the score compares |
| --- | --- |
| Signed projections | Per-band unary fields and pair sums/differences $(e_a\pm e_c)/\sqrt{2}$ emphasize interpretable signed spatial disagreements. |
| Pair alignment $\rho$ | With $G_{b,ac}=\sum_k g_{bk}^2 c_{ka}c_{kc}$, $\rho_{b,ac}=G_{b,ac}/\sqrt{(G_{b,aa}+\delta_{ba})(G_{b,cc}+\delta_{bc})}$. Positive frozen floors stabilize low-power bands. This is a within-state alignment. Posterior covariance would average products across states conditional on $y$. |
| Joint signed coefficients and means | One norm retains dependencies among all represented coordinates. A collection of marginal projection scores can miss such dependencies. |
| Log power | One complete vector of normalized $\log(1+G_{b,aa}/\delta_{ba})$ records band energy. The signed coordinates and power have different sensitivities. |
| Regional triples, when active | A fixed three-distinct-field bank measures centered products of filtered fields averaged on specified regions and transformed by a calibrated scale and an inverse hyperbolic sine. Fewer than three fields supply no such query. |

Additive unary/pair terms permit importance-corrected sampling. For a uniform target mean over $P$ terms, $K$ draws from positive proposal probabilities $p_i$ and observed multiplicities $n_i$ give weight $n_i/(KPp_i)$ per term. The joint and log-power vector norms are nonlinear in their coordinates and are evaluated in full. Applying the same subsampling inside their norm would change its expectation. [Scale implementation](../../../src/phycoflow_reconstruction/coherence/scale_compute.py) · [Query sampler](../../../src/phycoflow_reconstruction/coherence/query_sampling.py)

## 4. Shape measures excursion connectivity

Freeze the raster, mask, field transforms and filtration bank. A unary query uses a signed TRAIN-normalized field. For a pair of fields on the same raster, a sign choice $\eta_a$, offsets $b_a$ and a positive direction $v_a$ yield the scalar filtration $f_z(i)=\max_{a\in\mathrm{pair}}(\eta_a\tilde z_{ai}-b_a)/v_a$. Its sublevel set is the intersection of the two chosen field inequalities. Opposite signs allow a high excursion of one field to coincide with a low excursion of another. Four pair sign choices and three fixed lines give a finite set of intersections. On the fixed 2D cubical complex, $H_0$ records components and $H_1$ records holes over threshold. Translating or reflecting a pattern under a domain symmetry can preserve these observables while changing its physical location.

For each retained filtration and dimension, augment each finite persistence diagram with the diagonal projections of the other diagram. For each fixed angle, sort the projected points and sum absolute coordinate differences. Average over angles and divide by the number of valid raster vertices to obtain $F$. For essential intervals, compare the sorted birth values on the fixed domain using their summed absolute differences $E$. With positive frozen finite/essential scales $a_F,a_E$, the pooled observer combines $0.9F/a_F+0.1E/a_E$ with its declared query, homology and family weights. This preserves separate readouts for finite and essential classes. The two coefficients specify priorities and do not fix their observed contribution fractions. Score attraction and separation with this distance. [Shape kernel](../../../src/phycoflow_reconstruction/coherence/shape_compute.py) · [Diagram arithmetic](../../../src/phycoflow_reconstruction/coherence/families/topology/persistence.py)

Counting active components across thresholds and comparing their birth–death pairs address related structural questions. For example, $[0,2),[1,3)$ and $[0,3),[1,2)$ have the same counts at every threshold and different pairings. Diagram comparison retains access to this distinction. Its finite angular quadrature, aggregation over filtrations and separate essential terms require their own metric argument before claiming strict identification of the joint diagram law. A separate legacy positional observer adds soft occupancies in eight physical windows. The automatic rectilinear spatial path requires an unmasked raster without this positional extension. [Persistence-diagram construction](https://proceedings.mlr.press/v70/carriere17a.html) · [Positional observer](../../../src/phycoflow_reconstruction/coherence/positional_shape.py)

## 5. Testing the same method across datasets

**Example of an application design.** Consider collocated depth $h$ and two depth-averaged velocity components $(u,v)$ in a fully wet two-dimensional basin. Define State on area-weighted, TRAIN-normalized triples, Scale on alongshore and cross-shore increments with admissible endpoints inside the basin, and Shape on a declared raster with the physical shoreline represented. The sign convention fixes what an increasing threshold means for each field. A domain scientist can reserve discharge across a fixed oriented transect $\Gamma$ as a separate reconstruction task. In physical units it is $Q_\Gamma=\int_\Gamma h(u n_x+v n_y)\,ds$, where $n$ is the unit horizontal normal. Specify the same line quadrature and orientation for truth and predictions. Discharge weights transport normal to the section. Its sensitivity to sign, position and joint depth–velocity error makes it an informative check even when an SSS score improves. This is an illustrative study design for collaborators.

Within each dataset, compare the two versions of the same backbone on matched conditions, sensor inputs, spatial support and member-generation policy. Use cached predictions for native fieldwise errors, State, Scale, Shape and the reserved task. Report the change from the dataset's own pretrained model in that dataset's units, together with $A,R,S$ for stochastic endpoints. Report the dataset or trajectory units underlying any uncertainty interval. Across systems, ask which chosen relationships improved at acceptable cost in each field and on which systems further repair is needed. Raw scores from different physical transforms or geometries answer different questions. [Score decomposition in the development data](SSS_EVIDENCE.md#when-a-closer-endpoint-has-a-worse-score) · [Post-training strategy](../03_Posttraining/POSTTRAINING_STRATEGY.md)
