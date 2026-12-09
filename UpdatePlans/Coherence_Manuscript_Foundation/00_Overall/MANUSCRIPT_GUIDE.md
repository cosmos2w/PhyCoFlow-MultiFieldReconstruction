# Repairing physical consistency in multi-field reconstruction

A sparse-observation model reconstructs a physical state jointly. Its fields are then used together to calculate quantities such as transport, spatial alignment or the connectivity of an excursion. The research question is whether post-training **the same reconstruction backbone** can improve these relationships while keeping each field accurate. Here physical consistency means agreement on declared relationships among physical quantities, assessed on their physical support. A system with known balance laws can also test those laws directly. We formulate the problem for a variable number $C$ of physical fields on a declared domain. Field identities, geometry, sensors and scientific tasks belong to the application. The transferable method specifies what to measure on a reconstructed state, how those measurements supervise its endpoint, and how to assess the change against the same pretrained model. [Four-page English method paper](method_main.pdf) · [Architecture and evidence](MANUSCRIPT_EVIDENCE.md)

## 1. Why a coupled state needs a repair objective

Let $Z=(Z_1,\ldots,Z_C)$ be a snapshot and $Y$ its sparse observation, including the layout and field identities of the sensors. The endpoint $X_\theta(Y,\xi)$ is a reconstruction compatible with the model's observation and sampling procedure. For fixed $Y=y$, write $\mu_y=\mathcal L(Z\mid Y=y)$ and $q_{\theta,y}=\mathcal L(X_\theta(y,\xi))$. A deterministic model has a point-mass endpoint law. A generative model can assign several outcomes to the same observation. Both can learn from paired dense reference states.

Per-field errors leave a specific ambiguity. For residuals $\Delta_{ai}=X_{ai}-Z_{ai}$ at sites with normalized physical masses $w_i$, define $G_{ab}=\sum_iw_i\Delta_{ai}\Delta_{bi}$. Fieldwise MSE measures $G_{aa}$. The squared error of a coupled linear quantity with coefficients $c$ is $c^\top Gc$. In comparable units, residuals $(e,e)$ and $(e,-e)$ have identical field errors but produce zero and $4\sum_iw_ie_i^2$ error in a field difference. A nonlinear task can also depend on where structures occur or on how much physical mass lies near a threshold. This explains why the method measures both native field fidelity and explicit relations. [Finite-error bounds](../01_Theory/LPC_THEORY.md#7-finite-error-results-for-relationship-queries)

Local–Pair–Collective (LPC) organizes the mixed terms of a finite-grid cumulant expansion where it converges absolutely. Local terms involve several fields at one site, Pair terms capture mixed second-order dependence across sites, and Collective terms cover higher-order mixed dependence across sites. These distinctions motivate complementary observations of joint values, spatial organization and connectivity. Selecting finite observations makes endpoint supervision possible with one paired truth per condition. The three observations can overlap in the dependence they capture. [Theory and assumptions](../01_Theory/LPC_THEORY.md)

![LPC and finite-error ambiguity motivate physical measurements that supervise a pretrained endpoint under fieldwise risk constraints.](assets/01_manuscript_architecture.png)

Figure 1. The same reasoning applies when the fields, sensor layout and physical measure change. The application gives physical meaning to each observer and supplies a scientific task outside the training objective. [PDF master](assets/01_manuscript_architecture.pdf)

## 2. What can be learned from one reference state?

The collaborator draft identifies the central reduction. Specify a measurement $\Psi$ of one complete state, then compare how $\Psi(X)$ and $\Psi(Z)$ vary across states compatible with the sensors. The State, Scale and Shape (SSS) measurements each retain a different use of the spatial index. Two points with the same physical area, for example, may be interchangeable for occupation but far apart in a mode or on opposite sides of a boundary. [Original three-page collaborator draft](method.pdf) · [Relationship to main](MANUSCRIPT_EVIDENCE.md#method-pdf-against-main)

| Observer | Physical question | What the application specifies |
| --- | --- | --- |
| **State** | Which combinations of field values occupy the domain together? Project the co-located field vectors and compare their mass-weighted quantile functions. | Common valid support, physical mass, scaling of unlike field units, and marginal and mixed directions. State discards site labels. |
| **Scale** | Which fields share signed spatial patterns, and at which scales? Compare coefficients in a common basis, including piece means and the declared band statistics. | Geometry, boundary convention, spatial bands and normalization. Retained modes set the scales visible to this observer. |
| **Shape** | Over what thresholds do single-field or joint excursions form connected components or holes? Follow their births and deaths on a declared complex. | Field signs, excursion definitions, domain mask and connectivity. Main implements fixed 2D cubical persistence; other geometries need a physically justified representation. |

For a fixed Euclidean feature and independent endpoints $X,X'\sim q_{\theta,y}$, the energy score is

$$
S_\Psi(q_{\theta,y},z)=\mathbb E\,d(X,z)-\tfrac12\mathbb E\,d(X,X'),\qquad d(x,z)=\|\Psi(x)-\Psi(z)\|_2 .
$$

A projected threshold question has a binary answer on the reference. Integrating squared probability error across thresholds and directions gives this score. With finite first feature moments, its expected excess vanishes exactly at conditional feature-law agreement. The implemented families have their own distances and identification results. Agreement of three separate observers leaves some dependencies unmeasured, including possible dependence between the observers. This is why a physical task outside training matters. [Score derivation](../01_Theory/LPC_THEORY.md) · [Observer definitions and limits](../02_Computation/SSS_COMPUTATION.md)

With $J\ge2$ independent members at one observation, record reference attraction $A=J^{-1}\sum_jd(X_j,z)$ and positive separation $R=[J(J-1)]^{-1}\sum_{j<\ell}d(X_j,X_\ell)$. The fair score is $A-R$. One paired truth yields an unbiased score estimate for that forecast under conditional independence, and many conditions estimate its average performance. A deterministic model uses its single output with $R=0$. Spatial variation *within* one output and stochastic variation *between* members have different physical meanings. [Scoring evidence](../02_Computation/SSS_EVIDENCE.md)

## 3. How the same backbone receives physical supervision

Begin with the dataset's pretrained reconstructor. Keep its sensor inputs, output fields, solver and endpoint semantics fixed in the comparison. Only sparse observations and query geometry enter reconstruction. After the endpoint is generated, dense training references provide supervision for its three family scores and for native field retention. A point-query model can produce selected sites directly. A native-grid diffuser runs its original sampler before the scored sites are gathered. Both expose the same scientific object to post-training. [Endpoint dispatch](../../../src/phycoflow_reconstruction/training/rollout.py) · [Training and target handling](../../../src/phycoflow_reconstruction/training/post_training.py)

The design target is to reduce the vector of expected SSS scores subject to an allowance on each field's physically weighted member MSE, $M_a(\theta)=\mathbb E\|X_{\theta,a}-Z_a\|_w^2$. At a fixed sensor observation the risk of an independently paired member includes its conditional variance. An improvement in mean reconstruction and a reduction in member diversity can therefore look alike in a member-risk summary. The evaluation reports mean-field error and spread alongside per-field risk and the full family scores.

In main, the supplied direction combines fresh family gradients in parameter space. Let $L_k$ be a sampled family score, $C_0$ the application's fitted positive SOURCE scale, and $g_{a,t}$ the SOURCE-normalized excess of sampled field risk above its TRAIN allowance. At action $t$,

$$
v_t=C_0^{-1}\operatorname{ConFIG}\big(\nabla_\theta L_{\mathrm{State}},\nabla_\theta L_{\mathrm{Scale}},\nabla_\theta L_{\mathrm{Shape}}\big)+\sum_{a=1}^{C}\lambda_{a,t}\nabla_\theta g_{a,t}.
$$

The optimizer clips the supplied direction and applies AdamW. Proportional–integral (PI) feedback adjusts the field multipliers after an accepted action. The implementation uses paired endpoints without adding the backbone's native pretraining loss. The shared profile targets at most 3% higher per-field member MSE on TRAIN. The development study used a separate held-out point allowance of 5% higher pooled-member RMSE in each field. A case declares its scientific allowance and measurement support. Those example settings and numerical observer scales do not define multi-field consistency. [Portable profile](../../../configs/defaults/field_constrained_sss.yaml) · [Post-training strategy](../03_Posttraining/POSTTRAINING_STRATEGY.md)

This extends the older PDF's idea of endpoint supervision in two ways that matter to a user of the method. Fidelity has an explicit fieldwise criterion, so a strong channel cannot hide damage to another. Scientific tasks supply an external test of whether improved observer agreement helps someone use the reconstruction. The choice of solver and the kernels realizing each observer are documented at the level needed to reproduce main. [Design history](MANUSCRIPT_EVIDENCE.md) · [Executable case interface](../../../docs/Scalable_Anchored_Coherence.md)

## 4. How to establish transfer across physical systems

The primary comparison is **within each dataset**. Collaborators use a common backbone architecture across datasets, with input and output definitions and pretrained weights appropriate to each system. On each dataset the child starts at that dataset's exact pretrained checkpoint (SOURCE). Both are assessed on identical observations and conditions using the same observer and, for a generative model, matched latent streams with independent members within a forecast. This measures the net change from post-training. Attributing that change specifically to relational supervision would require a same-start continuation with matched exposure under the native objective.

| In each collaborator study | What to declare or report |
| --- | --- |
| Physical system and observer | Declare field order and units, native physical masses, masks, geometry, boundary conditions, sensor law and scientific length scales. Fit data-dependent observer scales on TRAIN and freeze them for the comparison. |
| External scientific question | Choose a quantity that uses several reconstructed fields and is withheld from the repair objective. For example, in a velocity–concentration system one can assess the domain-average advective flux density $\sum_i w_i c_i u_{x,i}$, with its sign and units. This is an illustrative task for those fields. |
| Paired outcome and cost | On matched held-out conditions report all field errors, all three complete family scores, the reserved quantity and training cost. For stochastic outputs give attraction, separation, mean-field error and spread. Record the learning horizon and account for correlated trajectories in the uncertainty. |

Across datasets, compare the *pattern* of paired changes by scientific relationship, field cost and geometry. A useful repair improves the declared relation at an acceptable cost to each field and is tested against the reserved task. Agreement or disagreement between that task and the trained scores is itself a result. Absolute scores from different fitted observers have different units. The cross-system results section should identify where gains repeat with the same backbone, where they reverse and which physical or sampling differences accompany those reversals. Collaborator applications are the intended validation of that claim. [New-case guide](../../../docs/Scalable_Anchored_Coherence.md) · [Dataset and model contracts](../../../src/phycoflow_reconstruction/contracts.py)

The local turbulent-combustion experiments inform that design. On one development panel, a flow model and a deterministic regressor both improved excursion morphology and an unoptimized event task, while their complete Scale changes had opposite signs. The native DiffusionPDE pilot exposed a failure important to any stochastic backbone: members moved closer to the paired truth yet also closer to one another. For Scale and Shape the loss of separation outweighed the improvement in attraction. Achieving better conditional reconstruction on DiffusionPDE remains an open method objective. The evidence companion quantifies the failure and identifies a matched comparison that can discriminate a proposed explanation. [Local development comparisons](MANUSCRIPT_EVIDENCE.md#what-each-comparison-can-decide) · [DiffusionPDE diagnosis](../03_Posttraining/POSTTRAINING_EVIDENCE.md#3-why-native-diffusionpde-still-needs-improvement)

## How to use the three-page collaborator draft

Use its sparse-observation premise, six-site illustration and feature-score argument as the entry to the paper. Section 3 explains how main implements field-constrained endpoint supervision. Section 4 defines the same-backbone, cross-dataset study in which the method's physical usefulness is tested. The historical formula-to-kernel mapping belongs in the evidence companion. [Original three-page PDF](method.pdf) · [Conceptual correspondence](MANUSCRIPT_EVIDENCE.md#method-pdf-against-main)
