# Methodology review before further cross-canonical tuning

Status: methodological audit and bounded development tuning; not a new
confirmation verdict. Requested by the user on 2026-09-07. Existing experiments,
source files, checkpoints and Kolmogorov confirmation locks remain preserved.

## Central distinction

PhyCoFlow proposes **three data-driven coherence families**, not a theorem that
all three must improve every inverse problem. The evidential chain is: competitive
reconstruction source; benefit over matched data-only continuation; comparison
with a properly tuned, explicitly specified PDE-supervised control; independent
physical characterization; then application-specific unknown-PDE evidence.
None of these steps follows just from reducing a trained descriptor.

"Consensus" needs an agreed evidence standard, not repeated tuning until a
preferred sign appears. A common standard across cases has been proposed to the
user; exact fresh-confirmation margins are not implicitly approved by a request
to tune. Previous confirmation observations cannot become a pristine test set
for new methods chosen in light of those observations.

## 1. What the current implementation actually optimizes

The shared direct recipe is

`L = endpoint_MSE + 0.1 * native_v_prediction_MSE + lambda * mean(s_j * L_j)`.

Gradients traverse the complete eight-step deterministic DDIM reconstruction.
Native diffusion training uses a uniformly sampled noise timestep and a noised
dense training target. These are two distinct gradient paths in one objective;
direct post-training is not merely a single middle-time endpoint projection.
Observations alone condition the sampler; dense targets supervise training losses.
KS time is finite/nonperiodic, and its spatial boundary is periodic.

Current KS/Brusselator family calibration uses eight training batches and RMS
parameter-gradient norms relative to the retained Data objective. An equal mean
of calibrated families fixes their nominal weights, **not the norm or direction
of their combined gradient**. Cancellation, reinforcement and changing gradient
directions during training remain possible. Loss scaling is not a demonstrated
solution to conflicting objectives.

C needs an additional precise qualification: `fast_topology.py` uses hard Betti
counts in its forward pass and a sigmoid **straight-through surrogate** in its
backward pass. Its nonzero autograd signal is not the exact derivative of the
piecewise-constant hard-count discrepancy. A 64-point analytic engineering probe
held the hard loss at 1.0 for sharpness 6/12/24 while the surrogate gradient norms
were approximately 1.010/0.529/0.0588; central finite differences of the hard loss
at the largest-gradient coordinate were zero. This is the estimator's intended
semantics, not a newly discovered execution bug. Sharpness changes can therefore
change optimization without changing the reported forward loss on fixed fields.
Any C tuning must assess actual held-out physical effects and activity, not infer
correctness from a nonzero backward signal alone. Probe receipt:
`/scratch/zituoc/phycoflow-scaleup.lG3n7e/cross_canonical_methodology_audit_v1/topology_surrogate_probe.json`.

Two-level selection also deserves scrutiny: each child checkpoint is selected
by validation MSE, then its lambda is selected by physical error under an MSE
constraint. This may miss a physics-favorable intermediate checkpoint even when
its MSE is acceptable. A future jointly constrained checkpoint rule must be a
separately recorded, equally budgeted development experiment for Data/PDE/coherence,
not a retrospective replacement of the current rule.

Evidence: `cases/kolmogorov/scale_model.py`,
`cases/canonical_extension/training.py`, `post.py`, `analysis.py`, `study.py`, and
[the frozen extension protocol](canonical-extension-source-v1/post_protocol.md).

## 2. Flow-OPD is a separate transfer method

The paper trains specialists with Flow-GRPO, uses a cold start, then distills
on-policy student states with task-specific teachers and an anchor. Its official
trainer additionally exposes a direct `gkd` transition-KL branch. Our historical
Kolmogorov trial adapted that branch to VP diffusion, with endpoint-trained
teachers and round-robin routing on the same reconstruction task. It did not
reproduce GRPO teacher training, flow matching or the paper's cold start.
[Paper, section 5](https://arxiv.org/html/2605.08063v5#S5),
[official trainer](https://github.com/CostaliyA/Flow-OPD/blob/main/scripts/train_sd3_opd_mix.py).

In the repository adaptation, rollouts are detached; gradients come from local
student/teacher transition-mean discrepancies. The reported eight-state schedule
assigns about 1306.34 to its last stochastic v-prediction discrepancy, versus
about 0.051--1.694 for the other six. Thus it is strongly late-transition weighted,
not uniform middle-time training. This is an analytical property of that schedule,
not evidence that a different weighting would perform better.

At a fixed state, balanced quadratic matching to multiple teachers and an anchor
has their weighted average prediction as its unconstrained minimizer. Alternation
therefore does not automatically remove incompatible targets. The existing OPD
results do not justify assuming it is better than direct endpoint training.
See [the preserved OPD report](kolmogorov-opd-results/manuscript.md) and
`cases/kolmogorov/scale_opd.py`. `kl_only` remains deferred.

## 3. The systems do not yet have interchangeable evidence

| Case | Reconstruction contract | Main methodological issue to investigate |
| --- | --- | --- |
| Kolmogorov | 256² u/v/p snapshots; 32 paired u/v sensor locations | Existing confirmation supports a restricted useful/PDE-comparable method, not universal ABC necessity; new tuning requires separate confirmation. |
| KS | 401 by 256 u trajectory; time/space stride 4/4 | Current diffusion Base loses to an observation-only Fourier/cubic interpolant by about 12x in validation MSE; isolate sampler/training limitations before changing the source. |
| Brusselator | 256² u/v snapshots; 128 u-only sensor values | v is unobserved; the snapshot model has no physical-time input, and the PDE arm receives privileged paired time derivatives. |

KS B_SF is explicitly a different, single-field realization of the spectral family.
Its equal lagged-complex and band-energy components have amplitude, DC and static
per-mode phase blind spots. Brusselator B uses actual u/v fields and has no added
log-power discrepancy; neither should be silently called historical B_F*.
Physical endpoints and applicable components may differ by system, provided the
information contract and claim logic are shared and the differences are explicit.

There is also a **training-resolution asymmetry**: KS A/C see a 64-point spatial
projection and only 17 time slices enter C, whereas the native PDE and curvature
metric retain all 256 spatial points. Brusselator A/C operate on 32² fields while
its native PDE and gradient/Laplacian metrics use 256². B uses native Fourier
information but reference-support masks and selected band definitions still
limit which discrepancies it can see. Thus native high-frequency errors can be
strongly penalized by PDE and largely invisible to some coherence terms. This is
a deliberate computational design, not proof of equal physical supervision.
Future resolution/threshold ablations must keep their costs explicit and cannot
retroactively replace native evaluation with the most favorable low-pass result.

Brusselator's independently perturbed initial v is not directly measured by its
u-only snapshot observations. This motivates measuring ambiguity and temporal
conditioning, but does not by itself quantify an irreducible error bound.

## 4. A PDE residual is a comparator, not an automatic best oracle

**Important search-budget mismatch in the current extension development study:**
each coherence arm and PDE receives three lambda candidates, but choosing the
best of seven coherence singles/pairs/triple searches 21 candidates against only
three PDE candidates. This is matched **per-arm**, not matched **strategy-level**
tuning. KS component ablations are not primary candidates and should not be counted
as additional chances in that selector. The existing Kolmogorov Stage-II protocol
explicitly provided 21 candidates to each PDE regime against 21 coherence
candidates; the extension did not carry over that protection.

This does not make independent held-out statistics fabricated, but it prevents
describing the current best-coherence/PDE contest as equally tuned strategies.
Before a new cross-canonical claim, either give each PDE strategy a prospectively
defined, genuinely distinct 21-candidate search (with full costs disclosed), or
predeclare one coherence family and compare matched per-family search budgets.
Changing weights on individual summands *inside* the KS residual would change
the equation; that is not an acceptable way to manufacture extra PDE presets.
New learning-rate choices also require matched Data controls to separate ordinary
optimization gains from coherence gains. Preserve the current three-weight
development results rather than silently rewriting their tuning history.

KS constructs u_t from the reconstructed trajectory. Brusselator and the assisted
Kolmogorov residual use privileged paired temporal information. These are not
identical supervision contracts. Both remain meaningful comparisons if stated
accurately and given matched tuning opportunities.

KS's fourth derivative heavily emphasizes spatial high-frequency error. For a
small Fourier perturbation epsilon*sin(k*x), the linear residual contribution
scales as (k^4-k^2)*epsilon and its squared loss approximately as k^8*epsilon^2 at
large k. This helps explain why a small field MSE can coexist with a huge native
residual; it does not prove all current residual error is numerical noise.
The source-142 calibrated PDE multiplier is about 1.25e-8 for KS and 7.07e-5 for
Brusselator. Neither is clipped by the existing bounds. Their sizes alone do not
establish inactive PDE supervision: calibrated gradient direction and resulting
physical reconstruction must be measured.

Keep native endpoints, target residual floors, common-spatial-band diagnostics
and observation-preserving smoothing controls. Coarsening nonlinear fields can
give the coarse target a nonzero closure residual; a lower raw coarse residual
is not sufficient evidence of better physics. Never discard a failed native
comparison in favor of the most favorable filtered endpoint.

## 5. First bounded tuning round: isolate inference from weight learning

Before any source architecture or weight change, evaluate **both Native and Base**
on source 142 at 8, 16, 32 and 64 DDIM steps in all three systems. Use all existing
32 validation ICs, two draws, fixed sensor masks and the existing evaluation frame
contract. Preserve the same initial-noise seed within each case/IC/draw across
step counts. Report all candidates, field MSE and the existing physical metrics.
Do not promote a sampler to a new baseline or open test/fresh ICs in this audit.

Native is included because Base was endpoint-aligned specifically for eight
steps. More inference steps need not improve an eight-step-aligned model. If a
different schedule helps, its extra network-evaluation cost must be reported and
subsequent source alignment and every post-training arm must share that schedule.
The identical eight-step replay is an implementation-control check.

This round uses existing model/data/metric interfaces and separate output
artifacts; it does not change a frozen module, rebrand a deterministic interpolant
as diffusion, add dense conditioning, or tune against confirmation outcomes.

## 6. Tuning sequence after the first audit

1. Agree on the shared evidence standard and case-specific confirmatory endpoints.
2. Address demonstrated baseline defects with separately versioned source trials;
   retain a deterministic interpolation control and evaluate sample variability.
3. Diagnose per-family gradient magnitudes, directions, support and activity on
   training data before selecting a new calibration/combination method.
4. Give Data/PDE and all applicable singles/pairs/triples equal, recorded validation
   tuning budgets for learning rate, retention, lambda and checkpoint selection.
5. Compare direct joint training with separately labeled specialist distillation,
   accounting for teacher acquisition and holding inference cost fixed.
6. Freeze selected methods, then evaluate on new independent confirmation ICs with
   ordered usefulness, PDE-comparability and combination-increment claims.

Keep old positive and negative results. Failure of ABC increment is a legitimate
conclusion, not an instruction to keep modifying the test until ABC wins. No
forecasting or unknown-PDE success is inferred from this audit. GPU queues are
allocation-bound; a request for convergence of scientific judgment is not an
unlimited compute budget.

## 7. Initial measured outcome and the next decision

The complete source-142 KS validation sweep (32 ICs, two draws) gives:

| DDIM steps | Native MSE | Base MSE | Base derivative-composite error |
| --- | --- | --- | --- |
| 8 | 4.67965e-5 | 1.62797e-5 | 0.0374828 |
| 16 | 3.43201e-5 | 1.43321e-5 | 0.0321419 |
| 32 | 3.30969e-5 | 1.49364e-5 | 0.0364398 |
| 64 | 3.08356e-5 | 1.45859e-5 | 0.0354777 |

Eight-step replays through the original evaluation interface matched the audit
rows and identities exactly. Sixteen-step Base improves mean MSE by approximately
12% and the primary derivative composite by approximately 14% versus eight steps,
at twice the denoiser-call count. These are development means, not confirmed
effects. Its MSE remains about 11.5 times the deterministic Fourier/cubic control's
1.24203e-6. Thus inference refinement alone does not resolve KS baseline strength.
The earlier 1.54e-5 source-selection value used one draw; this matched audit uses
two, explaining the different eight-step MSE denominator without changing a
checkpoint. All candidates, including non-monotone Base behavior, remain recorded.

The complete source-142 Brusselator Base sweep now gives:

| DDIM steps | Base MSE | Unobserved-v gradient error | Denoiser-call cost relative to 8 |
| --- | --- | --- | --- |
| 8 | 0.187676 | 5.81837 | 1x |
| 16 | 0.186021 | 2.78137 | 2x |
| 32 | 0.186233 | 1.98891 | 4x |
| 64 | 0.187213 | 1.85298 | 8x |

Thirty-two steps reduce this validation gradient error by approximately 65.8%
while reducing MSE by approximately 0.77%, without weight updates. This is a
substantial sampler effect at four times the inference calls, not a coherence
post-training benefit. Sixteen steps has the lowest Base MSE in this grid;
64 steps has the lowest gradient error, illustrating a cost/metric trade-off
rather than a unique best setting. Native results are retained in the audit
summary too. Before further post-training comparisons, all candidate and control
arms must share the selected inference contract and its cost must be explicit.
Kolmogorov is still queued/running in the same audit; no new Kolmogorov result is
inferred from these other two systems.

The training-only retention-gradient audit is separately declared in
`cross-canonical-retention-audit-v1.json`: three fixed training batches per case,
original Base, eight steps, no parameter updates, explicitly CPU diagnostics.
It measures endpoint/native gradient norms and their cosine rather than inferring
optimization dominance from scalar loss magnitudes. No retention coefficient has
been changed on the basis of an uncompleted audit.

The KS portion is now complete. Across its three fixed CPU training batches, the
0.1-weighted native gradient norm is 0.252--0.436 times the endpoint-MSE gradient
norm, and their cosine is +0.746 to +0.857. Thus these source-point probes do not
support the hypothesis that native retention dominates or opposes endpoint
accuracy, despite its larger weighted scalar loss. They do not establish that
0.1 is optimal throughout training or on every case. Retention probes for the
other systems remain separate pending results.

If further source development is agreed, a concrete KS candidate is diffusion
of the reconstruction residual around the strong observation-only interpolant.
The zero-residual control must reproduce interpolation; any residual normalization
must be fitted on training data only; physical post-training losses must still
evaluate the reconstructed full field, not silently switch to residual units.
This is a **proposed separately versioned source**, not an implemented result or a
reason to suppress the current absolute-field diffusion baseline. A harder sensor
task would be a different benchmark and must not replace this one simply because
the present deterministic control performs well.
