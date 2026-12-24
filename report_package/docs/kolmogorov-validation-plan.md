# Kolmogorov scientific-validation extension

Status: staged implementation approved by the user on 2026-09-05; Stage I's
three-source matrices and queued controls are complete. Stage II's original
three-source matrix and shared-selected replication on sources 145/146 are now
complete. Five-source fixed-coefficient deletions and their report are complete;
matched-exposure ensemble training and development evaluation are complete.
The five-source ensemble report and its artifact/visual checks are complete.
The selected-method structure report and its independent artifact/visual
checks are also complete. The frozen-model development sensor/noise matrix
has completed all 95 blocks; its full cache/provenance and five-source canonical
control checks passed. The six-page comparative stress report is now complete,
retaining all 67 metrics and all 19 conditions. The
six-page integrated development synthesis is available separately and does not
include comparative stress outcomes. Fresh confirmation and eligible-regime characterization remain
outstanding. The September 7 approval fixes the integral-error guardrail at 10%;
the read-only stress report and ordered-decision layer are implemented and tested.
The full-grid engineering pipeline passed on separate short trajectories. The
exact scientific lock is now frozen and the fresh evaluation queue is running;
the independently audited main canonical analysis passes B usefulness and both
PDE comparisons, but not ABC increment. The seven-page confirmation report is
available. Secondary Re=30/fresh observation tasks continue; Brusselator/KS are
now eligible for the approved next stage but have not begun training.
This is not a completed-results report or a preregistration of already
observed results. Existing reports are preserved.

## 1. Paper strategy and the claims that require evidence

The intended PhyCoFlow paper has three steps:

1. Propose three data-driven auxiliary post-training families for sparse
   reconstruction: A (field distributions), B (spectral relationships), and C
   (topological relationships). Preserve reconstruction fidelity while testing
   whether these families add physical value beyond continued supervised fitting.
2. On canonical systems with known equations, compare coherence post-training with
   explicitly PDE-supervised post-training under matched reconstruction conditions.
3. On a complex system without a usable PDE supervision operator, assess the same
   methodology using independently defined, system-relevant physical diagnostics.

These are hypotheses to test, not outcomes to force. Three proposed families do not
imply that every family or their joint combination must win in every system.
Kolmogorov can establish a canonical case, not automatically establish step 3 or
the plural claim about canonical systems. Application evidence is required.

Distinguish three information regimes throughout the paper:

- **No PDE supervision:** equations, PDE coefficients, and temporal-derivative
  labels are absent from the coherence objective. Dense reference training states
  can still be available. This is the current Kolmogorov coherence setting.
- **Unpaired-reference coherence:** coherence statistics come from independently
  sampled training states. This does not make the whole training pipeline unpaired
  if endpoint MSE or native diffusion retention still uses paired targets.
- **No dense-reference data:** a materially different learning problem, not
  established here and not silently substituted for either setting above.

Use "no usable PDE supervision operator" for the complex application unless it
is actually established that governing equations themselves are unknown. Limited
measurements, unresolved closures, and unknown equations are different obstacles.

## 2. Completed audit: what the current results already say

The source data for this additional descriptive audit are
`kolmogorov-opd-results/test_rows.csv`, SHA256
`ae6cdecc6883197cd8da9d80e33c7ada5380678821befa242cb80e78dae0eb96`.
Each arm contains 576 predictions: three source seeds, 32 trajectories, three
frames, and two draws. These are not 576 independent training replications.

The following percentages are ratios of pooled mean errors relative to matched
Data continuation, computed from the existing rows. They are descriptive,
post-hoc comparisons, not new confirmatory tests or confidence intervals.

| Error/defect | Direct B_F* lambda=0.1 | Direct ABC_F* lambda=0.1 |
| --- | ---: | ---: |
| Normalized MSE | -0.123% | -0.072% |
| Full-grid vorticity relative L2 | -4.279% | -3.580% |
| Common-64-support vorticity relative L2 | +0.082% | +0.029% |
| Full-grid divergence RMS | -20.225% | -15.683% |
| Common-64-support divergence RMS | -9.648% | -7.052% |
| Full-grid pressure-Poisson defect RMS | -29.359% | -23.203% |
| Common-64-support pressure-Poisson defect RMS | -22.340% | -16.470% |
| Full-grid enstrophy relative error | +15.489% | +7.266% |
| Common-64-support enstrophy relative error | +2.238% | -1.966% |
| Assisted momentum-u residual RMS | -15.755% | -12.322% |
| Assisted momentum-v residual RMS | -24.720% | -19.079% |
| Energy-injection absolute error | +1.414% | -0.136% |
| Energy-dissipation absolute error | +27.332% | +16.290% |

Common-64 support means the existing anti-aliased Fourier restriction
`|kx|, |ky| < 32`, applied to both prediction and reference. It is not an independently
trained 64-grid model. These results motivate a scale-resolved and smoothing-control
study: full-grid vorticity improvement alone is not evidence of better large-scale
vortex localization. The surviving low-pass constraint improvements also mean that
"only smoothing" has not been demonstrated. Causal attribution remains open.

Direct ABC_F* is a trade-off, not simply useless: its mean enstrophy error is lower
than B_F*'s, while several derivative-sensitive defects are higher. No overall
combination superiority has been established.

The current PDE comparator uses DNS-assisted instantaneous velocity derivatives,
viscosity/forcing information, and the full-grid momentum equations. It is an
explicitly assisted comparator, not a residual obtainable from a single sparse
snapshot without additional information. Coherence reconstruction inputs strip
dense targets and auxiliary context using `canonical_benchmark.model_inputs`.

Existing behavioral regression checks rerun during this audit: **13 passed** across
`test_kolmogorov_fourier_coherence.py`, `test_kolmogorov_scale_auxiliary.py`,
`test_kolmogorov_scale_evaluate.py`, `test_kolmogorov_opd.py`,
`test_kolmogorov_physics.py`, and `test_kolmogorov_physical_metrics.py`.
Passing these checks does not close the scientific hypotheses below.

## 3. Caveat register and closure criteria

| Caveat | Required evidence or action | Current status |
| --- | --- | --- |
| B_F* changes several aspects of B simultaneously | Matched support/power/phase/band ablations; distinguish basis comparison from component ablation | Completed three-source fixed and gradient-calibrated factorials; historical phase increment unresolved beyond power; no basis-causality claim |
| High-frequency cleanup versus accurate structures | Smoothing controls, scale-resolved errors, and independent localization metrics | Complete three-source supplement includes selected Stage-I B_relF_v1; mixed integral/derivative/structure trade-offs, no uniform filter superiority; fresh confirmation open |
| A and C may add no useful information | Individual, combination, and leave-one-family-out comparisons against B and Data | Five-source main and fixed-coefficient deletion reports complete: metric-dependent integral benefits, no universal three-term advantage; A/C/AC main selections are no-ops |
| Validation-driven Fourier design and reused test set | Freeze new choices before opening fresh trajectory test data | B_relF_v1 frozen before Stage II; 64 fresh trajectories generated/audited but reconstruction outcomes unopened |
| Only three training seeds | Expand matched source-seed replication and report seed-level effects | Five distinct source models and shared-selected replication complete, with source/cohort sensitivities reported; few-source coverage and fresh confirmation remain open |
| PDE might be a weak or privileged comparator | Equal tuning budget, disclosed information access, stronger validated PDE alternatives | Matched 21-candidate searches complete per assisted/static regime; both selected controls replicated on five sources; native-vorticity gains coexist with other physical-error regressions |
| Several favorable diagnostics are correlated | Predeclare metric families and multiplicity procedure; report all unfavorable outcomes | Open |
| Enstrophy/dissipation degradation | Pareto trade-off analysis and application guardrails fixed before final testing | Observed limitation, not removable by wording |
| Noisy sensors and hard clamping | Distinguish fixed-model stress tests from matched noise-aware retraining | Full frozen development matrix evaluated and audited: exact noisy-input clamping, clean-sensor error equals realized noise; comparative report pending, no noise-aware retraining claim |
| One Re/forcing and restricted sensors | New sensor layouts/densities and out-of-regime evaluation with correct operators | Sensor matrix evaluated and audited, comparative reporting pending; Re=30 DNS screen passed; Re=60 v1/v2 failed unchanged screen and reconstruction is withheld; shifted reconstruction remains open |
| Small coherence ensembles | Batch/ensemble sensitivity with equal data exposure and optimizer accounting | Five-source matched-exposure 4/8/16 grouping study and report complete: larger groups trade integral-error gains for derivative/structure costs; fixed coefficients do not isolate estimator variance |
| Baseline redesign confounds | Retain aggregate improvement wording; isolate factors only if causal baseline claims are made | Scope restriction |
| 512-grid DNS versus model scale-up | Keep resolution-check label; train a separate 512 model only for a 512 reconstruction claim | Scope restriction |
| Two diffusion draws do not validate uncertainty | Exclude calibration claims, or conduct a separate many-draw calibration study | Scope restriction |
| Transfer to a complex system | Independent application evaluation with an explicit data/reference contract | Outside Kolmogorov closure |
| Flow-OPD adaptation versus exact reproduction | Keep adaptation label and its negative/mixed results | Disclosed; kl_only remains deferred |

An unfavorable result can close a question. "Finished caveat" does not mean a
positive outcome, nor does it mean removing necessary limitations from the paper.

## 4. Proposed execution stages

### Stage I — Isolate the B-family mechanism

Preserve original B, B_energy, and B_F* implementations and results. Add a separate
case-local ablation profile using the existing training/evaluation interfaces.

Primary mechanism matrix: Fourier descriptors with four binary factors:

1. Restricted versus full spatial-frequency support (same Fourier basis).
2. Magnitude-squared versus complex normalized same-mode coherence.
3. Explicit log-power matching off versus on.
4. Cross-band energy coupling off versus on.

This is a 16-arm factorial, not 16 new families. Add a power-only control and an
exact historical B_F* reproduction anchor. Keep original graph B/B_energy as
historical comparators. A graph-versus-Fourier difference must not be presented as
an isolated basis effect without matched mode counts, spectral coverage, components,
normalization and geometry; add such a matched comparison if basis causality is claimed.

Before implementation, freeze exact support masks, active-mode thresholds,
cross-band boundaries, numerical stabilizers, and component coefficients. Do not
renormalize the component sum merely because a component is disabled. Freeze
training-only calibration once; use a separately labeled gradient-budget-matched
sensitivity check so changed gradient magnitude is not mistaken for a phase effect.
Keep the historical B_F* implementation as the exact compatibility oracle.

Use the existing source seed 142 for mechanism development, then repeat prespecified
contrasts on source seeds 143/144. This phase uses existing training/validation data;
its old-test analyses remain explicitly exploratory. Do not select a hypothesis
from the new confirmation test set.

Add frozen-Base and Data inference-only low-pass controls, with filter strength
chosen on validation under the same MSE guardrail. Measure sensor discrepancy
before and after filtering; if observations are reimposed, report the resulting
high-frequency artifacts as well. A filtered prediction is not a trained model.

Behavioral tests, one vertical TDD slice at a time: exact B_F* compatibility;
known sign/relative-phase perturbations; amplitude sensitivity; common-translation
invariance; controlled high-frequency perturbations; finite gradients and empty
support handling; reference/target leakage prevention; immutable source and exact
resumption. These are testable loss properties, not claims about DNS performance.

### Stage II — Test the three-family proposal and fair comparators

Once the spectral definition is frozen, compare A, B_selected, C, AB, AC, BC, ABC
with Base, matched Data continuation, and PDE. Retain original graph-B results
separately; label a revised B definition explicitly rather than retroactively
rewriting the original experiment. Use leave-one-family-out contrasts to quantify
incremental benefit and record gradient norms/conflicts for diagnosis, not as
proof that a family is useful.

Use equal, disclosed validation-search budgets for PDE and coherence, starting
from the same Base and using the same observations, update counts, data exposure,
and retention losses. Record runtime and additional PDE-label cost separately.
Keep the original lambda=0.1/1 results; freeze any expanded sweep and stopping rule
before it starts. Report no-op checkpoint selections and final fixed-step outcomes
separately so source retention is not called successful refinement.

Disclose two useful PDE information regimes: the current DNS-assisted momentum
comparator and a static-constraint comparator without temporal labels. A temporal
finite-difference variant is a sensitivity check, not automatically a fairer oracle.
Any new balance of PDE components needs the same validation-only tuning discipline.

### Stage III — Independent confirmation and robust physical characterization

Proposed confirmation size: 64 fresh independent trajectories at Re=40, generated
with initial-condition seeds disjoint from every existing development/DNS-refinement
set. Reuse the frozen training normalization, not statistics estimated from fresh
test fields. Save a manifest and verify seed/split separation. The existing generator
automatically creates train/validation/test splits and is fixed to Re=40; do not
repurpose it without an explicit confirmation-data contract.

Target five independently trained source seeds total, with identical matched
post-training contrasts on each. Existing source seeds 142/143/144 can be retained;
two new sources require actual training. Report both the existing-source cohort
and expanded cohort. Five seeds still do not establish universal generalization.

Freeze model/checkpoint choices, primary contrasts, effect estimands and analysis
before opening confirmation outcomes. Keep the historical 5% MSE and 10% vorticity
non-inferiority margins for continuity, justify their scientific relevance, and
report sensitivity to tighter margins without choosing the conclusion afterward.

Required claim gates:

- **Useful post-training:** a non-no-op refinement improves a prespecified physical
  endpoint versus Data while satisfying the reconstruction-fidelity guardrail;
  also report the contrast against frozen Base.
- **PDE comparability:** meet the predeclared non-inferiority criterion versus the
  validation-selected PDE comparator on the named co-primary endpoints. Do not
  extend this to all metrics unless those metrics are explicitly tested.
- **Combination advantage:** an incremental, predeclared benefit over the best
  eligible single family, with protected endpoints not materially degraded.
  An attractive average score alone is insufficient.

Report physics in distinct groups: local constraints; scale-resolved field accuracy;
integral quantities/budgets; and spatial structures/extreme events. Reuse all nine
existing headline diagnostics, but do not count correlated reductions as nine
independent confirmations. Add predefined vorticity-feature localization/overlap
and tail-sensitive errors not identical to the training estimators. Fix feature
thresholds and scales on training/validation data, not test examples.

Use paired trajectory/seed analysis with frames and draws nested appropriately;
report seed effects, confidence intervals and absolute errors/reference floors.
Predefine multiplicity handling for secondary superiority claims (for example,
Holm-adjusted tests within declared metric families). Preserve an all-metric table
and Pareto view, including enstrophy and dissipation regressions. Do not count
pixels, frames or draws as independent DNS trajectories.

### Stage IV — Robustness and transfer boundary

The completed development stress evaluation uses 16/32/64 velocity-sensor locations, independent layouts
both on and off the old 64-grid lattice, and observation noise at 0%, 1%, and 5%
of training field standard deviation. First evaluate frozen checkpoints with the
same perturbations for every arm. Noise-aware retraining or soft observation
conditioning is a separate matched experiment, not an undocumented inference fix.

All 95 source-condition blocks and 200,640 rows passed the full cache/provenance
audit (`kolmogorov-stress-results/five-source-completion-v1.json`). The canonical
condition reproduces 56 static metrics across all five sources within a maximum
per-row absolute difference of 5.56e-16, not bitwise identity. Comparative stress
statistics and figures remain unimplemented pending the previously requested
reporting-plan approval. Neither execution completeness nor exact noisy-input
clamping establishes robustness or a fresh-confirmation gate.

Proposed Reynolds-number shifts: Re=30 and Re=60 with forcing unchanged. Validate
solver time step/spatial resolution separately. Keep source normalization fixed
for zero-shot evaluation. If adapting on shifted training states, separate that
from zero-shot robustness and use new held-out trajectories. Current physical
diagnostics default to Re=40: parameterize and test them before using shifted-Re
energy-dissipation metrics. Never silently use Re=40 diagnostics at another Re.

Test ensemble-size sensitivity on selected arms while distinguishing batch size,
distinct trajectory count, optimizer steps and total training exposure. Assess
posterior calibration only if it becomes a paper claim; otherwise keep the present
reconstruction-only scope and make no uncertainty-calibration assertion.

## 5. Complex-system handoff, not a Kolmogorov inference

The repository includes a turbulent-combustion case with dense reference fields
and chronological splits. It is a possible application, not automatically a
completed independent demonstration. Its single trajectory requires temporal
dependence analysis and a justified separation/holdout strategy. Domain-appropriate
metrics must respect which fields are actually available; do not infer unavailable
species budgets or complete chemistry from CO/T/velocity/pressure alone.

The mass-transport/fluid three-frame integration dataset is explicitly marked
non-benchmark-eligible and must not support a scientific performance claim.

Select the application and its reference-data regime before launching this stage.
Freeze system-relevant metrics and acceptance tolerances independently of whichever
coherence losses happen to improve. Canonical success motivates this validation;
it cannot substitute for it. A and C can be useful in another system even if their
Kolmogorov contribution is weak, but that usefulness requires its own evidence.

## 6. Outputs and implementation boundary

Preserve `kolmogorov-scaleup-results` and `kolmogorov-opd-results`. Place new code in
a separate case-local profile with tests, and new generated outputs under a new
validation-results directory. Reuse the solver, periodic model, streaming data,
training checkpoint contracts, metric operators and report tooling; no generic
architecture rewrite is proposed. Large data/checkpoints remain in explicitly
identified scratch storage with manifests and recorded retention limitations.

The new paper-style supplement should include: protocol/evidence status; mechanistic
factor contrasts; family/composition ablations; fair PDE comparisons; fresh-test
uncertainty; scale-resolved and smoothing controls; robustness panels; absolute
physical defects and unfavorable trade-offs; reproducibility and an updated caveat
register. The paper must distinguish completed, inconclusive, failed and untested
claims. Old figures are not silently replaced.

Execution order is I → II → III → IV. The user approved the implementation/test
plan and requested subsequent Brusselator and KS trials when Kolmogorov passes
the declared usefulness and PDE-comparability gates. `kl_only`, forecasting, and
a claimed 512-grid reconstruction result remain outside this extension.

## 7. Approved additional canonical systems

Brusselator follows Kolmogorov, then KS, using existing case resources. They are
additional canonical systems, not substitutes for a complex unknown-PDE application.
Do not train these branches before the Kolmogorov gate has been assessed; readiness
inspection can proceed during Kolmogorov experiments.

Brusselator has two fields and a periodic reaction-diffusion provider with paired
temporal context. Preserve its sparse-u observation contract and disclose the PDE
temporal labels. Define independent pattern and cross-field fidelity diagnostics.

KS is currently a single-field space-time reconstruction problem, not forecasting.
Its saved time axis is not a periodic spatial axis. Multi-field cross-coherence
components are not applicable unchanged: do not invent extra measured fields or
silently identify time with a periodic spatial direction. Use valid self/distribution,
spatial-spectrum and topology components, documenting absent multi-field terms and
any separately proposed derivative-based extension. Establish a tested KS residual
provider and boundary treatment before calling a run PDE-supervised.
