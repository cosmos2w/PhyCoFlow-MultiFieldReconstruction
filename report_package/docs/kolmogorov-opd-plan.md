# Direct-KL on-policy distillation trial

Status: protocol fixed before new trial results; `kl_only` is deferred by the user.

## Question and scope

Does direct-KL teacher distillation improve sparse 256x256 Kolmogorov reconstruction
over the existing endpoint-loss post-training, singly and in combinations? No forecasting.
Preserve the existing `docs/kolmogorov-scaleup-results/manuscript.pdf` and all parents.
Produce a separate Figure 4 comparison and paper-style supplement.

## Method

Reuse the observation-conditioned VP v-prediction U-Net, existing data splits and
normalization. This is a **Flow-OPD-inspired adaptation**, not an exact reproduction
of its SD3.5 flow-matching experiments or Flow-GRPO teacher training.

- Frozen teachers: existing validation-selected A, B, C, B_fourier children at
  lambda=0.1; PDE at lambda=1; Data continuation. Report selected steps, including
  step-zero no-ops, and checkpoint hashes. Do not pick different teacher lambdas
  after observing new results.
- Students initialize from Base, without merging or teacher-trajectory cold start.
- Arms: Data, PDE, A, B, C, B_fourier, AB, AC, BC, ABC, ABC_fourier, plus Base
  self-distillation as a null control. Combination routing is round-robin by update;
  counts differ by at most one over 200 updates. Teacher outputs are not averaged.
- Each update samples four training observations and an eight-state stochastic
  DDIM trajectory under the current student, with no autograd graph. Eta=0.7.
  The seven positive-variance transitions supply local training examples. The
  deterministic clean endpoint is excluded from KL supervision.
- For alpha_bar(t)=a and alpha_bar(s)=b>a, variance is
  `q=eta^2*(1-b)/(1-a)*(1-a/b)`. Mean is
  `sqrt(b)*x0_hat + sqrt(1-b-q)*epsilon_hat`, using the existing v parameterization.
  Loss is mean per-unobserved-coordinate Gaussian KL,
  `mean((mu_student-mu_teacher)^2)/(2*q)`, plus beta=0.04 times the same
  KL to frozen Base. Hard-conditioned observed coordinates are excluded because
  their conditional transition is deterministic. Training states and teacher
  targets are detached. Gradients accumulate over seven local forwards, followed
  by one optimizer step. There is no endpoint MSE/coherence/PDE loss in this stage.
- AdamW: 200 updates, lr=1e-5, clip norm=1, **weight_decay=0** to ensure exact
  identical-teacher null invariance; zero decay also avoids regularization-induced
  motion in a zero-KL null. Existing direct-loss trials used decay=1e-4; disclose it.
- Reuse existing training batch/noise seed sequence; inference remains the same
  deterministic eight-step DDIM sampler. Validation MSE selection at steps
  0,50,100,150,200, with the unchanged source eligible, matching existing selection.

## Evaluation and interpretation

Primary seed 142: evaluate all new arms on the same 32 validation trajectories,
three interior frames and two draws as old Figure 4. Show its nine metrics:
normalized MSE, vorticity relative L2, divergence RMS, pressure-Poisson defect RMS,
energy-spectrum relative L1, enstrophy and palinstrophy relative errors, S2-x and
S4-y relative L2. Negative error changes are better. Use matched Data continuation
as the common denominator, and add paired OPD-versus-direct comparisons.

Choose one single-coherence and one combination candidate by lowest validation
vorticity among non-step-zero students with MSE <=1.05 times Data. If none is
eligible, report no candidate in that class. Freeze choices before new held-out
evaluation. Repeat chosen candidates plus OPD-PDE and OPD-Data on source seeds
143/144, creating missing fixed-lambda teachers using the old training protocol.
Evaluate their matched direct counterparts too; do not select candidates on test.
Previous test results already exist and informed this follow-up's motivation;
the reused test set is not a pristine independent confirmation of the new idea.

Report trajectory-paired uncertainty, each seed separately, no-op selections,
student runtime and teacher cost separately. Equal student update counts do not
mean equal end-to-end compute. No universal physics winner is assumed.

## Verification and deliverables

Test gradient isolation; exact Gaussian-KL identity; target-free stochastic
sampling; observation constraints; finite student gradients; balanced routing;
identical-teacher no-op; exact checkpoint resumption; immutable parents. Tests are
added one behavior at a time before its implementation (TDD).

New code and run profile remain separate from old post-training. Save protocol,
source snapshots, seed/checkpoint hashes, full metric rows, training histories,
new Figure 4 PNG/PDF, and a separate PDF/text supplement. `kl_only` is a future
trial, not silently substituted if direct KL performs poorly.

## Sources

- Flow-OPD paper: https://arxiv.org/html/2605.08063v5 (local transition KL, frozen
  teacher targets, on-policy states and anchor; Sec. 5).
- Official trainer: https://github.com/CostaliyA/Flow-OPD/blob/main/scripts/train_sd3_opd_mix.py
  (`gkd` direct-KL branch, no-grad rollout and local gradient updates).
- Official configuration: https://github.com/CostaliyA/Flow-OPD/blob/main/config/grpo.py
  (released defaults differ from paper and select `kl_only`; not used here).
