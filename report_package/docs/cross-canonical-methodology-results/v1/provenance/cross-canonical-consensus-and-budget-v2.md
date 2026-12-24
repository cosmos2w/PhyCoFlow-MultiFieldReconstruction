# Accepted direction and relaxed development budget

User approval, 2026-09-07: “sure. budget can be relieved.” This accepts the
proposed common evidence standard and relaxes the prior compute constraint.
It does not require a preferred outcome or remove validation/confirmation
separation. This receipt supplements, rather than rewrites, the earlier review.

## Initiating scientific goal

Propose three data-driven post-training coherence families for sparse
reconstruction; establish their usefulness beyond matched data-only continuation;
compare with properly tuned explicit-PDE supervision on canonical systems; then
assess unknown-PDE applications with independent physics-critical measurements
beyond MSE. The canonical systems here are Kolmogorov, KS and Brusselator.
Original cross-field B is not used as a single-field KS loss: KS uses B_SF.

## Accepted evidence standard

- Competitive frozen diffusion sources, with strong observation-only controls.
- Matched strategy-level PDE/coherence search opportunities, not merely equal
  lambda counts per individual coherence arm. Report acquisition/training and
  inference costs separately.
- Predeclared independent physical endpoints and MSE safeguards. Lowering the
  trained coherence descriptors alone does not demonstrate better physics.
- Evidence-based selection among singles and combinations; ABC need not win.
- Separate fresh confirmation for methods developed after earlier tests were
  observed. Exact new case-specific numeric confirmation margins still require
  a separate lock; the budget approval does not set those numbers.

## Bounded priorities under the relaxed budget

1. Preserve and finish the already-running source/post-training/supplement/report
   cohorts under their archived protocols. Mark their remaining limitations.
2. Use the completed sampler and retention audits to design source improvements.
   KS: assess residual diffusion around the existing Fourier/cubic control.
   Brusselator: assess source alignment at a longer common sampler. Kolmogorov:
   keep eight steps as the current reference; extra steps degraded both audited
   Base endpoints. These are development directions, not promoted new sources.
3. Audit A/B/C/PDE gradient activity and compatibility on training batches before
   changing calibration or combination. Keep C's straight-through semantics and
   spatial-resolution differences explicit.
4. Prospectively record each new source and post-training grid. For a
   best-of-seven coherence strategy with three lambdas (21 candidates), provide
   21 genuinely distinct PDE candidates or restrict the comparison to a
   prospectively fixed single family with matched search. Extra learning rates
   require matched Data controls. Do not alter individual summands inside KS's
   PDE to manufacture candidates. Source changes require all arms to share the
   new source and inference contract.
5. Replicate selected development candidates across independent training seeds,
   then freeze a new confirmation protocol. Retain failures and no-op selections.

No numerical success has been promised. Forecasting and `kl_only` remain deferred.
The KS adapter's interface and critical tests were presented separately for
confirmation, following the TDD skill; existing experiment/audit APIs can continue
to be used while that implementation choice is pending.

## Resource scope

The verified PhyCoFlow allocation is 18037781 on x3108c0s17b0n0, account cnteef,
one H100. At the status check it had about 5.4 hours remaining. Another allocation
listed under the user's account has not been established as this project's
resource and is not used. CPU diagnostics use two threads; new GPU training must
respect live workers' memory and checkpoint ownership. Relaxed budget permits
larger bounded rounds, not duplicate workers or unlimited unattended allocation.

## Completed audit outcome

All three sampler sweeps and all three retention audits finished successfully.
Sampler sweeps use source 142, all 32 validation ICs, two draws, and 8/16/32/64
steps. No test or fresh-confirmation IC was opened by these audits. Retention
uses three fixed CPU training batches, eight steps, and no optimizer updates.
See the accompanying [audit report](cross-canonical-methodology-results/v1/manuscript.pdf)
for figures and the measured limitations.
