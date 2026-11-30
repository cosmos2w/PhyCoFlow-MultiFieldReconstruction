# Round 11 review and decisions

Planning assessment, 29 November 2026, against `58cf14ca0c7f8bfa9667a0916dc5cad65408e64b`. Evidence comes from completed R9–R10 artifacts, current implementation, small CPU calculations and primary literature. No new training, model inference or population assessment was performed for this review. See the [workplan](WORKPLAN.md) for proposed execution.

## 1. The user's reading of the curves is substantially correct

R10 shows continuing optimization, not a broken training process. BaseShape's changing-draw training means decrease from epochs 451–500 to 951–1000 by 3.51% for State, 2.96% for Scale and 2.51% for PH Shape. Its diagnostic data loss is almost flat in those late windows. The actual-action journal also supplies little support for a broad Adam-induced reversal explanation: fresh ConFIG has no adverse family directional products in 12,000 actions; the composed direction has one adverse Shape product, and actual Adam displacements have two adverse State and two adverse Scale products. These are local first-order diagnostics, not finite-step or held-out guarantees. The [fidelity audit](evidence/FIDELITY_AND_UPDATE_AUDIT.md) defines the signs and populations.

The healthy curves and the R10 decision concern different questions. TRAIN fitting continues, while additional held-out benefits remain selective. Base1000 is a legitimate PH improvement and satisfies all five historical 1.10 point limits; it does not improve all the scientific observables. The [completed report](../../../_Reports/Coherence_Adaptive_Repair/Round_10/report.md) remains the historical disposition. R11 should ask a new useful question rather than treat that disposition as proof that long training cannot help.

| R10 evidence | BaseShape1000 | SpatialShape1000 | Consequence for R11 |
| --- | ---: | ---: | --- |
| Worst native VALIDATION member-MSE ratio | 1.06776 | 1.08327 | Both pass 10%; neither retrospectively passes 5% |
| PH fair-score improvement versus SOURCE | 11.65% | 10.87% | A useful learned PH benefit is established on this development panel |
| Complete Scale change versus SOURCE | +6.11% | +6.57% | The remaining distributional cost must stay visible |
| Location-score change versus SOURCE | +3.12% | +5.73% | PH topology does not establish better localization |
| PH fair-score change, epoch 500 to 1000 | −0.01528 | +0.05121 | Base leaves a more useful continuation question; Spatial's late PH change is adverse |

Lower scores are better. Spatial's CO/T ratios recovered from 1.10198/1.11174 at epoch 500 to 1.08327/1.07790 at 1000. That is direct evidence against using a small intermediate exceedance as an automatic rejection rule. It is not a guarantee that every tighter-budget run will recover.

Base1000 has lower point MSE in all five fields than StaticBase500. Their event-score difference is −0.00634, with paired interval [−0.10189, +0.08604]; several other contrasts also span zero. This supports “no established additional benefit at the measured cost,” not equivalence or proof of no benefit. R11 will not require every metric's interval to exclude zero to permit continuation or nomination. Conversely, a descending training curve alone does not establish that another 1000 epochs will improve held-out physics.

## 2. Preserve the scientific mainline, narrow its claims

LPC remains a useful organization of multi-field dependence under its stated moment and finite-grid assumptions. State, Scale and Shape form an overlapping finite observation system motivated by that organization. They are not an exhaustive, disjoint partition of physical laws. Current implementations support variable field count; the present PH implementation remains tied to its declared two-dimensional raster geometry and H0/H1 observations. General N-field support is not arbitrary-dimensional geometry support.

For fixed transforms, suitable negative-type distances and finite required distance moments, conditionally independent model draws given the same observations yield fair estimates of proper represented-law objectives. Fixed nonnegative aggregation preserves propriety; strict identification depends on the retained representation. [Pic et al.](https://ascmo.copernicus.org/articles/11/23/2025/index.html) supplies the transformation/aggregation argument; [Pacchiardi et al.](https://jmlr.org/papers/v25/23-0038.html) supplies a relevant generative scoring-rule learning implementation. Neither result proves that matching finite SSS observations recovers the complete field law or guarantees optimization/generalization.

Post-training remains well motivated: start from competent reconstructions, spend expensive relational derivatives on correction, and express fidelity as a constraint separate from a model-specific native training loss. A Jensen-gap argument diagnoses nonlinear discrepancies under its assumptions; it does not prove coherence supervision is universally useless before a particular reconstruction threshold. Prior from-scratch failures are empirical support for this project's sequence, not a universal theorem. Keep original native RF/data loss out of the candidate objective.

Fresh parameter-space ConFIG remains appropriate as the current research method. Its normalization controls family directions, while its length rule and the internal component definitions still matter. Internal reweighting can rotate a family's gradient; whole-family scaling can affect aggregate magnitude. ConFIG is not a scalar SSS loss, and adding a constraint row, clipping and AdamW do not preserve every directional guarantee. Current action evidence favors repairing demonstrated seams over replacing the optimizer. The [official ConFIG implementation](https://github.com/tum-pbs/ConFIG/blob/main/conflictfree/grad_operator.py) and the installed TorchJD implementation must not be assumed identical merely because both use the name ConFIG.

## 3. A 5% target is a meaningful change, not cosmetic tightening

The controller already acts during startup and throughout training. At epochs 991–1000, several online field risks sit near 1.10 with active multipliers. Constrained optimization can rationally consume allowed error to improve another objective. A 10% upper allowance does not ask the optimizer to return to SOURCE MSE.

The moving bound is released from zero over 100 epochs; the proportional filter sees actual SOURCE-relative drift, so budget release does not create a spurious proportional kick. Changing the final allowance to 5% or 3% changes the future integral feedback, not the instantaneous field gradient at fixed multipliers. CPU replay of the existing 12,000 measured inputs reproduces stored 10% multipliers to 2.39e−15 and shows stronger accumulated feedback with smaller allowances. It establishes implementation sensitivity, not the outcome of a new model trajectory. The [νPI paper](https://proceedings.mlr.press/v235/sohrabi24a.html) supports the controller family, not the choice of these gains for this dataset.

There is an unavoidable tradeoff to measure. Member MSE decomposes into ensemble-mean error plus member spread. Tightening it may suppress spread that fair Scale rewards. At Base1000, Scale attraction improves by 0.070919 but separation falls by 0.205388, producing net deterioration of 0.134469. Therefore R11 must measure both direct quality and represented dispersion. It should not promise that a smaller fidelity allowance fixes Scale, or reduce the separation coefficient to improve the printed score.

**Decision:** compare 5% and 3% with the same 100-epoch release, 50-epoch LR warmup, PI gains and source. Prefer 5% if 3% gives no useful measured tradeoff. Use one chosen continuation to investigate whether a tighter constraint preserves meaningful PH benefit at lower field cost. This is a more informative formal-run precursor than repeating unchanged 10% training.

## 4. The next exact acceleration has a concrete code seam

R10 costs about 82 seconds per reporting epoch. Callback and recorded data-wait costs together are only about 1.5%; bookkeeping is not the main target. The current endpoint executor reverses the selected model graph for State+Scale, Shape, then the weighted field penalty. The proposed schedule reverses it for State+Scale and Shape+weighted-field-selected, followed by a complement-only field reversal. It preserves four selected derivative signals and all three fresh family parameter rows while reducing selected graph traversals from three to two when feedback is active.

This is a scheduling hypothesis, not a promised speedup. [PyTorch's batched VJP API](https://docs.pytorch.org/docs/stable/generated/torch.autograd.grad.html) explicitly permits backend performance cliffs. Full-epoch timing, memory, actual Adam action and resume checks decide adoption. The installed library versions govern implementation; online current documentation does not authorize an upgrade. Optional per-action deterministic CQ context reuse has stricter applicability and previous numerical failures, so it receives only leftover preparation budget. Failure of either optimization leaves the qualified R10 executor available for the tighter-budget comparison.

## 5. One research nomination, with an explicit formal question

The proposed campaign compares `Progressive100_MemberMSE05_BaseShape` and `Progressive100_MemberMSE03_BaseShape` through 300 epochs, then advances one to 500 and at most 1000. The default total is 1300 learned reporting epochs within 48 occupied GPU-hours. GPU0 is the primary device. The [workplan](WORKPLAN.md) specifies frontloaded code/tests, assessment reuse, flexible recovery and a named Luna monitor.

A successful tighter-budget endpoint earns a retention claim only at its own 1.05 or 1.03 point limit. A research nomination is a separate decision: it can justify a later 1000→2000 continuation by a useful unresolved field/PH/Scale tradeoff without establishing SOURCE replacement or beating every historical checkpoint. The endpoint report must name one preferred candidate and present the actual evidence for or against that formal continuation; it must not invent a winner if no useful question remains. No epoch beyond 1000 and no TEST unlock is authorized by this planning document.

The retained operational model remains SOURCE/C8; StaticBase300 remains the PH research reference until new results justify a change. SpatialShape remains implemented and scientifically interpretable, but is not an additional R11 long-training arm. This allocation responds to its measured late behavior without declaring positional supervision intrinsically invalid.
