# Round 12 project review and decisions

Planning assessment against initial checkout `baebb4c284946f1c6a6ff5c58f26543cb56602c9` and the current terminal evidence identified in [Starting evidence](evidence/STARTING_EVIDENCE.json). The latest assessment records are dated 2 December UTC. The pre-existing R11 publication work was preserved and completed separately as `323956f` during this task. This review performs no model inference, training or new population scoring.

## 1. The project has earned a scoped scientific result

The latest user-approved R11 assessment accepts `Progressive100_MemberMSE03_BaseShape` at epoch 1500 as a **useful PH coherence improvement with acceptable pooled-member field error**. Its PH gains are 29.27% on TRAIN, 11.66% on VALIDATION and 12.48% on TEST; the largest member-RMSE increases are 3.00%, 4.44% and 3.69%. All five fields meet the clarified 5% pooled-member RMSE point allowance on each panel. This result deserves to be retained and developed, rather than rejected by the superseded 3%/5% MSE reporting gates.

| Established capability | R12 treatment |
| --- | --- |
| Frozen State–Scale–Shape observers, complete A/R/S decomposition and matched prediction banks | Reuse as the assessment foundation; preserve observer provenance and units |
| Fresh parameter-space ConFIG plus member-MSE Lagrangian/PI | Retain the qualified method; expected feedback is not a hard held-out constraint guarantee |
| Exact VJP scheduling, static-feature reuse and shared SSS reductions | Retain; R11's measured additional complete-epoch gain is only 0.978%, not a renewed large speedup |
| Explicit recording definitions, exact recovery, epoch schedules, ten-epoch curves and inclusive cost | Retain as shared training capabilities; test only affected paths |
| Progressive allowance release | Retain in the chosen recipe and as a startup option; do not declare it universally optimal |
| Epoch-1500 PH benefit | Preserve as the final FFM starting reference; a later disappointing endpoint does not erase it |

State and Scale still have real held-out costs. On TEST they worsen by 7.19% and 8.33%. State attraction improves by 0.007457 while separation falls by 0.028057; Scale attraction improves by 0.068943 while separation falls by 0.227716. PH improves through both attraction and separation. Location and the event task also worsen. Thus this is a PH-focused physical-query repair, not a uniform improvement of all scientific relations. That boundary informs where the candidate is useful; it need not invalidate the entire framework.

The latest authority is R11 `operations/CoherencePriority_TEST100_v1/Scientific_Disposition_v2.json`, supported by the fixed TEST100 readout. It explicitly supersedes the field-first epoch-300 preference. The portable Extension1500 report/proposal now incorporates that outcome in `323956f`; [the fidelity audit](evidence/FIDELITY_AND_EVALUATION_AUDIT.md) distinguishes the initial pre-amendment snapshot from the current decision. R12 must not revive the obsolete field-first rejection. Historical evidence remains protected.

## 2. The two error percentages serve different purposes

The training controller asks for a 3% increase in expected member MSE under its TRAIN sampling law. The user's accepted reporting allowance is a 5% increase in pooled-member RMSE on each declared assessment panel:

\[
\rho_f=\sqrt{M_f/M_{0,f}}\le1.05
\quad\Longleftrightarrow\quad M_f/M_{0,f}\le1.1025.
\]

A 3% MSE increase is approximately 1.49% RMSE; a 5% MSE increase is approximately 2.47% RMSE. The clarified allowance changes the assessment policy, not the stored controller. Retain the selected 3% PI target, rather than loosening it to 10.25% MSE to force matching percentages. Label TRAIN feedback and held-out acceptance separately, including their observation/support/SOURCE laws.

Member MSE decomposes into ensemble-mean error and member spread. Lower member spread can moderate member error while the ensemble mean gets worse. TEST CO illustrates this: its member RMSE increases 2.94%, but ensemble-mean RMSE increases 5.0129%. Keep both in reports. The declared member guard does not become a new mean-field gate, and passing it is not evidence that uncertainty is calibrated.

The latest trajectory is numerically productive: last-100 versus epochs 901–1000 sampled State/Scale/PH improve approximately 2.16%/1.89%/1.49%, and several late online risks sit near the 1.03 setpoint. The controller is active. Continued fitting provides a useful remaining question, but held-out gains fluctuate. This supports the user-confirmed **1500→2000 continuation**, not an automatic claim that 2000 must be the best checkpoint.

## 3. Generality is best tested by a genuine deterministic application

LPC provides the theoretical organization; finite State/Scale/Shape observations express computable relationships. They overlap, omit information and do not constitute a complete law of physics. Fixed transformed proper scores retain their stated represented-law meaning under the required moment and distance assumptions; this does not prove optimizer convergence or held-out improvement. [Pic et al.](https://ascmo.copernicus.org/articles/11/23/2025/index.html) supports that transformation/aggregation distinction.

For a deterministic prediction, the conditional model law is a point mass. Genuine J1 gives ordinary field MSE, zero separation and paired observer distance. The selected scalable implementation already uses the same State Hilbert distance as the generative route; the J1 path does not need a legacy squared-distance repair. A small CPU identity check found matching J1 versus coincident-endpoint J2/J4 values and gradients to roundoff. This checks the algebra, not Senseiver learning.

Senseiver is a useful second architecture because its observation encoder/query decoder supplies a deterministic reconstruction endpoint without rollout. The [original paper](https://www.nature.com/articles/s42256-023-00746-x) and [official repository](https://github.com/OrchardLANL/Senseiver) establish the architecture's sparse-observation setting; the local source and adapter, rather than external code, own this experiment. Its native completed source is available, and R11 already qualified an actual small J1 action. New work should address the actual frozen-calibration/full-batch learning path and assessment support instead of rewriting the model.

“Same method” means the same formulas, fitter, update rule and reporting policy, with legitimate source-specific calibration. Some existing observer directions/scales depend on SOURCE, so they cannot all be described as GT-only. Fit Senseiver's own TRAIN artifacts and field-risk reference; do not weaken cross-source identity checks or substitute FFM's C0/multipliers. For primary comparative assessment, retain the common frozen FFM-derived observer, explicitly label that origin, and compare each child with its own SOURCE. The actual sources have identical normalizer digests; verify this before direct score reuse. This tests portability of the procedure, not architecture-independent absolute score superiority.

Senseiver's deterministic results will also help locate the scope of the current difficulties. If it improves Scale without a member-separation term, that is useful evidence about this application; differing architectures and sources prevent a causal claim that generative separation alone caused FFM's transfer gap. No fake J4 members or posterior-calibration claims are allowed for J1.

## 4. Improve the remaining computation proportionately

The adopted R11 executor preserves three fresh family rows and one weighted field row while reducing selected-graph traversal. Its additional saving was 0.978%, with approximately 52.93 MiB extra allocated memory. Retain it, but do not spend another large fraction of the campaign chasing an assumed major speedup.

The bounded first opportunity is repeated Scale filter-power and per-field band-power preparation. Reuse identical invariant tensors and, if useful, repeated live field powers within one action without changing contractions, query weights or accumulation semantics. A second opportunity is Senseiver's repeated observation encoder across selected/complement calls. A narrow live-context split can preserve the architecture and state dict, but needs actual action and full-epoch qualification. The [PyTorch autograd API](https://docs.pytorch.org/docs/stable/generated/torch.autograd.grad.html) warns that batched VJP implementations can have performance cliffs; fewer calls alone is not an acceleration result.

Broader FFM context sharing has a retained post-Adam numerical rejection. It is not the default R12 optimization. Smaller queries, members or batches, stale gradients, removed constraints, new attention kernels and a replacement optimizer would change the question. A rejected optional optimization leaves the validated executor available, and must not cancel either learning lane.

## 5. Final branch outcome and fair decisions

The [workplan](WORKPLAN.md) reserves 48 new occupied GPU-hours for two lanes: default FFM to cumulative 2000 and one Senseiver application, with preparation, assessments, failures and CPU-tail forecasts included. Senseiver first receives an adequate 500-epoch study after a 100-epoch review, with continuation to 1000 and an optional cost-justified maximum of 2000. Its default training recipe uses the selected progressive 3% member-MSE policy; no new optimizer/objective matrix is added.

The user's later clarification permits fresh SOURCE post-training if a better strategy is found. Retain that option without treating a reset as an improvement by itself. Recorded late actions show active, correctly directed feedback; no present evidence requires restarting the early trajectory. A single evidence-led late half-LR comparison is a bounded option from epoch1500, with 100 learning epochs per child before selecting one. A genuinely early-stage strategy may instead justify a fresh route, but its full2000 cost currently exceeds the dual-model48-hour envelope. The executor must provide the concrete changed strategy, reason to restart and all-in revised budget before committing an unfunded long run; it must not launch both long FFM routes by default.

The final report must choose a useful FFM checkpoint from already declared assessments, preserve epoch 1500 if 2000 adds no worthwhile tradeoff, and independently decide whether the deterministic application supplies useful coherence repair. Neither route must improve every field error or every observer. The primary demonstrated utility is PH; State, Scale, location, task performance, mean-field error and cost remain visible in the final decision. An accepted result may be scoped. An unsupported broad claim may not.

The previously opened TEST100 panel is now known. It supports the historical fixed epoch-1500 result, but cannot be called untouched confirmation for a new R12 choice. New tuning uses TRAIN/VALIDATION. Further TEST access is a separately specified optional endpoint assessment, requiring authorization; it is not a prerequisite for completing the R12 study or preserving the existing achievement.
