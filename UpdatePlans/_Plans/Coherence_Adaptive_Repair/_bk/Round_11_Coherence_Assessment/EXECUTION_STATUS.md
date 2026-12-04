# Coherence-first assessment completed, 2 December 2026

The fixed SOURCE-versus-last-1500 TEST100/J4/T256 assessment is complete. It uses the first 100 actual TEST frames, matched member/query/observation draws and unchanged TRAIN-fitted normalizers and observers. Completed TRAIN800/J4 and VALIDATION caches were reused. TEST was opened only by this explicit amendment, without fitting, checkpoint selection or further learning; earlier TEST-locked artifacts remain unchanged. The [archived workplan](WORKPLAN.md) preserves the authorized scope.

Under the user's coherence-first priority, last 1500 is a useful **PH-focused improvement with acceptable pooled-member field error**. PH fair-score gains versus SOURCE are 29.27% on TRAIN, 11.66% on VALIDATION and 12.48% on TEST. Every field passes the inclusive 5% pooled-member RMSE guard on every panel; the largest increases are 3.00%, 4.44% and 3.69%, respectively. The guard is `sqrt(mean(candidate member MSE) / mean(SOURCE member MSE)) <= 1.05`, equivalent to member-MSE ratio at most 1.1025. It changes no saved training constraint.

This is not broad coherence repair or a general SOURCE replacement: TEST State and complete Scale fair scores worsen by 7.19% and 8.33%, location and event costs remain, and ensemble-mean RMSE is separate from expected-member RMSE. In particular, TEST CO ensemble-mean RMSE increases by 5.0129% despite the member guard passing. SOURCE/C8 remains protected. The earlier field-first epoch-300 preference is superseded; its disposition and report version remain preserved as historical drafts.

Learning remains stopped at epoch **1500**, checkpoint SHA256 `f62502d67ab28c2c8ffea12cf8530956dbe82dcff26bec2e59c82e4d5dc125f8`. All 1500 reporting epochs, 18000 accepted actions, saved configuration, recording definitions, checkpoints and ten-epoch curves remain preserved. Continued TRAIN progress does not establish convergence. See the [revised report](../../../../_Reports/Coherence_Adaptive_Repair/_bk/Round_11_Extension1500/report.md) and [formal-run proposal](../../../../_Reports/Coherence_Adaptive_Repair/_bk/Round_11_Extension1500/FORMAL_RUN_PROPOSAL.md).

Inclusive occupation is **42.758177459 of 48 GPU-hours**, with **5.241822541 hours remaining**, 33 closed leases and no active lease or missing occupation clock. TEST adds 93.1653 GPU1 seconds and 247.5991 recorded CPU-only seconds for qualification, preparation and scoring. Generation CPU is counted inside the two lease process trees once. Known CPU-only work totals 3979.7377 seconds; untimed review/report work remains unknown. The separate TEST scoring tail is 170.3071 seconds, including 168.2374 seconds of recorded active scoring. The prior 42.732298211-hour snapshot and the terminal TRAIN scoring tail remain unchanged.

The only formal-run proposal is one exact-state continuation from 1500 to 1700 **requiring separate authorization**, with unchanged scientific law, one VALIDATION1700 assessment and terminal TRAIN assessment, and no additional TEST. The proposed added budget is 4.956045 GPU-hours, projecting 47.714222459 inclusive hours. This is a proposal, not authorization or a queued job: the current learning ceiling remains 1500, physical GPU1 only, and the existing inclusive 48-hour cap remains binding.

Raw evidence paths below are local-only and relative to `cases/turbulent_combustion/runs/coherence_adaptive_repair/round_11`:

- `operations/CoherencePriority_TEST100_v1/{authorization.json,execution.json,Scientific_Disposition_v2.json}`: amendment, completed pipeline and main scientific decision.
- `assessment/Last1500_TEST100_v1/{readout.json,score_receipt.json}`: completed fixed TEST evidence and enclosing CPU score timer.
- `operations/CoherencePriority_TEST100_v1/Cost_Closure_v1/{cost.json,receipt.json,test_scoring_tail.json}`: updated closed costs, verified delta and separate TEST tail.
- `operations/CoherencePriority_TEST100_v1/Navigation_PreAmendment_v1/`: preserved prior navigation/status reading bytes.
- `operations/Plan_Archive_CoherenceAssessment_v1/receipt.json`: preserved plan reading source and the single outgoing-link rebase.

`Round11_Luna_RunMonitor` delivered the process-exit completion event; no primary progress polling, repeat scoring, new model inference or further learning was performed during closeout.
