# Extension and coherence-first assessment completed

Learning and the original TRAIN800/J4/T256 and VALIDATION100/J4/T256 packages completed at epoch 1500 on 2 December 2026. The exact last checkpoint is `f62502d67ab28c2c8ffea12cf8530956dbe82dcff26bec2e59c82e4d5dc125f8`, with 1500 complete reporting epochs and 18000 accepted actions. Saved configuration, optimizer/controller/RNG/cursor state, ordered recording definitions, complete histories and ten-epoch curves remain preserved. No further learning is authorized.

The user amended the scientific priority on **2 December 2026**: coherence improvement is primary, and field error is a guard against large decay. The accepted guard is a per-field pooled-member RMSE ratio at most 1.05, equivalent to member-MSE ratio at most 1.1025. Ensemble-mean RMSE and spread remain separate. The old 3%/5% member-MSE targets remain saved training constraints and historical diagnostics; they are not the current rejection rules.

The separately authorized matched TEST100/J4/T256 comparison of SOURCE and fixed last 1500 is complete. Completed TRAIN and VALIDATION evidence was reused. The [archived assessment workplan](../Round_11_Coherence_Assessment/WORKPLAN.md) permits neither observer fitting nor checkpoint selection; prior TEST-locked artifacts remain unchanged. The [assessment completion record](../Round_11_Coherence_Assessment/EXECUTION_STATUS.md) reports PH gains of 29.27%/11.66%/12.48% on TRAIN/VALIDATION/TEST with every field inside the accepted 5% pooled-member RMSE guard. Held-out State/Scale and location/event costs prevent broad coherence claims; ensemble-mean error is separate. Inclusive occupation is 42.758177459/48 GPU-hours, with 33 closed leases and no active lease. Physical GPU1 only remains in force.

The earlier field-first epoch-300 nomination in `operations/Extension1500_v1/Scientific_Disposition_v1.json` and `reports/Final_Extension1500_v1/Report_v1/` is a **superseded draft**, preserved with its exact evidence. The [revised report](../../../../_Reports/Coherence_Adaptive_Repair/_bk/Round_11_Extension1500/report.md) presents the useful PH-focused last-1500 result and remaining costs. Its only [formal-run proposal](../../../../_Reports/Coherence_Adaptive_Repair/_bk/Round_11_Extension1500/FORMAL_RUN_PROPOSAL.md) is a 1500→1700 continuation requiring separate authorization, without more TEST; this is not a queued job, and the current learning ceiling remains 1500. The original epoch-1000 publication and archived original Round 11 plan remain byte-identical. No claim of TRAIN convergence follows from the completed horizon.

All raw locations below are local-only and relative to `cases/turbulent_combustion/runs/coherence_adaptive_repair/round_11`:

- `operations/Extension1500_v1/Execution_v1/receipt.json` and `CPU_Closeout_v1/report_refs.json`: completed extension learning and original terminal metrics.
- `operations/Extension1500_v1/Terminal_Preservation_v1.json`: unchanged saved definitions, preserved journal prefixes/checkpoints and final curve decoding.
- `operations/CoherencePriority_TEST100_v1/authorization.json`: the separate user-authorized fixed TEST scope and current RMSE guard.
- `operations/CoherencePriority_TEST100_v1/Navigation_PreAmendment_v1/receipt.json`: exact prior reading/navigation bytes before this priority correction.
- `assessment/Last1500_TEST100_v1/`: completed fixed TEST banks, scoring and matched readout.
- `operations/CoherencePriority_TEST100_v1/{Scientific_Disposition_v2.json,Cost_Closure_v1/cost.json}`: main coherence-first decision and final closed accounting.

`Round11_Luna_RunMonitor` delivered event-based completion/failure notifications. The action owner did not poll ongoing progress to refresh this reading copy. Historical launch/recovery commands authorize no replay or learning beyond 1500.
