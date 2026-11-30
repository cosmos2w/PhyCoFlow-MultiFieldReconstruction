# Round 11 execution decision, 30 November 2026

**Current runtime restriction:** all subsequent Round 11 GPU work is limited to physical GPU1 until the user explicitly changes this instruction. GPU0 is reserved for the user's other tasks and must never be used, reserved or selected as a fallback. If GPU1 is unavailable, preserve state and report; do not use another GPU. Apply the [runtime policy and guarded launch commands](EXECUTION_COMMANDS.md#gpu1-only-runtime-policy) to training, continuation, evaluation, diagnostics and recovery. Preserve the active GPU1 run, its original runtime file and exact recovery state, the frozen scientific capsule and all prior device costs in the same 48 GPU-hour ledger.

Both initial recipes completed epoch 300, their four required VALIDATION100/J4 assessments and four startup TRAIN800/J2 field assessments. The complete cached comparison has nine endpoints, fourteen paired contrasts and no pending metrics. VALIDATION is used for selection; TEST remains locked. SOURCE/C8 remains operational.

## Selected continuation

Continue `Progressive100_MemberMSE03_BaseShape` unchanged from its literal epoch-300 state to epoch 500. Its CO/T member-MSE ratios are 1.05334/1.05067, versus 1.06814/1.06828 for the 5% recipe. The 3% recipe recovered 3.23/3.53 percentage points in those fields from 100 to 300; both recovery contrasts and both corresponding comparisons against 5% exclude zero in the existing ten-block intervals. It retains an 11.30% PH fair-score improvement over SOURCE, versus 12.07% for 5%. This measured chemistry-field benefit earns the additional tradeoff under the workplan's 5% tie preference.

The cost is worse pressure, State, complete Scale, location and event scores than 5%. The 3% pressure ratio remains 1.00851. Neither recipe achieves its own all-field point limit. This is a bounded recovery experiment, not a retention success or SOURCE promotion: can continued 3% feedback bring CO/T toward 1.03 while retaining useful PH benefit? Apply the existing evidence-led epoch-500 continuation rules, including the adverse coherence and task costs; do not introduce an incidental all-field-pass gate.

| Member-MSE ratio versus SOURCE at epoch 300 | CH4 | CO | T | U_1 | p |
| --- | ---: | ---: | ---: | ---: | ---: |
| Progressive100_MemberMSE03_BaseShape | 1.01157 | 1.05334 | 1.05067 | 1.01440 | 1.00851 |
| Progressive100_MemberMSE05_BaseShape | 1.02381 | 1.06814 | 1.06828 | 1.02165 | 0.97713 |

## Launch and forecast

The selected continuation launched at 16:59:17 UTC (08:59 Pacific) on 30 November 2026, using `phycoflow_env`, physical GPU1 and the unchanged qualified worker capsule. Tmux session: `Round11_MemberMSE03_Through500`; orchestration PID at launch: `1600593`; trainer PID at the one-time launch verification: `1600880`. The retained run is `Progressive100_MemberMSE03_BaseShape/20261130T043329Z_d121ec0e`, with original epoch-300 checkpoint SHA256 `506052150ee2c4d20305b284ea4570ca87d19248a5b6439c2210850c6b356e63`. The driver fixes its endpoint at 500 and then completes VALIDATION100/J4 scoring with one CPU scoring process and two library threads. Ten-epoch curves remain enabled. The unselected 5% run stays preserved at 300.

Before this continuation, inclusive occupation was 14.241091 GPU-hours: GPU0 7.412545 and GPU1 6.828546, including preparation and failed attempts. The measured 3% epoch rate of 81.1176 seconds forecasts 4.5065 additional training GPU-hours to 500; the conservative 95-second planning rate gives 5.2778 hours. Allow several minutes for the required generation and CPU assessment tail: expected review readiness is approximately 21:35 UTC (13:35 Pacific), conservatively 22:20 UTC (14:20 Pacific). If the later evidence justifies 1000, all 700 additional epochs after 300 forecast 15.7729 training GPU-hours at the measured rate, or 18.4722 at the planning rate. The shared inclusive 48 GPU-hour limit remains binding, with required assessment and terminal TRAIN800/J4 costs reserved separately.

## Completion ownership and time management

Both initial assessments were ready by 11:24 UTC (03:24 Pacific), but the selection was unattended for approximately five and a half hours before the user escalated. A completion notification without an activated decision owner was insufficient. This was a coordination failure, not a training failure.

`Round11_Luna_RunMonitor` remains the read-only `gpt-6-luna` / low monitor under the [mandatory policy](../../../../AGENTS.md#mandatory-run-monitoring-policy). It uses a process-exit event for immediate completion/failure notification, with one scheduled fallback observation at 21:45 UTC and subsequent timing revised only from that observation. On completion or failure it must activate `/root/round11_campaign_harness` using `collaboration.followup_task`, and notify the primary agent. A message to an idle coordinator alone is not the handoff.

The Sol max coordinator owns the next action: promptly analyze the completed epoch-500 assessment, record an evidence-led decision, and execute either a justified unchanged continuation of the same selected recipe through at most 1000 or closure with the required terminal TRAIN800/J4 assessment. It can request the existing Sol mathematical reviewer for the completed-artifact comparison. Neither Luna nor an unattended launcher chooses an extension. The main thread has reviewed and set the scientific rules and the epoch-300 selection. The coordinator must preserve all recovery state and report actionable failures rather than leave a finished job without an owner. No work beyond epoch 1000 is authorized.

## Evidence locations

All paths below are relative to the DATA2-owned logical campaign `cases/turbulent_combustion/runs/coherence_adaptive_repair/round_11/`:

- `assessment/analysis/Review300_Parallel_v1/readout.json`, `review_summary.json`, `review_notes.md` and `verification.json`: complete matched comparison and literal checkpoint/panel checks.
- `operations/Selected_Review300_v1.json` and `operations/selected_continuation.json`: main-owned decision and single-arm binding.
- `operations/Review300_Continuation_v1/main_launch.json` and `Selected_Review300_Through500_v1/launch.json`: launch command, frozen code identity, runtime and preserved starting state.
- `operations/Review300_Continuation_v1/Selected_Review300_Through500_v1/receipt.json`: training, generation and CPU assessment stages.
- `operations/Review300_Continuation_v1/gpu_ledger_terminal300_snapshot.json`: immutable pre-continuation device costs.
- `operations/Review300_Continuation_v1/LUNA_MONITOR.md`: monitor schedule and event handoff.

The final report, terminal transfer comparison and formal-run proposal remain pending the selected endpoint; no final scientific adoption decision is claimed here.
