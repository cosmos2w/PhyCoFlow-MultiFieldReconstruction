# Round 11 execution decision, 1 December 2026 UTC

**Current runtime restriction:** all subsequent Round 11 GPU work is limited to physical GPU1 until the user explicitly changes this instruction. GPU0 is reserved for the user's other tasks and must never be used, reserved or selected as a fallback. If GPU1 is unavailable, preserve state and report; do not use another GPU. Apply the [runtime policy and guarded launch commands](EXECUTION_COMMANDS.md#gpu1-only-runtime-policy) to training, continuation, evaluation, diagnostics and recovery. Preserve the active GPU1 run, its original runtime file and exact recovery state, the frozen scientific capsule and all prior device costs in the same 48 GPU-hour ledger.

Both initial recipes completed epoch 300, their four required VALIDATION100/J4 assessments and four startup TRAIN800/J2 field assessments. The selected 3% recipe also completed epoch 500 and its full VALIDATION100/J4 assessment; that cached review has ten endpoints, eighteen planned paired contrasts and no pending metrics. The complete TRAIN800/J4 epoch-500 transfer package is now an interim result. VALIDATION is used for selection; TEST remains locked. SOURCE/C8 remains operational.

## Current decision: exact epoch 500 to 1000, with last and preferred assessed checkpoints

Continue the unchanged `Progressive100_MemberMSE03_BaseShape` state from 500 to 1000. The earlier epoch-500 closure receipt is preserved as superseded history. It gave the 300→500 held-out regression too much stopping weight without adequately incorporating the full training trajectory. Over epochs 401–500 versus 301–400, sampled TRAIN State, Scale and PH family scores improve by approximately 1.16%, 0.90% and 0.91%; PH reverses by 0.91% over the last two 50-epoch windows. Optimization still improves on the longer window while fluctuating locally. This supports a bounded late-transfer question, not a promise that held-out accuracy will improve.

The adverse held-out evidence remains visible: epoch-500 CH4/CO/T member-MSE ratios are 1.03811/1.08660/1.07508, compared with 1.01157/1.05334/1.05067 at 300. PH gain versus SOURCE is essentially flat at 11.28% versus 11.30%; complete Scale remains worse than SOURCE. The completed interim TRAIN800/J4 package improves PH/State/Scale versus SOURCE by approximately 25.98%/18.83%/4.00%, while its CO/T/U_1 ratios remain 1.03625/1.05178/1.03990. The fitting/held-out gap is part of the continuation question. Neither age is an all-field 3% retention success.

Evaluate the terminal `last@1000` alongside the preferred checkpoint among the already assessed ages 300, 500 and 1000, using the identical VALIDATION100/J4/T256 panel and cached predictions. Apply the workplan's field-retention and useful-PH priorities, with State, complete Scale A/R/S, location and task costs visible. Epoch 300 is the provisional preferred assessed age because it retains better chemistry fields with essentially the same PH gain as 500. Final selection can retain that earlier age and must name its actual checkpoint. No scalar ConFIG objective or new weighted composite winner is introduced. `best assessed` does not mean the best unobserved epoch: external assessment disables automatic `best.pt` selection, and no predeclared TRAIN-nominated best exists. Resume uses the latest exact recovery state, independently of research-checkpoint nomination.

The original selected run remains `Progressive100_MemberMSE03_BaseShape/20261130T043329Z_d121ec0e`. Its preserved epoch-500 starting checkpoint SHA256 is `7320fd49e188d4a8dfd4f0934005de5367d5a5440aece64c6d9707bdba709975`; model, Adam, PI, RNG, cursor and saved recording definitions are retained. The epoch-500 histories and curves were snapshotted before continuation. The qualified capsule and original saved configuration remain unchanged. Training has a fixed maximum of 1000, with ten-epoch curves and no intervening inference sweep.

The GPU1-only continuation was dispatched at 00:42:17 UTC on 1 December 2026, tmux `Round11_MemberMSE03_Through1000`, coordinator PID `1903600`, in `phycoflow_env`. The coordinator is CPU-masked; its guarded training and generation children select physical GPU1. The initial 00:40:34 launch failed during a parent KeOps import before a GPU lease or training began; its receipt and log are preserved. The replacement changes only the runtime environment.

Inclusive prior occupation is 19.737232 GPU-hours, including historical GPU0 costs of 7.412545 and GPU1 costs of 12.324687. The latest measured 84.903–96.998 seconds per epoch forecasts 11.79–13.47 further training GPU-hours. Training completion is estimated at 12:30–14:11 UTC on 1 December; budget a further 45 minutes for required generation and CPU scoring. Learning, VALIDATION generation and terminal TRAIN generation reservations total 16.277778 GPU-hours, leaving 11.984990 hours below the inclusive 48-hour ceiling after prior costs. CPU scoring remains one process with two library threads; CPU-only work is recorded separately.

`Round11_Luna_RunMonitor` uses a process-exit event for immediate completion/failure notification and one fallback observation at 14:20 UTC on 1 December. It activates `/root/round11_campaign_harness` with `collaboration.followup_task` and notifies main. The Sol max coordinator owns the required terminal1000 TRAIN800/J4 package, complete cached last/best comparison, final accounting and report inputs; it may not launch learning beyond 1000. The current handoffs supersede historical schedules below. GPU1 unavailability means preserve state and report immediately, with no alternate GPU.

Current evidence is under campaign-relative `operations/Review500_Reconsideration_v1/`, including the revised review, last/best policy, prior ledger snapshot, failed launch and replacement `cpu_coordinator_launch.json`; `operations/Selected_Review500_v1.json` binds the exact continuation. The active pipeline is `operations/RuntimePolicy_GPU1_20261130_v1/Selected_Review500_Through1000_v1/`. Immutable curve evidence is under `assessment/analysis/Training500_LastBest_Review_v1/`. The prior closure and its successful CPU-only transfer recovery remain under `operations/Review500_Closure_v1/`. Required work after the 1000 assessment is described in `operations/Review1000_Handoff_v1/`.

## Historical epoch-300 selection

Continue `Progressive100_MemberMSE03_BaseShape` unchanged from its literal epoch-300 state to epoch 500. Its CO/T member-MSE ratios are 1.05334/1.05067, versus 1.06814/1.06828 for the 5% recipe. The 3% recipe recovered 3.23/3.53 percentage points in those fields from 100 to 300; both recovery contrasts and both corresponding comparisons against 5% exclude zero in the existing ten-block intervals. It retains an 11.30% PH fair-score improvement over SOURCE, versus 12.07% for 5%. This measured chemistry-field benefit earns the additional tradeoff under the workplan's 5% tie preference.

The cost is worse pressure, State, complete Scale, location and event scores than 5%. The 3% pressure ratio remains 1.00851. Neither recipe achieves its own all-field point limit. This is a bounded recovery experiment, not a retention success or SOURCE promotion: can continued 3% feedback bring CO/T toward 1.03 while retaining useful PH benefit? Apply the existing evidence-led epoch-500 continuation rules, including the adverse coherence and task costs; do not introduce an incidental all-field-pass gate.

| Member-MSE ratio versus SOURCE at epoch 300 | CH4 | CO | T | U_1 | p |
| --- | ---: | ---: | ---: | ---: | ---: |
| Progressive100_MemberMSE03_BaseShape | 1.01157 | 1.05334 | 1.05067 | 1.01440 | 1.00851 |
| Progressive100_MemberMSE05_BaseShape | 1.02381 | 1.06814 | 1.06828 | 1.02165 | 0.97713 |

## Historical epoch-300 launch and forecast

The selected continuation launched at 16:59:17 UTC (08:59 Pacific) on 30 November 2026, using `phycoflow_env`, physical GPU1 and the unchanged qualified worker capsule. Tmux session: `Round11_MemberMSE03_Through500`; orchestration PID at launch: `1600593`; trainer PID at the one-time launch verification: `1600880`. The retained run is `Progressive100_MemberMSE03_BaseShape/20261130T043329Z_d121ec0e`, with original epoch-300 checkpoint SHA256 `506052150ee2c4d20305b284ea4570ca87d19248a5b6439c2210850c6b356e63`. The driver fixes its endpoint at 500 and then completes VALIDATION100/J4 scoring with one CPU scoring process and two library threads. Ten-epoch curves remain enabled. The unselected 5% run stays preserved at 300.

Before this continuation, inclusive occupation was 14.241091 GPU-hours: GPU0 7.412545 and GPU1 6.828546, including preparation and failed attempts. The measured 3% epoch rate of 81.1176 seconds forecasts 4.5065 additional training GPU-hours to 500; the conservative 95-second planning rate gives 5.2778 hours. Allow several minutes for the required generation and CPU assessment tail: expected review readiness is approximately 21:35 UTC (13:35 Pacific), conservatively 22:20 UTC (14:20 Pacific). If the later evidence justifies 1000, all 700 additional epochs after 300 forecast 15.7729 training GPU-hours at the measured rate, or 18.4722 at the planning rate. The shared inclusive 48 GPU-hour limit remains binding, with required assessment and terminal TRAIN800/J4 costs reserved separately.

## Historical completion ownership and time management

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
