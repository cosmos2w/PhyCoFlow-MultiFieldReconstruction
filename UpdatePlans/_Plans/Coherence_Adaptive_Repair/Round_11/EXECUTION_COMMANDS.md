# Round 11 execution commands and ownership

These instructions execute the reviewed `WORKPLAN.md` under the user's current authorization. Run from the repository root in `phycoflow_env`. The [execution decision](EXECUTION_STATUS.md) records the completed initial comparison and active selected 3% continuation. The 30 November GPU1-only restriction supersedes the original GPU0 preference and the earlier parallel-device permission. Completed launch receipts remain historical evidence; do not replay initial training or freeze a replacement scientific capsule.

## GPU1-only runtime policy

**All subsequent Round 11 GPU activities must use physical GPU1 until the user explicitly instructs otherwise. GPU0 is reserved for the user's other tasks: never use it, reserve it or fall back to it. No other GPU is permitted.** This covers training, continuation, evaluation, diagnostics and recovery. If GPU1 is unavailable, preserve state and report immediately; do not retry reservations indefinitely or select another device.

The runtime authorization lives in `operations/RuntimePolicy_GPU1_20261130_v1/policy.json`, selected by `operations/runtime_policy_active.json`. Use the generic runtime guard below for every new GPU stage. It rejects unauthorized device selection before any device probe or lease reservation, then delegates to the unchanged qualified lease worker. The future epoch-1000 orchestration uses a separately preserved policy-aware copy identified in `operations/Review500_Handoff_v1/COMMANDS.md`. Earlier prepared unguarded continuation commands are superseded.

The active epoch-300→500 pipeline already selects physical GPU1 through its hash-bound `operations/runtime_gpu1.json`. Preserve that file, its launcher, frozen workers, saved scientific config, checkpoints and journals byte-for-byte except for normal trainer writes. Its later assessment/recovery stages use that same GPU1 runtime; no interruption or migration is necessary. Preserve historical `runtime_gpu0.json` and GPU0 receipts for provenance, but never pass that runtime to a subsequent job. Device selection is operational configuration, not a frozen scientific or UUID restriction.

```bash
conda activate phycoflow_env
round11_campaign=cases/turbulent_combustion/runs/coherence_adaptive_repair/round_11
round11_capsule="$round11_campaign/sources/code/Qualified_InitialComparison_v1"
round11_runtime="$round11_campaign/operations/runtime_gpu1.json"
round11_guard="$round11_campaign/operations/RuntimePolicy_GPU1_20261130_v1/lease_car_round11_runtime.py"

CAR_REPO_ROOT="$PWD" python "$round11_guard" \
  --campaign "$round11_campaign" --runtime "$round11_runtime" \
  --code-receipt "$round11_capsule/execution_receipt.json" \
  --phase assessment --label RuntimePolicy_Authorization_Check --max-seconds 1800 \
  --validate-only
```

The validation command is CPU-only and creates no GPU reservation. In GPU workers, `--device cuda:0` denotes the first visible logical device after physical GPU1 is selected; do not replace it with physical-index `cuda:1` inside the isolated process.

## Preserved scientific and cost identities

The campaign resolves through the existing case alias to DATA2. SOURCE checkpoint SHA256 remains `2d1da713538f6e9613560f3a7eb4a9df2a95d1ad1f56dd11a1a8a4f9ef65050c`. The qualified frozen capsule receipt SHA256 remains `c2a27762ca12862806d0f01f91cb317643a405aad37650e7298cdac30bd6e6a9`. Workers import from that capsule and use `CAR_REPO_ROOT` for original case/data ownership. Runtime restrictions do not authorize numerical requalification, altered protocols or rewritten history.

The recipes retain fresh parameter-space ConFIG, member-MSE PI constraints, `joint_selected_family_field`, seed47/reference47, B64/J2, S4096/C512, four Euler stages, twelve actions per epoch, release100, LR warmup50 and native loss disabled. Ten-epoch curves, complete histories, explicit ordered recording definitions and exact-state resume remain mandatory. Extensions use the execution horizon override without rewriting saved scientific config or logs. SOURCE/C8 remains protected and TEST locked.

The shared inclusive limit remains **48 occupied GPU-hours**, including prior GPU0 and GPU1 work, failed attempts and all future GPU1 leases. Do not reset the ledger or subtract historical GPU0 costs. At the completed epoch-300 comparison it contained 14.241091 GPU-hours: GPU0 7.412545 and GPU1 6.828546. Those are historical values, not a current or final snapshot. Reforecast from completed records before each authorized extension. Keep device-specific occupation, GPU-enclosed CPU work and standalone CPU scoring costs distinct.

## Completed initial comparison and active continuation

Both `Progressive100_MemberMSE05_BaseShape` and `Progressive100_MemberMSE03_BaseShape` completed epoch 300. The original serial coordinator was fenced before the separate parallel launch; its deliberate subsequent fork refusal is a historical orchestration handoff, not a training failure. Preserve all three sequence receipts and never restart the serial or completed initial coordinators.

| Required stage | Panel and status |
| --- | --- |
| Both recipes at 50 and 100 | Four completed TRAIN800/J2 startup field banks |
| Both recipes at 100 and 300 | Four completed VALIDATION100/J4/T256 native+selected packages and tasks |
| Selected recipe at 500 | Active unchanged 3% continuation on physical GPU1, followed by the same VALIDATION assessment |
| Selected recipe at 1000 | Conditional on the evidence-led epoch-500 decision; maximum authorized age |
| Selected actual terminal age | One complete TRAIN800/J4/T256 fitting-versus-held-out transfer package |

The selected run is `Progressive100_MemberMSE03_BaseShape/20261130T043329Z_d121ec0e`. Decision `operations/Selected_Review300_v1.json` binds the literal 300 state to the bounded 500 review. The active pipeline is `operations/Review300_Continuation_v1/Selected_Review300_Through500_v1`, tmux `Round11_MemberMSE03_Through500`. Do not start another writer or alter its live configuration. Its fixed driver stops learning at 500 and completes the declared VALIDATION100 assessment with one CPU scorer and two library threads.

## Epoch-500 decision and conditional continuation

Use the operation-owned `operations/Review500_Handoff_v1/HANDOFF.md` and `COMMANDS.md` for literal completed-500 inputs, cached analysis, conditional decision and guarded future driver. Analyze saved predictions once; reuse outputs for native field member/mean MSE and RMSE, spread, State/Scale/PH A/R/S, location and tasks. Keep the approximately 10% matched panels, original members/observations and uncertainty definitions. No output sweep, extra inference or TEST evaluation is authorized.

The Sol max coordinator must act when Luna activates it: record an evidence-led unchanged 3% continuation to at most 1000 when a useful recovery or late held-out question remains within budget, otherwise close at 500 and complete terminal transfer. Neither an unmet field cap nor a single adverse score is an incidental early-abort gate. Conversely, an extension is never automatic. Only one arm can continue; use `decide_car_round11.py` from the qualified capsule to bind the actual 500 result, completed evidence and measured reason. A later execution must use the guarded orchestration specified in the current handoff. No work beyond 1000 is authorized.

For a real interruption, preserve failed attempts and use the exact last complete checkpoint, Adam/PI/RNG/cursor state and saved recording definitions. Bind any required recovery decision to that literal state. Reuse valid generation/scoring stages, but do not relabel partial training as a completed endpoint. Every new recovery GPU stage uses the same GPU1-only guard; unavailable GPU1 means preserve and report.

## Terminal transfer

Set the terminal variables below from the actual completed 500 closure or 1000 result, never by copying or relabeling an earlier result. Prepare and CPU-score with the qualified capsule; GPU generation uses the guard. Do not wrap the whole pipeline in an outer GPU lease. One terminal TRAIN800/J4 package is required, distinct from startup TRAIN800/J2.

```bash
CAR_REPO_ROOT="$PWD" python "$round11_capsule/scripts/posttraining/car_round11_transfer.py" prepare \
  --campaign "$round11_campaign" --training-result "$round11_terminal_training" \
  --attempt "$round11_terminal_transfer_attempt"

CAR_REPO_ROOT="$PWD" python "$round11_guard" \
  --campaign "$round11_campaign" --runtime "$round11_runtime" \
  --code-receipt "$round11_capsule/execution_receipt.json" \
  --phase assessment --label Selected03_Terminal_TRAIN800_v1 --max-seconds 1800 -- \
  python "$round11_capsule/scripts/posttraining/car_round11_transfer.py" generate \
  --attempt "$round11_terminal_transfer_attempt" --device cuda:0

CAR_REPO_ROOT="$PWD" CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
python "$round11_capsule/scripts/posttraining/car_round11_transfer.py" score \
  --attempt "$round11_terminal_transfer_attempt" --threads 2
```

The same guard interface applies to any authorized training, assessment, diagnostic or recovery command, with its correct phase, bounded duration and qualified worker. Maintain one sequential CPU scorer for the remaining single-arm campaign, with two library threads. Record the final CPU queue tail separately from interim VALIDATION-only tails. Final publication and the single formal-run proposal remain subject to the workplan's complete matched-panel and artifact checks.

## Monitoring and action ownership

Follow the [mandatory run-monitoring policy](../../../../AGENTS.md#mandatory-run-monitoring-policy). `Round11_Luna_RunMonitor` uses `gpt-6-luna`, reasoning `low`, and read-only process-exit notification for the active GPU1 pipeline. Its original fallback observation is scheduled for 21:45 UTC / 13:45 Pacific on 30 November 2026, unless an earlier process exit triggers completion or failure handling. Keep automatic ten-epoch curves independent of conversational checks. The primary does not poll.

On a terminal event Luna must use `collaboration.followup_task` to activate `/root/round11_campaign_harness` and notify the primary, carrying the GPU1-only restriction and literal artifact identities. The Sol coordinator owns prompt completed-artifact analysis and the authorized next action. The monitoring amendment is recorded in `operations/Review300_Continuation_v1/LUNA_MONITOR.md`; future schedule changes use actual clock readings. GPU1 unavailability is reported with recovery state preserved; monitoring never authorizes another device, a restart, an extra scientific extension or epoch 1001.
