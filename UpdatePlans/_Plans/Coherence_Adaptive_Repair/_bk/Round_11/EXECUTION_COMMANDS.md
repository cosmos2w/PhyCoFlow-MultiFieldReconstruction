# Round 11 execution commands and ownership

**Completed campaign, 1 December 2026:** both initial recipes reached 300, the selected 3% recipe reached the hard maximum of 1000, and all required VALIDATION and terminal TRAIN800/J4 scoring is complete. Closed occupation is 31.371296/48 GPU-hours. No learning, generation or scoring job remains queued. Commands below preserve the executed procedure and recovery contract; do not replay them as new work. The [execution decision](EXECUTION_STATUS.md) records the final last/preferred distinction and disposition.

The procedure uses the reviewed `WORKPLAN.md`, repository-root working directory and `phycoflow_env`. The 30 November GPU1-only restriction supersedes the original GPU0 preference and the earlier parallel-device permission. Completed launch receipts remain historical evidence; do not freeze a replacement scientific capsule.

## GPU1-only runtime policy

**All subsequent Round 11 GPU activities must use physical GPU1 until the user explicitly instructs otherwise. GPU0 is reserved for the user's other tasks: never use it, reserve it or fall back to it. No other GPU is permitted.** This covers training, continuation, evaluation, diagnostics and recovery. If GPU1 is unavailable, preserve state and report immediately; do not retry reservations indefinitely or select another device.

The runtime authorization lives in `operations/RuntimePolicy_GPU1_20261130_v1/policy.json`, selected by `operations/runtime_policy_active.json`. Any separately authorized future GPU stage must use the generic runtime guard below. It rejects unauthorized device selection before any device probe or lease reservation, then delegates to the unchanged qualified lease worker. The completed epoch-1000 orchestration used the separately preserved policy-aware copy identified in `operations/Review500_Handoff_v1/COMMANDS.md`. Earlier prepared unguarded continuation commands remain superseded.

The completed epoch-300→500 pipeline selected physical GPU1 through its hash-bound `operations/runtime_gpu1.json`. Preserve that file, its launcher, frozen workers, saved scientific config, checkpoints and journals byte-for-byte except for normal trainer writes. The revised exact 500→1000 continuation uses the same retained run and policy-aware operational entry; main owns its decision and launch. Preserve historical `runtime_gpu0.json` and GPU0 receipts for provenance, but never pass that runtime to a subsequent job. Device selection is operational configuration, not a frozen scientific or UUID restriction.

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

## Completed initial comparison and selected continuation

Both `Progressive100_MemberMSE05_BaseShape` and `Progressive100_MemberMSE03_BaseShape` completed epoch 300. The original serial coordinator was fenced before the separate parallel launch; its deliberate subsequent fork refusal is a historical orchestration handoff, not a training failure. Preserve all three sequence receipts and never restart the serial or completed initial coordinators.

| Required stage | Panel and status |
| --- | --- |
| Both recipes at 50 and 100 | Four completed TRAIN800/J2 startup field banks |
| Both recipes at 100 and 300 | Four completed VALIDATION100/J4/T256 native+selected packages and tasks |
| Selected recipe at 500 | Completed VALIDATION100/J4 and interim TRAIN800/J4 package; initial closure is superseded by the coordinated review |
| Selected recipe at 1000 | Completed unchanged 3% continuation and VALIDATION100/J4 assessment; hard maximum reached |
| Selected actual terminal 1000 | Completed TRAIN800/J4/T256 fitting-versus-held-out transfer package; 500 remains interim evidence |

The selected run is `Progressive100_MemberMSE03_BaseShape/20261130T043329Z_d121ec0e`. Decision `operations/Selected_Review300_v1.json` and completed pipeline `operations/Review300_Continuation_v1/Selected_Review300_Through500_v1` bind the 300→500 history. Main records the revised 500→1000 decision and launch in `EXECUTION_STATUS.md`; do not replay the old 500 pipeline or start another writer. The guarded 1000 driver preserves the exact 500 checkpoint/configuration and stops learning at 1000 before its declared VALIDATION100 assessment, using one CPU scorer and two library threads.

## Historical revised epoch-500 decision and exact continuation

Use the operation-owned `operations/Review500_Handoff_v1/HANDOFF.md` and `COMMANDS.md` for literal completed-500 inputs, cached analysis, conditional decision and guarded future driver. Analyze saved predictions once; reuse outputs for native field member/mean MSE and RMSE, spread, State/Scale/PH A/R/S, location and tasks. Keep the approximately 10% matched panels, original members/observations and uncertainty definitions. No output sweep, extra inference or TEST evaluation is authorized.

Main reopened the initial 500 closure after the user's coordinated full-curve and last/best request and selected the unchanged 500→1000 continuation. The useful question is whether continued State/Scale/Shape learning, despite noisy held-out checkpoint variation, improves the final last-versus-best-assessed tradeoff. The original closure receipt and failed companion attempt remain historical evidence; neither is the current final scientific disposition. Main owns the revised decision and launch, bound to the literal 500 state through `decide_car_round11.py` and the guarded orchestration. No second arm, altered objective, extra inference sweep or learning beyond 1000 is authorized.

For a real interruption, preserve failed attempts and use the exact last complete checkpoint, Adam/PI/RNG/cursor state and saved recording definitions. Bind any required recovery decision to that literal state. Reuse valid generation/scoring stages, but do not relabel partial training as a completed endpoint. Every new recovery GPU stage uses the same GPU1-only guard; unavailable GPU1 means preserve and report.

## Epoch 1000 hard stop and last versus best-assessed evidence

At 1000, stop all learning and use `operations/Review1000_Handoff_v1/HANDOFF.md` and `COMMANDS.md` for event-triggered completion. `last` means the literal completed 1000 checkpoint. `best_assessed` is selected only among the already assessed 3% checkpoints at 300, 500 and 1000 using the matched VALIDATION100/J4 native field, PH/Scale/State A/R/S, location and task tradeoffs. Preserve each actual age/hash, paired contrasts and original ten-block sensitivity; label differing learning ages explicitly. VALIDATION is selection data, not independent confirmation. A noisy terminal value alone does not replace the complete learning trajectory.

The training protocol disables a model-evaluation best pointer, so no `best.pt` or scalar ConFIG objective exists. Do not invent an unassessed best state from a sampled training-loss minimum, create new checkpoint/inference sweeps, or relabel an earlier nominee as 1000. The report must show both the last checkpoint at 1000 and the evidence-selected best assessed checkpoint, including any tie or unresolved tradeoff. Nomination never starts another job. SOURCE/C8 and TEST lock remain protected.

## Completed terminal 1000 transfer procedure

The executed terminal variables came from the actual completed 1000 result, never by copying or relabeling the interim 500 package. Preparation and CPU scoring used the qualified capsule; GPU generation used the guard without an outer GPU lease. The completed terminal package is distinct from startup TRAIN800/J2 and the retained interim 500 assessment. The preferred assessed age 300 keeps its own VALIDATION evidence; do not assign terminal 1000 TRAIN metrics to it. Reuse the saved banks and `assessment/analysis/Terminal1000_Closeout_v1/` results rather than replaying the historical commands below.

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

The same guard interface applies to any authorized training, assessment, diagnostic or recovery command, with its correct phase, bounded duration and qualified worker. Maintain one sequential CPU scorer for the remaining single-arm campaign, with two library threads. The repaired R11 CPU adapter reuses the exact inherited SOURCE cache across only its already qualified Shape hash transition and preserves every other binding field. Record the final 1000 CPU queue tail separately from interim 500/VALIDATION tails and the 500 interruption; charge prior failed work and CPU recovery once with explicit timer covers. Final publication and the single formal-run proposal remain subject to the workplan's complete matched-panel and artifact checks. A proposal does not authorize epoch 1001.

## Completed monitoring and action ownership

Follow the [mandatory run-monitoring policy](../../../../../AGENTS.md#mandatory-run-monitoring-policy). `Round11_Luna_RunMonitor` uses `gpt-6-luna`, reasoning `low`, and read-only process-exit notification for the GPU1 pipeline. Main's current launch receipt owns the actual 1000 identity and forecast; retired 500 fallback times are historical. At 1000 completion, the monitor activates the downstream coordinator, who completes the one terminal package and gives Luna its new process-exit identity and measured forecast. Keep automatic ten-epoch curves independent of conversational checks. The primary does not poll.

On a terminal event Luna must use `collaboration.followup_task` to activate `/root/round11_campaign_harness` and notify the primary, carrying the GPU1-only restriction and literal artifact identities. The Sol coordinator owns prompt completed-artifact analysis and the authorized next action. The completed learning monitoring handshake is recorded in `operations/Review500_Reconsideration_v1/LUNA_MONITOR.md` and corrected launch `operations/Review500_Reconsideration_v1/cpu_coordinator_launch.json`; terminal completion is bound by `operations/Review1000_Completion_v1/Terminal1000_v1/receipt.json`. Luna delivered both completion events and activated final action. GPU1 unavailability preserves recovery state and is reported; monitoring never authorizes another device, a restart, an extra scientific extension or epoch 1001.
