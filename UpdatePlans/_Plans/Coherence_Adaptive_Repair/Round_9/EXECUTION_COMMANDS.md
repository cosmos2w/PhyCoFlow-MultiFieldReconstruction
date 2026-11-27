# Round 9 execution commands

Use this reference from the repository root with `phycoflow_env`. The BaseShape and SpatialShape main trajectories have already been launched; the historical launch commands below record what was used and must not be rerun. Future examples apply only to an authorized, ready arm or a stopped trajectory. The learning matrix remains bounded by 500 cumulative epochs for each primary trajectory, 300 epochs for each second-seed trajectory, 2,630 additional epoch exposures and 72 summed GPU-hours. Never launch or queue a full 5000-epoch job. TEST stays locked. The driver records the current execution environment separately and leaves the copied Round 8 configuration, history and environment files intact.

```bash
conda activate phycoflow_env
ROUND9=cases/turbulent_combustion/runs/coherence_adaptive_repair/round_9
ROUND9_BASELINE="$ROUND9/assessment/TRAIN64_NativeFields_SOURCE_BaseShape100_v2/result.json"
ROUND9_CODE="$ROUND9/operations/code/740cdcf3f016e8b5bb68f45e86e7697a7b35b82277fbe81cdc0ae84400f5e34b"
export CAR_REPO_ROOT="$PWD"
export KEOPS_CACHE_FOLDER="$PWD/$ROUND9/cache/keops/user_cpu"
mkdir -p "$KEOPS_CACHE_FOLDER"
```

`ROUND9_CODE` identifies the immutable code snapshot used by the actual main trajectories; `operations/execution_code.json` records its provenance. The explicit environment below selects the repository for relative data paths and preserves the tested CUBLAS and thread settings. Device selection remains in the runtime JSON.

The BaseShape and SpatialShape static-control copies and immutable age-100 rolling snapshots were already prepared; do not repeat `fork-control` for them. `operations/Control_Rolling_Snapshot_Preparation_v1.json` records their step-1,200 identities.

The following is the recorded `StaticBudget_BaseShape` v2 retry command, translated to repository-relative paths and the activated `phycoflow_env`; it was launched in the `phycoflow_r9_static_base` tmux session. It continues the preserved failed v1 receipt after the rolling snapshot was prepared. This is historical evidence, not a command to run again. The exact launch request is `operations/StaticBudget_BaseShape_StaticMain_v2_launch_request.json`.

```bash
env CAR_REPO_ROOT="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  python "$ROUND9_CODE/scripts/posttraining/lease_car_round9.py" \
  --campaign "$ROUND9" --runtime "$ROUND9/operations/runtime_gpu0.json" \
  --phase learning --label StaticBudget_BaseShape_Main_Retry_v2 --max-seconds 39000 --epoch-exposures 400 \
  --exposure-receipt "$ROUND9/operations/trajectories/StaticBudget_BaseShape/StaticMain_v2/receipt.json" -- \
  python "$ROUND9_CODE/scripts/posttraining/run_car_round9.py" trajectory \
  --campaign "$ROUND9" --arm StaticBudget_BaseShape --stop-epoch 500 \
  --source-baseline "$ROUND9_BASELINE" --name StaticMain_v2 \
  --continue-from "$ROUND9/operations/trajectories/StaticBudget_BaseShape/StaticMain_v1/receipt.json"
```

The `StaticBudget_BaseShape` lease closed successfully at 15:56:45 UTC on November 27 at age 500, with 400 actual additional epochs. Luna's completion and device-release notification followed at approximately 15:59 UTC. The closed receipt is `operations/completions/215427131c55403797b56f83101f29f7.json`.

The following `ProgressiveBudget_SpatialShape` command was launched on November 27 at 16:00:31.5 UTC in tmux session `phycoflow_r9_progressive_spatial`, using the GPU0 runtime selection from SOURCE through age 500 with a 48,500-second, 500-exposure lease. This is historical evidence and must not be rerun. The recorded request is `operations/ProgressiveBudget_SpatialShape_ProgressiveSpatialMain_v1_launch_request.json`. The lease includes training, the declared TRAIN64 field probes, VALIDATION generation and CPU scoring. Device selection remains a runtime setting.

```bash
tmux new-session -d -s phycoflow_r9_progressive_spatial -e "PATH=$PATH" -c "$PWD" \
  env CAR_REPO_ROOT="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  python "$ROUND9_CODE/scripts/posttraining/lease_car_round9.py" \
  --campaign "$ROUND9" --runtime "$ROUND9/operations/runtime_gpu0.json" \
  --phase learning --label ProgressiveBudget_SpatialShape_Main --max-seconds 48500 --epoch-exposures 500 \
  --exposure-receipt "$ROUND9/operations/trajectories/ProgressiveBudget_SpatialShape/ProgressiveSpatialMain_v1/receipt.json" -- \
  python "$ROUND9_CODE/scripts/posttraining/run_car_round9.py" trajectory \
  --campaign "$ROUND9" --arm ProgressiveBudget_SpatialShape --stop-epoch 500 \
  --source-baseline "$ROUND9_BASELINE" --name ProgressiveSpatialMain_v1
```

The `ProgressiveBudget_BaseShape` lease closed successfully at 18:10:11 UTC on November 27 at age 500, with 500 actual additional epochs. Luna's completion and device-release notification followed at approximately 18:15 UTC. The closed receipt is `operations/completions/2920f4a3b7c04a8e9785a7ddd5ecd416.json`.

The following `StaticBudget_SpatialShape` command was launched on November 27 at 18:17:03.16 UTC in tmux session `phycoflow_r9_static_spatial`, using the GPU1 runtime selection and the copied Round 8 age-100 state through age 500 with a 39,000-second, 400-exposure lease. This is historical evidence and must not be rerun. The recorded request is `operations/StaticBudget_SpatialShape_StaticSpatialMain_v1_launch_request.json`.

```bash
tmux new-session -d -s phycoflow_r9_static_spatial -e "PATH=$PATH" -c "$PWD" \
  env CAR_REPO_ROOT="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  python "$ROUND9_CODE/scripts/posttraining/lease_car_round9.py" \
  --campaign "$ROUND9" --runtime "$ROUND9/operations/runtime_gpu1.json" \
  --phase learning --label StaticBudget_SpatialShape_Main --max-seconds 39000 --epoch-exposures 400 \
  --exposure-receipt "$ROUND9/operations/trajectories/StaticBudget_SpatialShape/StaticSpatialMain_v1/receipt.json" -- \
  python "$ROUND9_CODE/scripts/posttraining/run_car_round9.py" trajectory \
  --campaign "$ROUND9" --arm StaticBudget_SpatialShape --stop-epoch 500 \
  --source-baseline "$ROUND9_BASELINE" --name StaticSpatialMain_v1 \
  --resume "$ROUND9/runs/formal/StaticBudget_SpatialShape/Round8_Epoch100_Continuation"
```

At this saved launch preflight, the forecast including already committed work and all remaining maximum grants was 63.3624 GPU-hours and 2,418 additional epoch exposures. This is a budget forecast, not a measurement of final GPU occupation.

The trajectory runs the fixed TRAIN64 field probe at epochs 25, 50, 75 and 100 and every 50 epochs thereafter. The historical BaseShape age-100 probe reuses the shared baseline only if checkpoint, saved configuration and matched bindings agree exactly; otherwise it runs the probe. It assesses the matched VALIDATION100/J4 endpoints at ages 100, 200, 300, 400 and 500, reuses the historical control's age-100 validation, and runs the terminal tasks from cached predictions. The second-seed pair follows the same cadence through age 300 and runs its task readout there. There is one writer per arm, including across devices.

For ongoing monitoring, follow the [mandatory monitoring policy](../../../../AGENTS.md). `operations/Execution_Handoff_SpatialPhase_v1.json` and `operations/Execution_Handoff_SpatialPhase_v2.json` record the `round9_monitor` schedule using `gpt-6-luna` with low reasoning and push notifications. The November 27 Progressive SpatialShape schedule places its startup check at 16:03:32 UTC, age 100 around 18:40 UTC, age 200 around 21:15 UTC and age 300 around 23:50 UTC; its age-500 completion estimate is around 04:15 UTC on November 28. The Static SpatialShape schedule places its startup check at 18:20:04 UTC, age 200 around 20:57 UTC and age 300 around 23:32 UTC on November 27; age 400 is around 02:07 UTC and age 500 around 04:02 UTC on November 28. These are saved schedule times and estimates, not live status. Revise later times from a scheduled observation; do not poll per epoch.

To request a graceful stop, send Ctrl-C to the selected tmux session. The lease forwards the signal and waits for its child to finish saving; the available cleanup grace is inside its granted time. Wait for the delegated monitor to report completion before resuming, and keep the receipt and saved checkpoint.

```bash
tmux send-keys -t phycoflow_r9_progressive_spatial C-c
```

For a stopped trajectory, resume from its receipt with a fresh execution name and an exposure reservation covering the remaining epochs. The example below is syntax-checked only. The receipt binds the saved checkpoint and any unfinished probe, bank generation, scoring or terminal task. Active leases reserve their full exposure; after exit, a verified saved-step chain is charged for actual progress, while unknown progress retains the full reservation. Failed or replayed updates remain charged. Check the remaining budget before choosing the new reservation. If two consecutive fixed-panel field checks triggered the emergency review, provide a review JSON with `continue`, `reason` and `test_locked` before resuming.

```bash
ROUND9_REMAINING_EPOCHS=200
tmux new-session -d -s phycoflow_r9_progressive_spatial_resume -e "PATH=$PATH" -c "$PWD" \
  env CAR_REPO_ROOT="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  python "$ROUND9_CODE/scripts/posttraining/lease_car_round9.py" \
  --campaign "$ROUND9" --runtime "$ROUND9/operations/runtime_gpu0.json" \
  --phase learning --label ProgressiveBudget_SpatialShape_Resume --max-seconds 21000 \
  --epoch-exposures "$ROUND9_REMAINING_EPOCHS" \
  --exposure-receipt "$ROUND9/operations/trajectories/ProgressiveBudget_SpatialShape/ProgressiveSpatialResume_v1/receipt.json" -- \
  python "$ROUND9_CODE/scripts/posttraining/run_car_round9.py" trajectory \
  --campaign "$ROUND9" --arm ProgressiveBudget_SpatialShape --stop-epoch 500 \
  --continue-from "$ROUND9/operations/trajectories/ProgressiveBudget_SpatialShape/ProgressiveSpatialMain_v1/receipt.json" \
  --source-baseline "$ROUND9_BASELINE" --name ProgressiveSpatialResume_v1
```

The remaining-epoch number above is a hypothetical example if Progressive SpatialShape stops at age 300; set it from the actual saved trajectory receipt after stopping. To continue after an emergency review, add `--review-decision "$ROUND9/operations/field_review.json"` to the trajectory command.

Cached evaluation can be checked again without model inference. For example, after the Progressive BaseShape age-100 bank exists:

```bash
python "$ROUND9_CODE/scripts/posttraining/assess_car_round9.py" score \
  --attempt "$ROUND9/assessment/ProgressiveBudget_BaseShape_Epoch100_ProgressiveMain_v1" --threads 2
```

After the matched age-300 review, save the predeclared Shape selection and reason in `operations/second_seed_review.json` with `matched_age: 300`, `selected_shape`, `reason` and `test_locked: true`, then prepare the separate second-seed matrix. This does not modify the primary matrix.

```bash
python "$ROUND9_CODE/scripts/posttraining/run_car_round9.py" prepare-second-seed \
  --campaign "$ROUND9" --review "$ROUND9/operations/second_seed_review.json" --seed 1729
```

For a BaseShape selection, the following syntax-checked example starts its static second-seed arm from SOURCE; replace `StaticBudget` with `ProgressiveBudget` for the paired arm. Use `SpatialShape` if that package was selected. Each arm stops at age 300 and has its own lease, name and runtime device.

```bash
tmux new-session -d -s phycoflow_r9_second_static_base -e "PATH=$PATH" -c "$PWD" \
  env CAR_REPO_ROOT="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  python "$ROUND9_CODE/scripts/posttraining/lease_car_round9.py" \
  --campaign "$ROUND9" --runtime "$ROUND9/operations/runtime_gpu0.json" \
  --phase learning --label SecondSeed_StaticBudget_BaseShape --max-seconds 29500 --epoch-exposures 300 \
  --exposure-receipt "$ROUND9/operations/trajectories/SecondSeed_StaticBudget_BaseShape/SecondSeedStatic_v1/receipt.json" -- \
  python "$ROUND9_CODE/scripts/posttraining/run_car_round9.py" trajectory \
  --campaign "$ROUND9" --arm SecondSeed_StaticBudget_BaseShape --stop-epoch 300 \
  --source-baseline "$ROUND9_BASELINE" --name SecondSeedStatic_v1
```

The monitor, budget and recovery rules above also apply to both second-seed arms.
