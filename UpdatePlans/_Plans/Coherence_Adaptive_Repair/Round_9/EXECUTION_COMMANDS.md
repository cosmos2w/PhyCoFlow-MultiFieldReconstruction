# Round 9 execution commands

Run these commands from the repository root after the startup decision, the current execution qualifications and the matched TRAIN64 SOURCE baseline have completed. The learning matrix remains bounded by 500 cumulative epochs for each primary trajectory, 300 epochs for each second-seed trajectory, 2,630 additional epoch exposures and 72 summed GPU-hours. TEST stays locked. The driver records the current execution environment separately and leaves the copied Round 8 configuration, history and environment files intact.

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

Create the unchanged BaseShape control copy once; use `StaticBudget_SpatialShape` for the other historical control. This copies the completed Round 8 state into a new Round 9 run.

```bash
python scripts/posttraining/run_car_round9.py fork-control \
  --campaign "$ROUND9" --arm StaticBudget_BaseShape
```

Launch the BaseShape pair in detached tmux sessions on independently selected runtime devices. Each lease includes training, the declared TRAIN64 field probes, VALIDATION generation and CPU scoring. Use distinct session names and the SpatialShape names for the other pair after a device becomes available. Device files are runtime settings; choose another permitted device by changing the runtime file argument.

```bash
tmux new-session -d -s phycoflow_r9_static_base -e "PATH=$PATH" -c "$PWD" \
  env CAR_REPO_ROOT="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  python "$ROUND9_CODE/scripts/posttraining/lease_car_round9.py" \
  --campaign "$ROUND9" --runtime "$ROUND9/operations/runtime_gpu0.json" \
  --phase learning --label StaticBudget_BaseShape_Main --max-seconds 39000 --epoch-exposures 400 \
  --exposure-receipt "$ROUND9/operations/trajectories/StaticBudget_BaseShape/StaticMain_v1/receipt.json" -- \
  python "$ROUND9_CODE/scripts/posttraining/run_car_round9.py" trajectory \
  --campaign "$ROUND9" --arm StaticBudget_BaseShape --stop-epoch 500 \
  --resume "$ROUND9/runs/formal/StaticBudget_BaseShape/Round8_Epoch100_Continuation" \
  --source-baseline "$ROUND9_BASELINE" --name StaticMain_v1

tmux new-session -d -s phycoflow_r9_progressive_base -e "PATH=$PATH" -c "$PWD" \
  env CAR_REPO_ROOT="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  python "$ROUND9_CODE/scripts/posttraining/lease_car_round9.py" \
  --campaign "$ROUND9" --runtime "$ROUND9/operations/runtime_gpu1.json" \
  --phase learning --label ProgressiveBudget_BaseShape_Main --max-seconds 48500 --epoch-exposures 500 \
  --exposure-receipt "$ROUND9/operations/trajectories/ProgressiveBudget_BaseShape/ProgressiveMain_v1/receipt.json" -- \
  python "$ROUND9_CODE/scripts/posttraining/run_car_round9.py" trajectory \
  --campaign "$ROUND9" --arm ProgressiveBudget_BaseShape --stop-epoch 500 \
  --source-baseline "$ROUND9_BASELINE" --name ProgressiveMain_v1
```

The trajectory runs the fixed TRAIN64 field probe at epochs 25, 50, 75 and 100 and every 50 epochs thereafter. The historical BaseShape age-100 probe reuses the shared baseline only if checkpoint, saved configuration and matched bindings agree exactly; otherwise it runs the probe. It assesses the matched VALIDATION100/J4 endpoints at ages 100, 200, 300, 400 and 500, reuses the historical control's age-100 validation, and runs the terminal tasks from cached predictions. The second-seed pair follows the same cadence through age 300 and runs its task readout there. There is one writer per arm, including across devices.

For ongoing monitoring, follow the [mandatory monitoring policy](../../../../AGENTS.md). The actual monitor is `round9_monitor`, using `gpt-6-luna` with low reasoning and push notifications. For the BaseShape launch, its schedule is one startup check at +3 minutes, then observations at +2h40, +5h15 and +7h50, with expected static/progressive completion checks at +9h45/+12h15. These use measured 83–88 seconds per training epoch plus assessment time. Revise later times from a scheduled observation; do not poll per epoch.

To request a graceful stop, send Ctrl-C to the selected tmux session. The lease forwards the signal and waits for its child to finish saving; the available cleanup grace is inside its granted time. Wait for the delegated monitor to report completion before resuming, and keep the receipt and saved checkpoint.

```bash
tmux send-keys -t phycoflow_r9_static_base C-c
```

Resume from the previous trajectory receipt with a fresh execution name and an exposure reservation covering the remaining epochs. The receipt binds the saved checkpoint and any unfinished probe, bank generation, scoring or terminal task. Active leases reserve their full exposure; after exit, a verified saved-step chain is charged for actual progress, while unknown progress retains the full reservation. Failed or replayed updates remain charged. Check the remaining budget before choosing the new reservation. If two consecutive fixed-panel field checks triggered the emergency review, provide a review JSON with `continue`, `reason` and `test_locked` before resuming.

```bash
ROUND9_REMAINING_EPOCHS=200
tmux new-session -d -s phycoflow_r9_static_base_resume -e "PATH=$PATH" -c "$PWD" \
  env CAR_REPO_ROOT="$PWD" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  python "$ROUND9_CODE/scripts/posttraining/lease_car_round9.py" \
  --campaign "$ROUND9" --runtime "$ROUND9/operations/runtime_gpu0.json" \
  --phase learning --label StaticBudget_BaseShape_Resume --max-seconds 21000 \
  --epoch-exposures "$ROUND9_REMAINING_EPOCHS" \
  --exposure-receipt "$ROUND9/operations/trajectories/StaticBudget_BaseShape/StaticResume_v1/receipt.json" -- \
  python "$ROUND9_CODE/scripts/posttraining/run_car_round9.py" trajectory \
  --campaign "$ROUND9" --arm StaticBudget_BaseShape --stop-epoch 500 \
  --continue-from "$ROUND9/operations/trajectories/StaticBudget_BaseShape/StaticMain_v1/receipt.json" \
  --source-baseline "$ROUND9_BASELINE" --name StaticResume_v1
```

The remaining-epoch number above is an example for a saved age of 300; set it from the actual saved trajectory receipt. To continue after an emergency review, add `--review-decision "$ROUND9/operations/field_review.json"` to the trajectory command.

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

For a BaseShape selection, the following starts its static second-seed arm from SOURCE; replace `StaticBudget` with `ProgressiveBudget` for the paired arm. Use `SpatialShape` if that package was selected. Each arm stops at age 300 and has its own lease, name and runtime device.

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
