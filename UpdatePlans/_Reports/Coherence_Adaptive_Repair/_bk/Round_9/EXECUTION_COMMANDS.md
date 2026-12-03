# Selected Round 9 recipe: execution commands

Run from the repository root in `phycoflow_env`. StaticBudget BaseShape at 300 epochs is the selected bounded PH-focused research recipe; it preserves the declared field point limits but has State, Scale, position and event-task tradeoffs. ProgressiveBudget BaseShape is an optional early-drift protection recipe. These configurations do not establish a general replacement for SOURCE. VALIDATION is a reused development panel and TEST remains locked.

The final report bundle publishes the selected 300-epoch config and optional progressive config as `UpdatePlans/_Reports/Coherence_Adaptive_Repair/Round_9/configs/StaticBudget_BaseShape_Epoch300.yaml` and `UpdatePlans/_Reports/Coherence_Adaptive_Repair/Round_9/configs/ProgressiveBudget_BaseShape_Epoch300_Optional.yaml`. The separate `StaticBudget_BaseShape_Epoch5000_UNEXECUTED.yaml` was prepared and checked on CPU only; no 5,000-epoch efficacy is established. A 5,000-epoch run requires a separate decision, authorization and budget, and no such launch or queue is specified here.

```bash
conda activate phycoflow_env
ROUND9=cases/turbulent_combustion/runs/coherence_adaptive_repair/round_9
REPORT=UpdatePlans/_Reports/Coherence_Adaptive_Repair/Round_9
PROFILE="$REPORT/configs/StaticBudget_BaseShape_Epoch300.yaml"
```

## Executed qualification and cached review

The following is the repository-relative transcription of the actual static qualification v2 launch. It is historical: do not rerun it. It uses the exact selected config bytes, the `0e8f868e36b878087cc2282681b3a2f30292e364ca9503f0a82a78f1b67e1d25` execution snapshot and a five-exposure, four-worker recovery check capped at age two. It completed successfully: saved-configuration reload, age-two model/Adam/PI/random state and histories, ordered recording/component definitions, resumed append and capture noninterference all matched. It used 449.34 seconds and five actual epoch exposures. The optional explicit epoch-one checkpoint comparison was unavailable because both runs did not save that milestone; the saved one-epoch pause and final two-epoch comparison passed. The earlier v1 attempt used an older snapshot and rejected `--budget-mode` in argument parsing before training; v2 uses the corrected helper.

```bash
CODE="$ROUND9/operations/code/0e8f868e36b878087cc2282681b3a2f30292e364ca9503f0a82a78f1b67e1d25"
CAR_REPO_ROOT=. CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 \
  python "$CODE/scripts/posttraining/lease_car_round9.py" \
  --campaign "$ROUND9" --runtime "$ROUND9/operations/runtime_gpu0.json" \
  --phase preparation --label Selected_StaticBudget_BaseShape_Recovery_v2 \
  --max-seconds 1500 --epoch-exposures 5 -- \
  python "$CODE/scripts/qualification/car_round9_production_resume.py" \
  --config "$ROUND9/configs/followup/StaticBudget_BaseShape_Epoch300.yaml" \
  --output "$ROUND9/operations/qualifications/Selected_StaticBudget_BaseShape_Recovery_v2" \
  --name Selected_StaticBudget_BaseShape_Recovery_v2 --device cuda:0 --budget-mode static
```

The all-six readout was built from completed cached endpoints, scores and terminal-task results by the archived command below. It performs no new prediction or scoring. This is also historical and must not be rerun over its saved output; the second line reads the existing review.

```bash
bash "$ROUND9/assessment/AllSix_Final_Review_v1/build_all_six.sh"
cat "$ROUND9/assessment/AllSix_Final_Review_v1/FINAL_SCIENTIFIC_REVIEW.md"
```

## Future bounded start, stop and resume

The following examples are syntax-checked, unlaunched instructions for a future separately authorized run. Select an available permitted physical device and keep it a runtime choice. The case CLI resolves config paths against its case directory, so `realpath` converts the repository-relative published path at execution time. Use a fresh run, one writer and a persistent session. Follow the [monitoring policy](../../../../../AGENTS.md): assign a low-effort Luna monitor an expected completion check around 40 minutes for a 25-epoch segment, adjusted for setup and observed rates, plus actionable-failure notification.

```bash
GPU_DEVICE=REPLACE_WITH_AVAILABLE_DEVICE_INDEX
export CUDA_VISIBLE_DEVICES="$GPU_DEVICE"
DEVICE=cuda:0
CACHE="$ROUND9/cache/Followup_StaticBudget_BaseShape_Manual_v1"
mkdir -p "$CACHE/keops" "$CACHE/matplotlib" "$CACHE/xdg" "$CACHE/tmp"
export KEOPS_CACHE_FOLDER="$CACHE/keops" MPLCONFIGDIR="$CACHE/matplotlib"
export XDG_CACHE_HOME="$CACHE/xdg" TMPDIR="$CACHE/tmp"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4

python cases/turbulent_combustion/run.py post-train \
  --config "$(realpath "$PROFILE")" --override "runtime.device=$DEVICE" \
  --capture-score-components --max-steps "$((25 * 12))"
```

This segment stops normally after at most 25 reporting epochs and saves its state. The selected recipe has 12 actions per epoch; `--max-steps` is an additional-action cap, including on resume. Save the printed child directory, wait for the process to exit and verify `checkpoints/last.pt` exists before starting the next segment. Replace the final path component below with that printed run ID.

```bash
CHILD="$ROUND9/runs/formal/Followup_StaticBudget_BaseShape_Epoch300/REPLACE_WITH_PRINTED_RUN_ID"
test -f "$CHILD/checkpoints/last.pt"
python cases/turbulent_combustion/run.py post-train \
  --config "$(realpath "$PROFILE")" --override "runtime.device=$DEVICE" \
  --capture-score-components --resume "$CHILD" --max-steps "$((25 * 12))"
```

Repeat only within an authorized budget and the configured 300-epoch horizon. A sudden interruption does not promise a fresh save; use a normally completed segment for a controlled stop. The examples use the current generic CLI, whose capture flag forwards to the same trainer source used by the qualification; the qualification called that trainer directly and does not prove a full 300-epoch CLI replay. BaseShape records online PH leaves; online location components belong to the enabled SpatialShape path. The common saved-prediction evaluation supplies position for every model.

The Round 9 study is closed at 63.0986 conservatively charged GPU-hours and 2,423 charged additional epoch exposures; all GPU leases are closed. The historical all-six review is marked pre-final-qualification for cost; the final cost refresh is in the report evidence. Future replay examples require a separate authorized budget and do not reopen this closed campaign.
