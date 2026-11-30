# Round 11 execution commands and ownership

These commands prepare or execute the reviewed `WORKPLAN.md`; they add no scientific variant. The user subsequently authorized parallel initial execution on GPU0/GPU1; the parallel handoff below supersedes the original serial launch instructions for this active campaign. Do not restart `InitialComparison_v1`. Run from the repository root in `phycoflow_env`. The initial recipes are already prepared under `cases/turbulent_combustion/runs/coherence_adaptive_repair/round_11/`. All commands below are examples for the execution coordinator; this command index launches nothing.

The initial comparison is now complete. The [30 November execution decision](EXECUTION_STATUS.md) selects the 3% recipe for its active epoch-300→500 continuation on GPU1 and records its forecast and completion-action owner. Initial launch examples below are historical instructions and must not be replayed against the completed runs.

## Prepared identities and cost

The ordinary campaign directory resolves through the existing case `runs/` alias to DATA2. `sources/inherited_inputs.json` binds SOURCE hash `2d1da713538f6e9613560f3a7eb4a9df2a95d1ad1f56dd11a1a8a4f9ef65050c`, the immutable R10 Base300 rolling checkpoint hash `183f4dec5a8b8c690a3f82e77f2fc8a1689ab5c4a04578912811807ea83e8e56`, both exact 10% panels, the original TRAIN800 startup draw manifest and existing SOURCE/R9/R10 banks. No historical checkpoint is resumed or written.

The initial configs use `joint_selected_family_field`, seed47/reference47, B64/J2, S4096/C512, four Euler stages, 12 accepted actions per epoch, release100, LR warmup50, native loss disabled and ten-epoch curve refresh. Both saved scientific configs declare 300 epochs. A later selected continuation uses the trainer's execution horizon override and preserves saved config bytes and journals. Keep qualification configs if the executor is rejected; prepare a separately named incumbent decision/config/matrix before learning instead of rewriting this preparation.

The inclusive ledger cap is 48 occupied GPU-hours: conservative learning34.306, preparation6, assessment2 and reserve5.694. These are planning allocations; actual lease durations include failures and GPU-enclosed CPU work. Standalone CPU scores are outside the lease. The historical original TRAIN800/J2 startup field bank took about63seconds, VALIDATION100 native+selected generation43–71seconds and scoring78–84seconds; a saved complete TRAIN800/J4 package took323seconds generation and524seconds scoring before additional companions. Reserve two hours for final CPU delivery and use two scoring workers with two library threads each. Reforecast before the selected extension; retain the required coverage if an estimate changes.

## Frontloaded qualification

Use the same runtime GPU for action and complete-epoch comparisons. A runtime change does not change scientific identities. Run each command under a new descriptive lease label and output directory. The shared preparation allocation includes all attempts; do not interpret each maximum reservation as a new allocation.

```bash
conda activate phycoflow_env
round11_campaign=cases/turbulent_combustion/runs/coherence_adaptive_repair/round_11
round11_parent=cases/turbulent_combustion/runs/coherence_adaptive_repair/round_10/runs/formal/Progressive100_BaseShape/20261128T182254Z_a5d5770d
python scripts/posttraining/lease_car_round11.py --campaign "$round11_campaign" --runtime "$round11_campaign/operations/runtime_gpu0.json" --phase preparation --label JointSelectedFamilyField_Action_v1 --max-seconds 7200 -- python scripts/qualification/car_round11_action.py --run "$round11_parent" --checkpoint "$round11_parent/checkpoints/round10_epoch_300_rolling.pt" --output "$round11_campaign/operations/qualifications/JointSelectedFamilyField_Action_v1" --device cuda:0
python scripts/posttraining/lease_car_round11.py --campaign "$round11_campaign" --runtime "$round11_campaign/operations/runtime_gpu0.json" --phase preparation --label JointSelectedFamilyField_Recovery_v1 --max-seconds 3600 -- python scripts/qualification/car_round11_production_resume.py --config "$round11_campaign/configs/Progressive100_MemberMSE05_BaseShape.yaml" --output "$round11_campaign/operations/qualifications/JointSelectedFamilyField_Recovery_v1" --name JointSelectedFamilyField_Recovery_v1 --device cuda:0
python scripts/posttraining/lease_car_round11.py --campaign "$round11_campaign" --runtime "$round11_campaign/operations/runtime_gpu0.json" --phase preparation --label JointSelectedFamilyField_MatureTiming_v1 --max-seconds 3600 -- python scripts/qualification/car_round11_mature_timing.py --campaign "$round11_campaign" --output "$round11_campaign/operations/qualifications/JointSelectedFamilyField_MatureTiming_v1" --name JointSelectedFamilyField_MatureTiming_v1 --device cuda:0
```

The action script compares SOURCE and restored mature state. The recovery wrapper performs independent fresh processes for uninterrupted versus save/reload/resume/append, plus capture-disabled noninterference, using the same retained observation law. The timing wrapper restores the exact Base300 10% objective/Adam/PI/RNG for each of four complete epochs in balanced incumbent/candidate/candidate/incumbent order, with active field feedback and normal recording. Its allowance is deliberately the parent's literal saved allowance, distinct from new 3%/5% learning. The coordinator-owned full TRAIN800 mechanism replay remains a separate required preparation item; these wrappers do not substitute for it. An actual J1 runtime action is required only if the changed boundary is not already covered by qualified adapter fixtures.

## Freeze the accepted execution and run both initial recipes

After qualification and the bounded code changes settle, freeze all current `src/` and `scripts/` files, including newly added modules. The capsule records exact bytes, tracked source diff and Git working state. Its workers import from that capsule and use `CAR_REPO_ROOT` for the original case/data owners. No ongoing run reads mutable checkout source. The earlier `Harness_CPU_Imports_v1` capsule is a CPU import qualification, not the formal launch capsule.

```bash
round11_capsule="$round11_campaign/sources/code/Qualified_InitialComparison_v1"
python scripts/posttraining/freeze_car_round11_code.py --campaign "$round11_campaign" --name Qualified_InitialComparison_v1
CAR_REPO_ROOT="$PWD" python "$round11_capsule/scripts/posttraining/sequence_car_round11.py" --campaign "$round11_campaign" --matrix "$round11_campaign/configs/run_matrix.json" --runtime "$round11_campaign/operations/runtime_gpu0.json" --code-receipt "$round11_capsule/execution_receipt.json" --name InitialComparison_v1 --device cuda:0
```

The sequence takes separate leases for GPU stages and lets two cached CPU scorers overlap later learning. It does not need an enclosing lease. It writes complete launch/stage receipts, preserves the same run state across 50→100→300, does not gate 100→300 on field exceedance, and stops with both epoch300 endpoints. On a real interruption, retain the previous attempt and pass `--resume-from` its receipt under a new descriptive sequence name using the same code capsule. Failed generation attempts are retained and missing support can be recovered with the existing recovery engine.

| Initial stage for each recipe | Saved payload | New scoring |
| --- | --- | --- |
| Epoch50 | One fixed TRAIN800/J2 field-only startup bank | Native fields; cached original SOURCE; no PH |
| Epoch100 | One TRAIN800/J2 startup bank and one VALIDATION100/J4/T256 native+selected package | Startup drift; complete State/Scale/PH, location and cached tasks on VALIDATION |
| Epoch300 | One VALIDATION100/J4/T256 native+selected package | Same held-out observers; both recipes300 selection |
| Selected500 and1000 | One VALIDATION100/J4/T256 package at each approved age | Same observers and tasks; no output sweep |
| Selected terminal age | One complete TRAIN800/J4/T256 package | Fitting-versus-held-out transfer; distinct from startup J2 |

Every required prediction is generated once per declared support/member manifest and reused. The J2 startup panel uses the original padded random-T192–384 observation/draw law; complete TRAIN/VALIDATION panels use their original J4/T256 manifests. Matching sample IDs does not make these laws interchangeable. The new member field readout reports the actual 1.05 or1.03 point limit, decoded member/mean MSE and RMSE, spread and existing paired/ten-contiguous-block VALIDATION intervals. Historical signed-risk and10% summaries remain explicitly historical.

## Authorized parallel runtime handoff

The 29 November 2026 runtime amendment keeps `Progressive100_MemberMSE05_BaseShape/20261130T023610Z_70b20b25` on GPU0 and starts `Progressive100_MemberMSE03_BaseShape` fresh on GPU1. The original `InitialComparison_v1` coordinator is excluded from all future process launches by a verified coordinator-only soft `RLIMIT_NPROC=0`; its existing epoch 100 lease and trainer retain their original limits and finish normally. A real fresh-process tmux qualification established that the existing child completes, a subsequent parent launch is rejected with `EAGAIN`, and the parent exits. No checkpoint, saved configuration, journal or qualified capsule is rewritten. The original coordinator's resulting launch refusal is an intentional orchestration handoff, not a failed training action.

`operations/Parallel_InitialComparison_v1/Serial_Coordinator_Launch_Fence.json` binds the old process identity, preserved sequence snapshot, literal active lease and epoch 100 result. The GPU0 replacement waits for the old coordinator's exit via a Linux process event, verifies the closed lease and exact epoch 100 checkpoint/config, adopts the completed epoch 50/100 evidence, then runs the required epoch 100 assessments and training through 300. The GPU1 replacement executes fresh50→100→300. Both use the existing frozen `Qualified_InitialComparison_v1` worker and lease scripts; the new orchestration file is separately frozen under `operations/Parallel_InitialComparison_v1/code/` with its own provenance.

Each coordinator holds its own arm orchestration lock and permits one cached CPU scoring worker with two library threads. Across both arms the maximum is two scoring workers; the original coordinator cannot start any CPU job after the handoff. Existing training writer locks and fresh-arm nonempty-output checks additionally prevent duplicate model writers. The shared ledger includes all closed and active leases on both devices and enforces 48 occupied GPU-hours. Record per-device times; the GPU0 executor timing result is not a GPU1 speed measurement.

```bash
conda activate phycoflow_env
round11_campaign=cases/turbulent_combustion/runs/coherence_adaptive_repair/round_11
round11_orchestrator="$round11_campaign/operations/Parallel_InitialComparison_v1/code/sequence_car_round11_arm.py"
round11_capsule="$round11_campaign/sources/code/Qualified_InitialComparison_v1"
round11_handoff="$round11_campaign/operations/Parallel_InitialComparison_v1/Serial_Coordinator_Launch_Fence.json"
CAR_REPO_ROOT="$PWD" python "$round11_orchestrator" --campaign "$round11_campaign" --matrix "$round11_campaign/configs/run_matrix.json" --runtime "$round11_campaign/operations/runtime_gpu0.json" --code-receipt "$round11_capsule/execution_receipt.json" --handoff "$round11_handoff" --arm Progressive100_MemberMSE05_BaseShape --name Parallel_MemberMSE05_InitialComparison_v1 --device cuda:0
CAR_REPO_ROOT="$PWD" python "$round11_orchestrator" --campaign "$round11_campaign" --matrix "$round11_campaign/configs/run_matrix.json" --runtime "$round11_campaign/operations/runtime_gpu1.json" --code-receipt "$round11_capsule/execution_receipt.json" --handoff "$round11_handoff" --arm Progressive100_MemberMSE03_BaseShape --name Parallel_MemberMSE03_InitialComparison_v1 --device cuda:0
```

Run those two commands in independent owned tmux sessions, with no enclosing GPU lease. `cuda:0` is the process-local index; each runtime file selects its physical device. On a real interruption, use a new descriptive attempt name and `--resume-from` the matching per-arm receipt; do not create another fresh run. Retain the original serial receipt and all prior failed or terminal attempts.

The required startup 50/startup 100 TRAIN800/J2 and VALIDATION100/J4 at 100/300 remain unchanged. Each arm stops at 300; after both complete assessments, the coordinator selects one continuation under the existing workplan rules. There is no automatic selection or beyond 300 launch. SOURCE/C8 and TEST remain locked, ten-epoch curves remain enabled, and no stage exceeds 1000.

`Round11_Luna_RunMonitor` follows the [mandatory monitoring policy](../../../../AGENTS.md#mandatory-run-monitoring-policy). Revised absolute milestone times and device-specific forecasts are recorded in `operations/Parallel_InitialComparison_v1/Forecast.json` and the launch receipt. Plan GPU1 at 95 seconds/epoch until its own measured histories are available; the initial GPU0 observation was 80.832 seconds/epoch through 77. Parallelism reduces elapsed completion time but does not halve occupied GPU-hours. Reserve the unchanged assessment coverage and final CPU tail, and reforecast before the selected continuation.

## Selected continuation and final transfer

At both300, record one measured coordinator choice rather than auto-rank. `decide_car_round11.py` binds one selected arm, the literal saved state, supporting evidence and a concrete reason; it launches nothing. The initial decision ends at500. An unchanged1000 continuation requires a new review decision from the500 state, within the same selected arm and remaining budget. Any age above1000 is refused.

```bash
python scripts/posttraining/decide_car_round11.py --campaign "$round11_campaign" --training-result "$round11_campaign/operations/sequences/Parallel_MemberMSE05_InitialComparison_v1/Progressive100_MemberMSE05_BaseShape_Epoch300_Parallel_MemberMSE05_InitialComparison_v1_training.json" --through-epoch 500 --evidence "$round11_campaign/assessment/Progressive100_MemberMSE05_BaseShape_Epoch300_Parallel_MemberMSE05_InitialComparison_v1_VALIDATION100/round11_assessment.json" --reason "Replace with the measured useful field and PH question from both300 results." --output "$round11_campaign/operations/Selected_Review300_v1.json"
```

Use `run_car_round11.py` under a new learning lease with `--stop-epoch 500`, the same `--arm`, `--resume` from the recorded run and `--continuation-decision operations/Selected_Review300_v1.json`. Prepare/generate/score its VALIDATION endpoint through `assess_car_round11.py` using the same commands as initial endpoints. Repeat only after the age500 continuation decision for `--stop-epoch 1000`; no process automatically queues it. If the selected route closes earlier, use its actual terminal age and preserve the reason.

```bash
python scripts/posttraining/car_round11_transfer.py prepare --campaign "$round11_campaign" --training-result "$round11_campaign/operations/Selected_Terminal_Training.json" --attempt "$round11_campaign/assessment/Selected_Terminal_TRAIN800_v1"
python scripts/posttraining/lease_car_round11.py --campaign "$round11_campaign" --runtime "$round11_campaign/operations/runtime_gpu0.json" --phase assessment --label Selected_Terminal_TRAIN800_v1 --max-seconds 1800 -- python scripts/posttraining/car_round11_transfer.py generate --attempt "$round11_campaign/assessment/Selected_Terminal_TRAIN800_v1" --device cuda:0
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python scripts/posttraining/car_round11_transfer.py score --attempt "$round11_campaign/assessment/Selected_Terminal_TRAIN800_v1" --threads 2
```

`Selected_Terminal_Training.json` above is a placeholder for the actual retained terminal result, not a requested copy or relabeling. The complete transfer wrapper uses the unchanged legacy scoring engine with an explicit R11 campaign binding and emits `round11_transfer.json` plus its actual tighter member-risk verdict.

## Monitoring and remaining work

Follow the [mandatory run-monitoring policy](../../../../AGENTS.md#mandatory-run-monitoring-policy) with `Round11_Luna_RunMonitor`, model `gpt-6-luna`, reasoning `low`; the primary never polls. At95seconds/epoch, schedule first-arm useful startup/review checks near1.32h (50),2.64h (100),7.92h (300), adjusted for known bank stages. The original serial roster is superseded by the parallel runtime amendment. The 3% GPU1 run is `20261130T043329Z_d121ec0e`, launched at04:33:23UTC30November2026; the 5% GPU0 run remains `20261130T023610Z_70b20b25`. Use the absolute checks in `operations/Parallel_InitialComparison_v1/Forecast.json`, not the former serial offsets. For a selected age300 restart, age500 is about5.28h later and age1000 about18.47h later before assessments. Push only completed milestones, completion or actionable failure. Recalculate from a scheduled observation rather than short polling. No reservation retry loop is provided; after30minutes continuously blocked on the required device, preserve state and return for direction.

Required execution evidence is recorded separately: actual-action qualification, fresh-process recovery, balanced complete-epoch timing, full TRAIN800 mechanism clones, any uncovered actual J1 action, scientific learning and all new prediction banks. Source reload and focused CPU/harness tests establish execution only. TEST remains locked. No GPU work was launched by the harness preparation, and no scientific outcome is claimed.
