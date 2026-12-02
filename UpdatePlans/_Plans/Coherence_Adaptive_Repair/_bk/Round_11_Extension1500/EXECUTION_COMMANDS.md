# Exact-state extension execution

**Closed execution record, 2 December 2026.** The authorized extension and terminal scoring completed at epoch 1500. The commands below preserve the reviewed launch and recovery procedure; do not replay them. See [EXECUTION_STATUS.md](EXECUTION_STATUS.md) for the measured outcome and last/preferred distinction.

This entry implements the explicit authorization in [WORKPLAN.md](WORKPLAN.md). It admits only the selected 3% run's exact last@1000, reviews 1250, and stops learning at 1500. The original capsule, saved configuration, archived plans and completed report remain unchanged. Do not replay a completed launch or start a second writer.

Use the repository root and `phycoflow_env`. Operational adapters are copied once into `operations/Extension1500_v1/code/` and bound by `authorization.json`; their imports load numerical workers from the unchanged qualified capsule. The authorization also binds the immutable extension plan copy, original report, preservation receipt and affected qualification. Launch identities and measured start times are recorded in `operations/Extension1500_v1/launch_identity.json`.

```bash
conda activate phycoflow_env
round11_campaign=cases/turbulent_combustion/runs/coherence_adaptive_repair/round_11
round11_extension="$round11_campaign/operations/Extension1500_v1"
round11_runtime="$round11_campaign/operations/runtime_gpu1.json"

CAR_REPO_ROOT="$PWD" CUDA_VISIBLE_DEVICES='' \
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
python "$round11_extension/code/sequence_car_round11_extension.py" \
  --campaign "$round11_campaign" \
  --authorization "$round11_extension/authorization.json" \
  --runtime "$round11_runtime" \
  --attempt "$round11_extension/Execution_v1" \
  --name Selected03_Last1000_Through1500_v1 --device cuda:0
```

The coordinator is CUDA-masked. Each training or generation stage separately invokes the existing runtime guard, which selects **physical GPU1 only**; `cuda:0` is its isolated logical device. Unavailable GPU1 preserves state and stops the pipeline without retry or fallback. CPU scoring uses one process and two library threads, outside GPU leases. All previous and new costs remain in the shared inclusive 48-GPU-hour ledger.

The coordinator generates each required VALIDATION100/J4/T256 bank once, scores it from saved outputs, and continues automatically after the 1250 assessment. It generates and scores the terminal TRAIN800/J4/T256 bank after 1500. Cached 300/500/1000 predictions supply comparisons; report work adds no inference. Ten-epoch curves and complete histories remain in the original run's `logs/` directory. The pre-extension snapshot preserves their published epoch-1000 state.

`Execution_v1/epoch_1250_validation_completed.json` is the atomic review event; `Execution_v1/receipt.json` records terminal success or failure. `Round11_Luna_RunMonitor` observes process exit and milestone file events, with sparse fallback times bound in `LUNA_MONITOR.md`. It immediately activates `/root/round11_campaign_harness` and notifies main. The Sol action owner completes cached analysis and publication without waiting for another user prompt. Follow the [monitoring policy](../../../../../AGENTS.md#mandatory-run-monitoring-policy).

For an actual interruption, retain the failed stage, current last checkpoint and partial result. Diagnose the specific failure and record a separate recovery decision binding that exact current state. The same coordinator supports explicit `--recover --recovery-decision` admission; it reuses completed generation/scoring and never rewinds to 1000 or changes saved recording definitions. Recovery remains within GPU1, 48 hours and epoch 1500. No automatic retry, alternative device or further learning is authorized.
