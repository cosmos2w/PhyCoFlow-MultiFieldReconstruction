# Training, configuration and source audit

Adopt the new portable `configs/defaults/field_constrained_sss.yaml` entry and its derived PI update clock. It exposes the selected 3% TRAIN member-MSE controller with fresh parameter-space family ConFIG, without importing combustion fields, SOURCE risk values, frozen family artifacts, a physical device, or the historical B64/12 clock. Existing configurations retain their original settings. The optional DiffusionPDE application remains separate from this shared-code acceptance.

## Selected policy and epoch semantics

The new fragment extends `scalable_anchored_coherence.yaml`, selects eval-mode reconstruction, `family_scalarization: none`, `outer_aggregation: null`, factored fresh `torchjd_config` family gradients and Lagrangian field feedback. Its per-field TRAIN bound is `1.03 * SOURCE_member_MSE` with zero absolute allowance. This is soft sampled TRAIN feedback. A separately declared 5% pooled-member RMSE assessment guard corresponds to an MSE ratio of 1.1025 on that assessment's matched SOURCE panel; it is not the TRAIN controller allowance.

The transferred PI response settings are explicit: `gamma: 11.621005062848388`, `tau_epochs: 1.0`, `horizon_epochs: 10.0`. They are an exposed FFM/Senseiver example, not universally optimal gains. The PI increment is `kI * delta * violation + horizon_epochs * kI * (z_new - z_old)`, where `kI = 0.0012 * gamma`, `delta = 1 / steps_per_epoch`, and the filter decay is `exp(-delta / tau_epochs)`. The response horizon is independent of the learning endpoint, LR warmup and optional progressive allowance release.

`training/update_budget.py::resolve_external_policy_settings` deep-copies the policy settings and derives only an omitted `steps_per_epoch` from the actual training subset and resolved reporting-epoch definition. An explicit existing PI clock must still match. The saved configuration is not rewritten: checkpoints contain the resolved controller settings, and the run manifest records the reporting clock. `control_schedule: epoch_smoothstep` with `control_release_epochs: 100.0` is an explicit case choice; the new fragment does not enable it automatically.

The inherited generic profile fits its TRAIN/SOURCE representations before optimization and calibrates internal block coefficients online at reporting epochs 1, 3, 6, 8 and 10, then freezes them. It does not reuse an FFM prefit, C0, risk reference or family-unit capsule for another source. Deterministic models require a genuine J1 path; generative members require distinct declared random streams. The separate R13 SSS audit owns their broader N-field value/gradient/action qualification.

## Recording and recovery

The trainer preserves saved configuration order, typed `logs/recording_definitions.json`, loss-component accumulation order, partial-epoch accumulators, model/optimizer/controller state and random/sampler state. Fresh-process tests exercise saved-configuration reload, resume and append against uninterrupted training. The runtime horizon test now also exercises an omitted PI update clock while preserving the original response horizon and saved configuration through extension.

New fork recording descriptions use their actual parent-update and epoch offsets rather than literal 6000/500 constants. Existing valid fork resumes already enforce an integral parent boundary in the resolved epoch clock. The original 6000-update/500-epoch wording remains numerically identical for that historical clock. Immediate source-quadrature and direct-replay callbacks now bind their current tensors by value; no tensor is detached and no objective arithmetic changes.

Complete histories and PNG/PDF loss curves remain run-owned under `logs/`; existing legacy `metrics/` readers are retained. The legacy `runtime.plot_every_steps` remains an epoch interval with default 10. Curves refresh at first available history, every ten completed epochs, validation, pause and completion without extra inference. A runtime device change or an authorized execution-horizon extension does not migrate or rewrite scientific logs.

The standard case CLI uses repeated `--override` options, not separate SOURCE flags:

```bash
python cases/<case>/run.py post-train --config configs/posttrain/<profile>.yaml --override source_run=runs/<source>/<run-id> --override source_checkpoint=last.pt --override runtime.device=cuda:0
```

The config path and a relative `source_run` are resolved against the case directory. Supply `--resume` as the run path expected by the current working directory, ordinarily a repository-relative `cases/<case>/runs/...` path. Native diffusion also requires its full-grid query contract, explicit native solver/observation mode and its admitted SOURCE weight view.

## Optional literal DiffusionPDE source

The requested source is `cases/turbulent_combustion/runs/tc_diffusion_pde_5000ep/20261027T222333Z_187a0271`, physically DATA2-owned. Its resolved formulation is conditional EDM, with a 50,164,677-parameter U-Net, BF16 CUDA autocast, EMA evaluation and native 32-step Heun sampling. This is the local conditional adapter; the older DDPM implementation remains a separate checkpoint-compatibility path.

| Bound artifact | Verified identity |
|---|---|
| Selected `last.pt` | 88,200 updates / 63 saved updates per epoch = epoch 1400 |
| Selected checkpoint SHA-256 | `0bcaa0cf7d1082536fea8fce698646018912d1e8b9f76004c9480ad4a9c3f753` |
| Populated EMA | 88,200 updates, strict model and auxiliary-state loading succeeded |
| Materialized EMA view SHA-256 | `be04c9814910da262b57391f2fe4924805e8ccc495c21c9ab78900f4c4dc4600` |
| Original configuration identity | `187a027108ff77b33b90043e4705aee497162b10890f084433e9c1f778cb9825` |
| Immutable source snapshot | R13 `sources/DiffusionPDE_Last1400_EDM_EMA_R13` |
| Snapshot receipt SHA-256 | `1361bc5ee26e70afb48f3c79cec56d2fb96dda607bdd9d91e63dabfc97ac4886` |

The original status still says `running`, while its retained history reaches epoch 1403 and its rolling checkpoint reaches 1400. One bounded cwd/command/writable-descriptor ownership scan found no matching writer. The existing snapshot helper verified the original checkpoint before and after copying, retained the original metadata/status bytes and made the copy read-only. The original run was not marked complete. `source.admission: frozen_snapshot` and `weight_view: ema_materialized` admit this declared copy without misusing `allow_integration_source`.

The saved native base-training telemetry records a median 109.99 training seconds per epoch, peak 41.82 GiB allocated and 46.56 GiB reserved at effective batch 128/microbatch 64. These measurements are historical base-training evidence; they do not forecast post-training's 63 denoiser calls per native member.

The actual-source GPU1 qualification uses one explicitly declared TRAIN condition, B1/J2, all 40,300 sites, 297 sampled T observations, native 32-step Heun and native rectilinear area masses. Targets are removed from model inputs. The diagnostic objective is the sum of physical-area-weighted member-MSEs in model-normalized field units squared. All saved field units are `unknown`; no SI claim is made. This is execution qualification, not a population metric evaluation, SSS optimizer qualification or learning evidence.

The first actual GPU comparison measured 6.631 seconds and 1.377 GiB allocated with activation recomputation, versus 3.937 seconds and 45.123 GiB for the direct graph. Both supplied finite gradients for all 248 parameter tensors and identical endpoints. The original elementwise gradient tolerance (`rtol=1e-4`, `atol=1e-6`) failed and remains failed. A diagnostic replay measured a global gradient relative-L2 difference of 0.09215%, maximum absolute difference `2.7031e-4`, and 214 tensors outside the strict tolerance. A later diagnostic also found variation between repeated checkpointed calls. These attempts omitted the trainer's strict deterministic CUDA setup; finite outputs alone did not qualify them.

Attempt 6 corrected the harness to call the shared `seed_everything(42, deterministic=True, strict_algorithms=True)` and configure `CUBLAS_WORKSPACE_CONFIG=:4096:8` before CUDA initialization. CuDNN determinism was enabled and benchmarking disabled. Checkpointed versus direct outputs, all 248 parameter gradients, the repeated checkpointed gradients, and the complete fresh AdamW parameter displacement then matched exactly: every recorded absolute and relative difference was zero. The original failed receipts were preserved, with no tolerance relaxation. Adopt strict-runtime activation checkpointing for this native source; this result does not qualify an SSS update or endpoint reuse.

| Strict native member-MSE pass | Seconds | Peak allocated | Denoiser calls |
|---|---:|---:|---:|
| Checkpointed first pass | 8.391 | 1.422 GiB | 252 |
| Direct graph | 5.110 | 45.175 GiB | 126 |
| Checkpointed repeat | 7.850 | 1.421 GiB | 252 |

The two-member AdamW displacement norm was `0.07062227277412733` for both variants (`lr=1e-5`, zero weight decay, gradient clip 1.0). Attempt 6 occupied CUDA for 29.231 seconds; its enclosing process timer was 32.53 seconds. Each forward member still makes 63 native denoiser calls. The direct B1 graph already uses about 45 GiB, so its apparent short timing cannot be extrapolated to an affordable multi-member, multi-row SSS graph.

## Native structured support and own-source preparation

Actual preparation exposed two concrete adapter defects before any learning update. The legacy classwide Scale guard required all native sites even for scalable selected-support scoring. The native route also chose random scoring sites after full-grid generation although the descriptor was fitted on `fixed_shared` sites. The scalable route now fits and gathers the same deterministic selected support in coherence and physical SOURCE-risk fitting. Native generation, observation clamp, member seeds, physical quadrature and descriptor definitions are unchanged. The legacy full-grid admission guard remains for the legacy route. A production CPU EDM preparation test uses 8 scoring sites from a 16-site native model and executes real Scale fitting, own core/risk/C0 fitting and exact own-artifact reuse.

The common SOURCE-panel loader previously admitted generative J4 only. It now admits genuine generative J>=2 and deterministic J1 while retaining exact artifact member count, complete coupling/seed manifests, shape, source-weight, support, family and hash checks. Focused tests cover J1/J2/J3/J4; this does not collapse different member laws into one identity.

Actual loading of retained R12 conditional State artifacts exposed the native calibration guard's source-fingerprint regression. The qualified compatibility helper admits only the historical conditional loader (`14716801086ecc5464b9f3028ff3de8180a945631e7ab825f5ab764dfd4e94d0`) with either the R12 routing (`a81581c479b4a88bbd9872e1869134661fcf58cf48ab2532cf1cee53b323e2d7`) or the active SOURCE preparation's routing (`d5eec2c8efabc88ba43b8068272ae3b0e6b9face6124bbd0f3f8958966a66616`), into the current admission-only loader (`1014e509e0abe3ba476101a75a7f95c05d01c7c759d802d6f1943c66cc11d0af`) and current routing. Every other source and identity key must match exactly, and the original saved identity and artifact bytes are not rewritten. Hash-pinned AST checks show that the conditional numerical methods and draw routing are unchanged; the routing change adds only the scalable calibration exception. Historical and current State values and J2/J4 member gradients match bitwise. Unknown saved/runtime sources, added or changed backend metadata and incompatible scientific configuration are rejected.

The retained R12 cached-descriptor replay then passed on real artifacts: all 18 descriptor arrays and 15 IDs matched exactly, and all 23 input files retained their original hashes. The repair does not refit or rewrite those artifacts.

Native endpoint reuse is confined to tensors produced in the same invocation. Under `no_grad`, physical complement sites can be gathered directly from those native outputs. Training reuse is an explicit default-off `optimization.rollout_execution.native_endpoint_reuse` setting and requires eval mode; the existing replay path remains the default. Float64 tests establish the mathematical family/field VJP and ConFIG/AdamW/controller identity, and a small real EDM test exercises the joint selected executor. A separate float32 factored experiment changed near-zero Adam moments and reached a maximum parameter difference of about `2.3e-6`; no production-precision action-equivalence claim is made from those CPU tests. Those CPU tests did not admit BF16 reuse; the actual-source action and recovery qualifications below provide the application-specific decision.

Own-source preparation uses `operations/run_diffusion_source_preparation.py` and `configs/DiffusionPDE_StrictNative32_Train800_SourceFit_R13.yaml` in the raw R13 campaign. It keeps native 32-step Heun, J2, the original T observation distribution, physical rectilinear area weights, 4096 fixed SSS sites, a declared physical 16x64 Shape raster, and no borrowed FFM/Senseiver calibration. The own SOURCE core and independent risk/C0 panels each select reproducible 10% TRAIN conditions (800 for this dataset). The expected native generation work across these panels is 4800 member forwards before fitting/scoring overhead.

Preparation Attempt 1 failed at the obsolete guard, using 2.379 occupied GPU seconds and a 5.20-second enclosing timer; its receipt is retained. Attempt 2 completed with zero optimizer updates in **2767.293 occupied GPU seconds** and 2767.360 enclosing seconds, with peak allocated memory 895,552,512 bytes. Its eight own-source artifacts are under `runs/preparation/DiffusionPDE_StrictNative32_Train800_SourceFit_R13/20261203T210035Z_38b8119d/artifacts` in the raw campaign. The independent SOURCE C0 is `1.0500392377700971`; the physical member-MSE references for CH4, CO, T, U_1 and p are respectively `0.0009168517987382074`, `0.007643559428397566`, `0.0009400001793619595`, `0.01064979945193045` and `0.014082775166607463` in their model-field units squared. The controller uses 1.03 times these references; no denominator floor was activated. Preparation is not learning evidence.

After actual action, recovery and complete-epoch cost qualified, the application selected consistent B4 optimization/coherence caps and a twelve-update reporting epoch, with initial and maximum horizons of 100 epochs. This contains 4800 objective-bearing condition visits, 0.6 TRAIN-pass equivalents, rather than matched FFM exposure or unique population coverage. It is a bounded transfer pilot; low exposure must not be used to refute SSS efficacy. A 500-epoch nominal learning cost exceeds the whole optional budget, so that endpoint is excluded. TEST remains locked.

The prepared optional assessment worker reuses the exact R12 VALIDATION100 condition/observation IDs: fixed 256-T observations lie within the native source's 192–384-T observation support, while its native clamp operator remains unchanged. It uses the first two distinct historical member seeds and generates each native checkpoint bank once; both own 16x64 and common frozen 32x128 observer supports are gathered from those cached fields. The retained common compiled targets are reused, without refitting. A one-condition cached kernel fixture reproduced historical common J4 State/Scale/Shape scores exactly and exercised genuine J2 A/R/S in 1.03 seconds total. This qualifies the adapter, not population performance or the final CPU tail. The 100-condition SOURCE bank and both frozen observer assessments completed before the learning launch; their costs are recorded below. J2 versus J4, native32, the observation operator, static versus progressive allowance, Shape raster and condition exposure remain explicit comparison differences.

## Actual native SSS action and first-epoch recovery

The native32/J2/B4 joint selected-family/field executor was qualified on the literal SOURCE under strict deterministic BF16 runtime. Replay and same-update reuse matched all five physical-risk gradient rows, all three family rows in each of two updates, optimizer/controller state and the complete two-update AdamW displacement **bitwise**. The natural two-update trajectory had zero multipliers, so a separately named action fixture initialized multipliers to 0.1 and exercised the actual combined field branch. Its field-penalty rows and complete optimizer action also matched bitwise. The fixture is not a learning initialization. Reuse is adopted for this qualified native application; the shared default remains off. Receipts are `operations/DiffusionPDE_Native_SSS_Action_Analysis_Attempt1.json` and `operations/DiffusionPDE_Native_SSS_NonzeroMultiplier_Action_Analysis_Attempt1.json`.

The first actual saved-configuration fresh-process recovery attempt failed correctly: all 188 differences were in partial `training_monitor` accumulators. Model, optimizer, RNG, controller and coupling matched, but resuming before epoch one found neither a column-definition file nor a completed history row and incorrectly chose legacy recording. This discarded saved sums/counts before the first reporting boundary. The failed attempt, its malformed append and original source capsule remain preserved; they are not reclassified as successful recovery.

The narrow repair admits ordered member-MSE recording when no completed history or definitions exist, then uses the existing strict checkpointed-partial-state checks. Populated legacy histories keep their original recording mode. Fresh-process tests reproduce the failure before the fix and match uninterrupted history/typed definitions after the fix, with progress enabled and disabled and both portable member-MSE and common-prefit profiles. Twenty focused monitor/recording tests and Ruff pass. A new immutable `DiffusionPDE_Static3pct_SSS_RecordingRecovery_R13_v2` capsule differs from release `d24d7a5` in exactly `training/monitoring.py`; the earlier capsule is unchanged. `operations/Native_FirstEpoch_Recording_Fix.patch` retains the source/test patch.

Sequence Attempt 2 completed in 676.306 enclosing seconds. The actual saved-configuration prefix-one/fresh-process append-one recovery matched all scientific state and partial monitor accumulators exactly, with no differences. Both updates precede the first reporting boundary; the corresponding typed-history append is covered by the fresh-process CPU tests above. The separate actual twelve-update native epoch emitted its declared typed history and first PNG/PDF loss/coherence curves. No earlier failed receipt was relabeled.

| Native complete-epoch measurement | Result |
|---|---:|
| Objective updates / batch / genuine members | 12 / 4 / 2 |
| Update work | 380.069 seconds |
| Complete reporting-epoch wall, including callbacks | 386.384 seconds |
| Callback/reporting work | 6.315 seconds |
| Enclosing worker / occupied GPU | 395.189 / 395.107 seconds |
| Peak allocated / reserved | 7.877 / 12.119 GiB |
| Denoiser calls | 5796 |

The first two updates had an inactive field branch; the remaining ten exercised the natural field penalty. The separately active-field fixture gives a conservative 35.289-second update after removing diagnostic-only extra reversals/transfers. Planning uses 429.782 seconds per epoch, including callbacks, rather than extrapolating the cheaper initial branch. No matched full-epoch reuse-speed claim is made.

The matched SOURCE VALIDATION100 bank completed in 180.353 occupied GPU seconds. Both own/common frozen observers scored all 100 saved rows with four workers/two threads each in 21.437 wall seconds (98.787 aggregate worker CPU seconds); the enclosing scoring process took 24.010 seconds. No additional inference or observer fitting was used for scoring. SOURCE pooled-member native-grid RMSE for CH4, CO, T, U_1 and p is respectively 0.00646304, 0.00495621, 195.311, 27.7211 and 4453.287 in declared dataset units (units metadata remains unknown). Own State/Scale/Shape fair scores are 0.366912/1.366498/3.893054; common frozen-observer scores are 0.301797/1.407895/2.310306. Complete attraction/separation/score rows and immutable cached predictions remain in the raw baseline; these SOURCE values are not a post-training benefit.

## Bounded native learning launch

`DiffusionPDE_Static3pct_J2_Native32_B4_Train100_TransferPilot_R13` launched at Unix `1796340766.7131274`, coordinator PID 399552, with runtime GPU selection outside the scientific contract. Its initial and maximum horizons are 100 reporting epochs, twelve updates per epoch, 4800 objective-bearing condition visits and 0.6 TRAIN-pass equivalents. The literal native source, original TRAIN observation law, 4096/rotating-512 risk support, own 16x64 Shape raster and static 3% TRAIN member-MSE allowance remain unchanged. Native32/J2, calibration, observation operator, static rather than progressive policy and exposure differences stay explicit in FFM comparisons.

The learning capsule is bound to commit `ecac50dbc0ece267fc87708150ca8365793eb86b` (release d24d7a5 plus the demonstrated recording fix). All 220 package files match the actual qualified v2 source exactly. Config SHA-256 is `2c5bc0270f3f6c0f13ca950bfb81482adcc0c0bf9c0cff9f7ebb6bde3e9e0d58`. The raw launch receipt is `operations/DiffusionPDE_Static3pct_J2_Native32_B4_Train100_Pilot_Attempt1_Launch.json`; the immutable code/config/budget manifests and workplan are adjacent. This records launch, not completed learning or a held-out improvement.

Known closed preparation/failed/qualification GPU work is 1.137345 hours. Unmeasured early launcher timers remain unknown, with a separate 0.25-hour planning reserve. Nominal 100-epoch learning is 11.9467 GPU-hours; a 20% margin gives 14.3361 hours. The conservative whole optional forecast, including those costs and a 600-second child-generation reserve, is **15.8901/24 GPU-hours**. Nominal 500-epoch learning alone is 59.7002 hours and is excluded. Each GPU worker is counted once; coordinator wall and CPU-only scoring are separate.

The driver will generate one raw epoch-100 VALIDATION100 bank and reuse it for physical native-grid field errors and complete declared own/common State/Scale/Shape A/R/S. Its SOURCE transforms are cached. Forecast child generation is 216.424 GPU seconds and CPU scoring/tail is 60 seconds, well below 20% of learning wall. Five-percent pooled-member RMSE retention is assessed per field on that native support, separately from TRAIN selected/complement member-MSE feedback. There is no blend/sweep, new FFM inference, full-population assessment, observer refit or TEST.

Luna `diffusion_source_prepare_monitor` owns launch verification, a first-history/curve check near launch+9 minutes, a useful exposure/cost milestone near +6 hours and terminal observations near +12 hours, revised from measured timing within the conservative +14.5-hour forecast. The primary does not poll. Curves remain first/every-ten-completed-epoch/review/pause/final, and recovery checkpoints remain run-owned. Stop and assess at epoch 100; no automatic extension. The required cached held-out assessment is pending, so no efficacy or architecture-ranking conclusion is made.

## Spatial budgets and downsampling

| Setting | Scientific and execution effect |
|---|---|
| `coherence.compute_budget.point_count` | Declares SSS scoring sites; native-grid models still execute their complete grid before gathering those sites. |
| `topology.geometry.grid_shape` | Changes the Shape raster observable; a coarse raster does not establish native topology equivalence. |
| `topology.geometry.raster_mapping: physical_cell_overlap_v1` | Uses declared physical cell overlap; do not combine it with the incompatible `antialias_downsample` or periodic switches. |
| `topology.filtration.smoothing_sigma` | Changes the observer's smoothing scale. |
| `evaluation.query_points: null` | Preserves full-grid native EDM generation. |
| `optimization.rollout_execution.checkpointing` | Changes activation retention/recomputation; preserve the endpoint law and qualify its finite-precision gradients. |
| `optimization.rollout_execution.native_endpoint_reuse` | Default-off same-update native graph reuse; qualify production-precision optimizer action before enabling it. |
| `model.train_microbatch_size` | Controls the native EDM base-loss backward path, not post-training rollout memory. |
| Optimization/coherence batch caps | Keep both caps consistent, measure actual memory/cost and record changed condition visits/exposure. |

Retain the pretrained model's dataset grid and observation operator. Choose scoring support and Shape resolution from the physical feature sizes and a matched resolution qualification. There is no universal `downsample: true` recommendation. Current `scalable_prefit.py` already supports structured sources through native microbatch-one generation followed by selected-query gathering; the separate cached Round-12 J1 risk fitter is intentionally point-model-specific.

## Checks performed

CPU tests used `phycoflow_env` with OMP/MKL/OpenBLAS threads bounded to two. The focused profile/runtime-horizon/ordered-recording/PI/EDM batch passed 56 tests; the expanded lifecycle/monitoring/warmup/recording/configuration batch passed 110 tests; the follow-up profile/direct-resume/fidelity-integration batch passed 15 tests. The later native-support/reuse/profile/fidelity batch passed 26 tests, and the common SOURCE fitting batch passed 15 tests. These batches overlap and are not summed as unique coverage. Touched training/configuration/test files pass Ruff. The root R13 audit owns the final repository-wide suite, portable publication checks and PR closeout.

The final conditional-State compatibility and numerical-contract batch passed 29 tests, including both known historical combinations, unchanged current roundtrip, exact historical value/member-gradient equivalence and strict unknown-identity rejection. Its three touched files pass Ruff. A separate raw CPU execution-worker fixture completed two production joint-executor updates for replay and native reuse; the saved family/per-field gradients, complete optimizer/controller state and two-update parameter displacement matched exactly. That worker check establishes the actual qualification harness, not the BF16 native application's qualification.

The durable CPU harness stores its source, own fitted references, runs and checkpoints in the DATA2 R13 cache. Its active combined field-penalty row also matched exactly, and a separate saved-configuration fresh-process resume matched the uninterrupted state, typed history, recording definitions, coupling, scalable and PI journals. `operations/DiffusionPDE_Durable_CPU_Action_RecordedSource.json` and `operations/DiffusionPDE_Durable_CPU_Recovery.json` retain the comparison receipts. A synthetic cached-assessment check matched the existing frozen observer's State and Scale exactly and Shape within `5.96e-8`, while reconstructing complete attraction/separation/score components; it is not a population model assessment.

Raw snapshots, scripts, complete per-attempt logs, failure receipts and timers remain under the DATA2-backed R13 campaign. Attempt 1 failed during eager KeOps import before the explicit CUDA initialization boundary; its enclosing launcher time is unavailable. Attempt 2 failed because user-site isolation hid `h5py` and has a measured 1.06-second launcher timer. The successful native executions retain both enclosing process timers and explicit CUDA-occupation clocks; no missing timer is represented as a measured zero.
