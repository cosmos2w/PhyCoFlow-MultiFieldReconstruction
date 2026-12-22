# Turbulent combustion post-training TRAIN exposure audit

Audit date 2026-12-22. This snapshot supports retraining decisions for the 8,000-frame combustion TRAIN split.
Nine directly registered runs and 26 additional formal attempt directories used twelve updates per epoch and logged 48–384 frame visits per epoch, equivalent to 0.60%–4.80% of TRAIN.
The table lists stored attempts and preserved continuation segments. Repeated run IDs or named aliases can share a checkpoint lineage.

## How to read the table

- Run paths are relative to `cases/turbulent_combustion/runs/02_Posttrained/`. Local aliases and the underlying attempts both appear where they help locate the evidence.
- Batch caps and update budgets come from each `resolved_config.yaml`. The denominator comes from `artifacts/split_manifest.json`. The frame count is the sum of sample IDs over the first complete accepted update block in `metrics/training_coupling.jsonl`.
- TRAIN share measures frame visits per reporting epoch. For the affected runs, `full_pass` streams shuffled TRAIN frames continuously across reporting boundaries. A dataset-pass tail can shorten a batch. Spatial score sites, conditional members, SOURCE calibration frames and validation panels do not contribute to the frame count.
- The retraining reference is 800 frames per epoch. The new combustion template draws a fresh subset of 800 distinct TRAIN frames each epoch, with 12 updates and training and coherence batch caps of 67. Use the exact case and attempt identity when planning a replacement.

## Directly registered runs below 10%

| Registered entry | Attempt ID | Train batch | Coherence batch | Updates per epoch | TRAIN frame visits | TRAIN share | Share of the 800-frame target | Logged update range |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `DiffusionPDE_EDM_EMA1400_Native32_MemberMSE03` | `20261219T015321Z_6e8193a9` | 4 | 4 | 12 | 48 | 0.60% | 6% | 1–12 |
| `DiffusionPDE_EDM_EMA1400_Native32_MemberDispersionFloor_Epoch100` | `20261220T175252Z_096e8cb5` | 4 | 4 | 12 | 48 | 0.60% | 6% | 1–12 |
| `VoronoiCNN_Paired_SOURCE_Transfer` | `20261221T185047Z_206a4da7` | 12 | 12 | 12 | 144 | 1.80% | 18% | 1–12 |
| `DeepONet_Live5000_Paired_Fidelity_To_Epoch2000` | `20261219T010602Z_b812caf8` | 16 | 16 | 12 | 192 | 2.40% | 24% | 6001–6012 |
| `MIMONet_Live5000_Paired_Fidelity_To_Epoch2000` | `20261219T021937Z_045bcd80` | 16 | 16 | 12 | 192 | 2.40% | 24% | 6001–6012 |
| `GeoFNO_Live2580_CO_Stronger_PI` | `20261217T160508Z_b6813851` | 16 | 16 | 12 | 192 | 2.40% | 24% | 1–12 |
| `MLP_RBF_Temperature256_Live5000_Paired_Fidelity_Epoch2000` | `20261220T131005Z_9163fc17` | 16 | 16 | 12 | 192 | 2.40% | 24% | 1–12 |
| `MIMONet_Paired_SOURCE_Transfer` | `20261221T164515Z_24a8d6fb` | 16 | 16 | 12 | 192 | 2.40% | 24% | 1–12 |
| `FFM_Paired_SOURCE_Transfer` | `20261221T164516Z_98e57935` | 32 | 32 | 12 | 384 | 4.80% | 48% | 1–12 |

## Additional formal attempts with twelve updates

These include original baselines, retained controls and continuation branches.

| Run path | Train batch | Coherence batch | Updates per epoch | TRAIN frame visits | TRAIN share | Share of the 800-frame target | Logged update range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `_Campaigns/DiffusionPDE_EDM_Native32/runs/formal/HalfLR_AfterCalibration/20261219T164224Z_9ca1c102` | 4 | 4 | 12 | 48 | 0.60% | 6% | 1–12 |
| `_Campaigns/Paired_Source_Posttraining_Transfer/runs/formal/VoronoiCNN_AdamW_Beta080_Paired_SOURCE_Exact_Fit_Reuse/20261221T210429Z_9cbe1409` | 12 | 12 | 12 | 144 | 1.80% | 18% | 1–12 |
| `_Campaigns/DeepONet_PointQuery/runs/formal/Continuation_Epoch500/Continuation_Epoch500-20261218T212957Z-dj4Irw/20261218T205604Z_9463c9d4` | 16 | 16 | 12 | 192 | 2.40% | 24% | 1–12 |
| `_Campaigns/DeepONet_PointQuery/runs/formal/Feasible_Continuation/Feasible_Continuation_Recovery-20261218T210910Z-QqOwYq/Epoch001/20261218T205604Z_9463c9d4` | 16 | 16 | 12 | 192 | 2.40% | 24% | 1–12 |
| `_Campaigns/DeepONet_PointQuery/runs/formal/Feasible_Continuation/Feasible_Continuation_Recovery-20261218T210910Z-QqOwYq/Epoch010/20261218T205604Z_9463c9d4` | 16 | 16 | 12 | 192 | 2.40% | 24% | 1–12 |
| `_Campaigns/DeepONet_PointQuery/runs/formal/Feasible_Continuation/Feasible_Continuation_Selection-20261218T210445Z-XeXyUr/Epoch010/20261218T205604Z_9463c9d4` | 16 | 16 | 12 | 192 | 2.40% | 24% | 1–12 |
| `_Campaigns/DeepONet_PointQuery/runs/formal/Gentler_PI_MemberMSE03/20261218T131847Z_9bf1896e` | 16 | 16 | 12 | 192 | 2.40% | 24% | 1–12 |
| `_Campaigns/DeepONet_PointQuery/runs/formal/MemberMSE03/20261218T052936Z_d7375e79` | 16 | 16 | 12 | 192 | 2.40% | 24% | 1–12 |
| `_Campaigns/DeepONet_PointQuery/runs/formal/Optimizer_Only_Study/Optimizer_Only_Study-20261218T152139Z-aSmve9/Half_Model_LR/20261218T153718Z_d59b7b1e` | 16 | 16 | 12 | 192 | 2.40% | 24% | 1–12 |
| `_Campaigns/DeepONet_PointQuery/runs/formal/Optimizer_Only_Study/Optimizer_Only_Study-20261218T152139Z-aSmve9/Standard_PI_Control/20261218T152454Z_d6c918ce` | 16 | 16 | 12 | 192 | 2.40% | 24% | 1–12 |
| `_Campaigns/DeepONet_PointQuery/runs/formal/Optimizer_Only_Study/Optimizer_Only_Study-20261218T152139Z-aSmve9/Stronger_Proportional_PI/20261218T154949Z_6c8bd323` | 16 | 16 | 12 | 192 | 2.40% | 24% | 1–12 |
| `_Campaigns/DeepONet_PointQuery/runs/formal/Paired_Source_PI/Paired_Field_Continuation-20261218T194532Z-cXv4Yq/20261218T195049Z_8e60edcd` | 16 | 16 | 12 | 192 | 2.40% | 24% | 1–12 |
| `_Campaigns/DeepONet_PointQuery/runs/formal/Source_Retraction/Source_Retraction_Recovery-20261218T204815Z-hq3s6A/20261218T204821Z_498a0559` | 16 | 16 | 12 | 192 | 2.40% | 24% | 1–12 |
| `_Campaigns/DeepONet_PointQuery/runs/formal/Source_Retraction/Source_Retraction_Step_Control-20261218T205558Z-a7QPqs/20261218T205604Z_9463c9d4` | 16 | 16 | 12 | 192 | 2.40% | 24% | 1–12 |
| `_Campaigns/DeepONet_PointQuery/runs/formal/Stronger_Integral_PI/Integral_PI_Continuation-20261218T185806Z-GuroDZ/20261218T190037Z_5673e02f` | 16 | 16 | 12 | 192 | 2.40% | 24% | 1–12 |
| `_Campaigns/DeepONet_PointQuery/runs/formal/Velocity_PI_Epoch300/Velocity_PI_Epoch300-20261218T175438Z-WuHg2V/20261218T175642Z_44f43179` | 16 | 16 | 12 | 192 | 2.40% | 24% | 1–12 |
| `_Campaigns/Fidelity_Feedback_Cross_Backbone/runs/formal/DeepONet_Paired_Fidelity_Margin/20261219T010602Z_b812caf8` | 16 | 16 | 12 | 192 | 2.40% | 24% | 6001–6012 |
| `_Campaigns/Fidelity_Feedback_Cross_Backbone/runs/formal/DeepONet_Paired_LowerLR/20261218T233755Z/20261218T233758Z_c4f48681` | 16 | 16 | 12 | 192 | 2.40% | 24% | 1–12 |
| `_Campaigns/Fidelity_Feedback_Cross_Backbone/runs/formal/DeepONet_Paired_Velocity_Margin/20261219T012615Z_b0a42193` | 16 | 16 | 12 | 192 | 2.40% | 24% | 7201–7212 |
| `_Campaigns/Fidelity_Feedback_Cross_Backbone/runs/formal/MIMONet_Paired_LowerLR/20261219T002638Z/20261219T002642Z_4a03dd6b` | 16 | 16 | 12 | 192 | 2.40% | 24% | 1–12 |
| `_Campaigns/Fidelity_Feedback_Cross_Backbone/runs/formal/MIMONet_Paired_Reference/20261218T235301Z/20261218T235304Z_8a6e77b4` | 16 | 16 | 12 | 192 | 2.40% | 24% | 1–12 |
| `_Campaigns/GeoFNO_NativeGrid/runs/formal/MemberMSE03/20261217T032827Z_a7dde4d2` | 16 | 16 | 12 | 192 | 2.40% | 24% | 1–12 |
| `_Campaigns/GeoFNO_NativeGrid_LowerLR/runs/formal/LowerLR_MemberMSE03/20261217T150649Z_49520d04` | 16 | 16 | 12 | 192 | 2.40% | 24% | 1–12 |
| `_Campaigns/MIMONet_PointIndex256T/runs/formal/MemberMSE03/20261218T213116Z_a1c876db` | 16 | 16 | 12 | 192 | 2.40% | 24% | 1–12 |
| `_Campaigns/Paired_Source_Posttraining_Transfer/runs/formal/MIMONet_Epoch300_Recorded_Velocity_Margin/20261221T201349Z_7ae42a7e` | 16 | 16 | 12 | 192 | 2.40% | 24% | 3601–3612 |
| `_Campaigns/Paired_Source_Posttraining_Transfer/runs/formal/MIMONet_Epoch300_Tighter_Velocity_Margin/20261221T201350Z_885a2ddc` | 16 | 16 | 12 | 192 | 2.40% | 24% | 3601–3612 |

## Other recorded low-exposure budgets

The LatentFM runs and EDM batch-qualification arms used the update counts shown below.

| Run path | Train batch | Coherence batch | Updates per epoch | TRAIN frame visits | TRAIN share | Share of the 800-frame target | Logged update range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `_Campaigns/LatentFM_Global_Stage1_SSS/runs/formal/LatentFM_FreshGuarded_Epoch5000_FieldConstrained_SSS/20261215T003710Z_0e9dca24` | 1 | 1 | 24 | 24 | 0.30% | 3% | 1–24 |
| `_Campaigns/LatentFM_Global_Stage1_SSS/runs/formal/LatentFM_Global_Stage1_FieldConstrained_SSS/20261214T021832Z_3b4eec88` | 1 | 1 | 24 | 24 | 0.30% | 3% | 1–24 |
| `_Campaigns/DiffusionPDE_EDM_Native32/runs/formal/Batch_Qualification/batch-qualification-20261219T015626Z-5cTx4a/Batch12/20261219T022635Z_c6be8c5a` | 12 | 12 | 4 | 48 | 0.60% | 6% | 1–4 |
| `_Campaigns/DiffusionPDE_EDM_Native32/runs/formal/Batch_Qualification/batch-qualification-20261219T015626Z-5cTx4a/Batch16/20261219T023538Z_b4ff8033` | 16 | 16 | 3 | 48 | 0.60% | 6% | 1–3 |
| `_Campaigns/DiffusionPDE_EDM_Native32/runs/formal/Batch_Qualification/batch-qualification-20261219T015626Z-5cTx4a/Batch8/20261219T021812Z_57c1949c` | 8 | 8 | 6 | 48 | 0.60% | 6% | 1–6 |

## Twelve-update qualification and replay records

These measured execution or optimizer actions over bounded segments.

| Run path | Train batch | Coherence batch | Updates per epoch | TRAIN frame visits | TRAIN share | Share of the 800-frame target | Logged update range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `_Campaigns/DiffusionPDE_EDM_Native32/runs/qualification/Shared_Epoch10_Calibration/20261219T153018Z_57be6cea` | 4 | 4 | 12 | 48 | 0.60% | 6% | 1–12 |
| `_Campaigns/Paired_Source_Posttraining_Transfer/runs/qualification/VoronoiCNN_Epoch100_AdamW_Action_Replay/20261221T200810Z_d5054f21` | 12 | 12 | 12 | 144 | 1.80% | 18% | 1201–1212 |
| `_Campaigns/Paired_Source_Posttraining_Transfer/runs/qualification/MIMONet_Epoch100_Recorded_Velocity_Margin/20261221T183517Z_a7be04a5` | 16 | 16 | 12 | 192 | 2.40% | 24% | 1201–1212 |
| `_Campaigns/Paired_Source_Posttraining_Transfer/runs/qualification/MIMONet_Epoch100_Tighter_Velocity_Margin/20261221T183518Z_31841563` | 16 | 16 | 12 | 192 | 2.40% | 24% | 1201–1212 |

## Archived runs for reference

The retired batch-12 Voronoi pair and the earlier registered Round 13 EDM diagnostic endpoint are preserved here for lineage comparisons.

| Run path | Train batch | Coherence batch | Updates per epoch | TRAIN frame visits | TRAIN share | Share of the 800-frame target | Logged update range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `../03_Archive/Coherence_Adaptive_Repair/Diagnostic_Endpoints/DiffusionPDE_EDM_Native32_Round13_Epoch100/run` | 4 | 4 | 12 | 48 | 0.60% | 6% | 1–12 |
| `_bk/Voronoi_CNN_Epoch2000_Default_vs_Data_Loss_B12/runs/formal/Paired_SOURCE_SSS_Default/20261222T162836Z_35fdb74a` | 12 | 12 | 12 | 144 | 1.80% | 18% | 1–12 |
| `_bk/Voronoi_CNN_Epoch2000_Default_vs_Data_Loss_B12/runs/formal/Paired_SOURCE_SSS_With_Data_MSE/20261222T162836Z_e7bb9824` | 12 | 12 | 12 | 144 | 1.80% | 18% | 1–12 |

## Runs near the 10% reference

The B64 controls used 768 frames per displayed epoch. The replacement Voronoi pair used 804 on the first epoch and averages 800 across its continuous sampling cycle.

| Run path | Train batch | Coherence batch | Updates per epoch | TRAIN frame visits | TRAIN share | Share of the 800-frame target | Logged update range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `03_Archive/Coherence_Adaptive_Repair/_Campaign/round_11/runs/formal/Progressive100_MemberMSE03_BaseShape/20261130T043329Z_d121ec0e` | 64 | 64 | 12 | 768 | 9.60% | 96% | 1–12 |
| `03_Archive/Coherence_Adaptive_Repair/_Campaign/round_12/runs/formal/FFM_Progressive100_MemberMSE03_BaseShape_Continue1500to2000_R12/20261202_Exact1500_Continuation_v1` | 64 | 64 | 12 | 768 | 9.60% | 96% | 1–12 |
| `03_Archive/Coherence_Adaptive_Repair/_Campaign/round_12/runs/formal/Senseiver_Progressive100_MemberMSE03_BaseShape_R12/20261202T105848Z_8e0157ec` | 64 | 64 | 12 | 768 | 9.60% | 96% | 1–12 |
| `_Campaigns/FFM_Coverage_Smooth_Euler/runs/formal/MemberMSE03/20261216T182232Z_78271328` | 64 | 64 | 12 | 768 | 9.60% | 96% | 1–12 |
| `_Campaigns/Theory_Repair/Round_01/runs/formal/FFM_Coverage_Exhaustive_Additive_Scale/20261211T154513Z_1c850dbc` | 64 | 64 | 12 | 768 | 9.60% | 96% | 18001–18012 |
| `_Campaigns/Theory_Repair/Round_01/runs/formal/Senseiver_Exhaustive_Additive_Scale/20261211T154504Z_e774af03` | 64 | 64 | 12 | 768 | 9.60% | 96% | 6001–6012 |
| `_Campaigns/Voronoi_CNN_Epoch2000_Default_vs_Data_Loss_Train10pct/runs/formal/Paired_SOURCE_SSS_Default/20261222T170015Z_8895ac81` | 67 | 67 | 12 | 804 | 10.05% | 100.5% | 1–12 |
| `_Campaigns/Voronoi_CNN_Epoch2000_Default_vs_Data_Loss_Train10pct/runs/formal/Paired_SOURCE_SSS_With_Data_MSE/20261222T170015Z_759c7d08` | 67 | 67 | 12 | 804 | 10.05% | 100.5% | 1–12 |

## Attempts with no verified complete update block

These configured attempts did not supply a complete accepted update block for the exposure calculation.

- `_Campaigns/DeepONet_PointQuery/runs/formal/Source_Retraction/Source_Retraction-20261218T204300Z-svVNn3/20261218T204622Z_4da69cb6`
- `_Campaigns/Fidelity_Feedback_Cross_Backbone/runs/formal/MIMONet_Paired_Reference/20261218T233755Z/20261218T235150Z_adc5a8dd`
- `_Campaigns/GeoFNO_NativeGrid/runs/formal/MemberMSE03/20261217T032656Z_a7dde4d2`
- `_Campaigns/Paired_Source_Posttraining_Transfer/runs/formal/VoronoiCNN_AdamW_Beta080_Paired_SOURCE/20261221T205932Z_2c62a711`
