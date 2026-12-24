# Cost provenance for canonical reconstruction studies

PhyCoFlow | Completed-phase snapshot, 2026-09-08 UTC | Overall research goal unfinished

This snapshot covers 674 completed source/post-training phases with 42.12 recorded phase-hours. It lists 0 further declared phases without completion records at observation time. Phase-hours sum overlapping process timers; they are neither allocated GPU-hours nor a controlled training-speed comparison. Evaluation, data generation and several setup costs remain outside these timers.

## 1. Completed phase ledger

![Recorded completed-phase costs](recorded_phase_costs.png)

| Case / category | Runs | Updates spent | Selected zero | Phase-hours |
| --- | --- | --- | --- | --- |
| brusselator / direct posttraining | 61 | 18,300 | 16 | 4.870 |
| brusselator / source acquisition | 13 | 56,000 | 0 | 3.734 |
| kolmogorov / direct posttraining | 260 | 52,000 | 42 | 7.510 |
| kolmogorov / ensemble posttraining | 35 | 7,000 | 0 | 3.202 |
| kolmogorov / mechanism ablation | 139 | 27,800 | 0 | 2.350 |
| kolmogorov / source acquisition | 10 | 127,500 | 0 | 4.239 |
| kolmogorov / specialist student | 20 | 4,000 | 1 | 0.710 |
| ks / component ablation | 14 | 4,200 | 1 | 1.382 |
| ks / direct posttraining | 61 | 18,300 | 1 | 5.702 |
| ks / source acquisition | 10 | 47,500 | 0 | 5.099 |
| ks_residual / direct posttraining | 49 | 14,700 | 1 | 1.850 |
| ks_residual / source acquisition | 2 | 9,500 | 0 | 1.469 |

The 62 zero-update selections still consumed 14,300 optimizer updates and 2.858 recorded phase-hours. Step-zero output is retained as a no-op outcome, but the search that selected it was not free.

Scope: the authenticated 622-phase v2 snapshot plus 49 completed KS residual matched-search candidates and three Brusselator sampler-alignment phases. Earlier KS residual Native/Base and shared Brusselator source acquisition are already counted; zero-update imports add no training phase. Other historical datasets and diagnostics are outside this inventory. No missing completion record is interpreted as evidence that a worker stopped.

## 2. Specialist acquisition and reuse

The recorded OPD cohort has 20 student runs across source seeds 142-144. Their 16 distinct additional teacher runs cost 1863.0 recorded seconds. Summing acquisition separately for every student route gives 3689.5 seconds and double-counts reused teachers. Shared Base acquisition is already in the source category. All teacher acquisition is already included in direct post-training, so neither teacher total should be added to the phase-ledger total.

| Source-142 student | Student seconds | Additional teachers, seconds | Teacher updates spent | Teacher selected updates |
| --- | --- | --- | --- | --- |
| A | 69.0 | 109.6 | 200 | 150 |
| AB | 87.1 | 213.6 | 400 | 150, 150 |
| ABC | 80.4 | 378.3 | 600 | 150, 150, 150 |
| ABC_fourier | 68.8 | 432.9 | 600 | 150, 150, 150 |
| AC | 72.3 | 274.3 | 400 | 150, 150 |
| B | 79.9 | 104.0 | 200 | 150 |
| BC | 116.2 | 268.8 | 400 | 150, 150 |
| B_fourier | 117.7 | 158.6 | 200 | 150 |
| Base | 88.9 | 0.0 | 0 | shared Base |
| C | 68.8 | 164.8 | 200 | 150 |
| Data | 68.5 | 119.3 | 200 | 150 |
| PDE | 79.6 | 111.6 | 200 | 150 |

Each non-Base teacher in this source-142 table ran 200 updates even though its selected checkpoint is at update 150. The historical OPD table headed "Teacher steps" reports selected checkpoint steps. It must not be read as teacher optimization expenditure. Teacher hashes and recorded acquisition seconds were matched against each saved student identity and current teacher completion record.

The adaptation uses frozen endpoint-trained teachers and local transition-KL student updates. It changes the optimization path, weight-decay convention and acquisition cost relative to direct endpoint training. Equal student update counts and equal inference calls therefore do not establish equal end-to-end compute. These cost records do not turn the observed negative/mixed OPD reconstruction findings into a speed or accuracy advantage.

Timing boundaries were inspected in canonical_extension/training.py, canonical_extension/post.py and kolmogorov/scale_opd.py. Timers include in-loop checkpoint validation and checkpoint I/O; they start after initial selection validation/model setup. Direct calibration, final physical evaluation, report rendering, allocation waiting and unsaved interrupted work are excluded. Historical interrupted BC work after its last saved checkpoint may be missing from the accumulated timer.

## 3. Inference calls and remaining measurement gaps

| Method / setting | Calls per draw | Calls per evaluated IC |
| --- | --- | --- |
| Archived Kolmogorov / 8-step | 8 | 48: three frames, two draws |
| KS residual matched / 8-step | 8 | 16: full trajectory, two draws |
| Brusselator / 8-step | 8 | 48: three frames, two draws |
| Brusselator Align32 / 32-step | 32 | 192: three frames, two draws |
| KS Fourier/cubic interpolation | 0 denoiser calls | Interpolation work still has a cost |

Calls are specified by the sampler and evaluation contracts, not measured latency. OPD students reuse the eight-step inference sampler without teacher inference. Smoothing retains the underlying denoiser calls and adds Fourier filtering. Residual diffusion also computes its observation-derived interpolant. Grid shape, model size, batch size, memory and preprocessing differ, so call counts cannot substitute for a matched hardware latency benchmark.

The completed Brusselator trial spent 49,500 training batch forward calls for 1500 updates at 32 steps, 13,500 for 1500 at eight steps, and 49,500 for 5500 at eight steps. These include one native-loss forward per update but exclude selection validation and backward work. The long control selected update 3250 after all 5500 updates and had 23 checkpoint opportunities versus seven for each short arm. All three completed training timers are included in source acquisition above.

Required additions before complete campaign cost claims: data generation and numerical audits; descriptor calibration and training-only audits; validation-search and final-evaluation wall time; pipeline/report work; interruption losses; peak memory and matched inference latency/throughput. Record these separately rather than manufacturing a total from incomplete timers. A future controlled benchmark should use the same authorized hardware, warmed-up models, fixed sensor inputs, batch/draw counts and synchronization around the measured region.

## 4. Verification and reproducibility

The extension authenticates the immutable v2 snapshot and its inputs, then checks all 52 added completion records, budgets and checkpoint digests against the completed study reports. Earlier checkpoints are retained as the v2 observation, not rehashed by this extension. Historical Kolmogorov completion records generally lack stored best-checkpoint digests; their snapshot hashes do not independently prove historical immutability. The renderer rechecks archived-input checksums and reconciles all 674 phase rows, group sums and teacher deduplication against raw snapshots.

Extension observation interval: 2026-09-08T16:43:19.029819+00:00 through 2026-09-08T16:43:19.952973+00:00. Earlier records retain their v2 observation provenance. The separate allocation-v3 inventory records 27.285278 allocated H100-hours across four named completed jobs; it overlaps this phase ledger and must not be added. Neither inventory measures active GPU time, monetary charges or all historical campaign costs.

Reproduce with the repository virtual environment: python docs/cross-canonical-cost-results/render_v3.py --snapshot docs/cross-canonical-cost-results/v3 --output /tmp/phycoflow-cost-report-v3. Use a fresh output directory. Complete coverage of this declared ledger does not establish completion of the overall research goal.

