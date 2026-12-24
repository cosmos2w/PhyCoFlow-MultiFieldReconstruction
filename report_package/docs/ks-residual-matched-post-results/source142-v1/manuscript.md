KS residual: matched post-training development

21 coherence candidates, 21 distinct PDE candidates and 7 learning-rate Data controls. Every child spends 300 updates, with the same seven validation-MSE checkpoints. Stars identify selected strategies; the dashed line is the common 5% MSE safeguard.

Checkpoint and strategy selection used these validation ICs. Results and nominal paired intervals are development evidence conditional on one source; they do not establish fresh confirmation or independent-source generalization.

All candidates appear in the scatter and CSV, including failed safeguards and selected no-ops. If every candidate in a strategy fails, its minimum-MSE failure is retained. Frozen controls are shown in the table; interpolation is excluded from the candidate scatter. Equal search counts do not imply equal wall time or effective statistical complexity.

Native physical diagnostics and strategy comparisons

The derivative composite averages relative temporal-derivative and curvature squared errors on full trajectories. Target PDE/balance rows are numerical reference floors. Lower error is preferable; reducing a trained descriptor alone is not evidence of improved physical reconstruction.

Bootstrap: 10,000 paired IC resamples, seed 20260908, after averaging two draws within IC. Intervals omit checkpoint/strategy-selection uncertainty and source variability. No multiplicity adjustment or new numerical confirmation threshold is applied.

Optimization controls, combinations and costs

First-update memory checks are included in the fixed optimizer budget. Calibration is repeated per learning rate. Timers omit some setup/interruption work and are not allocated GPU-hours; cache reads are labeled separately. Eight denoiser calls per draw means 16 calls per evaluated IC. Measured inference latency is unavailable.

A uses distribution matching on 64 spatial points; B_SF uses native-grid lag/band spectra; C uses H0 topology on 64 points at 17 time slices, with a hard forward score and straight-through gradients. PDE uses the complete native KS residual with time derivatives from reconstructed trajectories. These objectives differ in information and resolution.

The source CPU audit found C activity in one of eight batches. Production GPU calibration and zero-gradient counts accompany the report. Activity does not establish usefulness. All 15 metrics and every specified contrast, including frozen controls, remain in the JSON/CSVs. Independent source replication and separately locked fresh confirmation remain required.
