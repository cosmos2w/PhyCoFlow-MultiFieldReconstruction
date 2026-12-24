# High-resolution Kolmogorov reconstruction study

Status: new study initiated 2026-09-05. The earlier pilot is preserved separately.

## Initiating goal and revised scope

The initiating question was whether global-distribution (A), cross-spectrum (B),
and topology (C) coherence terms, singly or combined, can match PDE-residual
post-training while improving the physical fidelity of sparse reconstructions.
The pilot established only narrow reconstruction/forecast parity for B; it did
not establish an additional benefit over data-only continuation.

The revised goal is a larger-data, higher-resolution reconstruction study with a
substantially stronger frozen diffusion source, a systematic coherence comparison,
and a new paper-style report. Forecasting is excluded. Claims will follow measured
results, not a presumed advantage of either PDE or coherence refinement.

## Execution plan and controls

1. Generate a separately named 256-square DNS corpus: 192 independent trajectories,
   split 128/32/32 by trajectory, with fresh seeds and training-only normalization.
   Store 61 snapshots over 30 time units after 40 time units of burn-in. Dataset
   generation must resume by completed trajectory batches without overwriting the
   pilot. Save DNS instantaneous velocity derivatives for the explicitly supervised
   PDE comparator; these are not model inputs.
2. Measure 256/512 solver and model feasibility. Verify timestep/resolution
   sensitivity on matched initial conditions and static turbulence statistics.
   A finer raster at the same Reynolds number does not imply higher-Re turbulence.
3. Strengthen the baseline with sufficient multiscale receptive field, periodic
   boundaries, observation-only spatial conditioning, longer native diffusion
   training, validation-selected weights, and reconstruction alignment before
   freezing. Measure gains on common held-out physical targets and observations;
   never compare unrelated dataset averages as proof of improvement.
4. Use 32 colocated velocity sensors for the primary fixed-information comparison;
   pressure remains unobserved. Additional sensor counts are labeled sensitivity
   tests, not silently easier replacements for the primary protocol.
5. Compare the immutable source, matched Data continuation, PDE, A/B/C, all pairs,
   and ABC. Explore fixed gradient-calibrated strengths and component variants.
   Increase coherence spatial coverage where feasible and label any coarse raster.
6. Select by validation vorticity relative error under a 5% MSE guardrail relative
   to Data. Record all arms, including failures. Freeze selected weights and
   comparisons before test evaluation; repeat selected comparisons across seeds.
7. Produce a separate manuscript-style report with abstract, methods, related work,
   data/refinement checks, learning curves, ablations, field/error maps, spectra,
   structure functions, uncertainty, limitations, and reproducibility instructions.

## Static evidence

Primary quantities are reconstruction MSE and vorticity relative error. Secondary
diagnostics include vorticity correlation, divergence, pressure-Poisson defect,
pressure fidelity/gauge, energy and enstrophy, palinstrophy, energy injection and
dissipation, energy spectra, and directional second/fourth-order increments.
Descriptor scores remain useful but do not substitute for these checks. Spatial
permutation/translation controls expose descriptor ambiguity. Frames from one
trajectory are not independent replicates. Practical margins are 5% MSE and 10%
vorticity-error degradation against PDE; added benefit over Data is a distinct
question. Small-sample uncertainty is not a general equivalence guarantee.

## Initial feasibility measurements

Synthetic native denoising forward/backward profiling (not accuracy results) with
a five-level, 4.08-million-parameter U-Net and batch four measured 0.0127 seconds
per update and 1.41 GiB peak allocation at 256 square; at 512 square, 0.0387 seconds
and 5.38 GiB. These omit data loading, optimizer, EMA, validation, and unrolled
post-training. DNS stepping measured 0.00108 seconds/batch step at 256 (batch 8)
and 0.00188 seconds at 512 (batch 4), over 20 short steps. Long-run stability and
full-workflow costs still require measurement.

## Literature anchors

- [DiffusionPDE](https://arxiv.org/abs/2406.17763): diffusion priors for partially
  observed PDE problems. The repository adapter is a local implementation, not a
  reproduction of the paper's exact architecture or published benchmark scores.
- [Guiding diffusion models to reconstruct flow fields from sparse data](https://arxiv.org/html/2510.19971v2):
  observation guidance and physical training are relevant comparators. Its masked
  diffusion and conflict-free training are not automatically reproduced by ordinary
  conditional denoising or a weighted sum of our coherence terms.
- [Elucidating the design space of diffusion-based generative models](https://arxiv.org/abs/2206.00364):
  motivates treating training, conditioning, and sampling choices explicitly rather
  than attributing a stronger baseline to coherence post-training.

The existing Flow-OPD assessment remains relevant, but multi-teacher distillation
is optional and must be named separately if implemented. No external submission,
publication, or unsupported positive finding is implied by a paper-style report.

## Resolved implementation details and additional ablations

The full 256-square corpus and matched 12-trajectory 512-square/half-timestep
reference corpora are generated. Large artifacts are stored under
`/scratch/zituoc/phycoflow-scaleup.lG3n7e`; see `kolmogorov-scaleup-storage.json`.
Home quota, not filesystem capacity, prevented storing the expanded corpus here.
The failed partial file was preserved in scratch and excluded from all data use.

The native baseline budget is 24,000 updates followed by 1,500 reconstruction-only
alignment updates before freezing. The 28-trajectory control uses the same budget,
architecture and reference normalization. The new model has a five-level periodic
U-Net, observation-only Gaussian context in physical coordinates, consistent noisy
sensor conditioning during DDIM, and EMA/raw checkpoint selection on validation.
Short-run native checkpoints are retained as learning-curve controls.

The coherence grid is 32 square (spectrally low-pass resampled); C uses all three
fields and all pairs, with one fibered line per pair. Beyond all family combinations,
component ablations will isolate A's marginal component, add B's existing band-energy
component, and isolate C's self component. A further hypothesis is to augment A with
full-grid vorticity-distribution matching, both alone and alongside B/C. This is a
kinematically informed application of the same distribution family, not an extra PDE
residual or a claim of entirely physics-free learning. Vorticity placement error,
divergence and pressure compatibility remain distinct from matching its histogram.
These variants are declared before any coherence efficacy measurements or test use.

## Completed baseline and audit evidence

Both seed-142 source runs completed 24,000 native plus 1,500 alignment updates.
On the fixed validation set, full-grid MSE is 0.13520 with 128 training trajectories
and 0.13718 with 28. More training trajectories provide only a modest gain in this
matched-budget comparison; the overall source redesign is the major improvement.
At common 64-grid Fourier support and identical physical sensors, the legacy
source has MSE 0.28186 and vorticity relative error 0.80778, versus 0.13514 and
0.45906 for the new frozen source. These are validation results, not test claims.
The new source still has significant full-grid divergence/pressure defects.

The training-only 12-initial-condition refinement audit finds mean relative
velocity/vorticity discrepancies of 4.10e-4/7.88e-4 when halving the time step,
and 2.26e-8/9.41e-7 for the matched 256/512 grid comparison at the smaller step.
The mean energy spectrum discrepancy of a quarter-domain x-translation is about
8.5e-17 despite vorticity placement error 1.335. The finite-time ensemble is not
asserted to be fully stationary: mean kinetic energy rises from 0.644 to 0.682.

The original seven combinations and five variants produce 27 children including
Data and the two PDE strengths. Within-arm checkpoint selection is validation
MSE; across-arm selection uses the predeclared vorticity/MSE rule. Independently
initialized source repetitions use seeds 143 and 144, with selected arm identities
and strengths frozen from seed-142 validation before any new test comparison.

Latest validation status: all 33 Kolmogorov regression tests and the separate
diffusion-v-parameterization regression test passed (both XML records in the
report directory). A broad repository test run exposed two unrelated
GL-RBF-CQ point-cloud failures because the optional `pykeops` backend is absent;
no fallback backend was silently substituted and no unrelated model was changed.

Seed 144 uses explicitly configured CPU-staged corpus storage (`--cpu-storage`)
to allow another independent source run within GPU memory. The same full corpus
is held in CPU RAM and only selected batches are transferred to the GPU. A
GPU-backed equality test checks identical targets, sensor values/locations,
query grids and instantaneous PDE labels against the original resident loader
for three fixed random schedules. This changes storage, not the model, training
objective, observations or statistical split.

## Exploratory Fourier extension (declared after partial validation, before test use)

The original single-term validation results show nearly unchanged common-64
vorticity error but worse full-256 defects than PDE post-training. This motivates
a bounded, explicitly adaptive extension, not a retroactive change to the original
27-arm protocol: add `B_fourier` and `ABC_fourier`, each at strengths 0.1 and 1,
under `post_fourier_v1/`, with the same frozen parent, 200 updates, learning rate,
retention loss and stochastic schedule.

`B_fourier` compares full-grid log auto-power (floor 1e-12 in model units) and
complex normalized cross-spectra. Phase comparison is restricted to reference
field pairs whose per-mode powers exceed 1e-8 of their respective maximum power,
and the absolute floor; zero modes are excluded. The two components are averaged.
`ABC_fourier` averages calibrated A, B_fourier and C. These terms require paired
training fields and periodic geometry, but no PDE coefficients or temporal labels.

Motivation: phase-blind coherence cannot distinguish velocity modes with the
correct incompressible relative sign from modes with the wrong sign. For physical
velocity spectral covariance C(k), mean squared divergence at mode k is
k-transpose C(k) k. Thus matching complex covariance has a direct kinematic
interpretation, while translation invariance still prevents it from identifying
the correct field without observation/fidelity constraints. The implemented
floors and support restrictions mean this is not an exact hard constraint.

The final validation selection may compare these four additional candidates, but
the best original seven-family-combination candidate will also be retained for
the replicated test. The report must label this as validation-driven method
development, not part of a prospectively frozen 31-arm experiment. Test trajectories
remain untouched during this extension's design and training.

## Frozen comparison

All 27 original-protocol children and four adaptive Fourier children completed.
The immutable primary decision is
`/scratch/zituoc/phycoflow-scaleup.lG3n7e/scale256_seed142/post_v1/selection.json`.
Validation selected `B_fourier_w0.1` against `PDE_w1` and `Data`.
Their full-grid vorticity relative errors are 0.48645, 0.48449 and 0.51871,
respectively. The predeclared-protocol choice is `ABC_omega_w1` and the
original-family choice is `ABC_w1`; both select the unchanged source in seed 142.
Ties among unchanged-source arms are not evidence that the named combination
outperformed another no-op arm.

These exact five child identities are carried into source-seed repetitions 143
and 144. No new strengths, objectives or checkpoint-selection rules are introduced
after opening test results. Static characterization uses the first test trajectory,
middle frame and first draw for its example figure, without visual cherry-picking.

## Completion and measured outcome

All three source seeds (142, 143, 144) completed the fixed held-out follow-up.
Each has Base, Data, selected PDE, selected Fourier, original-family and
predeclared-protocol comparisons on 32 trajectories × three frames × two draws.
The primary seed additionally has the matched legacy comparison and full field/
descriptor characterization. The earlier pilot remains unchanged.

The new frozen source reduces primary-seed matched-grid test MSE by 58.9% and
vorticity error by 46.8% versus the legacy model. Across all three seeds,
Fourier coherence has MSE 0.111161 and vorticity error 0.468624, compared with
0.111431 / 0.465992 for PDE and 0.111298 / 0.489575 for Data continuation.
The Fourier-versus-PDE upper 95% interval endpoints are +0.44% MSE and +1.83%
vorticity error, within the 5% / 10% non-inferiority margins. Against Data,
vorticity error decreases 4.28% (95% interval: 2.44–6.18% reduction).

Physical improvements are qualified: divergence and pressure defects decline,
but enstrophy error increases versus Data. Fourier post-training improves
vorticity only modestly versus the already strengthened Base (2.38% mean
reduction), rather than delivering the large source-development MSE gain.
Both selected original/predeclared arms are no-ops in every repetition.

The completed paper-style report and figures are under
`docs/kolmogorov-scaleup-results/`. It includes source/audit/experiment-record
copies, per-sample CSVs, test intervals and provenance hashes. The approximately
25 GiB of datasets and checkpoints remain in scratch; permanent retention still
requires an archival arrangement. No forecasting or external submission occurred.
