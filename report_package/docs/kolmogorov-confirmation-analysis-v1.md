# Approved Kolmogorov confirmation analysis

The September 7 approval resolves the integral-error margin at **10%**, using
the upper endpoint of a two-sided 95% paired crossed-bootstrap interval and a
strict inequality. The historical analysis draft is preserved; its pending-choice
language is superseded by `kolmogorov-confirmation-approval-v1.json` and this
version. The authoritative execution lock is the separately generated JSON binding
the exact analysis implementation, checkpoints, datasets and conditions. This
Markdown document alone is not a release of fresh outcomes.

## Initiating objective and ordered claims

PhyCoFlow proposes data-driven A/B/C post-training to improve physical sparse
reconstruction beyond matched Data continuation, and tests comparability to
explicit PDE supervision on canonical systems. Success on these systems would
support proceeding to complex unknown-PDE applications; it would not establish
their success in advance. Forecasting and `kl_only` remain deferred.

1. **Usefulness:** frozen best coherence B versus Data: native-vorticity relative-L2
   error upper relative-change bound below zero; normalized MSE below +5%;
   enstrophy relative error and dissipation absolute error each below +10%.
   Every source must have an actual nonzero-update B checkpoint. Report B versus
   Base too, without treating a no-op or a favorable source subset as refinement.
2. **PDE comparability:** conditional on claim 1, the same B versus **both** selected
   PDE-assisted and snapshot-only PDE: MSE upper bound below +5% and native-vorticity
   error upper bound below +10%. This is endpoint-specific non-inferiority, not
   equality, equivalence, or an assertion that PDE supervision is always best.
   Retain PDE versus Data and Base effects, including adverse integral quantities.
3. **ABC increment:** conditional on claims 1 and 2, ABC versus the fixed best single
   B and best pair AB: vorticity upper bound below zero, MSE below +5%, both integral
   errors below +10%, and nonzero ABC updates on every source. An ABC benefit over
   Base or Data alone does not establish incremental three-family necessity.

All requirements within a claim must pass. Undefined ratio bounds fail a gate.
Compute and disclose the later numerical comparisons even if an earlier gate
fails. No choice of a favorable endpoint, comparator, source or checkpoint is
allowed after confirmation. Failure of claim 3 does not itself prohibit extension
to Brusselator/KS if claims 1 and 2 pass; it limits the three-term advantage claim.

## Frozen design and computation

Use all five source models, 142–146. The original three participated in method
selection; sources 145/146 retain the shared settings and are reported separately.
The selected B, ABC and AB checkpoints are step 150 on all five sources. A/C/AC
select step zero and remain explicit secondary no-op evidence. Bind all eleven
selected methods and all ten post-training final checkpoints (21 paths per source).
Final-checkpoint contrasts use final Data, not selected Data, and are sensitivity
analyses, never replacements for a failed selected-checkpoint claim.

The primary Re=40 corpus contains 64 unseen initial conditions 60000–60063 on the
256 grid, with 61 saved frames. Evaluate interior frames 1, 30, 59 and diffusion
draws 0, 1, with batch size 4 and eight DDIM steps. Use 32 paired velocity locations
on the original reference lattice and observation seed 2027. Pressure and dense
targets are not model inputs. Source normalization, structure thresholds, sampling
order and observation noise generation remain fixed.

Average the three frames and two draws within each source–trajectory cell; then
weight sources and trajectories equally. Compute ratios of the pooled metric
means minus one, not averages of per-frame percentages. Use 20,000 paired crossed
source/trajectory percentile bootstrap draws, seed 202709, and two-sided 95%
intervals. Keep signed differences in original units when ratios are undefined;
do not discard zero-denominator resamples. Vorticity correlation (native and
common-support) uses difference-only mode. Export all 67 metrics, all method means,
all per-source means, and all selected/final versus matched Data intervals.

For B versus Data on the four primary/guardrail metrics, retain every individual
source, both declared source cohorts and every leave-one-source-out sensitivity.
Report the nine prespecified MSE (0%, 2%, 5%) by PDE-vorticity (0%, 5%, 10%) margin
combinations without changing the primary 5%/10% margins. The tolerances are
engineering choices, not physical constants. Crossed percentile intervals with
five source models remain approximate; ordered all-required gates do not cure
finite-source coverage limitations. The statistical rationale and references are
retained in the historical analysis draft.

## Secondary conditions and claim boundaries

Keep each of the 18 prescribed density/layout/noise combinations separately labeled
under the existing sensor-stress protocol, in addition to canonical observations.
The development stress report is descriptive and does not select confirmation
methods. Any fresh stress evaluation uses the same frozen checkpoint set and
condition list; it cannot change the primary canonical gate. Its final-checkpoint
results are also explicitly secondary.

Re=30 uses the numerically screened 32-trajectory corpus and actual-Re dissipation
and PDE operators, with the same frozen Re=40 reconstruction weights. It is a
separate zero-shot, canonical-observation diagnostic, not another opportunity to
pass the main gate. Re=60 is withheld because its numerical screens failed; no
criteria are relaxed and its failed audits remain visible. A 512-grid DNS refinement
is not evidence of a 512-grid reconstruction model.

Local residuals, scale-resolved errors, integral errors and structures/extremes are
reported as distinct but correlated diagnostics. All ordinary secondary intervals
are descriptive, without multiplicity-protected superiority claims. Preserve
unfavorable pressure, enstrophy, dissipation, common-support and localization
effects. Hard-clamping noisy observations is not recovery of clean truth. Existing
smoothing, fixed-coefficient deletion and matched-exposure ensemble controls remain
separate evidence; neither retuning nor checkpoint substitution is authorized.

Brusselator/KS training follows only if the fresh main usefulness and joint
PDE-comparability gates pass. Their data generation, information contracts and
independent physics metrics still require system-specific validation. In particular,
KS has one measured field; invented extra measured derivative channels must not be
used to make cross-field coherence appear applicable.
