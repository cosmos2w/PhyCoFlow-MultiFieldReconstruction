# Prospective matched post-training development on KS residual diffusion

Status: preparation and training-only CPU activity audit. No production
post-training search, additional GPU allocation, or confirmation is launched.

The completed source-142 residual Base passed the existing two-endpoint source
screen. Its checkpoint SHA-256 is
`96cfd43898f81aa1fe20f9b50c27010ec9823d5293c3c54634e785fe343fe88f`.
All children share this source, normalization, uniform space/time stride-four
sensors, eight-step sampler, full 401-by-256 trajectories and residual retention
units. See the [source report](../ks-residual-source-results/source142-v1/manuscript.pdf).

## Activity and objective contract

Use the unchanged `CanonicalAuxiliary` and `CanonicalPost` definitions. A is
the paired distribution objective on the 64-point spatial restriction; B_SF is
the native-grid single-field lag/band spectral objective; C is spatial-slice H0
topology on 64 points, 17 time slices, reference quantiles, periodic space and
nonperiodic time. C uses hard-forward Betti scores with a straight-through
gradient estimator. Its estimator is not the derivative of a smooth topology
score. PDE is the complete native-grid KS residual, with temporal derivatives
computed from reconstructed trajectories; its individual summands are not
separate search candidates. These are distinct supervision contracts and
resolutions, not identical physical information.

The Data objective is full-field MSE plus `0.1 * residual_scale**2` times native
diffusion loss. Auxiliary terms are calibrated by RMS parameter-gradient norm
relative to that Data objective. Combinations use the equal mean of calibrated
families. Preserve the existing eight training batches (seeds 700000–700007),
reconstruction seeds 800000–800007, batch size four, inactivity threshold 1e-12
and scale bounds [1e-12, 1e12]. Record raw losses, norms and any clipping.

`audit.py` performs this calibration on CPU with two threads, no optimizer and
no validation/test evaluation. It authenticates the reviewed source inputs and
training-IC membership. CPU activity does not certify GPU activity. Before any
production child, GPU calibration must confirm the planned availability pattern
for A/B_SF/C and an active PDE objective. A disagreement stops the round before
optimization; it does not silently change the grid or reuse CPU scales.

An inactive family is reported as unavailable. Do not change its loss, floor,
resolution or estimator to force nonzero gradients. All combinations containing
it are unavailable and retained in the report. This is a limitation of the
current objective at this source, not evidence that all topological information
is useless. If PDE or all coherence families are inactive, stop the comparison.

## Equal strategy-level search opportunities

The following availability rule is recorded before the CPU audit finishes.
Let k be the number of available nonempty subsets of active A/B_SF/C families.
Each coherence subset receives three weights: 0.01, 0.1 and 1, at learning rate
2e-5. PDE receives the same three weights at k distinct learning rates. Include
one Data control for each of those learning rates.

| Active families | k | PDE learning rates | Coherence / PDE candidates | Data controls | Total updates |
| --- | ---: | --- | ---: | ---: | ---: |
| Three | 7 | 2.5e-6, 5e-6, 1e-5, 2e-5, 4e-5, 8e-5, 1.6e-4 | 21 / 21 | 7 | 14,700 |
| Two | 3 | 1e-5, 2e-5, 4e-5 | 9 / 9 | 3 | 6,300 |
| One | 1 | 2e-5 | 3 / 3 | 1 | 2,100 |

The nested learning-rate grids bracket the original 2e-5 rate by powers of two.
They are optimization choices, not altered PDE equations or duplicate trials.
Every child runs 300 updates with AdamW and the source's weight decay, clipping,
batch schedule and diffusion-noise schedule. Validation-MSE checkpoint selection
occurs at steps 0, 50, 100, 150, 200, 250 and 300. Preserve optimizer resumption,
all spent updates, selected zero-step outputs, failures and attempted costs.
No test-driven restarts, grid expansion or pruning by interim performance.

Equal candidate counts and validation checkpoints do not imply equal wall time,
backward compute or effective statistical complexity. Report actual costs and
this remaining distinction. Data has k optimization choices, with the control
matched to every PDE rate and the common coherence rate; no duplicate lambda
labels artificially enlarge its search.

## Development selection and reporting

Evaluate every completed selected checkpoint on all 32 validation ICs
70192–70223, two draws, all 15 native physical metrics. Average draws within IC
before averaging ICs. All candidates use the same evaluation seeds and inputs.
Authentication and exact cohort coverage precede selection.

The anchor is Data at 2e-5. Apply the existing development MSE tolerance of 5%
relative to this same anchor to every Data/PDE/coherence candidate. Choose the
smallest derivative-composite error among eligible candidates within each
strategy; break ties by MSE, then stable candidate ID. If all candidates in a
strategy fail the MSE safeguard, retain the minimum-MSE candidate and label the
strategy failed. This is symmetric for PDE and coherence and prevents a weak
learning-rate-specific Data control from relaxing the safeguard.

Also retain the selected candidate within every available single/pair/full
combination, best single, best proper subset and full combination. Report
coherence versus both its exact-rate Data control and selected Data strategy;
report PDE versus its exact-rate Data control and selected Data strategy.
Compare selected coherence/PDE on the independent derivative endpoint and all
secondary diagnostics. Combination increment remains a separate question.
Base and observation-only Fourier/cubic interpolation remain frozen controls.

These are validation development choices, not confirmation verdicts. The old
development-test cohort has already been observed on other sources and must not
be described as pristine confirmation. Independent source replication and a
fresh cohort with separately approved numeric confirmation margins remain
required. This protocol does not create those margins or authorize an allocation.

## Execution readiness

The plan builder and selector are being checked with behavior tests. A sealed
production release still requires the completed activity audit, authenticated
execution/collection code, source-preserving integration checks, explicit
memory/resource gates, a bounded submission and an analysis lock. No script in
this directory submits a scheduler job. The prepared Brusselator allocation
request remains separate; it does not authorize this search.
