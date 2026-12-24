# Frozen B definition for the matched family trial

We select **B_relF_v1** (`full_complex_p0_b1`) from the completed three-source,
gradient-calibrated development matrix. This is an exploratory design decision
before Stage II, not a fresh-test finding or a retroactive change to B_F*.
The machine-readable companion records the exact factors and evidence hashes.

The loss gives coefficient one half to complex same-mode normalized cross-spectrum
discrepancy and one half to squared normalized cross-band energy-covariance
discrepancy. It uses all nonzero Fourier modes with the existing reference-support
mask and radial bands [0,4), [4,12), [12,infinity). There is **no explicit log-power
matching loss**. Cross-band energy relationships still use energy statistics;
"without explicit power matching" must not be shortened to "energy-independent."
Paired dense training references are still required. A and C are unchanged.

## Why this choice, and not a claim of universal optimality

Relative changes below use the same three-source Data continuation, at the Stage I
gradient calibration and lambda=0.1. Negative means a lower error. These are
validation point estimates, not confirmatory superiority tests.

| Definition | MSE | Vorticity | Enstrophy | Dissipation absolute error |
| --- | ---: | ---: | ---: | ---: |
| Historical complex + full log-power | +0.002% | -4.417% | +12.274% | -3.432% |
| Complex coherence alone | +0.052% | -0.765% | -4.874% | -5.193% |
| **Selected complex + cross-band, no log-power** | **+0.055%** | **-2.341%** | **-0.150%** | **-6.493%** |
| Restricted complex + log-power | +0.151% | -1.643% | -4.991% | -7.319% |

The historical full-power result is essentially reproduced by power-only; its
tiny phase increment is below the engineering-repeat variation. We retain that
control but cannot use it as proof of a cross-field-coherence mechanism.

The selected variant keeps both same-mode and cross-band relationship families
from the B concept and avoids explicit power matching. It lowers vorticity error
in all three source seeds (-4.806%, -1.195%, -1.025%), with a small MSE change,
without the historical full-power arm's mean enstrophy penalty. Complex-only has
more consistent integral-error benefits but a smaller vorticity change. The chosen
trade-off prioritizes retaining both B relationship types with useful vorticity
improvement; it was not selected by a predeclared scalar optimization rule.

Important counterevidence remains: the selected variant's common-64-support
vorticity error changes by +0.105%, so improved low-frequency reconstruction is
not established. Its descriptive crossed-bootstrap enstrophy interval spans
approximately -4.36% to +5.27%, and dissipation spans -13.39% to +3.82%.
We do not claim uniform physical improvement, resolved superiority to the
magnitude-plus-band variant, or superiority to sensor-preserving filters.

## Next falsifiable comparison

The frozen Stage II protocol searches A, B_relF_v1, C, AB, AC, BC and ABC at the
same three weights, against 21-candidate assisted-PDE and static-PDE strategies
and matched Data continuation. Shared settings are selected only on development
validation. Fresh trajectories remain unopened until final settings, contrasts,
guardrails and multiplicity rules are locked. If the resulting evidence does not
pass the useful-post-training and PDE-comparability gates, report that outcome;
do not force a positive claim or advance the conditional systems prematurely.
