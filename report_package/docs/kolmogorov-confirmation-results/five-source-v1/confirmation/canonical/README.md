# Fresh canonical confirmation: primary result

[Seven-page report with four figures](paper/manuscript.pdf) ·
[complete analysis](analysis.json) · [all contrasts](paper/contrasts.csv) ·
[independent arithmetic audit](independent-audit.json).

All 64 previously unopened initial conditions, five source models and 105
selected/final checkpoints were evaluated under the frozen analysis: 40,320
reconstructions, 67 metrics, 20,000 paired crossed-bootstrap draws.

The ordered primary decisions are **usefulness passed; joint PDE comparability
passed; ABC incremental advantage not passed**. B is the prespecified best
coherence candidate, not a method selected from these outcomes.

| B error versus Data | Change | Two-sided 95% interval |
| --- | ---: | ---: |
| Normalized MSE | +0.032% | [−0.232%, +0.371%] |
| Native vorticity relative L2 | −2.530% | [−4.293%, −1.202%] |
| Enstrophy relative error | +4.224% | [+1.447%, +7.740%] |
| Dissipation absolute error | +0.281% | [−8.827%, +9.120%] |

Enstrophy error genuinely increases versus Data; passing the approved 10%
guardrail is not an assertion of no integral degradation. The dissipation upper
bound is close to that margin. Both source-cohort dissipation upper bounds
exceed 10% when considered separately (additional 11.44%, selection 10.47%);
the declared five-source aggregate, not a selected source subset, is primary.
The source/cohort/leave-one-out figure retains this sensitivity.

B's vorticity error is 1.96% higher than PDE-assisted (upper bound 3.08%) and
1.64% higher than snapshot-only PDE (upper bound 2.79%). Both satisfy the fixed
10% non-inferiority margin, and also the prespecified tighter 5% sensitivity.
This is not equality: the PDE controls are better on this vorticity endpoint.
Their enstrophy/dissipation errors, however, increase by approximately 36%/40%
versus Data. They are not uniformly best physical reconstructions.

Relative to frozen Base, B improves native vorticity, enstrophy and dissipation
errors by 2.12%, 5.89% and 7.83%, respectively, with ordinary intervals below
zero. Its MSE change is −0.02% with an interval spanning zero. This supports
modest physical refinement, not a large MSE leap. Vortex overlap and tail-error
intervals also favor B versus Data; common-64 vorticity does not show a clear gain.
These secondary endpoints are descriptive and correlated.

ABC's vorticity error is higher than B by 1.04% [0.22%, 1.81%] and than AB by
0.60% [0.24%, 0.99%], failing both incremental-superiority checks. ABC improves
enstrophy relative to B, but no universal three-family advantage or necessity
follows. Final-checkpoint sensitivities and the adverse A/C/AC behaviors are
retained rather than substituted for selected results.

The independent audit verified all 110 cache/protocol hashes and all 40,320
paired rows, and directly recomputed all 36 primary/control effects and intervals
using NumPy rather than the production statistical/decision functions. The
maximum numerical deviation was zero. This verifies arithmetic/provenance,
not exact statistical coverage with five source models. The report was visually
checked on all seven pages; rendering copies the numerical analysis unchanged.
Research and TDD guided the implementation and evidence checks; 83 regression
tests passed in 38.68 seconds.

The declared prerequisite for proceeding to Brusselator/KS is satisfied. Their
datasets, numerical validation and case-specific scientific contracts remain to
be implemented; no case training is claimed here. The separate Re=30 analysis
is complete with mixed transfer results (including worse MSE/common-support
vorticity); the eighteen fresh observation-stress tasks continue, without reopening the primary
decision or relaxing the failed Re=60 numerical screen. The wider scientific goal
and the complete multi-system paper remain unfinished.
