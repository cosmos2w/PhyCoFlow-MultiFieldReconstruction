# KS residual matched-search reporting

## Completed production study: 2026-09-08

Job **18146153 completed with exit 0:0** at 16:35:02 UTC. All 49 candidates
spent 300 updates each (14,700 total), followed by complete evaluation and the
frozen selection. The [three-page report](source142-v1/manuscript.pdf) and
[numerical archive](source142-v1/analysis.json) authenticate 614 inputs and
3,264 rows, including Base and interpolation. Independent replay passed for
765 means, 150 contrasts/intervals, 49 safeguards and ten roles. Every PDF page
was inspected and is readable without clipping.

Coherence selects A at learning rate 2e-5 and weight 1. Data and PDE select
learning rate 1.6e-4, with PDE weight 1. Selected strategies pass the common
MSE safeguard. Principal validation contrasts are:

| Comparison | MSE change, nominal 95% interval | Derivative-composite change, nominal 95% interval |
| --- | --- | --- |
| A versus best Data | +2.77% [−1.93, +9.00] | +8.59% [+6.91, +10.23] |
| A versus same-rate Data | −1.11% [−1.90, −0.50] | −0.76% [−0.94, −0.57] |
| A versus selected PDE | +7.14% [+3.77, +12.11] | +27.41% [+24.37, +30.64] |
| Selected PDE versus best Data | −4.07% [−5.74, −1.78] | −14.77% [−15.81, −13.85] |
| ABC versus A (best single/proper subset) | +0.92% [+0.29, +1.48] | +0.40% [+0.27, +0.54] |

Within this fixed search, the small same-rate A advantage does not establish
coherence usefulness beyond best Data or comparability to selected PDE. ABC has
higher errors than A. PDE's MSE/derivative gains coexist with higher energy,
production, dissipation and spectrum relative errors than selected Data; all
15 metrics remain visible. These are single-source validation-selected results,
without selection/source uncertainty or a new confirmation margin.

The 21-versus-21 search matches candidate opportunities but differs in axes:
coherence varies seven family combinations and three weights at one learning
rate; PDE varies seven rates and three weights. Selected Data/PDE rates and the
selected PDE weight lie at the tested upper boundary. This defines the search
scope; no grid expansion follows automatically. The selected no-op
`PDE_lr2.5e-06_w1` retains all 300 spent updates. Subsequent independent-source
replication requires its own protocol. See [production review](production-review-v1.json).

## Historical preparation

The report pipeline is prepared and sealed; there are no production matched-search
results yet. The [protocol](protocol.md) binds descriptive validation comparisons
without changing the existing candidate grid, selector or confirmation boundaries.
The [plan](plan-v1/plan.json) has SHA-256
`8473e2b66eec164fb37dd6f76ab0112c650a2c32bbcc8aa75bee8b233b9e6428`.

The [synthetic layout](engineering-v2/manuscript.pdf) contains 49 candidates and
32 paired validation ICs. Its three pages were visually inspected: tables, plot,
labels and page breaks are readable and unclipped. Every page explicitly identifies
the fixture; none of its numbers are scientific results. The earlier engineering
render is retained. Eleven analysis/collection checks and lint passed, covering
known paired contrasts, draw averaging, complete cohorts, invalid metrics/source
identities, frozen controls, driver agreement and changed memory-gate rejection.

The actual production invocation below rejected the missing completed allocation
before opening candidate outcomes and created no output directory. After an
authorized search completes, choose a fresh versioned output directory. The
production PDF still needs independent numerical replay and review of every page.

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python docs/ks-residual-matched-post-results/report.py \
  --plan docs/ks-residual-matched-post-results/plan-v1/plan.json \
  --plan-sha256 8473e2b66eec164fb37dd6f76ab0112c650a2c32bbcc8aa75bee8b233b9e6428 \
  --output docs/ks-residual-matched-post-results/production-probe-v1
```

The production report will contain all candidate means, all 15 native metrics,
ten specified role contrasts, paired IC intervals, calibration activity and costs.
It authenticates readiness, source/control and checkpoint records, retains all
failed safeguards and no-ops, and reproduces the sealed driver's selection.
Intervals condition on the selected source and validation-selected methods; they
do not account for selection uncertainty or independent-source variability.

The [independent replay checker](verify.py) is now prepared separately from the
frozen analysis implementation. It checks the complete candidate cohort, 765 means,
49 safeguards, fixed strategy/family/combination roles and 150 planned contrasts
with direct paired-IC bootstrap resampling. Zero-reference effects and failed
guards remain explicit. Nine new synthetic checks plus the existing eleven pass;
the full 49-candidate fixture includes ABC comparisons. Production execution of
the replay remains unverified until a completed report exists. See
[verification preparation](verification-preparation-v1.json).

After collecting a complete production report, obtain its analysis SHA-256 and
run the following with the actual path and checksum:

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python docs/ks-residual-matched-post-results/verify.py --report COMPLETED_REPORT_DIRECTORY --analysis-sha256 ACTUAL_ANALYSIS_SHA256
```

The checker authenticates the original plan, report artifacts and archived rows;
it writes a new `independent-verification.json` without altering the report or
re-running models. Every actual PDF page also requires visual review.

The [preparation review](preparation-review-v1.json) records these checks.
Both allocation requests were subsequently approved and submitted as jobs
18146153 (KS) and 18146188 (Brusselator). They are running; full production results
remain incomplete. The reporting release changes no numerical confirmation margin.
