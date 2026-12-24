# Scientific confirmation lock v1

Frozen before fresh model outcomes, after the 80-test regression and a successful
full-grid engineering run using separate short ICs 63000/63001. The engineering
pipeline covered all five sources and 105 selected/final checkpoints (1,260 rows).

The [approved analysis description](../kolmogorov-confirmation-analysis-v1.md)
and [machine-readable analysis](analysis.json) define the ordered usefulness,
joint PDE-comparability and ABC-increment rules. The integral-error guardrail is
the approved strict 10% upper-bound criterion. No outcomes changed that choice.

`lock.json` binds all source configurations, checkpoints and completion records;
the 64-trajectory Re=40 corpus and its audit; the eligible 32-trajectory Re=30
corpus and passed numerical screen; the exact evaluation operators; and all
19 observation conditions. `analysis.json` additionally binds the decision and
cohort-analysis implementation, approval, source cohorts, metric lists and
all 20 permitted tasks. The primary canonical test has 40,320 rows. Re=30 and
the eighteen additional Re=40 observation conditions are descriptive secondary
tasks, for 786,240 total declared rows. Each retains selected and final checkpoints.

Primary claim candidates are B, best single B, best pair AB and ABC, with both
PDE-assisted and snapshot-only PDE controls. Selected A/C/AC no-ops remain
secondary. Final checkpoints never replace an unfavorable selected result.

Lock SHA256: `6d53de5e4b77c7183eecdc2ab2151750f706f6f44525cf3c1fcaaaa478c7d9e8`.
Analysis SHA256: `a45ccb48775e4d4887bb6499f827c71d817d814c594a90d5c0182cbe0ee893d6`.
Freeze-receipt SHA256: `901605210f10bf19ad30eeeb15d5d778cdf4cda5acb479c9532b07cd397592ca`.

Both primary and Re=30 read-only preflights passed for all five sources before
launch. The durable job is recorded in `launch-receipt.json`: PID 3787393,
allocation 18037781, host `x3108c0s17b0n0`, log
`1a162ccb59714916859d486dd51d24a4.log` under
`/scratch/zituoc/phycoflow-scaleup.lG3n7e/confirmation_queue_v1/`.
Do not launch a duplicate worker. Raw results are in `confirmation_cohort_v1/`;
complete task analyses go to `docs/kolmogorov-confirmation-results/five-source-v1/`.

The queue starts with canonical Re=40, then Re=30, then fresh observation stress.
Task completion and primary numerical decisions are logged explicitly. This launch
is not a claim that any scientific gate passes or that the broader goal is complete.
Re=60, forecasting and `kl_only` remain excluded. Brusselator/KS training remains
conditional on the two primary extension gates.
