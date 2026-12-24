# Completed allocation inventory

All four named jobs completed with exit code 0:0. The authenticated scheduler
snapshot records 98,227 seconds, or **27.285278 allocated H100-hours**:

| Job | Allocated H100-hours |
| --- | ---: |
| 18037781 | 20.390833 |
| 18104837 | 3.909722 |
| 18146153, KS matched search | 1.950556 |
| 18146188, Brusselator sampler | 1.034167 |

Each job allocated one H100. Typed and generic GPU resource entries describe
the same device and are counted once. Scheduler timestamps use MDT (UTC−06:00).
The [raw record](sacct.psv), [analysis](analysis.json) and [receipt](receipt.json)
retain the observation interval and resource contract. Independent arithmetic is
bound in the [cost review](../v3/report/review-receipt.json).

These hours include idle time and other work within the allocations. They overlap
the recorded phase timers and must not be added to them. Neither inventory measures
active GPU time, monetary charges or every historical campaign cost.
