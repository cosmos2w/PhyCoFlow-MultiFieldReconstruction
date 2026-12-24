# Ready bounded KS matched-search submission

Status: **prepared and checked; not submitted or authorized**.

The [submission plan](submission-plan.json) requests one H100, 12 CPUs, 125 GiB
memory and at most eight hours in account `cnteef`, partition `gpu-h100`.
It executes the fixed source-142 residual search: 21 coherence candidates,
21 PDE candidates and seven learning-rate Data controls, each with 300 updates
(14,700 total). The first-update memory checks are part of those budgets.
There is no automatic requeue, new allocation or resubmission.

The [complete activity review](../activity-review-v1/review.json) supports all
three families. C has zero gradient in seven of eight training batches and is
active in one. CPU calibration is not imported into the production optimizer:
each learning rate receives the fixed eight-batch GPU calibration, and the
availability pattern must agree before any candidate update. Repeated calibration
costs are retained separately.

The [execution release](release.json) binds 193 data/code/configuration/review
inputs. SHA-256:
`9f29466e397dbf39a26384e8b38a9e6174d3fa258323b44a21a1d1bd1f48dce4`.
All inputs authenticated through `run.sh --validate-only`, which launched no
worker. Shell syntax checks and ten driver checks passed; the existing 21
execution/collection checks and 15 design/residual integration checks remain
applicable. Production GPU behavior is still untested.

`sbatch --test-only` accepted the request. Its printed ID 18124531 was a
hypothetical scheduling result, not an actual submission; the job-name query was
empty. Invoking the driver in the current workspace correctly rejected allocation
18109192 before GPU access or search-output creation. The driver checks the
predecessor's scheduler and scientific completion independently; no dependency on
an old queued job record is required.

After explicit authorization, submit exactly once from the workspace root:

```bash
sbatch --parsable /home/zituoc/PhyCoFlow/docs/ks-residual-matched-post-v1/execution-v1/run.sh
```

The driver verifies job identity/resources, exclusive source-output ownership,
one visible H100, frozen inputs and calibration readiness. Each candidate's first
optimizer update must preserve its optimizer state and leave a 14 GiB margin
between peak allocated memory and total device memory. This is not a guarantee
against every later OOM. Training proceeds to the original 50-update checkpoint
boundaries, preserving RNG schedules, seven validation-MSE selection points and
the total 300 updates. Existing searches require a matching-release explicit
`--resume`; a missing first-update memory receipt is preserved for review rather
than fabricated. A later allocation requires separate authorization.

All 49 candidates receive full validation. Artifact collection and symmetric
selection run only after every declared budget completes. Outputs include
per-candidate evaluations, calibration/memory/runtime/timing receipts, collection
and selection JSON. Paper-quality rendering, independent source replication and
separately locked fresh confirmation remain later work. No new confirmation
margin or claimed benefit is created by this submission.

This request is separate from the previously prepared Brusselator sampler job.
