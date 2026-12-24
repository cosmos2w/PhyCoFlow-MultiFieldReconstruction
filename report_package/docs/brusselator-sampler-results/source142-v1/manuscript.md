# Brusselator sampler-alignment validation trial

All three declared adaptation budgets and their full validation cohorts are complete. This is source-development evidence from one selected source, not fresh confirmation or coherence/PDE post-training evidence.

![Native endpoints](native_endpoints.png)

Each mean averages three frames and two draws within each of 32 validation ICs. The second identical Frozen8 replay was verified exactly and is omitted from the plot. All 55 native/common-band metrics remain in metrics.csv and analysis.json.

| Prospective screen | Mean ordering | Apparent advantage uncertain |
|---|---|---|
| alignment mechanism | fail | False |
| training call advantage | fail | False |
| competitive raw source | fail | False |

Alignment requires strictly lower native v-gradient error and no higher MSE than both Frozen32 and Align8_updates. The training-call screen applies that ordering separately against Align8_calls. Raw-source competitiveness requires no higher MSE or v-gradient error than archived Data+Smoothing32. Smoothed outputs do not replace raw Align32 in any screen.
Paired IC-bootstrap differences and 95% intervals use 10,000 resamples, seed 20260908. Apparent advantages with an endpoint interval including zero are labelled uncertain. Intervals condition on the selected source and omit checkpoint-selection and source-replication uncertainty. A passed mean ordering does not automatically promote a source.
| Arm | Spent updates | Selected update | No-op | Recorded training seconds | Training batch forward calls | Denoiser calls / IC |
|---|---:|---:|---|---:|---:|---:|
| Align32 | 1500 | 1500 | False | 1265.70 | 49500 | 192 |
| Align8_updates | 1500 | 1500 | False | 369.24 | 13500 | 48 |
| Align8_calls | 5500 | 3250 | False | 1907.62 | 49500 | 48 |

The forward-call match excludes backward work, validation, optimizer steps and elapsed time. The eight-step 5,500-update arm has 23 selection checkpoints, versus seven in each 1,500-update arm. Recorded training timers exclude some setup, evaluation and interrupted work; the last invocation duration excludes the separate pilot. Immutable invocation events, source acquisition references and no-op costs are retained. These are not full campaign costs or controlled inference latency measurements.
The archived smoothing control has its distinct previous 300-update Data adaptation. New frozen imports have zero additional source updates. PDE diagnostics use privileged paired temporal derivatives; common-band residuals retain reference floors and cannot replace failed native endpoints. Sensor restoration follows the model contract and engineering checks; this evaluator does not save a separate measured observation-error column.
Further source replication, training-gradient audit, matched post-training and fresh confirmation require the later recorded protocols. No new method selection, margin or automatic allocation follows from this report.
