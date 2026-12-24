# Filtered Brusselator matched post-training

Single-source validation development; no confirmation claim. The source-acquisition physical advantage remains uncertain.

Completed 49 candidates and 14700 updates; retained 40 selected no-ops.

| Selected role | Candidate | MSE | Native v-gradient error |
|---|---|---:|---:|
| Data strategy | Data_lr1e-05_w0 | 0.145553 | 0.725549 |
| PDE strategy | PDE_lr2.5e-06_w1 | 0.142466 | 0.730539 |
| Coherence strategy | A+B+C_lr2e-05_w0.01 | 0.147527 | 0.737066 |
| Best single | A_lr2e-05_w0.01 | 0.147527 | 0.737066 |
| Best proper subset | A+B_lr2e-05_w0.01 | 0.147527 | 0.737066 |
| ABC | A+B+C_lr2e-05_w0.01 | 0.147527 | 0.737066 |
| Coherence-rate Data | Data_lr2e-05_w0 | 0.147527 | 0.737066 |
| PDE-rate Data | Data_lr2.5e-06_w0 | 0.141992 | 0.744436 |
| Base | Base | 0.147527 | 0.737066 |

![Selected physical effects](physical-effects.png)

Intervals resample 32 paired ICs after averaging three frames and two draws; they omit strategy/checkpoint selection uncertainty, source variation and multiplicity.

PDE uses privileged paired temporal derivatives. All methods use the identical fixed filter; targets and native evaluation metrics are unchanged.

Candidate counts are equal for coherence and PDE; the search axes and compute costs differ. All 17 metrics and failed MSE safeguards are retained in JSON/CSV.
