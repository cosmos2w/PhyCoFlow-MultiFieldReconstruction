# Local gradient compatibility across three canonical systems

PhyCoFlow | Completed training-only audit | 7 September 2026

All three families have active gradients on every audited batch, but equal RMS scaling does not guarantee compatible directions. The strongest observed A/B conflict occurs in Brusselator; Kolmogorov C opposes endpoint MSE on all three batches. These are local optimization diagnostics on original source-142 Base checkpoints, not reconstruction improvements or confirmation outcomes.

## 1. Fixed source and information contracts

Each case uses three fixed training batches of four samples (seeds 700000-700002), eight differentiable DDIM steps and fixed reconstruction seeds 800000-800002. Data is endpoint MSE plus 0.1 times native v-prediction loss. No optimizer updates were made. The CPU run used two threads; it is not a cross-GPU numerical reproduction. Bsf in figures means the separately defined KS B_SF, not cross-field B.

Figure 1. Mean parameter-gradient cosines over three batches. Positive values indicate aligned descent directions at the sampled source point. Means can hide a batch-level sign reversal; the complete raw matrices are archived.

![Figure 1. Mean parameter-gradient cosines over three batches. Positive values indicate aligned descent directions at the sampled source point. Means can hide a batch-level sign reversal; the complete raw matrices are archived.](pairwise_cosines.png)

KS uses reconstructed temporal derivatives in PDE supervision. Brusselator and the assisted balanced-equal Kolmogorov comparator use privileged paired temporal labels. KS A/C are spatially coarsened to 64 points (C also uses 17 time slices); Brusselator A/C use 32 by 32 fields. Native PDE/physical evaluation remains at 256 spatial resolution. C uses hard topology in its forward pass and a straight-through backward estimator, whose gradient is not the exact derivative of the hard score.

## 2. All singles, pairs and the triple

For each family j, s_j is the three-batch RMS norm of Data divided by the RMS norm of that family, bounded to [1e-12, 1e12]. For a group S, g_S is the mean of s_j g_j. The cancellation ratio is norm(g_S) divided by the mean of norm(s_j g_j). A ratio below one reflects directional mismatch, including orthogonality; it does not by itself prove antagonism. These diagnostic scales do not replace archived optimizer calibration.

Figure 2. Every batch and all seven combinations, with no selection. Upper panels show the cancellation ratio; lower panels show alignment with endpoint MSE. Dots are local batch probes, not independent source replicates or uncertainty intervals.

![Figure 2. Every batch and all seven combinations, with no selection. Upper panels show the cancellation ratio; lower panels show alignment with endpoint MSE. Dots are local batch probes, not independent source replicates or uncertainty intervals.](combination_activity.png)

| Case / triple | Cancellation range | MSE cosine range | PDE cosine range |
| --- | --- | --- | --- |
| ks | +0.682 to +0.777 | +0.356 to +0.926 | -0.137 to +0.633 |
| brusselator | +0.315 to +0.766 | +0.072 to +0.490 | -0.252 to +0.160 |
| kolmogorov | +0.555 to +0.685 | -0.178 to +0.163 | +0.333 to +0.775 |
## 3. Case-specific findings and next decisions

KS: A and C are strongly aligned with each other (cosine 0.886-0.980). B_SF is nearly orthogonal to MSE (-0.038 to +0.098). The triple remains positively aligned with MSE (+0.356 to +0.926), but its alignment with PDE changes sign. This supports inspecting redundancy and native-frequency coverage on the new residual source; it does not establish that B_SF is useless or that the old source is competitive.

Brusselator: A/B cosine ranges from -0.882 to +0.115. On batch 700002, their calibrated mean has only 0.254 of the mean separate norms. B aligns with PDE (+0.995) while opposing MSE (-0.801); A shows the opposite trade-off (+0.971 with MSE, -0.875 with PDE). The triple cancellation ratio spans 0.315-0.766. A longer common sampler/source requires a new gradient check because these observations use the old eight-step source.

Kolmogorov: C opposes MSE on every batch (-0.480 to -0.298); B aligns with the PDE comparator (+0.703 to +0.940). The triple has MSE cosines +0.163, +0.086 and -0.178. Equal scaling therefore leaves a local conflict in one batch. The existing eight-step reference and historical negative ABC-increment verdict remain intact; local gradients do not revise that confirmation result.

Decision: retain the present calibration for archived cohorts. Do not introduce gradient surgery or select a winning family from these nine probes. First finish competitive source development, then repeat training-only diagnostics on the candidate source and prospectively freeze equally budgeted Data/PDE/coherence searches. Preserve all singles, pairs and the triple. Specialist transfer remains a separate, cost-accounted adaptation rather than an assumed cure for conflicting teachers.

## 4. Verification, coverage and limits

Executed here: authenticated all three output checksums, the protocol, source checkpoint hashes, completed worker result, and training-ID membership against resolved splits (and HDF5 trajectory-ID metadata for KS/Brusselator). Each case contains exactly the three declared batch/noise-seed pairs and four samples per batch. KS/Brusselator each cover 11 unique training trajectories; Kolmogorov covers 12. No evaluation targets were opened for this report.

Independently recomputed RMS norms, diagnostic scales and all 63 batch/combination records from the archived norm/cosine matrices. Symmetry, unit diagonal, bounded cosines, positive-semidefinite Gram structure, finite losses, and all seven combinations passed. Maximum absolute algebra discrepancy: 3.33e-16. This verifies summary algebra; parameter gradients were not recomputed.

Recorded evidence: the original audit command and zero-exit worker receipt. Limits: no source-seed replication, no optimization-path coverage, no new performance evaluation, and no full dataset rehash in this report audit. The original launcher did not bind every imported module hash; archived command/checkpoint identity alone does not prove a complete historical software dependency closure. Raw outputs and resolved source metadata are retained in provenance/.

Reproduce the report from the repository virtual environment: python docs/cross-canonical-family-gradient-results/build_report.py --output /tmp/phycoflow-gradient-report. Output must be a fresh directory. See combinations.csv for every MSE/Data/PDE cosine, analysis.json for ranges, and provenance/manifest.json for authenticated inputs.

