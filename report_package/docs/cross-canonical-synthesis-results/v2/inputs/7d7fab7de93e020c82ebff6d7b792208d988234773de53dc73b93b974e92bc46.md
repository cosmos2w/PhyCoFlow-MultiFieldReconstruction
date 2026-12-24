KS and Brusselator: audited canonical data for sparse reconstruction

Dataset and numerical-methods report | 256-point/grid development datasets

## Scope and numerical release

This report characterizes actual generated training trajectories and matched numerical refinements. It is not reconstruction evidence and does not establish that coherence post-training improves accuracy. The study tests reconstruction, not forecasting. Independent random initial-condition perturbations define split units; adjacent frames and grid points are not independent samples.

| Quantity | KS | Brusselator |
| --- | --- | --- |
| Logical field layout | (401, 256), one u field | (256, 256), u and v |
| IC split: train / validation / test | 192 / 32 / 32 | 192 / 32 / 32 |
| Stored frames / solver dt | 401 / 0.00625 | 241 / 0.01 |
| Domain / boundaries | L=60; periodic space, finite time | L=20 square; periodic space |
| Fixed physical parameters | u_t + u u_x + u_xx + u_xxxx = 0 | A=1, B=3, D_u=1, D_v=0.1 |

![Figure 1. Full-window matched-IC refinement. Curves show maximum error over the 12 audit ICs and fields at each saved time. Release additionally requires the mean of every comparison to be at most 1%. The maximum-cell threshold is 5%; no threshold was relaxed after the failed KS attempt.](numerical_refinement.png)

| Attempt | Time mean | Time max | Recorded gate |
| --- | --- | --- | --- |
| ks | 1.71e-05 | 0.00112 | PASS |
| brusselator | 1.83e-05 | 7.79e-05 | PASS |
| ks_failed | 0.00435 | 0.338 | FAIL |

## KS: diversity of complete trajectories

![Figure 2. First training ICs in identifier order, with a common physical-u color scale. The vertical axis is physical time, not a second spatial dimension. No example was selected for reconstruction performance.](ks_training_examples.png)

KS uses dealiased Fourier ETDRK4 with a resolution-independent continuous Fourier perturbation of the existing notebook's initial field. The primary data use 256 spatial points; the numerical audit compares 512 points at the same continuous IC. The successful refinement uses dt=0.00625; the earlier dt=0.025 full-window pathwise audit failed and its dataset was withheld. These are new, explicitly versioned data, not a reproduction of absent historical payload checksums.

## Brusselator: coupled-field pattern diversity

![Figure 3. First three training ICs, showing both concentrations at the middle and final saved times. Color limits are shared within each field across all displayed ICs/times. The reconstruction task observes sparse u only; v remains unobserved.](brusselator_training_examples.png)

The solver uses periodic spectral diffusion and RK4 reaction in a Strang split, in float64 before float32 storage. All ICs share A=1, B=3, D_u=1, D_v=0.1 and the same perturbation-amplitude family. Differences are independent perturbation realizations, not parameter diversity. Concentration positivity and full-window spatial/time refinement passed on the released production dataset. The finite transient window is not presented as a stationary ensemble.

## Ensemble characterization and limits

![Figure 4. Solid curves are means over all training ICs; bands are empirical 10th--90th percentiles, not confidence intervals. KS spectra are averaged over each trajectory's recorded times. Brusselator spectra use the final saved state; its contrast curves show the full transient window. Only training data enter these summaries.](training_diversity_statistics.png)

Diversity is established here within one fixed-parameter IC family per system. It does not prove parameter, forcing, boundary-condition or sensor-distribution transfer. All normalizers use training statistics only. Subsequent reconstruction reports must distinguish physical accuracy from matching the descriptors explicitly optimized during post-training, retain Data and PDE controls, and average diffusion draws and frames within trajectories before uncertainty estimates.

## Reproducibility and primary numerical reference

The provenance directory contains dataset manifests, executed generation source archives and numerical-audit artifacts. Raw ensemble summaries accompany the figures in data_summary.json. The HDF5 content checksums below, rather than a family-name string alone, identify the exact datasets.

ks: SHA256 5f04ca3577db173c2ec41a8861c4fa7f3156649bdbe7da43917b249740f14b12

brusselator: SHA256 009cc2ee6e2723148049de453ab82e36d0881ff031f357460b2d22c11ddea085

KS ETDRK4 reference: [Kassam and Trefethen, Fourth-order time-stepping for stiff PDEs (2005)](https://people.maths.ox.ac.uk/trefethen/fourth-order.pdf). The implementation also reuses the existing workspace KS/Brusselator notebooks and canonical HDF5 reader contracts.
