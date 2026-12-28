# Full-domain SSS verification and CoastalBench evidence

## What changed

The original automatic path inferred a complete rectangle from the storage tensor. Its lower-level operators already accepted weighted endpoint stencils, valid-site quadrature and masked persistence. The missing pieces were a common loader, barrier-aware element construction, mask propagation through calibration, and a consistent mapping from model outputs to all observers. A separate selected-site prefit or an unmasked Shape calibration could give a different scientific measurement.

The [structured domain profile](../configs/defaults/structured_domain_sss.yaml) adds those pieces for static nonperiodic structured planes. Existing Cartesian and periodic paths retain their interpolation and Shape conventions. The [onboarding guide](Structured_Domain_SSS.md) defines the contract. The implementation changes spatial support only. It keeps regional Increment Scale at $\alpha=1$, shared field sampling, Conditional Scoring, three SSS gradients and separate physical field feedback.

## CoastalBench evidence

The [ICML paper by Xu et al.](https://proceedings.mlr.press/v267/xu25ak.html) describes ROMS simulations of Charlotte Harbor, Florida, from 2008 through 2017 at half-hour intervals, with a nonuniform $898\times598$ horizontal layout, 12 vertical levels and nominal spacing around $120\times100$ m. The [paper and variable table](https://openreview.net/pdf/aed8df3996b9880cb6b5e7616c24a82555cd3d3a.pdf) identify $pm,pn$ as inverse-length curvilinear metrics, free-surface elevation in m, velocities, temperature, salinity and vertical mixing. The simulation uses ocean boundary forcing, Chapman free-surface conditions, Flather depth-averaged currents and radiation conditions for temperature and salinity. No periodic seam follows from the rectangular storage.

The [official repository and download instructions](https://github.com/spatialdatasciencegroup/CoastalBench) point to an anonymous OSN distribution. The [90-day preview](https://huggingface.co/datasets/YupuZ/CoastalBench-preview) describes reduced precision. This check used the public NetCDF distribution. No field archive is included in Git.

| Inspected object | Direct observations |
|---|---|
| [Static grid](https://udel1.osn.mghpcc.org/coastalbench-data/static.nc) | 34,381,158 bytes. Two-dimensional `lon`, `lat`, `pm`, `pn`, `mask_rho`, `angle`, `h` and `f`. Longitude ranges from $-82.551$ to $-81.512$ and latitude from $26.205$ to $27.211$. Values agree with geographic degrees in the paper. These arrays lacked explicit units attributes in the file inspected. |
| [2008-01-02 daily file](https://udel1.osn.mghpcc.org/coastalbench-data/20080102.nc) | Read only the HDF5 header, indexes and selected compressed chunks by HTTP range. The full object is 4,213,748,017 bytes. `ocean_time` begins at 0 and 30 minutes. `wetdry_mask_rho` and `zeta` have shape $[48,898,598]$. The stored $u,v,w$, temperature, salt and `AKs` have shape $[48,12,898,598]$. |
| Masks | `mask_rho` contains 423,402 ones. The first two wet masks have 281,029 and 280,948 ones. None lies outside the static mask. Exactly 1,015 sites change and 280,481 remain wet in both frames. |
| Free surface | The first $449\times299$ tile for two frames is finite even on excluded sites. Testing finiteness alone cannot identify water. The two-frame intersection retains 102,796 tile sites. |

**Physical assumptions in this check.** Treat array entries as colocated centers for this geometry exercise. Convert angular differences in radians to $x=R\cos(26.7^\circ)\Delta\lambda$, $y=R\Delta\phi$ about $(-82^\circ,26.7^\circ)$ with $R=6{,}371{,}000$ m. Use $1/(pm\,pn)$ as a candidate control area and the intersection of the two masks as a diagnostic support. Its summed measure is approximately $2{,}632$ km². The paper describes a study area of about $800$ km². The geographic extent and integration boundary must be reconciled before interpreting this as an estuary area. This local projection, area rule, and two-frame intersection are provisional. Neither the projection accuracy nor field staggering, vertical colocation, vector orientation or year-round mask validity has been certified.

**Measured geometry.** The intersection has 268,256 complete interpolation faces, 2,490 additional links with no incident face and 514 four-connected components. The last count warrants inspection against the original mesh. For eastward and northward displacements of 100 m the respective eligible counts are 263,203 and 263,160. On the smaller free-surface tile the counts are 95,426 and 94,596. After replacing excluded entries with NaN, all 380,044 accepted increments across both frames were finite. Their physically weighted RMS values in m were $(0.003456,0.001790)$ eastward and $(0.005299,0.003016)$ northward. These are raw observation checks. There was no CoastalBench model training or skill evaluation.

## Numerical checks and costs

[Geometry tests](../tests/test_structured_domain.py) compare nodal mass against rectilinear quadrature and independent polygon area, compare aligned increments with the existing Cartesian implementation, and check affine Self and Mutual responses including empty bins to absolute and relative tolerance $10^{-12}$. They cover finite autograd derivatives, zero excluded-site gradients, constant fields, area-weighted sampling and repeatable per-epoch redraws. Barriers with valid endpoints, disconnected domains, a one-row channel and a fixed hole exercise visibility and essential versus finite persistence. Malformed geometry, changing masks, missing valid values, incompatible masks, corrupted region tensors and angular coordinates without a physical map must fail.

[Training checks](../tests/test_spatial_observation.py) compare restored and uninterrupted model and optimizer tensors exactly, plus histories, column definitions and epoch plans. Masked runs use 15 valid sites in 16 storage slots. The point models request 15 sites and grid diffusion computes 16. The independent scorer recovers zero discrepancy for identical valid data with NaN and extreme finite sentinels outside the mask. Existing DeepONet, MIMONet and LatentFM combustion observer artifacts reloaded read-only with historical 4,096-site prefit, 40,300 native sites and matching support digest prefix `900f1c020bfe`.

CPU examples used a Threadripper PRO 5975WX, PyTorch 2.5.1, two OpenMP threads and one OpenBLAS thread. One illustrative comparison used two synthetic fields, one paired condition, two unit lags, $4\times4$ origin bins and the same $32\times48$ topology dimensions. A small fitted State bank, a fixed shared query draw and pooled Shape with four projections were used. Times are medians of seven forward and gradient evaluations after two warmups. The sum of medians can differ from the median total.

| Path | Valid sites | Build once | Plan bytes | State | Scale | Shape | Three observers |
|---|---:|---:|---:|---:|---:|---:|---:|
| Complete rectangle | 1,536 | 11.01 ms | 200,704 | 5.38 ms | 1.45 ms | 10.69 ms | 17.54 ms |
| Deformed grid with a hole | 1,458 | 15.73 ms | 194,768 | 5.20 ms | 2.12 ms | 11.21 ms | 18.54 ms |

Plan bytes count the tensor payloads for sites, State, projection, stencils and region tables. They exclude Python objects, search structures and field caches. Real-grid domain validation took 0.22 s and constructing both 100 m stencils plus the compact plan took 26.42 s in a separate CPU check. The frozen operator avoids another search on restore. No geometry search occurs in a differentiable update. These fixtures have different site counts and interpolation rules. Their timing difference is descriptive. It cannot predict a CoastalBench epoch or accelerator memory use. Model generation, input/output, ConFIG and optimizer work are excluded.

The original structured-domain regression command below passed 144 tests in 281 seconds. Three existing GPU-specific loader tests were skipped in the CPU environment. A separate isolated RTX 6000 Ada check with PyTorch 2.5.1 and CUDA 12.1 exercised the resident and asynchronous loaders with masked NaNs, valid sensor IDs, point and grid selection, and CPU-to-device value and derivative comparisons for a weighted field moment, regional increment products and cubical persistence. The largest absolute difference was $7.46\times10^{-9}$ or less. This check did not run a GPU campaign.

```bash
python -m pytest -ra tests/test_{structured_domain,increment_support_config,increment_scale,increment_position,periodic_support,spatial_plans,spatial_support,scalable_fitting,full_domain_sss,scalable_shape_geometry,conditional_state_source_compatibility,increment_comparison,repository_architecture,training_batches,scalable_runtime,scalable_paired_contract,spatial_observation}.py
```

## Pre-release migration checks

On the untouched development revision `752fdad`, a public `post-train --check-support` invocation with a child field path selected the inherited archive and failed on its missing mask. A separate synthetic child accepted a second valid Scale calibration fitted to changed TRAIN values during independent loading. Internal self-consistency and identical geometry alone could not tie the fitted scales to a run.

The [CLI integration test](../tests/test_spatial_observation.py) now preserves the original archive byte for byte, supplies geometry separately and checks both diagnostics, prefit, calibration, independent assessment and a fresh-process resume. Its two-epoch execution matches uninterrupted model and optimizer tensors, scientific histories and spatial draws. The test swaps two real fits on different TRAIN frames and checks manifest, checkpoint, corrupted-artifact and explicit legacy paths. The [geometry tests](../tests/test_structured_domain.py) cover axis order, wrong shape, missing files, conflicting sources, projected coordinates, mask and mass alignment, and identical relocated geometry. The two documented $32\times48$ examples produced the same operator digest and all four origin counts.

All three retained combustion observers (DeepONet, MIMONet and LatentFM) reloaded read-only with their original 4,096-site prefit and 40,300-site online support. A separate $4\times4$ historical masked fixture used a matched synthetic two-member conditional prediction. The largest absolute difference between revisions was zero for independent State, Shape, Scale, Self, Mutual and both field member MSEs, and for all three family derivatives with respect to the valid member tensors. The qualified Shape implementation hash admits the previous exact implementation while retaining rejection of unknown revisions.

## Prefit memory and replay

**Method.** Compare `752fdad` and the revised code in separate processes with PyTorch 2.5.1, two OpenMP threads and one OpenBLAS thread. Each row is a single observation. Peak resident memory is the process high-water mark including the runtime and geometry. GPU memory is peak allocated tensor memory, measured on one RTX 6000 Ada with CUDA 12.1. Wall time covers the scalable prefit call, excluding prior geometry and separate Increment Scale fitting. All comparisons used 12 of 120 TRAIN frames and a small coordinate MLP with fixed parameters. Timing variation at this scale cannot establish a speedup.

| Scope | Version or frame chunk | Peak RSS (MiB) | Peak GPU (MiB) | Seconds |
|---|---|---:|---:|---:|
| Coastal geometry, CPU panel staging | Original | 1,499 | — | 2.34 |
| Coastal geometry, CPU panel staging | 3 | 1,316 | — | 2.42 |
| Coastal geometry, GPU rollout | Original | 1,464 | 374 | 2.20 |
| Coastal geometry, GPU rollout | 3 | 1,292 | 374 | 2.31 |
| Synthetic masked grid, complete scalable fit | Original | 664 | — | 4.33 |
| Synthetic masked grid, complete scalable fit | 1 | 617 | — | 4.73 |
| Synthetic masked grid, complete scalable fit | 3 | 617 | — | 4.34 |
| Synthetic masked grid, complete scalable fit | 8 | 628 | — | 4.20 |

**Coastal scope.** The first four rows reuse the cached coordinates, physical metrics and provisional two-frame wet intersection above. They stage six synthetic FP32 fields on 280,481 of 537,004 sites. The fixture uses HDF5 fill values. These rows end with a hash of the reference, SOURCE prediction, coordinates, masses and provenance at the fitting boundary. Both revisions matched on each device. No real field archive throughput, full coastal persistence fit, training cost or production feasibility follows from these measurements.

**Complete fit.** The remaining rows include State direction fitting, native Shape projection and persistence, semantic units and optional panel serialization on a deformed $80\times120$ fixture with 5,640 valid sites, two smooth fields, two physical lags and one Shape query batch. The saved SOURCE panel decreased from 2,711,161 to 1,222,201 bytes. The serialized Scale operator with calibration used 774,721 bytes and the fitted scalable core used 5,320 bytes. Panel, core and Increment Scale content digests agreed exactly across chunk sizes. A final repeat with the static quadrature cast once at chunk size 3 measured 619 MiB and 4.32 seconds with the same digests. Separate $16\times20$ stochastic point FFM and grid diffusion comparisons matched pre-change member tensors, observation coupling, seeds and fitted identities. The [automated replay check](../tests/test_native_prefit_chunks.py) crosses SOURCE batch boundaries with chunk sizes 1, 4 and 12 for all three model types.

**Memory ownership.** The prior code kept all native samples, a second collated query panel and per-member lists followed by concatenations and stacking. The native path now gathers one compact reference row per HDF5 snapshot, shares static coordinates, masses and query IDs and writes SOURCE results directly into their final CPU panel. Fresh fits reread selected frames for SOURCE batches. This trades extra archive reads for lower host memory. Resume recomputes reference identity without fresh SOURCE rollout. Historical sparse fitting retains its original observation construction.

State fits each direction on matched members and references. Model-unit inputs reuse the saved panel tensors. Shape preallocates its two raster panels and gathers valid entries before FP64 conversion. It chunks projection and filtration construction, then restores query-major diagram order for the original global distances, reductions and pooled units. No per-chunk statistic replaces a population statistic. The SOURCE call boundaries remain one grid or up to eight point frames because the observation and independent member streams depend on the batch start. The separate Increment Scale fit retains every tenth TRAIN frame and its original groups of eight.

**Extrapolated storage.** For $F$ prefit frames, $V$ valid sites, $C$ fields, $J$ members and $G$ Shape raster sites, budget $4FVC(1+J)$ bytes for compact FP32 reference and members, plus $8FGC$ bytes for the two FP32 Shape grids. At $F=1000$, $C=6$, $J=2$, $V=280481$ and $G=537004$, that is about 20.2 GB and 25.8 GB respectively. Gathering and converting valid raster values for global moments can temporarily require another 6.7 GB in FP32 and 13.5 GB in FP64. These are decimal GB. Allow additional capacity for physical geometry, HDF5 buffers, model copies and activations, State sorting, persistence diagrams and backend workspaces. The panel and diagram populations still grow with frame count. A chunk setting alone cannot guarantee fit on a given host. Test storage and persistence with a small representative case before committing to long runs.

## Adoption decision

The static structured path is suitable for implementation review. Joseph and Alexis should verify the projection, control volumes, colocation, valid links and a scientifically justified fixed domain on their data. If shoreline movement is central to the target, the current fixed observer cannot answer that question. Native cubical persistence runs on CPU and can dominate large cases. Check the TRAIN panel footprint, simultaneous source members and topology memory at the intended resolution before increasing the horizon. This is a geometry integration result only.
