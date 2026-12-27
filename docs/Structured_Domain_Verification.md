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

The focused regression command below passed 144 tests in 281 seconds. Three existing GPU-specific loader tests were skipped in the CPU environment. A separate isolated RTX 6000 Ada check with PyTorch 2.5.1 and CUDA 12.1 exercised the resident and asynchronous loaders with masked NaNs, valid sensor IDs, point and grid selection, and CPU-to-device value and derivative comparisons for a weighted field moment, regional increment products and cubical persistence. The largest absolute difference was $7.46\times10^{-9}$ or less. This check did not run a GPU campaign.

```bash
python -m pytest -ra tests/test_{structured_domain,increment_support_config,increment_scale,increment_position,periodic_support,spatial_plans,spatial_support,scalable_fitting,full_domain_sss,scalable_shape_geometry,conditional_state_source_compatibility,increment_comparison,repository_architecture,training_batches,scalable_runtime,scalable_paired_contract,spatial_observation}.py
```

## Adoption decision

The static structured path is suitable for implementation review. Joseph and Alexis should verify the projection, control volumes, colocation, valid links and a scientifically justified fixed domain on their data. If shoreline movement is central to the target, the current fixed observer cannot answer that question. Native cubical persistence runs on CPU and can dominate large cases. Check the TRAIN panel footprint, simultaneous source members and topology memory at the intended resolution before increasing the horizon. This is a geometry integration result only.
