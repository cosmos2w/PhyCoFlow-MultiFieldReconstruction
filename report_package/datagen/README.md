# Data generation

The generators below reproduce the September study design. The December branch adds [dataset contracts](../code/Canonical-Zituo/datasets/README.md) and a [combustion data guide](../code/Canonical-Zituo/datasets/turbulent_combustion/README.md). It expects external data for that application. Use the September code directory for the canonical generation commands below.

The [notebook index](viz.ipynb) links to interactive examples. The production generators live alongside their solvers in the [case source tree](../code/PhyCoFlow-MultiFieldReconstruction-main/cases/). This preserves the imports and file hashes used by the experiments.

| Dataset | Grid | Solver step | Burn-in / duration / save interval | Seeds | Train / validation / test |
|---|---|---|---|---|---|
| Kolmogorov development | 256 × 256 | 0.005 | 40 / 30 / 0.5 | 30000–30191 | 128 / 32 / 32 |
| Kolmogorov confirmation | 256 × 256 | 0.005 | 40 / 30 / 0.5 | 60000–60063 | 0 / 0 / 64 |
| KS | 256 spatial points | 0.00625 | 50 / 100 / 0.25 | 70000–70255 | 192 / 32 / 32 |
| Brusselator | 256 × 256 | 0.01 | 0 / 12 / 0.05 | 70000–70255 | 192 / 32 / 32 |

Each split counts independent initial conditions. Normalization uses training trajectories. Kolmogorov confirmation reuses development statistics.

## Kolmogorov

Use the [ETDRK4 solver](../code/PhyCoFlow-MultiFieldReconstruction-main/cases/kolmogorov/simulation.py), [development generator](../code/PhyCoFlow-MultiFieldReconstruction-main/cases/kolmogorov/large_dataset.py) and [confirmation generator](../code/PhyCoFlow-MultiFieldReconstruction-main/cases/kolmogorov/confirmation_dataset.py). The [generation settings](../settings/kolmogorov_generation.json) were exported from the HDF5 headers, seed arrays and split indices of the original primary, half-step and 512-grid files. Their recorded combined generator and solver hash matched the packaged files.

From the model project directory, inspect the command interfaces with `python cases/kolmogorov/large_dataset.py --help` and `python cases/kolmogorov/confirmation_dataset.py --help`. The [confirmation launch record](../settings/confirmation_job_v1/launch.json) lists the development donor and exclusion datasets. See the [confirmation protocol](../docs/kolmogorov-confirmation-data-protocol.md) and [manifest](../settings/kolmogorov_confirmation256_v1.manifest.json) before preparing any replacement data.

## KS and Brusselator

Both use the [refinement audit](../code/PhyCoFlow-MultiFieldReconstruction-main/cases/canonical_extension/audit.py) and [HDF5 writer](../code/PhyCoFlow-MultiFieldReconstruction-main/cases/canonical_extension/data.py). The production manifests preserve every seed, split, batch size and solver setting. The generator and solver hashes match the packaged files.

| Case | Solver | Dataset | Recorded Python invocation |
|---|---|---|---|
| KS | [Fourier ETDRK4](../code/PhyCoFlow-MultiFieldReconstruction-main/cases/ks/numerics.py) | [KS manifest](../docs/canonical-extension-data-results/v1/provenance/ks_dataset.manifest.json) | [Second audit and generation](../settings/canonical_extension_ks_numerics_queue_v2/launch.json) |
| Brusselator | [Strang splitting](../code/PhyCoFlow-MultiFieldReconstruction-main/cases/brusselator/numerics.py) | [Brusselator manifest](../docs/canonical-extension-data-results/v1/provenance/brusselator_dataset.manifest.json) | [Initial audit and generation](../settings/canonical_extension_numerics_queue_v1/launch.json) |

The [initial plan](../docs/canonical-extension-numerical-plan-v1.json) used a KS time step of 0.025 that failed the audit. The [revised KS plan](../docs/ks-numerical-refinement-plan-v2.json) passed at 0.00625. The launch records store the actual code in the final element of the `command` array. They contain historical paths. Use new output directories for any rerun. The [numerical report](../docs/canonical-extension-data-results/v1/manuscript.pdf) documents acceptance criteria and the failed attempt.
