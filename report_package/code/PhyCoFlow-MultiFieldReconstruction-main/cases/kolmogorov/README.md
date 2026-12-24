# Kolmogorov Flow Case

This formal initial benchmark reconstructs periodic `u,v,p` snapshots on a verified `256×256` grid. The primary protocol observes sparse colocated `u,v` velocity values and evaluates pressure as an entirely unmeasured field. Single-component `u`-only and `v`-only protocols expose directional inference asymmetry. Auxiliary vorticity is available to later physics and evaluation providers, but is not an implicit model input.

Validate and perform a deliberately truncated integration update from this directory:

```bash
python run.py validate --config configs/dataset.yaml
CUDA_VISIBLE_DEVICES=1 python run.py train-base \
  --config configs/base/pointcloud_ffm.yaml --max-steps 1
```

Point models train against deterministic 4,096-point query subsets by default; their scientific evaluation must reconstruct the full field in chunks. Grid models use the full verified raster. A `--max-steps` run validates mechanics only and is never a performance result.

The current data holds Reynolds number, forcing amplitude, and forcing wavenumber fixed, so experiments test cross-trajectory reconstruction rather than condition generalization. `physics.py` now implements differentiable periodic momentum residuals, divergence, forcing, and the zero-mean pressure gauge, with explicitly labeled paired finite-difference temporal supervision.

## Canonical post-training pilot

`canonical_benchmark.py` compares a common frozen diffusion baseline, data-only
continuation, PDE refinement, and all seven nonempty combinations of distribution
(A), cross-spectrum (B), and topology (C). The case-owned loop harmonizes data
retention, sensor realizations, sampling, and step budgets across all children.
It reuses the shared diffusion model and coherence families. This pilot generates
its own 64-square dataset with `simulation.py`; it does not claim to be the missing
256-square archive dataset described above.

From the outer workspace, after installing the editable package in `.venv`:

```bash
.venv/bin/python code/PhyCoFlow-MultiFieldReconstruction-main/cases/kolmogorov/simulation.py \
  code/PhyCoFlow-MultiFieldReconstruction-main/datasets/kolmogorov/kolmogorov_pilot64.h5
.venv/bin/python code/PhyCoFlow-MultiFieldReconstruction-main/cases/kolmogorov/canonical_benchmark.py \
  --config code/PhyCoFlow-MultiFieldReconstruction-main/cases/kolmogorov/configs/canonical/pilot64.yaml \
  --output code/PhyCoFlow-MultiFieldReconstruction-main/cases/kolmogorov/runs/canonical_pilot64_v_seed42
```

Outputs include configuration and dataset hashes, immutable source checkpoints,
fixed gradient calibration, histories, completion records, per-snapshot physical
metrics, and cohort-level coherence scores. Default evaluation uses validation;
reserve `--split test` for configurations selected without test results. `--seed`
and `--arms`, together with `--weights`, support replication of a validation-selected comparison. Existing
completed arms can be reused. New child runs save exact optimizer state and resume
automatically. Use `--execute-arm AC --execute-weight 1 --max-updates 100` to split
a long arm across bounded execution windows without changing its configuration or
update sequence. Interrupted older runs without optimizer state fail visibly and
must be preserved before restarting. Per-arm evaluation caches are keyed by the
checkpoint, configuration, evaluator source, and split.

The maintained diffusion adapter additionally accepts `prediction_type: v` for
stable low-SNR reconstruction; historical profiles retain `epsilon`. These
parameterizations need separately trained checkpoints despite identical tensor keys.
The matched pilot selects `v`. Its topology runs on a fixed 16-square raster, and
cross-spectrum uses a periodic torus embedding for the existing graph builder.
All physical diagnostics run on complete 64-square physical fields.

Generate the full validation table and freeze its comparison with:

```bash
.venv/bin/python code/PhyCoFlow-MultiFieldReconstruction-main/cases/kolmogorov/analyze_canonical.py \
  --runs code/PhyCoFlow-MultiFieldReconstruction-main/cases/kolmogorov/runs/canonical_pilot64_v_seed42 \
  --output docs/kolmogorov-results --split validation
```

The selection remains closed until every configured arm has completed evaluation.
For a test report, supply all replication directories to `--runs`, use `--split test`,
and pass `--selection docs/kolmogorov-results/selection.json`. Only arms present in
every replication are compared. The bootstrap resamples training seeds and held-out
trajectories, with correlated frames/draws averaged within each crossed cell.

The completed pilot selected `B` and `PDE` at weight `0.1`. Its two replications
use the same configuration with `--seed 43` or `--seed 44`, `--arms Data PDE B`,
and `--weights 0.1`, each in a new `canonical_pilot64_v_seed43` or `seed44` output
directory. Use these same override flags when subsequently evaluating those runs;
changing them changes the configuration identity and is rejected.

`configs/canonical/requirements.txt` records direct environment versions. This
workspace uses Python 3.11 and PyTorch 2.5.1 with CUDA 12.4; the installed default
system Python cannot run the package. Install the CUDA-matching PyTorch wheel from
its official wheel index before installing the editable project and its extras.

See the outer workspace's `docs/kolmogorov-canonical-report.md` for the protocol,
independent diagnostic rationale, numerical audit, and limits on scientific claims.
