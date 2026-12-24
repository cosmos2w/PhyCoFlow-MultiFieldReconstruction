# Frozen-model observation stress: implementation and prospective conditions

This is a reconstruction stress test, not forecasting, posterior calibration or
noise-aware retraining. It does not change the frozen Base or post-trained weights.
The current `stress_evaluate.py` entrypoint is **development-validation only** and
explicitly refuses confirmation-only datasets. A separately locked confirmation
analysis remains required before applying these conditions to fresh outcomes.

## Conditions

Retain the canonical 32-location, zero-noise, old-64-lattice condition with the
existing observation-layout seed 2027. In addition, use the Cartesian product:

- 16, 32 or 64 paired velocity-sensor locations (32, 64 or 128 observed scalars).
- `on_reference`: on the old 64-by-64 sensor lattice; or `off_reference`: sampled
  strictly outside that lattice, not merely unrestricted native-grid sampling.
- Independent Gaussian measurement noise with standard deviation 0, 0.01 or 0.05
  times the frozen training standard deviation of the corresponding u/v field.

The **18 additional conditions** use observation-layout seed **20270017**, distinct
from the canonical layout seed. Keep the existing per-frame/batch layout offsets,
three evaluation frames, two diffusion draws and batch size four. Count differences
refer to paired u/v locations; pressure is never added as a measured channel.
These settings are prospective for the stress evaluation, not chosen from stress
outcomes. Source 142 Base at 64 off-reference sensors and 5% noise is the declared
full-grid engineering smoke condition; running it is not a robustness claim.

## Pairing and information contract

Use one random ordering of candidate locations per observation batch, so the
16-location set is contained in the 32-location set and then the 64-location set.
Off-reference candidates exclude every old-lattice grid point. Physical coordinates
and measured field indices are checked; paired u/v values come from the same points.

Generate a standard-normal noise field over native grid points and the two measured
velocity fields using the observation seed plus 917000. Look up the selected
locations afterward. Thus shared locations keep the same noise across sensor
densities, and 1%/5% levels scale the same realization. Neither source/model identity
nor diffusion-draw identity enters measurement noise. Batch size and sample order
remain fixed; this protocol does not claim arbitrary batching-invariant sampling.

Only noisy sparse values enter the model. Dense targets and temporal-derivative
context are stripped with the unchanged `model_inputs` function. They remain
available to evaluation, not reconstruction. Preserve source training normalization
and source grid exactly, reject altered normalization, and retain the existing
Re=40/forcing restriction until the separate shifted-regime reader/operators are
implemented and tested.

## Reporting

Report the existing full-grid and common-support physical metrics, signed-vorticity
overlap/tail diagnostics, and three separate sensor discrepancies in training-
normalized units: prediction versus noisy measurement, prediction versus clean
truth at the sensor, and realized measurement noise versus clean truth. Exact
hard-clamping to noisy values is not exact recovery of the clean sensor values.

Record dataset/checkpoint/configuration/operator/audit hashes, every condition,
complete paired trajectory/frame/draw rows and selected checkpoint step. Reject
altered protocols, incomplete or duplicate caches and nonfinite metrics. Do not
silently drop unfavorable conditions. Compare fixed-model stress separately from
any future matched noise-aware or softened-observation training study.

These tests characterize a transfer boundary. They do not establish universal
robustness, solve the shifted-Reynolds caveat, or satisfy the main fresh-confirmation
usefulness/PDE-comparability gates on their own.
