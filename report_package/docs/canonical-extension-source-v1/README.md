# Canonical extension source training v1

Prospectively recorded before native diffusion training, 2026-09-07.
KS: 256 spatial points, 401 recorded times (50 through 150); Brusselator:
256 by 256, 241 snapshots (0 through 12). Each has 256 independent ICs,
192 training, 32 validation and 32 development-test trajectories. Fixed physical
parameters and a single continuous Fourier IC family; this is not parameter OOD.

Five initialization seeds (142--146), each with 8,000 native v-prediction updates
and 1,500 endpoint-alignment updates, batch size four. Alignment differentiates
through eight DDIM steps and uses endpoint MSE plus 0.1 native diffusion loss.
This is the repository's endpoint-alignment recipe, not FlowOPD distillation.
Both phases retain step zero and select raw/EMA checkpoints by validation MSE.
No downstream method can redefine its source after test inspection.

The initial budgets are a development experiment, not an assertion that the
baseline is strong or converged. Report the full learning curves and comparison
with observed-only interpolation; any further source-budget revision must be
a separately labeled attempt before post-training and fresh confirmation.

KS observes a regular 4-by-4 time/space stride including both time endpoints;
only space is periodic. Brusselator observes 128 random u locations per snapshot;
v is entirely unobserved. Its PDE control alone receives paired finite-difference
time-derivative context. Neither model conditioning nor coherence receives it.

Dataset and numerical-audit SHA256 values are pinned in each configuration.
Executed source, normalization, sensor protocol and split identities are archived
by the runner. Production data cannot bypass a failed numerical audit.
The failed KS dt=0.025 audit remains archived; released KS uses dt=0.00625.

Fresh confirmation endpoint/margin approval is separate and still pending;
development training does not authorize a claim of non-inferiority.
