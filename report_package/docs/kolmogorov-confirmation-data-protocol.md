# Fresh Kolmogorov confirmation-data contract

Prepared before generating this dataset or evaluating any model on it. Model and
weight selection remain on the existing development training/validation sets.
Generating labels does not authorize opening reconstruction outcomes early.

The confirmation corpus contains 64 independent initial-condition seeds
60000–60063 at Re=40, forcing `sin(4y) e_x`, on the same 256×256 periodic square.
Reuse the existing float64 dealiased ETDRK4 solver, burn-in 40, recorded duration
30, solver dt=0.005, and save interval 0.5 (61 saved frames). Preserve physical
u/v/p states and DNS instantaneous velocity derivatives as evaluation labels.
This is sparse snapshot reconstruction, not forecasting.

Every trajectory belongs to the confirmation/test split. Training and validation
splits are empty. Copy the development corpus's stored training mean/std exactly;
do not estimate a fresh normalizer or a new training split from confirmation
fields. Record the donor path, seed/header fingerprint and normalization digest.
The ordinary training-batch interface must reject this empty-training corpus.

Check seed separation against the development 256 corpus, its half-dt and 512-grid
refinement corpora, and the earlier 64-grid pilot. Their inspected DNS seeds are
30000–30191 (refinements use its first 12) and 19000–19039. The incomplete older
scale-up file also declares 30000–30191. Preserve explicit exclusion seed lists
and header fingerprints in the generation identity; these are not full-field
checksums. Reinspect the supplied exclusion files at generation/resumption.

Keep fields in a `.partial.h5` until all requested trajectories are finite and
persisted. Save completed-trajectory progress only after flushing their arrays.
An interrupted batch may be recomputed from its original seeds; completed batches
are not regenerated. Refuse changed seeds, solver code, time settings, donor
normalization or exclusion fingerprints when resuming. Do not replace a completed
dataset. Record the generator/solver source text and hashes alongside it.

Before confirmation evaluation, freeze the selected B definition, all method and
weight choices, checkpoint-selection algorithm, contrasts, co-primary endpoints,
non-inferiority margins, multiplicity procedure and trade-off guardrails. Verify
that evaluation uses the original training normalizer and checkpoint configuration,
not a config hash recomputed by pretending confirmation data were training data.
Keep fresh and historical outcome rows in separately identified cohorts.

Re=30/60 stress datasets require their own parameterized data/metric contracts;
they are not silently passed through the existing Re=40-only reader. The present
generator contract closes fresh in-regime data separation, not every robustness
or physical-resolution caveat.
