# Training-only filtered-source gradient audit

Fixed on 2026-09-08 after the completed sampler sensitivity results and before
opening the proposed source's gradient diagnostics. The hypothesis is that the
fixed grid-32 filtered endpoint retains active A/B/C/PDE parameter gradients;
paired raw endpoints identify changes in local direction and activity caused by
the output operator at the same model weights. This does not test performance,
posterior calibration, causation of earlier training artifacts or source-seed
generalization.

Use the completed source-142 Align8_calls checkpoint selected at update 3,250
after spending all 5,500 updates. Preserve its sampler-import provenance and
checkpoint digest. Eight-step sampling, full native 256 fields, 128 u-only
sensors, original normalization and the existing auxiliary definitions are fixed.
The filter uses normalized fields, periodic grid-32 downsampling/upsampling and
exact sensor restoration. PDE has its existing privileged paired temporal
labels; C retains its hard-forward/straight-through estimator qualification.

The cohort is exactly three batches of four distinct training trajectories per
batch, seeds 700000–700002, with reconstruction noise seeds 800000–800002.
Interior snapshot frames follow the unchanged CanonicalData training sampler.
Save actual training row indices, sample IDs and frame indices. The two variants
reuse the same batch and reconstruction noise. Reset the native-loss random
seed identically in each variant. No validation/test target is sampled by this
audit; the model checkpoint itself was selected on previously observed validation.

For each raw/filtered batch, retain MSE, Data (MSE plus 0.1 native loss), PDE,
A, B and C losses, full-parameter gradient norms and all 36 pairwise cosines.
Cosines with norm products at or below 1e-24 are unavailable. Data norm at or
below 1e-12, nonfinite losses/gradients, changed exact sensors or changed source
weights stop the audit with an explicit failure record. Other zero-gradient
objectives are retained and do not trigger replacement batches or new seeds.
Three-batch RMS norm at or below 1e-12 defines an inactive diagnostic objective;
this is the existing activity convention, not a confirmation margin.

Subsequent reporting must retain both variants and every batch. Report RMS
activity, raw directional matrices and, if summarized, all seven coherence
combinations using explicitly diagnostic Data-relative RMS scales. Do not replace
an optimizer calibration, select a favorable subset or infer optimization
benefit from a cosine. All-zero family activity requires a source/objective
review before a matched-search lock; active but conflicting gradients motivate
retaining matched ablations, not deleting a family. Activity alone permits only
further source preparation, not source promotion.

Budget: zero optimizer updates, six gradient rows, two CPU threads, at most
3,600 seconds, no CUDA calls and no new GPU allocation. Save each completed row
immediately. Failure/timeout preserves partial artifacts; no automatic retry or
batch substitution. Check the live process before any later intervention.

Authentication covers the original sampler release plus completed checkpoint,
completion/status, resolved config, current endpoint/diagnostic code and this
protocol. Verify before and after execution and compare in-memory model state
digests. The collector writes to a fresh audit directory and archives small
code/metadata inputs; large datasets and checkpoint files remain at pinned paths.
The source constructor verifies its existing identity. A complete six-row audit
still requires numerical summary checks before interpretation.
