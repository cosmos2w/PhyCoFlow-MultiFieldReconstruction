# Additional independent source preparation

Prepare source seeds **145 and 146**, in addition to existing 142/143/144, using
the unchanged `configs/canonical/scale256.yaml` settings: 24,000 native diffusion
updates followed by 1,500 reconstruction-alignment updates. Only the source seed
and explicit CPU-staged corpus storage differ. The YAML was checked exactly equal
to source 142's resolved scientific configuration before launch. New output paths
are `scale256_seed145` and `scale256_seed146` under the existing scratch study.

This preparation overlaps Stage II to use the current allocation, like the earlier
fresh DNS preparation. It does not advance confirmation analysis, change the
three-source hyperparameter-selection cohort, or open fresh reconstruction outcomes.
Native/alignment checkpoints retain the original validation-MSE/EMA rules. Do not
choose among seeds or rerun an unfavorable seed; keep both completed sources and
report numerical failures if they occur.

The 64-candidate Stage II grid and shared auxiliary settings are selected using
**only sources 142/143/144**. Once those settings and confirmation analysis are
frozen, run the selected matched Data/coherence/PDE contrasts on 145/146. Report
both the original-source and five-source cohorts, with individual seed effects.
Two additional initializations are not two additional datasets; more trajectories
do not replace training-seed replication, and five seeds still limit inference.

The two new sources run serially in one separate-session worker, while the Stage II
worker continues. Both share the H100 allocation; observed wall times are not
isolated throughput comparisons. Record exact command, config/source hashes,
checkpoint/resume states, host, allocation and terminal exit status. Preserve all
existing sources and reports. No additional system or new model architecture is
introduced by this preparation.
