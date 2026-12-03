# Independent R13 release review

The bounded read-only review on 3 December 2026 found no actionable correctness defect or misleading scientific claim in the inspected release changes.

The review covered production changes in `src/` and the new configuration and visualization interfaces, together with `README.md`, `ModelExplain.md`, the maintained support/configuration guides and current manuscript foundation. In particular, it checked:

- Structured native-grid fitting and reconstruction followed by gathering the fixed SSS support, including the scalable calibration guard and exact J2 common-artifact admission checks.
- PI reporting-clock resolution, static versus scheduled feedback, saved recording semantics and the distinction between controller response and learning horizons.
- Default-off native endpoint reuse during gradient-bearing updates: live same-invocation tensors, independent member streams and retained selected/complement VJP dependencies.
- Visualization field order, physical weights and masks, displayed-mean versus expected-member RMSE, genuine J1 separation and JN member declarations.
- Scientific claim boundaries: root-norm State, complete Scale anchors, finite 2D Shape geometry and CPU persistence pairing, online versus prefit calibration, separate TRAIN MSE and held-out RMSE allowances, and qualification versus learning evidence.

This was a bounded code/document review, not a new learning experiment, independent efficacy confirmation or exhaustive correctness proof. No production files were edited, and no active jobs, logs, status files or GPU state were inspected. Existing qualifications were reviewed through source and regression-test contracts; this review did not rerun the full test suite.

## README CLI/configuration follow-up

The subsequent parser/configuration check found one incomplete README example: composing only the portable fragment and dataset/sensor/model fragments omitted the post-training stage, rollout and observation-consistency settings. The example was corrected to extend the complete `cases/turbulent_combustion/configs/posttrain/global_distribution_canonical.yaml` profile first, then the portable SSS fragment. The README now identifies this as a combustion composition example, requires a completed SOURCE at validation and launch, and explains which case-specific contracts collaborators must supply.

All displayed case-command argument forms, data-helper arguments and help commands passed their actual parsers with dispatch intercepted before work began. The Brusselator base configuration resolved and validated. The corrected README YAML also resolved and passed `cli._load_case_config` validation using a temporary SOURCE-configuration-only fixture derived from `gl_rbf_cq_cached_kv_5000ep.yaml`; dataset reader/validator calls were patched to fail if invoked. Checks confirmed SOURCE model/data/sensor inheritance, the child physical measure, exactly the three SSS families, disabled native loss, member-MSE/PI feedback, factored execution, matching batch caps and ten-epoch plotting. The SOURCE configuration bytes remained unchanged. No dataset payload, model weights or GPU operations were used, and no training or assessment command was dispatched. Temporary configuration fixtures were removed after the check.

## Independent portability-fix verification

The fixes in `tests/test_car_round7_review100_readout.py`, `tests/test_coherence_readiness.py` and `tests/test_repository_architecture.py` were independently reviewed. Explicit controller/configuration fixtures replace incidental local campaign reads while retaining the existing assertions. Only the historical prediction-bank check skips when its required local artifacts are absent. The readiness stub now supplies the capability queried before mask validation. Canonical YAML exclusions use repository-relative path components, so an ancestor directory named `runs` no longer excludes the entire checkout. No additional defect or weakened scientific assertion was found; retain these fixes.

A new minimal source/config/test export contained 900 files (9,547,658 bytes), with verified copy hashes, no symlinks and no campaign payloads. Its absolute checkout path deliberately contains `runs`: local raw evidence locator `cases/turbulent_combustion/runs/coherence_adaptive_repair/round_13/cache/Independent_Portability_Review_R13_v1/runs/checkout`. A fresh process verified that `phycoflow_reconstruction` imported from that export rather than the editable workspace. The three complete test modules produced **19 passed, 1 skipped in 8.00 seconds** with OMP/MKL/OpenBLAS thread limits of two. The sole skip explicitly reports absent historical Round 7 prediction payloads. The attempt's `export_inventory.json`, `focused_pytest.log` and `test_receipt.json` retain the exact files, command, import identity and 8.833-second subprocess wall time.

This check used the existing dependency environment and covered the three repaired modules, not a hermetic installation or another full-suite run. It supplies portability evidence, not learning evidence. The active release export and all ongoing jobs were left untouched and uninspected; no production code changed.
