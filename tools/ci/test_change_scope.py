"""Check the fast path and the full CPU triggers without project dependencies."""

import unittest

from tools.ci.change_scope import classify, tracked_paths


class ChangeScopeTests(unittest.TestCase):
    def test_reading_docs_and_parameter_changes_use_fast_checks(self):
        paths = [
            "README.md",
            "cases/turbulent_combustion/README.md",
            "src/phycoflow_reconstruction/coherence/README.md",
            "cases/turbulent_combustion/configs/base/voronoi_cnn.yaml",
            "cases/turbulent_combustion/configs/posttrain/field_constrained_sss.yaml",
            "cases/turbulent_combustion/configs/normalization/train_mean_std.json",
            "configs/defaults/field_constrained_sss.yaml",
            "benchmarks/v0_integration/configs/periodic_physics_posttrain.yaml",
        ]
        self.assertEqual(classify(paths[:3]), set())
        self.assertEqual(classify(paths), {"parameters"})

    def test_training_and_shared_dependencies_require_full_cpu(self):
        for path in (
            "src/phycoflow_reconstruction/training/base_training.py",
            "src/phycoflow_reconstruction/training/post_training.py",
            "src/phycoflow_reconstruction/training/update_budget.py",
            "src/phycoflow_reconstruction/data/training_batches.py",
            "src/phycoflow_reconstruction/models/deterministic/voronoi_cnn.py",
            "cases/turbulent_combustion/run.py",
            "scripts/posttraining/run_qualification.py",
            "tests/test_scalable_post_training_integration.py",
            "pyproject.toml",
            "environment.yml",
        ):
            with self.subTest(path=path):
                self.assertIn("full", classify([path, "configs/defaults/field_constrained_sss.yaml"]))
        self.assertEqual(
            classify(["src/old_trainer.py", "docs/archived_trainer.py"]),
            {"full", "helper_syntax"},
        )

    def test_publication_ci_and_helpers_keep_targeted_checks(self):
        self.assertEqual(classify(["UpdatePlans/export.pdf", ".gitignore"]), {"publications"})
        self.assertEqual(classify(["tools/docs/check_markdown_links.py"]), {"publications"})
        self.assertEqual(classify([".github/workflows/ci.yml", "tools/ci/test_change_scope.py"]),
                         {"ci_rules"})
        self.assertEqual(classify(["scripts/analysis/plot_case.py"]), {"helper_syntax"})

    def test_no_changes_and_unavailable_comparisons_are_distinct(self):
        self.assertEqual(classify([]), set())
        self.assertIn("full", classify(None))
        self.assertEqual(tracked_paths(b"README.md\0configs/preset with spaces.yml\0"),
                         ["README.md", "configs/preset with spaces.yml"])
