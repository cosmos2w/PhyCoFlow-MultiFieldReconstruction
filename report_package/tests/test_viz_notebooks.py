import json
import os
from pathlib import Path
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def execute_notebook(relative_path):
    path = ROOT / relative_path
    notebook = json.loads(path.read_text(encoding="utf-8"))
    namespace = {"__name__": "__notebook_test__"}
    previous = os.environ.get("PHYCOFLOW_VIZ_SMOKE")
    os.environ["PHYCOFLOW_VIZ_SMOKE"] = "1"
    try:
        for cell in notebook["cells"]:
            if cell["cell_type"] != "code":
                continue
            source = "".join(cell["source"])
            exec(compile(source, f"{path}::{cell.get('id', 'cell')}", "exec"), namespace)
    finally:
        if previous is None:
            os.environ.pop("PHYCOFLOW_VIZ_SMOKE", None)
        else:
            os.environ["PHYCOFLOW_VIZ_SMOKE"] = previous
    return notebook, namespace


class VisualizationNotebookTests(unittest.TestCase):
    def test_index_links_to_each_case_notebook(self):
        index = json.loads((ROOT / "datagen/viz.ipynb").read_text(encoding="utf-8"))
        text = "".join(
            "".join(cell["source"])
            for cell in index["cells"]
            if cell["cell_type"] == "markdown"
        )
        for relative_path in (
            "ks/viz.ipynb",
            "burgers/viz.ipynb",
            "navier_stokes/viz.ipynb",
        ):
            self.assertIn(relative_path, text)
            self.assertTrue((ROOT / "datagen" / relative_path).is_file())

    def test_ks_notebook_runs_and_exposes_a_finite_trajectory(self):
        notebook, result = execute_notebook("datagen/ks/viz.ipynb")

        self.assertEqual(notebook["nbformat"], 4)
        self.assertEqual(result["case_name"], "kuramoto_sivashinsky")
        fields = result["fields"]
        self.assertEqual(fields.ndim, 3)
        self.assertEqual(fields.shape[1], 1)
        self.assertEqual(fields.shape[0], result["times"].size)
        self.assertEqual(result["domain_length"], 60.0)
        self.assertGreater(result["burn_in_time"], 0.0)
        self.assertTrue(np.isfinite(fields).all())
        self.assertGreater(float(np.std(fields[-1, 0])), 1.0e-4)
        self.assertIn("relative_pde_residual", result["diagnostics"])
        self.assertLess(result["diagnostics"]["relative_pde_residual"], 1.0e-2)

    def test_burgers_notebook_runs_and_resolves_a_viscous_shock(self):
        notebook, result = execute_notebook("datagen/burgers/viz.ipynb")

        self.assertEqual(notebook["nbformat"], 4)
        self.assertEqual(result["case_name"], "viscous_burgers")
        fields = result["fields"]
        self.assertEqual(fields.ndim, 3)
        self.assertEqual(fields.shape[1], 1)
        self.assertEqual(fields.shape[0], result["times"].size)
        self.assertTrue(np.isfinite(fields).all())
        self.assertGreater(result["diagnostics"]["maximum_abs_gradient"], 0.1)
        self.assertLess(result["diagnostics"]["relative_pde_residual"], 1.0e-2)

    def test_brusselator_notebook_runs_and_exposes_two_coupled_fields(self):
        notebook, result = execute_notebook("datagen/brusselator/viz.ipynb")

        self.assertEqual(notebook["nbformat"], 4)
        self.assertEqual(result["case_name"], "brusselator")
        fields = result["fields"]
        self.assertEqual(fields.ndim, 4)
        self.assertEqual(fields.shape[1], 2)
        self.assertEqual(fields.shape[0], result["times"].size)
        self.assertTrue(np.isfinite(fields).all())
        self.assertTrue((fields > 0.0).all())
        self.assertGreater(float(np.std(fields[-1, 0])), 1.0e-5)
        self.assertIn("relative_pde_residual_u", result["diagnostics"])
        self.assertIn("relative_pde_residual_v", result["diagnostics"])
        self.assertLess(result["diagnostics"]["relative_pde_residual_u"], 1.0e-2)
        self.assertLess(result["diagnostics"]["relative_pde_residual_v"], 1.0e-2)

    def test_navier_stokes_notebook_runs_with_velocity_pressure_and_constraints(self):
        notebook, result = execute_notebook("datagen/navier_stokes/viz.ipynb")

        self.assertEqual(notebook["nbformat"], 4)
        self.assertEqual(result["case_name"], "navier_stokes")
        fields = result["fields"]
        self.assertEqual(fields.ndim, 4)
        self.assertEqual(fields.shape[1], 3)
        self.assertEqual(fields.shape[0], result["times"].size)
        self.assertEqual(result["channel_names"], ("u", "v", "p"))
        self.assertEqual(result["reynolds_number"], 40.0)
        self.assertEqual(result["forcing_wavenumber"], 4)
        self.assertGreater(result["burn_in_time"], 0.0)
        self.assertEqual(result["vorticity"].shape[0], result["times"].size)
        self.assertTrue(np.isfinite(fields).all())
        self.assertLess(result["diagnostics"]["maximum_divergence_rms"], 1.0e-10)
        self.assertLess(result["diagnostics"]["maximum_pressure_mean"], 1.0e-10)
        self.assertIn("relative_momentum_residual_u", result["diagnostics"])
        self.assertIn("relative_momentum_residual_v", result["diagnostics"])
        self.assertLess(result["diagnostics"]["relative_momentum_residual_u"], 1.0e-2)
        self.assertLess(result["diagnostics"]["relative_momentum_residual_v"], 1.0e-2)


if __name__ == "__main__":
    unittest.main()
