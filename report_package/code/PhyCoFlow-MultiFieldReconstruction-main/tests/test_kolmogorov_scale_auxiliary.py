"""High-resolution auxiliary objectives reuse the declared families faithfully."""

from pathlib import Path
from types import SimpleNamespace

import torch
import yaml
from test_kolmogorov_physics import load_case_module

from phycoflow_reconstruction.contracts import DataSpec
from phycoflow_reconstruction.data.normalization import FieldNormalizer


def test_scale_auxiliary_is_differentiable_and_basis_is_fixed_across_restarts(
    tmp_path, monkeypatch
):
    case = Path(__file__).resolve().parents[1] / "cases/kolmogorov"
    monkeypatch.syspath_prepend(str(case))
    torch.set_num_threads(2)
    cfg = yaml.safe_load((case / "configs/canonical/scale256.yaml").read_text())
    cfg["coherence_grid"] = 8
    cfg["coherence"]["C"]["geometry"]["grid_shape"] = [8, 8]
    cfg["coherence"]["B"]["graph"]["num_modes"] = 18
    data = SimpleNamespace(
        n=32,
        device=torch.device("cpu"),
        spec=DataSpec(("u", "v", "p"), ("1",) * 3, 2, (32, 32)),
        normalizer=FieldNormalizer.identity(3),
    )
    module = load_case_module("scale_auxiliary")
    aux = module.ScaleAuxiliary(cfg, data, tmp_path, vorticity_scale=3.0)
    torch.manual_seed(51)
    target = torch.randn(4, 1024, 3)
    prediction = (target + 0.1 * torch.randn_like(target)).requires_grad_()
    batch = SimpleNamespace(target_fields=target)
    names = ("A", "B", "C", "A_self", "B_energy", "C_self", "A_omega")
    terms = aux.terms(prediction, batch, names)
    assert all(torch.isfinite(value) and value >= 0 for value in terms.values())
    sum(terms.values()).backward()
    assert torch.isfinite(prediction.grad).all() and prediction.grad.norm() > 0
    restarted = module.ScaleAuxiliary(cfg, data, tmp_path, vorticity_scale=3.0)
    repeated = restarted.terms(prediction.detach(), batch, names)
    for key in names:
        torch.testing.assert_close(terms[key], repeated[key], rtol=0, atol=0)
    assert module.arm_terms("ABC_omega") == ("A_omega", "B", "C")
