"""Validation-only choices must respect the MSE guardrail."""

from test_kolmogorov_physics import load_case_module


def test_static_selection_rejects_more_vorticity_accurate_but_mse_damaging_arm(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "cases/kolmogorov"))
    module = load_case_module("scale_selection")
    rows = []
    for arm, mse, vort in [
        ("Base/best.pt", 2, 2),
        ("post_v1/Data/best.pt", 1, 1),
        ("post_v1/PDE_w0.1/best.pt", 1.02, 0.8),
        ("post_v1/A_w0.1/best.pt", 1.1, 0.5),
        ("post_v1/BC_w1/best.pt", 1.03, 0.85),
    ]:
        for trajectory in range(4):
            rows.append(
                {
                    "arm": arm,
                    "normalized_mse": mse,
                    "vorticity_relative_l2": vort,
                    "trajectory": trajectory,
                    "seed": 142,
                }
            )
    result = module.select(rows)
    assert result["candidate"] == "post_v1/BC_w1/best.pt"
    assert result["reference"] == "post_v1/PDE_w0.1/best.pt"
    assert result["status"] == "selected on validation only"


def test_adaptive_selection_preserves_original_and_predeclared_comparisons(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "cases/kolmogorov"))
    module = load_case_module("scale_selection")
    rows = [
        {
            "arm": arm,
            "normalized_mse": 1.0,
            "vorticity_relative_l2": error,
            "trajectory": 160,
            "seed": 142,
        }
        for arm, error in (
            ("post_v1/Data/best.pt", 1.0),
            ("post_v1/PDE_w1/best.pt", 0.6),
            ("post_v1/ABC_w1/best.pt", 0.95),
            ("post_v1/A_omega_w1/best.pt", 0.8),
            ("post_fourier_v1/B_fourier_w1/best.pt", 0.7),
        )
    ]
    result = module.select(rows)
    assert result["candidate"] == "post_fourier_v1/B_fourier_w1/best.pt"
    assert result["predeclared_candidate"] == "post_v1/A_omega_w1/best.pt"
    assert result["original_family_candidate"] == "post_v1/ABC_w1/best.pt"
