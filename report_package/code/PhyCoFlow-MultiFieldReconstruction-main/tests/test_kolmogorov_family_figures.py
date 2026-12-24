"""The development report retains ineligible choices and fixed-step trade-offs."""

from pathlib import Path

from test_kolmogorov_family_selection import selection_panel
from test_kolmogorov_physics import load_case_module


def test_family_paper_renders_all_searches_and_labels_development_limits(tmp_path, monkeypatch):
    rows, cells = selection_panel(monkeypatch)
    selection = load_case_module("scale_family_selection").select_validation_candidates(
        rows, "full_complex_p0_b0", cells
    )
    metrics = load_case_module("scale_mechanism_report").METRICS
    rows = [{**dict.fromkeys(metrics, 1.0), "independent_extra_metric": 2.0, **r} for r in rows]
    data = [r for r in rows if r["arm"].endswith("/Data/best.pt")]
    rows += [
        {**r, "arm": str(Path(r["arm"]).with_name("last.pt")), "selected_step": 200} for r in rows
    ]
    rows += [{**r, "arm": "Base/best.pt"} for r in data]
    module = load_case_module("scale_family_figures")
    module.render_family_report(rows, {"selection": selection}, tmp_path)
    assert (tmp_path / "manuscript.pdf").read_bytes().startswith(b"%PDF")
    text = (tmp_path / "manuscript.md").read_text()
    assert "Development validation" in text
    assert "not fresh confirmation" in text
    assert "C: no eligible candidate" in text
    for name in (
        "family_search",
        "selected_tradeoffs",
        "selected_vs_final",
        "validation_intervals",
    ):
        assert (tmp_path / f"{name}.pdf").exists()
    assert (tmp_path / "all_candidate_metrics.csv").exists()
    assert (
        "independent_extra_metric"
        in (tmp_path / "all_candidate_metrics.csv").read_text().splitlines()[0]
    )
