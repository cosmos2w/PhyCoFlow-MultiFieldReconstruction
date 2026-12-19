"""Collect report-specific tests only where their local runners are present."""

from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_ANALYSIS = _ROOT / "scripts/analysis"
_REPORTS = {round_id: _ANALYSIS / f"report_car_round{round_id}.py" for round_id in (
    2, 3, 4, 5, 6, 7, 9, 10, 11,
)}
_TEACHER = _ROOT / "scripts/posttraining/run_car_round4_teacher.py"

# These modules import a machine-local report tool during collection.
_REPORT_MODULES = {
    "test_car_round2_report_inputs.py": (2,),
    "test_car_round3_report.py": (3,),
    "test_car_round4_report.py": (3, 4),
    "test_car_round5_report.py": (5,),
    "test_car_round6_report_decision.py": (5, 6),
    "test_car_round7_report.py": (5, 6, 7),
    "test_car_round7_review100_readout.py": (5, 6, 7),
    "test_car_round8_final_assembly.py": (5,),
    "test_car_round8_j3_action_report.py": (5,),
    "test_car_round8_learning_summary.py": (5,),
    "test_car_round8_report.py": (5,),
    "test_car_scale_followup_report.py": (5, 6),
    "test_round2_report.py": (2,),
    "test_round9_component_report.py": (5,),
    "test_round9_learning_readout.py": (5, 9),
    "test_round9_report_pdf.py": (5, 9),
    "test_round10_costs.py": (5,),
    "test_round10_history_prefix.py": (5,),
    "test_round10_online_action_exposure.py": (5,),
    "test_round10_report.py": (5, 9, 10),
    "test_round10_review1000.py": (5,),
    "test_round10_transfer_readout.py": (5,),
    "test_round11_closeout_readout.py": (5,),
    "test_round11_extension_readouts.py": (5, 9, 10, 11),
    "test_round11_learning_readout.py": (5,),
    "test_round11_report.py": (5, 9, 10, 11),
}
collect_ignore = [
    name for name, rounds in _REPORT_MODULES.items()
    if any(not _REPORTS[round_id].is_file() for round_id in rounds)
]
if not _TEACHER.is_file():
    collect_ignore.append("test_teacher_stream_resume.py")

# In mixed modules, keep the shared calculation/contract tests enabled.
_MIXED_MODULES = {
    "test_car_round4_teacher_warm_cost.py": {
        "test_closed_fixture_produces_immutable_review": (_TEACHER,),
    },
    "test_empirical_teacher.py": {
        "test_reference_transform_cache_reuses_condition_identity": (_TEACHER,),
        "test_endpoint_replay_uses_exact_finite_mean_and_physical_units": (_TEACHER,),
    },
    "test_car_round6_assessment.py": {
        test: (_REPORTS[5], _REPORTS[6])
        for test in (
            "test_report_figure_case_uses_physical_mask_and_predeclared_cases",
            "test_learning_separates_raw_families_leaves_and_coefficients",
            "test_preparation_figures_keep_action_products_distinct_from_finite_shape",
            "test_grouped_query_report_uses_bound_geometry_and_saved_field_units",
        )
    },
}


def pytest_collection_modifyitems(items):
    for item in items:
        tests = _MIXED_MODULES.get(item.path.name, {})
        missing = [path.name for path in tests.get(getattr(item, "originalname", None), ())
                   if not path.is_file()]
        if missing:
            item.add_marker(pytest.mark.skip(reason=f"Local report inputs absent: {', '.join(missing)}"))
