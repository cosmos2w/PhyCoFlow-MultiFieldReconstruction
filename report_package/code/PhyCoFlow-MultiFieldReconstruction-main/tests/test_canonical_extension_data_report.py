"""Reports display measured fields and do not promote engineering fixtures."""

import pytest
from test_canonical_extension_numerics import case_module
from test_canonical_extension_training import engineering_dataset


def test_data_report_uses_real_training_fields_and_preserves_existing_pdf(tmp_path):
    build = case_module("canonical_extension", "data_report").build_data_report
    configs = {
        case: {
            "path": str(engineering_dataset(tmp_path, case)),
            "case": case,
            "engineering_only": True,
            "sensors": 8,
        }
        for case in ("ks", "brusselator")
    }
    output = tmp_path / "paper"
    result = build(configs, output)
    assert result["engineering_only"] is True
    assert result["training_trajectories"] == {"ks": 4, "brusselator": 4}
    assert (output / "manuscript.pdf").stat().st_size > 10000
    assert "not reconstruction evidence" in (output / "manuscript.md").read_text()
    old = (output / "manuscript.pdf").read_bytes()
    with pytest.raises(FileExistsError):
        build(configs, output)
    assert (output / "manuscript.pdf").read_bytes() == old
