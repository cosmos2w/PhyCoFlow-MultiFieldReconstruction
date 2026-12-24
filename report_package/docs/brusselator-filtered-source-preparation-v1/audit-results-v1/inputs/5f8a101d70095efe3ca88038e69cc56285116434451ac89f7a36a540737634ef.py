"""Local filtered-source diagnostics use real objectives without updating weights."""

import torch
from test_canonical_extension_numerics import case_module
from test_canonical_filtered_endpoint import problem


def test_paired_diagnostic_retains_all_objectives_and_does_not_update_model(tmp_path):
    row = case_module("canonical_filtered", "diagnostic").gradient_row
    data, model, batch = problem(tmp_path)
    batch = data.training_batch(4, seed=700000)
    auxiliary = case_module("canonical_extension", "auxiliary").CanonicalAuxiliary(
        data, {"brusselator_grid": 8}
    )
    before = {name: value.clone() for name, value in model.state_dict().items()}
    try:
        records = [
            row(
                model,
                batch,
                auxiliary,
                sampling_steps=2,
                filtered=filtered,
                grid=8,
                batch_seed=700000,
                noise_seed=800000,
            )
            for filtered in (False, True)
        ]
        for record in records:
            assert set(record["norms"]) == {"MSE", "Data", "A", "B", "C", "PDE"}
            assert record["norms"]["Data"] > 0
            assert record["max_sensor_error"] == 0
            assert record["sample_ids"] == list(batch.sample_ids)
            for left, values in record["cosines"].items():
                for right, value in values.items():
                    assert value == record["cosines"][right][left]
                    assert value is None or -1.000001 <= value <= 1.000001
        assert records[0]["raw_losses"]["MSE"] != records[1]["raw_losses"]["MSE"]
        assert records[0]["native_retention_loss"] == records[1]["native_retention_loss"]
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, before[name], atol=0, rtol=0)
    finally:
        data.close()
