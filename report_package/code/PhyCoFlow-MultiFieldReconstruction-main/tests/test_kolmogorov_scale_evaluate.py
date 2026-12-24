"""The legacy comparison must preserve physical observations across normalizers."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from test_kolmogorov_physics import laminar_batch, load_case_module

from phycoflow_reconstruction.data.normalization import FieldNormalizer


def test_legacy_conversion_preserves_physical_sensors_and_strips_privileged_inputs(monkeypatch):
    case = Path(__file__).resolve().parents[1] / "cases/kolmogorov"
    monkeypatch.syspath_prepend(str(case))
    module = load_case_module("scale_evaluate")
    batch = laminar_batch(128)
    new = FieldNormalizer([1.0, 2.0, 3.0], [2.0, 3.0, 4.0])
    old = FieldNormalizer([-1.0, -2.0, -3.0], [4.0, 5.0, 6.0])
    physical_target = batch.target_fields
    batch.target_fields = new.encode(physical_target)
    ids = torch.tensor([[0, 2, 256, 16254] * 2])
    batch.obs_indices = ids
    batch.obs_coords = batch.query_coords[0, ids[0]][None]
    field_ids = batch.obs_field_ids
    batch.obs_values = batch.target_fields[0, ids[0], field_ids[0]][None, :, None]
    data = SimpleNamespace(
        n=128,
        device=torch.device("cpu"),
        normalizer=new,
        sensor_lattice=64,
        coords=batch.query_coords[0] * 2 * torch.pi,
    )
    converted = module.legacy_batch(batch, data, old)
    expected = physical_target[0, ids[0], field_ids[0]][None]
    decoded = converted.obs_values[..., 0] * old.scale[field_ids] + old.offset[field_ids]
    torch.testing.assert_close(decoded, expected)
    torch.testing.assert_close(
        converted.query_coords[0, converted.obs_indices[0]], batch.obs_coords[0]
    )
    assert converted.target_fields is None
    assert set(converted.metadata) == {"query_indices"}
    assert converted.logical_shapes == ((64, 64),)
    assert batch.target_fields is not None
    batch.obs_indices[0, 0] = 1
    with pytest.raises(ValueError, match="off the common"):
        module.legacy_batch(batch, data, old)
