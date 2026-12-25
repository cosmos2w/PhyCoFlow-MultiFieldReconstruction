"""Architecture compatibility of inherited stage-2 Latent FM checkpoints."""

import pytest
import torch

from phycoflow_reconstruction.contracts import DataSpec
from phycoflow_reconstruction.models import build_model


@pytest.mark.parametrize(
    "settings,hidden,width,depth",
    [
        ({}, 32, 64, 3),
        ({"autoencoder_channels": 8, "velocity_width": 12, "velocity_depth": 4}, 8, 12, 4),
    ],
)
def test_inherited_latent_dimensions_and_frozen_autoencoder(tmp_path, settings, hidden, width, depth):
    spec = DataSpec(("u", "v"), ("1", "1"), 2, (4, 4), mesh_type="structured")
    config = {"name": "latent_fm", "latent_channels": 4, **settings}
    source = build_model({**config, "stage": 1}, spec)
    path = tmp_path / "stage1.pt"
    torch.save(
        {"model_name": "latent_fm", "model_config": {"stage": 1}, "model": source.state_dict()},
        path,
    )
    model = build_model({**config, "stage": 2, "stage1_checkpoint": str(path)}, spec)
    assert not model.rollout_checkpointing
    assert all(not p.requires_grad for p in model.autoencoder.parameters())
    torch.testing.assert_close(model.autoencoder.state_dict(), source.autoencoder.state_dict())

    # Strict loading depends on both layer indices and widths, including the old defaults.
    params = model.state_dict()
    assert params["autoencoder.encoder.0.weight"].shape == (hidden, 2, 3, 3)
    assert params["autoencoder.decoder.2.weight"].shape == (2, hidden, 3, 3)
    assert params["velocity.network.0.weight"].shape == (width, 9, 3, 3)
    for index in range(1, depth - 1):
        assert params[f"velocity.network.{2 * index}.weight"].shape == (width, width, 3, 3)
    assert params[f"velocity.network.{2 * (depth - 1)}.weight"].shape == (4, width, 3, 3)
