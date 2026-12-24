"""Observation isolation and mixed-boundary conditional diffusion checks."""

import pytest
import torch

from test_canonical_extension_numerics import case_module
from test_canonical_extension_physics import trajectory_batch


def test_ks_conditioning_uses_only_observations_and_sampling_clamps_them():
    module = case_module("canonical_extension", "model")
    times = torch.arange(9, dtype=torch.float32)*0.25
    fields = times[:,None].expand(9,64)[None]
    batch = trajectory_batch(fields,times)
    torch.manual_seed(511)
    model = module.CanonicalDiffusion("ks", (9,64), base_channels=4, channel_multipliers=(1,2), num_res_blocks=1, time_embed_dim=16, attention_levels=(), training_timesteps=16)
    values, mask, context = model.conditioning(batch)
    torch.testing.assert_close(context[:,0], fields)
    native = model.training_loss(batch).total
    clean = module.model_inputs(batch)
    assert clean.target_fields is None and set(clean.metadata) == {"query_indices"}
    batch.target_fields = torch.full_like(batch.target_fields,float("nan"))
    batch.metadata["sample_context"]["physics"] = {"temporal_derivative":torch.full_like(values,float("nan"))}
    torch.testing.assert_close(model.conditioning(batch)[2],context)
    prediction = model.differentiable_reconstruct(clean,steps=2,generator=torch.Generator().manual_seed(16))
    torch.testing.assert_close(prediction.gather(1,batch.obs_indices[...,None]),batch.obs_values,rtol=0,atol=0)
    loss = prediction.square().mean()+native
    loss.backward()
    assert any(p.grad is not None and p.grad.norm()>0 for p in model.parameters())
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())


def test_ks_convolution_wraps_space_but_never_the_time_endpoints():
    module = case_module("canonical_extension", "model")
    convolution = module.SpatialPeriodicConv2d(1,1,3,padding=1,bias=False)
    with torch.no_grad():
        convolution.weight.fill_(1)
    field = torch.zeros(1,1,9,16)
    field[0,0,-1,0] = 1
    result = convolution(field)
    assert result[0,0,0].abs().max() == 0
    assert result[0,0,-1,-1] > 0
    model = module.CanonicalDiffusion("ks", (9,64), base_channels=4, channel_multipliers=(1,2), num_res_blocks=1, time_embed_dim=16, attention_levels=(), training_timesteps=16)
    convolutions = [layer for layer in model.modules() if isinstance(layer,torch.nn.Conv2d)]
    assert convolutions and all(isinstance(layer,module.SpatialPeriodicConv2d) for layer in convolutions)


@pytest.mark.parametrize("problem", ["missing_endpoint", "hole", "irregular_columns"])
def test_ks_conditioning_rejects_undeclared_sensor_geometry(problem):
    module = case_module("canonical_extension", "model")
    times = torch.arange(9,dtype=torch.float32)*0.25
    batch = trajectory_batch(times[:,None].expand(9,64)[None],times)
    model = module.CanonicalDiffusion("ks", (9,64), base_channels=4, channel_multipliers=(1,2), num_res_blocks=1, time_embed_dim=16, attention_levels=(), training_timesteps=16)
    if problem == "missing_endpoint":
        batch.obs_valid_mask &= batch.obs_indices < 8*64
    elif problem == "hole":
        batch.obs_valid_mask[0,3] = False
    else:
        batch.obs_valid_mask &= batch.obs_indices % 64 != 8
    with pytest.raises(ValueError,match="regular"):
        model.conditioning(batch)
