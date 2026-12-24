"""Read-only local objective gradients at raw or filtered Brusselator endpoints."""

import math

import torch

from cases.canonical_extension.model import model_inputs
from cases.canonical_filtered.endpoint import filtered_endpoint
from phycoflow_reconstruction.training.coherence_calibration import (
    gradient_cosine,
    gradient_norm,
    loss_gradients,
)


def gradient_row(
    model, batch, auxiliary, *, sampling_steps, filtered, grid, batch_seed, noise_seed
):
    """Keep every objective, including zero-gradient families; perform no update."""
    torch.manual_seed(batch_seed)
    prediction = model.differentiable_reconstruct(
        model_inputs(batch),
        steps=sampling_steps,
        generator=torch.Generator(device=batch.target_fields.device).manual_seed(noise_seed),
    )
    if filtered:
        prediction = filtered_endpoint(model, batch, prediction, grid=grid)
    observed = prediction.gather(1, batch.obs_indices[..., None].expand(-1, -1, 2))[:, :, :1]
    sensor_error = float((observed - batch.obs_values).abs().max().detach())
    if sensor_error != 0:
        raise ValueError("endpoint changed exact sensors")
    mse = (prediction - batch.target_fields).square().mean()
    native = model.training_loss(batch).total
    parts = {
        "MSE": mse,
        "Data": mse + 0.1 * native,
        **auxiliary.terms(prediction, batch, ("PDE", "A", "B", "C"), split="train"),
    }
    names = ("MSE", "Data", "PDE", "A", "B", "C")
    parameters = tuple(model.parameters())
    gradients = {
        name: loss_gradients(parts[name], parameters, retain_graph=i < len(names) - 1)
        for i, name in enumerate(names)
    }
    norms = {name: gradient_norm(gradients[name]) for name in names}
    losses = {name: float(parts[name].detach()) for name in names}
    if any(not math.isfinite(value) for value in (*norms.values(), *losses.values())):
        raise FloatingPointError("nonfinite objective or gradient")
    if norms["Data"] <= 1e-12:
        raise FloatingPointError("inactive Data gradient")
    cosines = {
        left: {
            right: None
            if norms[left] * norms[right] <= 1e-24
            else gradient_cosine(gradients[left], gradients[right], epsilon=1e-24)
            for right in names
        }
        for left in names
    }
    return {
        "filtered": filtered,
        "grid": grid if filtered else None,
        "batch_seed": batch_seed,
        "noise_seed": noise_seed,
        "sample_ids": list(batch.sample_ids),
        "raw_losses": losses,
        "native_retention_loss": float(native.detach()),
        "norms": norms,
        "cosines": cosines,
        "max_sensor_error": sensor_error,
    }
