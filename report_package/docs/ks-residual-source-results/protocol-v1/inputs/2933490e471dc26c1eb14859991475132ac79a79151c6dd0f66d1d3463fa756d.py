"""Differentiable KS residual on a finite time interval and periodic space."""

import math

import torch

from phycoflow_reconstruction.contracts import LossBundle
from phycoflow_reconstruction.physics.operators import periodic_derivative, reshape_fields


def ks_residual(physical, times, *, domain_length=60.0):
    """Return interior-time PDE residual; no dense temporal derivative labels.

    The conservative nonlinear term uses a strict two-thirds Galerkin projection
    before multiplication and after differentiation. Native linear terms retain
    every spatial mode so unresolved reconstruction noise is not hidden.
    """
    if physical.ndim != 3 or physical.shape[1] < 3 or physical.shape[-1] < 4 or physical.dtype not in (torch.float32,torch.float64) or not bool(torch.isfinite(physical).all()):
        raise ValueError("KS residual needs finite real [batch,time,x] with >=3 times and >=4 points")
    if not math.isfinite(domain_length) or domain_length <= 0:
        raise ValueError("positive finite KS domain length required")
    if not isinstance(times,torch.Tensor) or times.shape != (physical.shape[1],) or not bool(torch.isfinite(times).all()):
        raise ValueError("stored times must align with the complete time axis")
    times = times.detach()
    differences = times.diff()
    if not bool((differences>0).all()) or not torch.allclose(differences, differences[:1].expand_as(differences), rtol=1e-5, atol=0):
        raise ValueError("strictly increasing uniform times required")
    n = physical.shape[-1]
    modes = torch.fft.fftfreq(n, d=1/n, device=physical.device, dtype=physical.dtype)
    wave = modes * (2*math.pi/domain_length)
    mask = modes.abs() < n/3
    transformed = torch.fft.fft(physical, dim=-1)
    projected = torch.fft.ifft(transformed * mask, dim=-1).real
    advection = 0.5*torch.fft.ifft(1j*wave*torch.fft.fft(projected.square(), dim=-1)*mask, dim=-1).real
    uxx = periodic_derivative(physical, axis=-1, domain_length=domain_length, order=2)
    uxxxx = periodic_derivative(uxx, axis=-1, domain_length=domain_length, order=2)
    denominator = (times[2:]-times[:-2]).to(physical)[None,:,None]
    ut = (physical[:,2:]-physical[:,:-2])/denominator
    return ut + (advection+uxx+uxxxx)[:,1:-1]


class KSSpaceTimePhysics:
    required_query_layout = "full_grid"

    def __init__(self, settings, data_spec, normalizer):
        if data_spec.field_names != ("u",) or data_spec.reconstruction_unit != "space_time_trajectory" or len(data_spec.logical_shape) != 2:
            raise ValueError("KS physics requires a complete single-field space-time trajectory")
        self.data_spec, self.normalizer = data_spec, normalizer
        self.domain_length = float(settings.get("domain_length", 60.0))
        self.residual_scale = float(settings.get("residual_scale", 1.0))
        if not all(math.isfinite(x) and x > 0 for x in (self.domain_length, self.residual_scale)):
            raise ValueError("positive finite domain length and residual scale required")

    def loss(self, prediction, batch):
        indices = batch.metadata.get("query_indices")
        if not isinstance(indices,torch.Tensor) or indices.shape != prediction.shape[:2] or not torch.equal(indices, torch.arange(prediction.shape[1],device=indices.device)[None].expand_as(indices)) or not bool(batch.query_valid_mask.all()) or any(tuple(shape) != self.data_spec.logical_shape for shape in batch.logical_shapes):
            raise ValueError("KS physics requires the complete ordered query grid")
        fields = reshape_fields(self.normalizer.decode(prediction), self.data_spec.logical_shape)[:,0]
        times = batch.metadata.get("sample_context", {}).get("time")
        if not isinstance(times, (tuple,list)) or len(times) != fields.shape[0] or not all(isinstance(t, torch.Tensor) and torch.equal(t, times[0]) for t in times):
            raise ValueError("KS physics requires shared stored time coordinates for every trajectory")
        residual = ks_residual(fields, times[0], domain_length=self.domain_length)
        total = (residual/self.residual_scale).square().mean()
        if not bool(torch.isfinite(total)):
            raise FloatingPointError("nonfinite KS residual loss")
        return LossBundle(total, {"physics_ks_residual_mse": total}, diagnostics={
            "temporal_derivative_source": "reconstruction_centered_difference",
            "boundary_operator": "periodic_space_nonperiodic_time",
            "nonlinear_operator": "two_thirds_Galerkin_conservative",
            "residual_scale": self.residual_scale,
        })

    @torch.no_grad()
    def evaluate(self, prediction, batch):
        result = self.loss(prediction,batch)
        return {"ks_residual_mse": float(result.total)*self.residual_scale**2, **result.diagnostics}


def build_physics_provider(settings, data_spec, normalizer):
    return KSSpaceTimePhysics(settings,data_spec,normalizer)
