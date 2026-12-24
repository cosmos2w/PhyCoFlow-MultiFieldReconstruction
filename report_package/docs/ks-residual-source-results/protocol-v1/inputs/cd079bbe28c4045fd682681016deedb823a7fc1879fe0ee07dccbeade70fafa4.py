"""Per-trajectory physical errors; coherence descriptors are labeled separately."""

import torch

from cases.ks.physics import ks_residual
from phycoflow_reconstruction.physics.operators import periodic_derivative


def derivative(field, axis, length, order=1):
    return periodic_derivative(field, axis=axis, domain_length=length, order=order)


def _mean(field):
    return field.flatten(1).mean(1)


def _relative_error(a, b, floor):
    return _mean((a - b).square()) / _mean(b.square()).clamp_min(floor)


@torch.no_grad()
def ks_metrics(prediction, reference, *, times, domain_length, field_scale):
    if prediction.shape != reference.shape or prediction.ndim != 3 or field_scale <= 0:
        raise ValueError(
            "KS metrics require matched [trajectory,time,space] and positive training scale"
        )
    a, b = prediction.double(), reference.double()
    times = torch.as_tensor(times, device=a.device, dtype=a.dtype)
    ra, rb = [ks_residual(f, times, domain_length=domain_length) for f in (a, b)]
    dt = times[2:] - times[:-2]
    ta, tb = [(f[:, 2:] - f[:, :-2]) / dt[None, :, None] for f in (a, b)]
    xa, xb = [derivative(f, -1, domain_length) for f in (a, b)]
    xxa, xxb = [derivative(f, -1, domain_length, 2) for f in (a, b)]
    ea, eb = [0.5 * f.square().mean(-1) for f in (a, b)]
    pa, pb = [f.square().mean(-1) for f in (xa, xb)]
    da, db = [f.square().mean(-1) for f in (xxa, xxb)]
    ba, bb = [
        (e[:, 2:] - e[:, :-2]) / dt[None] - p[:, 1:-1] + d[:, 1:-1]
        for e, p, d in ((ea, pa, da), (eb, pb, db))
    ]
    sa, sb = [torch.fft.rfft(f, norm="forward").abs().square().mean(1) for f in (a, b)]
    # Parseval weights: double positive frequencies except the even-grid Nyquist.
    weights = torch.full_like(sa, 2.0)
    weights[:, 0] = 1
    if a.shape[-1] % 2 == 0:
        weights[:, -1] = 1
    sa, sb = sa * weights, sb * weights
    base_floor = field_scale**2 * 1e-12
    k = 2 * torch.pi / domain_length
    result = {
        "normalized_mse": _mean((a - b).square()) / field_scale**2,
        "temporal_derivative_error": _relative_error(ta, tb, base_floor),
        "spatial_gradient_error": _relative_error(xa, xb, base_floor * k**2),
        "curvature_error": _relative_error(xxa, xxb, base_floor * k**4),
        "energy_relative_error": (ea.mean(1) - eb.mean(1)).abs()
        / eb.mean(1).abs().clamp_min(base_floor),
        "production_relative_error": (pa.mean(1) - pb.mean(1)).abs()
        / pb.mean(1).abs().clamp_min(base_floor * k**2),
        "dissipation_relative_error": (da.mean(1) - db.mean(1)).abs()
        / db.mean(1).abs().clamp_min(base_floor * k**4),
        "energy_balance_rms": ba.square().mean(1).sqrt(),
        "target_energy_balance_rms": bb.square().mean(1).sqrt(),
        "energy_balance_error": _mean((ba - bb).square())
        / (pb.square().mean(1) + db.square().mean(1)).clamp_min(base_floor**2),
        "mean_field_error": _mean((a.mean(-1) - b.mean(-1)).square()) / field_scale**2,
        "pde_residual_mse": _mean(ra.square()),
        "target_pde_residual_mse": _mean(rb.square()),
        "spectrum_relative_error": (sa - sb).abs().sum(1) / sb.sum(1).clamp_min(base_floor),
    }
    result["derivative_composite_error"] = 0.5 * (
        result["temporal_derivative_error"] + result["curvature_error"]
    )
    if not all(torch.isfinite(v).all() for v in result.values()):
        raise FloatingPointError("nonfinite KS physical metrics")
    return result


@torch.no_grad()
def brusselator_metrics(prediction, reference, *, temporal_derivative, domain_length, field_scales):
    if (
        prediction.shape != reference.shape
        or prediction.ndim != 4
        or prediction.shape[1] != 2
        or temporal_derivative.shape != prediction.shape
    ):
        raise ValueError(
            "Brusselator metrics need matched [trajectory,2,y,x] and paired time context"
        )
    a, b, td = [f.double() for f in (prediction, reference, temporal_derivative)]
    scales = torch.as_tensor(field_scales, device=a.device, dtype=a.dtype)
    if scales.shape != (2,) or not bool((scales > 0).all()):
        raise ValueError("two positive training field scales required")
    result = {"normalized_mse": _mean(((a - b) / scales[None, :, None, None]).square())}
    laplacians = []
    k = 2 * torch.pi / domain_length
    for j, name in enumerate(("u", "v")):
        gradients = [
            torch.stack([derivative(f[:, j], axis, domain_length) for axis in (-2, -1)], 1)
            for f in (a, b)
        ]
        lap = [
            sum(derivative(f[:, j], axis, domain_length, 2) for axis in (-2, -1)) for f in (a, b)
        ]
        laplacians.append(lap)
        result[f"{name}_normalized_mse"] = _mean((a[:, j] - b[:, j]).square()) / scales[j] ** 2
        result[f"{name}_gradient_error"] = _relative_error(
            *gradients, scales[j] ** 2 * k**2 * 1e-12
        )
        result[f"{name}_laplacian_error"] = _relative_error(*lap, scales[j] ** 2 * k**4 * 1e-12)
    qa, qb = [f[:, 0].square() * f[:, 1] for f in (a, b)]
    result["reaction_rate_error"] = _relative_error(qa, qb, 1e-12)
    means_a, means_b = a.mean((-2, -1)), b.mean((-2, -1))
    result["mean_concentration_error"] = (
        (means_a - means_b).square() / means_b.square().clamp_min(1e-12)
    ).mean(1)
    result["positivity_violation_fraction"] = _mean((a < 0).to(a))
    result["positivity_violation_mse"] = _mean(torch.relu(-a).square())
    for prefix, f, q, index in (("", a, qa, 0), ("target_", b, qb, 1)):
        ru = td[:, 0] - laplacians[0][index] - (1 - 4 * f[:, 0] + q)
        rv = td[:, 1] - 0.1 * laplacians[1][index] - (3 * f[:, 0] - q)
        result[f"{prefix}paired_pde_residual_mse"] = 0.5 * (_mean(ru.square()) + _mean(rv.square()))
        balance = (td[:, 0] + td[:, 1]).mean((-2, -1)) - (1 - f[:, 0].mean((-2, -1)))
        result[f"{prefix}integral_balance_squared"] = balance.square()
    result["integral_balance_error"] = (means_a[:, 0] - means_b[:, 0]).square()
    sa, sb = [torch.fft.fft2(f, norm="forward").abs().square() for f in (a, b)]
    # Fluctuation spectrum excludes DC, which is reported through concentrations.
    sa[..., 0, 0] = 0
    sb[..., 0, 0] = 0
    result["spectrum_relative_error"] = (
        (sa - sb).abs().flatten(2).sum(-1).div(sb.flatten(2).sum(-1).clamp_min(1e-12)).mean(1)
    )
    if not all(torch.isfinite(v).all() for v in result.values()):
        raise FloatingPointError("nonfinite Brusselator physical metrics")
    return result


def batch_metrics(data, prediction, batch):
    a, b = [
        data.normalizer.decode(f)
        .transpose(1, 2)
        .reshape(f.shape[0], len(data.spec.field_names), *data.logical_shape)
        for f in (prediction, batch.target_fields)
    ]
    if data.case == "ks":
        return ks_metrics(
            a[:, 0],
            b[:, 0],
            times=data.times,
            domain_length=data.metadata["domain_length"],
            field_scale=float(data.normalizer.scale[0]),
        )
    td = (
        batch.metadata["sample_context"]["physics"]["temporal_derivative"]
        .to(a)
        .transpose(1, 2)
        .reshape_as(a)
    )
    return brusselator_metrics(
        a,
        b,
        temporal_derivative=td,
        domain_length=data.metadata["domain_length"],
        field_scales=data.normalizer.scale,
    )
