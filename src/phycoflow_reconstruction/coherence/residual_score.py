"""Squared residual inner products shared by position-sensitive diagnostics."""

import torch


def squared_residual_terms(residuals, weights, *, mode):
    """Return score, attraction and separation per condition and field.

    Residuals are real [members, conditions, features, fields] and feature
    weights are [features]. Paired scoring uses one squared residual (J1).
    Conditional scoring (JN) crosses distinct independent draws. Empirical
    scoring uses the squared residual of the finite ensemble mean.
    """
    if (
        residuals.ndim != 4
        or not all(residuals.shape)
        or not residuals.is_floating_point()
        or mode not in ("paired", "conditional", "empirical")
        or (len(residuals) != 1 if mode == "paired" else len(residuals) < 2)
    ):
        raise ValueError("real residuals [J,B,K,C] and a matching ensemble mode are required")
    with torch.autocast(device_type=residuals.device.type, enabled=False):
        residuals = residuals.to(dtype=torch.promote_types(residuals.dtype, torch.float32))
        weights = torch.as_tensor(weights, device=residuals.device)
        if (
            weights.shape != (residuals.shape[-2],)
            or weights.is_complex()
            or not torch.isfinite(weights).all()
            or (weights < 0).any()
            or not (weights > 0).any()
        ):
            raise ValueError("feature weights must be finite, nonnegative and have positive mass")
        return _weighted_terms(residuals, weights, mode=mode)


def _weighted_terms(residuals, weights, *, mode):
    """Caller has validated the ensemble mode and weights."""
    count = len(residuals)
    feature_weights = weights.to(residuals)[:, None]

    def inner(left, right):
        return (left * right * feature_weights).sum(-2)

    if mode == "paired":
        score = inner(residuals[0], residuals[0])
    elif mode == "empirical":
        mean = residuals.mean(0)
        score = inner(mean, mean)
    else:
        # Sum unordered pairs by a running prefix, without a J by J array
        # or a nondeterministic CUDA cumulative sum.
        prefix = residuals[0]
        score = inner(prefix, residuals[1])
        for j in range(2, count):
            prefix = prefix + residuals[j - 1]
            score = score + inner(prefix, residuals[j])
        score = score / (count * (count - 1) / 2)
    if mode == "paired":
        return {"score": score, "attraction": score, "separation": torch.zeros_like(score)}
    attraction = inner(residuals, residuals).mean(0)
    centered = residuals - residuals.mean(0)
    separation = inner(centered, centered).sum(0) / (count - int(mode == "conditional"))
    return {"score": score, "attraction": attraction, "separation": separation}
