"""Exact finite-sample moment bounds implied by scalar Wasserstein distance."""

import torch


def second_moment_certificate(prediction, reference):
    if prediction.shape != reference.shape or prediction.ndim < 2:
        raise ValueError("matched batched scalar samples are required")
    a, b = prediction.flatten(1), reference.flatten(1)
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError("moment certificates require finite samples")
    w2 = (a.sort(1).values - b.sort(1).values).square().mean(1).sqrt()
    rms_a, rms_b = a.square().mean(1).sqrt(), b.square().mean(1).sqrt()
    return {
        "wasserstein_w2": w2,
        "half_second_moment_error": 0.5 * (rms_a.square() - rms_b.square()).abs(),
        "wasserstein_bound": 0.5 * w2 * (rms_a + rms_b),
    }
