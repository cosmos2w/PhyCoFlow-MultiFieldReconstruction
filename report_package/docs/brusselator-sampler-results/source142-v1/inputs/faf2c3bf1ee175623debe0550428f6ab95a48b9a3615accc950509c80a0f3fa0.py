"""Alias-controlled periodic resolution comparisons for static reconstruction."""

from __future__ import annotations

import torch


def periodic_resample(fields, n):
    """Fourier resampling; discard the ambiguous even-grid Nyquist boundaries.

    The retained support is |kx|,|ky| < min(input_n, output_n)/2. Physical-domain
    amplitudes are preserved by forward-normalized Fourier coefficients.
    """
    h, w = fields.shape[-2:]
    if h != w or h % 2 or n % 2 or n < 2:
        raise ValueError("periodic resampling requires square even grids")
    cutoff = min(h, n) // 2
    spectrum = torch.fft.fftshift(torch.fft.fft2(fields, norm="forward"), dim=(-2, -1))
    core = spectrum[
        ..., h // 2 - cutoff + 1 : h // 2 + cutoff, h // 2 - cutoff + 1 : h // 2 + cutoff
    ]
    output = spectrum.new_zeros(*fields.shape[:-2], n, n)
    output[..., n // 2 - cutoff + 1 : n // 2 + cutoff, n // 2 - cutoff + 1 : n // 2 + cutoff] = core
    return torch.fft.ifft2(torch.fft.ifftshift(output, dim=(-2, -1)), norm="forward").real


def static_measures(prediction, target, normalizer):
    from physical_metrics import compare_fields

    result = compare_fields(prediction, target)
    a = normalizer.encode(prediction.flatten(2).transpose(1, 2))
    b = normalizer.encode(target.flatten(2).transpose(1, 2))
    result["normalized_mse"] = (a - b).square().mean((1, 2))
    for i, name in enumerate(("u", "v", "p")):
        result[f"{name}_normalized_mse"] = (a[..., i] - b[..., i]).square().mean(1)
    return result
