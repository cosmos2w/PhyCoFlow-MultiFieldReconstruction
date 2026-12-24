"""Exploratory full-grid auto-power and phase-sensitive cross-spectrum coherence."""

from itertools import combinations

import torch


def fourier_components(prediction, reference, *, floor=1e-12, support_fraction=1e-8):
    if prediction.shape != reference.shape or prediction.ndim != 4:
        raise ValueError("Fourier coherence requires matched [B,C,H,W] fields")
    if prediction.shape[0] < 3 or prediction.shape[1] < 2:
        raise ValueError("Fourier coherence requires at least three samples and two fields")
    if floor <= 0 or not 0 < support_fraction < 1:
        raise ValueError("positive floor and an interior support fraction are required")
    a = torch.fft.fft2(prediction, norm="forward").flatten(2)[:, :, 1:]
    b = torch.fft.fft2(reference, norm="forward").flatten(2)[:, :, 1:]
    pa, pb = a.abs().square().mean(0), b.abs().square().mean(0)
    power = (pa.clamp_min(floor).log() - pb.clamp_min(floor).log()).square().mean()
    phase_costs = []
    for i, j in combinations(range(prediction.shape[1]), 2):
        active = (pb[i] > torch.maximum(pb[i].max() * support_fraction, pb.new_tensor(floor))) & (
            pb[j] > torch.maximum(pb[j].max() * support_fraction, pb.new_tensor(floor))
        )
        if not bool(active.any()):
            continue
        ca = (a[:, i] * a[:, j].conj()).mean(0) / (pa[i] * pa[j]).clamp_min(floor**2).sqrt()
        cb = (b[:, i] * b[:, j].conj()).mean(0) / (pb[i] * pb[j]).clamp_min(floor**2).sqrt()
        phase_costs.append((ca[active] - cb[active]).abs().square().mean())
    phase = torch.stack(phase_costs).mean() if phase_costs else prediction.sum() * 0
    return {"power": power, "phase": phase}
