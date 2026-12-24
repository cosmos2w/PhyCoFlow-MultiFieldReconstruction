"""Case-local spectral mechanism ablations; historical implementations stay frozen."""

from itertools import combinations

import torch

from phycoflow_reconstruction.coherence.families.cross_spectrum.statistics import (
    band_energies,
    normalized_cross_band_coupling,
    off_diagonal_pair_mean_square_values,
)


def spectral_loss(
    prediction, reference, *, coherence="complex", support="full", power=True, bands=False
):
    if prediction.shape != reference.shape or prediction.ndim != 4:
        raise ValueError("matched [ensemble, fields, H, W] tensors required")
    if prediction.shape[0] < 3 or prediction.shape[1] < 2:
        raise ValueError("at least three samples and two fields required")
    if coherence not in {"complex", "magnitude", "none"}:
        raise ValueError("unknown same-mode coherence statistic")
    if support not in {"full", "restricted"}:
        raise ValueError("unknown Fourier support")
    floor, support_fraction = 1e-12, 1e-8
    reference = reference.detach()
    a = torch.fft.fft2(prediction, norm="forward").flatten(2)[:, :, 1:]
    b = torch.fft.fft2(reference, norm="forward").flatten(2)[:, :, 1:]
    if support == "restricted" or bands:
        h, w = prediction.shape[-2:]
        ky = torch.fft.fftfreq(h, d=1 / h, device=prediction.device)
        kx = torch.fft.fftfreq(w, d=1 / w, device=prediction.device)
        radii = (ky[:, None].square() + kx[None, :].square()).sqrt().flatten()[1:]
    if support == "restricted":
        keep = ((ky[:, None].abs() < 16) & (kx[None, :].abs() < 16)).flatten()[1:]
        a, b = a[..., keep], b[..., keep]
        radii = radii[keep]
    pa, pb = a.abs().square().mean(0), b.abs().square().mean(0)
    power_loss = (pa.clamp_min(floor).log() - pb.clamp_min(floor).log()).square().mean()
    costs = []
    for i, j in combinations(range(prediction.shape[1]), 2):
        if coherence == "none":
            break
        active = (pb[i] > torch.maximum(pb[i].max() * support_fraction, pb.new_tensor(floor))) & (
            pb[j] > torch.maximum(pb[j].max() * support_fraction, pb.new_tensor(floor))
        )
        if not bool(active.any()):
            continue
        ca = (a[:, i] * a[:, j].conj()).mean(0) / (pa[i] * pa[j]).clamp_min(floor**2).sqrt()
        cb = (b[:, i] * b[:, j].conj()).mean(0) / (pb[i] * pb[j]).clamp_min(floor**2).sqrt()
        if coherence == "magnitude":
            ca, cb = ca.abs().square(), cb.abs().square()
        costs.append((ca[active] - cb[active]).abs().square().mean())
    same = torch.stack(costs).mean() if costs else prediction.sum() * 0
    result = (power_loss * power + same) / 2
    if bands:
        band_ids = (radii >= 4).long() + (radii >= 12).long()
        ea = band_energies(a.transpose(1, 2), band_ids)
        eb = band_energies(b.transpose(1, 2), band_ids)
        ca = normalized_cross_band_coupling(ea, floor)
        cb = normalized_cross_band_coupling(eb, floor)
        pairs = tuple(combinations(range(prediction.shape[1]), 2))
        result = result + 0.5 * off_diagonal_pair_mean_square_values(ca, cb, pairs).mean()
    return result
