"""A two-draw score for spatial composition on the periodic 256² grid."""

from __future__ import annotations

import math

import torch
from torch import nn

SIDE = 256


class SpatialScale(nn.Module):
    """Mean inner product of bandpass residuals from two independent draws.

    The cross product targets the conditional mean map without adding a draw
    variance penalty. A single pair can score below zero. The fixed unit s is
    the RMS of band power on TRAIN targets, so the product is divided by s once.
    """

    def __init__(self, s: float):
        super().__init__()
        if isinstance(s, bool) or not math.isfinite(s) or s <= 0:
            raise ValueError("spatial_s must be a positive finite TRAIN power RMS")
        self.s = float(s)

        # Strictly 4 < wavelength < 6 cells. The real FFT omits the negative
        # horizontal frequencies, except for the zero and Nyquist columns.
        k = torch.arange(SIDE)
        ky = torch.minimum(k, SIDE - k)
        kx = k[: SIDE // 2 + 1]
        radius2 = ky[:, None].square() + kx.square()
        keep = (radius2 * 36 > SIDE**2) & (radius2 * 16 < SIDE**2)
        multiplicity = torch.where((kx == 0) | (kx == SIDE // 2), 1, 2)
        self.register_buffer("weights", keep * multiplicity, persistent=False)

    def power(self, phi: torch.Tensor) -> torch.Tensor:
        """Mean squared bandpass composition for each TRAIN map."""
        if phi.shape[-2:] != (SIDE, SIDE) or not phi.is_floating_point():
            raise ValueError("Expected real composition maps [...,256,256]")
        with torch.autocast(device_type=phi.device.type, enabled=False):
            x = phi if phi.dtype == torch.float64 else phi.float()
            spectrum = torch.fft.rfft2(x.contiguous(), norm="forward")
            squared = spectrum.real.square() + spectrum.imag.square()
            return (squared * self.weights).sum((-2, -1))

    def components(self, draws: torch.Tensor, target: torch.Tensor):
        """Return the signed score, attraction and separation for each condition."""
        if (
            draws.ndim != 5
            or draws.shape[1:] != (2, 3, SIDE, SIDE)
            or target.shape != (draws.shape[0], 3, SIDE, SIDE)
            or not draws.is_floating_point()
            or not target.is_floating_point()
        ):
            raise ValueError("Expected two draws [B,2,3,256,256] and target [B,3,256,256]")

        # Parseval gives the spatial mean directly from one batched FFT.
        # Cross the residuals directly to avoid subtracting two large energies.
        dtype = torch.float64 if torch.float64 in (draws.dtype, target.dtype) else torch.float32
        with torch.autocast(device_type=draws.device.type, enabled=False):
            residual = draws[:, :, 0].to(dtype) - target[:, None, 0].to(dtype)
            spectrum = torch.fft.rfft2(residual.contiguous(), norm="forward")
            a, b = torch.view_as_real(spectrum).unbind(1)

            def reduce(z):
                return (z.sum(-1) * self.weights).sum((-2, -1)) / self.s

            return (
                reduce(a * b),
                0.5 * reduce(a.square() + b.square()),
                0.5 * reduce((a - b).square()),
            )

    def forward(self, draws: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.components(draws, target)[0]
