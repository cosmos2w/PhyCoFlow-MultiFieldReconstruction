"""Spatial residual scores on a fitted Scale basis or a complete periodic lattice."""

from __future__ import annotations

import math

import torch
from torch import nn

from .families.multiscale_spectrum.statistics import piecewise_fluctuations, spectral_coefficients

SIDE = 256


def _indices(selection, count, label):
    indices = tuple(selection)
    if not indices or any(type(i) is not int or not 0 <= i < count for i in indices):
        raise ValueError(f"Expected nonempty {label} indices in [0, {count})")
    if len(set(indices)) != len(indices):
        raise ValueError(f"Repeated {label} indices")
    return indices


class _SpatialScore(nn.Module):
    """Average selected fields, summing the energy of the selected filters.

    One deterministic prediction gives a squared error. Crossing residuals
    from two independent conditional draws targets the conditional mean map
    without penalizing draw variance. An individual pair can score below zero.
    """

    def __init__(self, s, point_count, field_count, field_indices):
        super().__init__()
        if isinstance(s, bool) or not math.isfinite(s) or s <= 0:
            raise ValueError("spatial_s must be a positive finite TRAIN power RMS")
        self.s = float(s)
        self.point_count = point_count
        self.field_count = field_count
        self.field_indices = _indices(field_indices, field_count, "field")

    def _select(self, x):
        if x.shape[-2:] != (self.point_count, self.field_count) or not x.is_floating_point():
            raise ValueError("Expected real fields on the configured spatial support")
        # The common all-field case needs no gather on the full grid.
        y = (
            x
            if self.field_indices == tuple(range(self.field_count))
            else x[..., self.field_indices]
        )
        return y if y.dtype == torch.float64 else y.float()

    def _reduce(self, product):
        # [B, field, mode, real/imag] or [B, field, mode, 1] for real bases.
        return (product.sum(-1) * self.weights.flatten()).sum(-1).mean(-1)

    def target_power(self, target: torch.Tensor) -> torch.Tensor:
        """Unscaled band power per TRAIN sample, with fields [B,points,channels]."""
        if target.ndim != 3:
            raise ValueError("Expected target [B,points,channels]")
        with torch.autocast(device_type=target.device.type, enabled=False):
            return self._reduce(self._coefficients(self._select(target)).square())

    def components(self, draws: torch.Tensor, target: torch.Tensor):
        """Signed score, attraction and separation per sample for [B,draw,points,channels]."""
        if draws.ndim != 4 or draws.shape[1] not in (1, 2) or target.shape != draws[:, 0].shape:
            raise ValueError("Expected one deterministic prediction or two conditional draws")
        with torch.autocast(device_type=draws.device.type, enabled=False):
            residuals = self._select(draws) - self._select(target)[:, None]
            coeff = self._coefficients(residuals.flatten(0, 1)).unflatten(0, draws.shape[:2])
            if draws.shape[1] == 1:
                score = self._reduce(coeff[:, 0].square()) / self.s
                return score, score, torch.zeros_like(score)
            a, b = coeff.unbind(1)
            # Cross directly to avoid subtracting two large energies.
            return (
                self._reduce(a * b) / self.s,
                0.5 * self._reduce(a.square() + b.square()) / self.s,
                0.5 * self._reduce((a - b).square()) / self.s,
            )

    def forward(self, draws: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.components(draws, target)[0]


class SpatialScale(_SpatialScore):
    """Strict radial wavelength band in grid cells on a periodic 1D, 2D or 3D grid."""

    def __init__(
        self,
        s: float,
        *,
        grid_shape=(SIDE, SIDE),
        field_count=3,
        field_indices=(0,),
        wavelength_cells=(4, 6),
    ):
        shape = tuple(grid_shape)
        if not 1 <= len(shape) <= 3 or any(type(n) is not int or n < 2 for n in shape):
            raise ValueError("Expected one to three grid dimensions of at least two cells")
        super().__init__(s, math.prod(shape), field_count, field_indices)
        self.grid_shape = shape
        lo, hi = wavelength_cells
        if (
            not all(math.isfinite(x) and not isinstance(x, bool) for x in (lo, hi))
            or not 0 < lo < hi
        ):
            raise ValueError("Expected positive increasing finite wavelengths in cells")

        # Use a common frequency denominator to keep integer shell boundaries
        # exact, including rectangular grids. Only the last FFT axis is packed.
        denominator = math.lcm(*shape)
        radius2 = 0
        for axis, n in enumerate(shape):
            k = torch.arange(n if axis < len(shape) - 1 else n // 2 + 1, dtype=torch.float64)
            freq = torch.minimum(k, n - k) * (denominator // n)
            radius2 = radius2 + freq.square().view(-1, *([1] * (len(shape) - axis - 1)))
        keep = (radius2 * hi**2 > denominator**2) & (radius2 * lo**2 < denominator**2)
        if not keep.any():
            raise ValueError("No Fourier modes in the requested open wavelength band")
        multiplicity = torch.where((k == 0) | (2 * k == shape[-1]), 1, 2)
        self.register_buffer("weights", keep * multiplicity, persistent=False)

    def _fft(self, maps):
        dims = tuple(range(-len(self.grid_shape), 0))
        return torch.fft.rfftn(maps.contiguous(), dim=dims, norm="forward")

    def _coefficients(self, values):
        maps = values.transpose(1, 2).unflatten(-1, self.grid_shape)
        return torch.view_as_real(self._fft(maps).flatten(2))

    def power(self, phi: torch.Tensor) -> torch.Tensor:
        """Unscaled power of individual maps, retaining their leading axes."""
        if phi.shape[-len(self.grid_shape) :] != self.grid_shape or not phi.is_floating_point():
            raise ValueError("Expected real maps on the configured periodic grid")
        with torch.autocast(device_type=phi.device.type, enabled=False):
            spectrum = self._fft(phi if phi.dtype == torch.float64 else phi.float())
            squared = spectrum.real.square() + spectrum.imag.square()
            return (squared * self.weights).flatten(-len(self.grid_shape)).sum(-1)

    def components(self, draws, target):
        # Preserve the original two-draw channels-first map interface.
        if draws.ndim == 5:
            if (
                draws.shape[1:] != (2, self.field_count, *self.grid_shape)
                or target.shape != draws[:, 0].shape
            ):
                raise ValueError("Expected two draws [B,2,C,H,W] and target [B,C,H,W]")
            draws = draws.flatten(3).transpose(2, 3)
            target = target.flatten(2).transpose(1, 2)
        return super().components(draws, target)


class FamilySpatialScale(_SpatialScore):
    """Use the fitted FEM or graph measure, connected pieces and Scale band windows."""

    grid_shape = None

    def __init__(self, s: float, family, *, field_indices, band_indices=None):
        if not family.fitted:
            raise ValueError("Spatial Scale requires the fitted multiscale_spectrum geometry")
        super().__init__(
            s,
            family.geometry_record["points"],
            len(family.input_data_contract["field_names"]),
            field_indices,
        )
        count = len(family.filters)
        bands = range(count) if band_indices is None else band_indices
        self.band_indices = _indices(bands, count, "band")
        # M-orthonormality makes the spatial inner product diagonal in this
        # basis. Share the fitted buffers and never materialize a point projector.
        for name in ("basis", "mass", "analysis_index", "piece_measures", "piece_index"):
            self.register_buffer(name, getattr(family, name), persistent=False)
        weights = family.filters[list(self.band_indices)].square().sum(0)
        self.register_buffer("weights", weights, persistent=False)

    def _coefficients(self, values):
        selected = values.index_select(1, self.analysis_index).to(self.basis)
        centered = piecewise_fluctuations(selected, self.piece_measures, self.piece_index)
        coefficients = spectral_coefficients(centered * self.mass[None, :, None], self.basis)
        return coefficients.transpose(1, 2).unsqueeze(-1)


def build_spatial_scale(config, family, *, s=None):
    """Build the same operator for TRAIN calibration and the post-training objective."""
    from ..config.spatial import spatial_options

    options = spatial_options(config)
    names = config["dataset"]["field_names"]
    fields = tuple(names.index(name) for name in options["spatial_fields"])
    unit = options["spatial_s"] if s is None else s
    if options["spatial_operator"] == "periodic_fft":
        return SpatialScale(
            unit,
            grid_shape=config["dataset"]["grid_shape"],
            field_count=len(names),
            field_indices=fields,
            wavelength_cells=options["spatial_wavelength_cells"],
        )
    return FamilySpatialScale(
        unit, family, field_indices=fields, band_indices=options["spatial_bands"]
    )
