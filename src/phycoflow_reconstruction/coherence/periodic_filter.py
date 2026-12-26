"""Position-sensitive residual energy in a periodic FFT wavelength band."""

from math import isfinite, lcm

import torch
from torch import nn

from .periodic_support import PeriodicLattice
from .residual_score import squared_residual_terms


class PeriodicBandDiagnostic(nn.Module):
    """Score an open radial band, with wavelengths expressed in grid cells.

    Fourier phases are retained when residual maps are compared. The spatial
    inner product averages over the complete lattice's equal-mass cells.
    """

    def __init__(self, lattice: PeriodicLattice, *, wavelength_cells):
        super().__init__()
        if (
            not isinstance(wavelength_cells, (tuple, list))
            or len(wavelength_cells) != 2
            or any(
                type(value) not in (int, float) or not isfinite(value) for value in wavelength_cells
            )
            or not 0 < wavelength_cells[0] < wavelength_cells[1]
        ):
            raise ValueError("expected positive increasing finite wavelengths in cells")
        self.grid_shape = lattice.shape
        self.point_count = len(lattice.index_to_site)
        self.wavelength_cells = tuple(wavelength_cells)
        self.register_buffer("index_to_site", lattice.index_to_site, persistent=False)

        # A common denominator preserves the radial shells of rectangular grids.
        denominator = lcm(*self.grid_shape)
        last_axis = len(self.grid_shape) - 1
        radius_squared = 0
        for axis, count in enumerate(self.grid_shape):
            modes = torch.arange(count if axis < last_axis else count // 2 + 1, dtype=torch.float64)
            frequency = torch.minimum(modes, count - modes) * (denominator // count)
            radius_squared = radius_squared + frequency.square().view(
                -1, *([1] * (last_axis - axis))
            )
        wavelength = denominator / radius_squared.sqrt()
        lower, upper = self.wavelength_cells
        keep = (lower < wavelength) & (wavelength < upper)
        if not keep.any():
            raise ValueError("no Fourier modes in the requested open wavelength band")
        # The packed real FFT omits conjugates except on the DC and Nyquist planes.
        multiplicity = torch.where((modes == 0) | (2 * modes == self.grid_shape[-1]), 1, 2)
        self.register_buffer("mode_indices", keep.flatten().nonzero().flatten(), persistent=False)
        self.register_buffer(
            "weights", multiplicity.expand_as(keep)[keep].repeat_interleave(2), persistent=False
        )

    def components(self, members, target, *, mode, field_indices=None):
        """Return squared residual terms [B, selected fields] in the supplied field units.

        Members [J,B,points,fields] and target [B,points,fields] use the original
        native site order of the verified lattice. Conditional members must be
        independent draws for each condition.
        """
        if (
            members.ndim != 4
            or not all(members.shape)
            or members.shape[1:] != target.shape
            or members.shape[-2] != self.point_count
            or not members.is_floating_point()
            or not target.is_floating_point()
            or members.device != target.device
        ):
            raise ValueError("expected real fields [J,B,points,fields] and aligned targets")
        if field_indices is not None:
            indices = tuple(field_indices)
            if (
                not indices
                or any(
                    type(index) is not int or not 0 <= index < target.shape[-1] for index in indices
                )
                or len(set(indices)) != len(indices)
            ):
                raise ValueError("field_indices must be unique and within the field range")
            fields = torch.tensor(indices, device=members.device)
            members = members.index_select(-1, fields)
            target = target.index_select(-1, fields)

        with torch.autocast(device_type=members.device.type, enabled=False):
            dtype = torch.promote_types(
                torch.promote_types(members.dtype, target.dtype), torch.float32
            )
            residuals = members.to(dtype) - target.to(dtype)
            maps = residuals.index_select(-2, self.index_to_site.to(members.device))
            maps = maps.transpose(-1, -2).unflatten(-1, self.grid_shape)
            dimensions = tuple(range(-len(self.grid_shape), 0))
            # Forward normalization gives a site average with the conjugate weights.
            spectrum = torch.fft.rfftn(maps.contiguous(), dim=dimensions, norm="forward")
            selected = spectrum.flatten(dimensions[0]).index_select(
                -1, self.mode_indices.to(members.device)
            )
            coefficients = torch.view_as_real(selected).flatten(-2).transpose(-1, -2)
            return squared_residual_terms(coefficients, self.weights, mode=mode)
