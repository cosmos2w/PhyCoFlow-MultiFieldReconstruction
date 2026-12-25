"""Resolve Spatial Scale selections without changing saved configurations."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

SPATIAL_SELECTION_KEYS = {
    "spatial_operator",
    "spatial_fields",
    "spatial_bands",
    "spatial_wavelength_cells",
}


def implicit_ae_profile(config: Mapping[str, Any]) -> bool:
    """Recognize saved AE fits that predate explicit operator and field selection."""
    dataset = config["dataset"]
    settings = config["coherence"]["scalable_anchored_coherence"]
    return (
        settings.get("scale_objective") == "spatial"
        and "spatial_chunk_size" in settings
        and not SPATIAL_SELECTION_KEYS.intersection(settings)
        and dataset.get("grid_shape") == [256, 256]
        and dataset.get("field_names") == ["phi", "vx", "vy"]
    )


def uses_periodic_fft(config: Mapping[str, Any]) -> bool:
    settings = config.get("coherence", {}).get("scalable_anchored_coherence", {})
    return settings.get("scale_objective") == "spatial" and (
        settings.get("spatial_operator") == "periodic_fft" or implicit_ae_profile(config)
    )


def spatial_options(config: Mapping[str, Any]) -> dict[str, Any]:
    """Use the fitted Scale basis by default, or an explicit periodic FFT."""
    dataset = config["dataset"]
    coherence = config["coherence"]
    settings = dict(coherence["scalable_anchored_coherence"])
    names = dataset.get("field_names")
    if not isinstance(names, (list, tuple)) or not names:
        raise ValueError("Spatial Scale requires dataset.field_names")
    if implicit_ae_profile(config):
        settings.update(
            spatial_operator="periodic_fft", spatial_fields=["phi"], spatial_wavelength_cells=[4, 6]
        )
    operator = settings.setdefault("spatial_operator", "scale_basis")
    fields = settings.setdefault("spatial_fields", list(names))
    if (
        not isinstance(fields, (list, tuple))
        or not fields
        or any(not isinstance(name, str) or name not in names for name in fields)
        or len(set(fields)) != len(fields)
    ):
        raise ValueError("spatial_fields requires a nonempty list of unique dataset field names")

    if operator == "scale_basis":
        if "spatial_wavelength_cells" in settings or "spatial_chunk_size" in settings:
            raise ValueError("spatial_wavelength_cells and spatial_chunk_size require periodic_fft")
        bands = coherence["families"]["multiscale_spectrum"].get("bands", {})
        count = bands.get("count")
        if count is None and isinstance(bands.get("wavelengths"), (list, tuple)):
            count = len(bands["wavelengths"])
        if type(count) is not int or count < 1:
            raise ValueError("Spatial Scale requires multiscale_spectrum bands")
        selected = settings.setdefault("spatial_bands", list(range(count)))
        if (
            not isinstance(selected, (list, tuple))
            or not selected
            or any(type(index) is not int or not 0 <= index < count for index in selected)
            or len(set(selected)) != len(selected)
        ):
            raise ValueError("spatial_bands requires unique zero-based Scale band indices")
    elif operator == "periodic_fft":
        shape = dataset.get("grid_shape")
        if "spatial_bands" in settings:
            raise ValueError("spatial_bands requires scale_basis")
        if (
            not isinstance(shape, (list, tuple))
            or not 1 <= len(shape) <= 3
            or any(type(n) is not int or n < 2 for n in shape)
        ):
            raise ValueError("periodic_fft requires a 1D, 2D or 3D dataset.grid_shape")
        limits = settings.get("spatial_wavelength_cells")
        if (
            not isinstance(limits, (list, tuple))
            or len(limits) != 2
            or any(type(x) not in (float, int) or not math.isfinite(x) for x in limits)
            or not 0 < limits[0] < limits[1]
        ):
            raise ValueError("spatial_wavelength_cells requires two positive increasing bounds")
    else:
        raise ValueError("spatial_operator must be scale_basis or periodic_fft")
    return settings
