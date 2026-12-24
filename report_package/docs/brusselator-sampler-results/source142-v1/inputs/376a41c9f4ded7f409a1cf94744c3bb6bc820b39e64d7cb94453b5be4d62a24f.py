"""Exact-pairing acceleration for the existing straight-through Betti estimator."""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from phycoflow_reconstruction.coherence.families.topology.betti_curves import (
    _straight_through,
    euler_curve,
)
from phycoflow_reconstruction.coherence.families.topology.family import TopologyFamily


@lru_cache(maxsize=1)
def pairing_library():
    compiler = shutil.which("g++")
    if compiler is None:
        raise RuntimeError("the explicitly selected compiled topology backend requires g++")
    source = Path(__file__).with_name("topology_pairs.cpp")
    version = subprocess.check_output([compiler, "--version"])
    digest = hashlib.sha256(source.read_bytes() + version).hexdigest()
    directory = Path(tempfile.gettempdir()) / f"phycoflow-topology-{os.getuid()}"
    directory.mkdir(exist_ok=True)
    output = directory / f"{digest}.so"
    if not output.exists():
        temporary = directory / f"{digest}.{os.getpid()}.tmp.so"
        subprocess.run(
            [compiler, "-O3", "-std=c++17", "-shared", "-fPIC", str(source), "-o", str(temporary)],
            check=True,
        )
        temporary.replace(output)
    library = ctypes.CDLL(str(output))
    function = library.superlevel_pairs
    function.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    function.restype = ctypes.c_int
    return library


def fast_pairs(field, periodic):
    values = field.detach().to(device="cpu", dtype=torch.float64).contiguous().numpy()
    if not np.isfinite(values).all():
        raise FloatingPointError("topology pairing requires finite fields")
    births = np.empty(values.size, dtype=np.int32)
    deaths = np.empty(values.size, dtype=np.int32)
    essential = ctypes.c_int()
    count = pairing_library().superlevel_pairs(
        values.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        *values.shape,
        int(periodic),
        births.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        deaths.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        ctypes.byref(essential),
    )
    if count < 0:
        raise RuntimeError("compiled topology pairing failed")
    return births[:count].astype(np.int64), deaths[:count].astype(np.int64), essential.value


def fast_betti_curves(field, levels, dimensions, *, sharpness, periodic):
    if not set(dimensions) <= {0, 1}:
        raise ValueError("topology coherence supports only H0 and H1")
    births_ids, deaths_ids, essential_id = fast_pairs(field, periodic)
    flat = field.reshape(-1)
    essential = flat[essential_id]
    b0 = _straight_through(
        torch.sigmoid(float(sharpness) * (essential - levels)), essential >= levels
    )
    if len(births_ids):
        births = flat[torch.as_tensor(births_ids, device=field.device)]
        deaths = flat[torch.as_tensor(deaths_ids, device=field.device)]
        threshold = levels[:, None]
        born = _straight_through(
            torch.sigmoid(float(sharpness) * (births[None] - threshold)), births[None] >= threshold
        )
        alive = _straight_through(
            torch.sigmoid(float(sharpness) * (threshold - deaths[None])), threshold > deaths[None]
        )
        b0 = b0 + (born * alive).sum(1)
    result = {0: b0} if 0 in dimensions else {}
    if 1 in dimensions:
        chi = euler_curve(field, levels, sharpness=sharpness, periodic=periodic)
        minimum = field.min()
        b2 = (
            _straight_through(
                torch.sigmoid(float(sharpness) * (minimum - levels)), minimum >= levels
            )
            if periodic
            else torch.zeros_like(levels)
        )
        result[1] = b0 - chi + b2
    return result


class FastTopologyFamily(TopologyFamily):
    """Same family contract and estimator; only discrete pairing is compiled."""

    def _curve_cost(self, generated, reference):
        costs = []
        requested, unique = 0, 0
        quantiles = torch.as_tensor(self.quantiles, device=generated.device, dtype=generated.dtype)
        for sample in range(generated.shape[0]):
            sample_costs = []
            for direction in self.directions:
                sign = 1.0 if direction == "superlevel" else -1.0
                a, b = sign * generated[sample], sign * reference[sample]
                levels = torch.quantile(b.detach().reshape(-1), quantiles)
                requested += levels.numel()
                levels = torch.unique(levels, sorted=True)
                unique += levels.numel()
                left = fast_betti_curves(
                    a, levels, self.dimensions, sharpness=self.sharpness, periodic=self.periodic
                )
                right = fast_betti_curves(
                    b, levels, self.dimensions, sharpness=self.sharpness, periodic=self.periodic
                )
                for dimension in self.dimensions:
                    sample_costs.append((left[dimension] - right[dimension]).square().mean())
            costs.append(torch.stack(sample_costs).mean())
        return torch.stack(costs), {
            "requested_threshold_count": requested,
            "unique_threshold_count": unique,
        }
