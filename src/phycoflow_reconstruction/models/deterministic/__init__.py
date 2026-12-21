"""Deterministic point, grid, and physics-informed adapters."""

from .coordinate_mlp import CoordinateMLP, PINNRegressor
from .deeponet import SparseDeepONet
from .mlp_rbf import MLPRBFRegressor
from .senseiver import SenseiverRegressor
from .voronoi_cnn import VoronoiCNNRegressor

__all__ = [
    "CoordinateMLP",
    "MLPRBFRegressor",
    "PINNRegressor",
    "SenseiverRegressor",
    "SparseDeepONet",
    "VoronoiCNNRegressor",
]
