"""Frozen paired resampling for the 100 chronological validation frames."""

import numpy as np


def validation100_bootstrap_indices() -> tuple[np.ndarray, np.ndarray]:
    """Use the established frame and ten-block bootstrap streams."""
    seed = 6042026
    replicates = 2000
    frames = np.random.default_rng(seed).integers(0, 100, size=(replicates, 100))
    blocks = np.random.default_rng(seed).integers(0, 10, size=(replicates, 10))
    return frames, np.arange(100).reshape(10, 10)[blocks].reshape(replicates, 100)
