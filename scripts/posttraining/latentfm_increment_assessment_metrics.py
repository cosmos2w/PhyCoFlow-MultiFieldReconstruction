"""Matched combustion measurements for the offline LatentFM Scale assessment."""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import torch

from phycoflow_reconstruction.coherence.increment_scale import (
    increment_differences,
    increment_features,
    increment_query_pairs,
    rectangular_increment_geometry,
    score_increment_features,
)
from phycoflow_reconstruction.coherence.query_sampling import full_target_query_batch
from phycoflow_reconstruction.coherence.scale_compute import sampled_scale
from phycoflow_reconstruction.data.training_batches import fixed_query_indices

FIELDS = ("CH₄", "CO", "T", "U₁", "p")
MODEL_FIELDS = ("CH4", "CO", "T", "U_1", "p")
GRID_SHAPE = (100, 403)
LAGS = ("x04", "x08", "x16", "y04", "y08", "y16")
FULL_QUERIES = full_target_query_batch(len(FIELDS))
QUERY_PAIRS = increment_query_pairs(FULL_QUERIES, len(FIELDS))
QUERY_NAMES = tuple(
    f"self {FIELDS[left]}" if left == right else f"{FIELDS[left]}–{FIELDS[right]}"
    for left, right in QUERY_PAIRS
)
NATIVE = "native calibrated increments"
PHYSICAL = "native physical field RMSE"
COHERENCE = "external coherence four temperature pairs"
SPECTRAL = "external historical fitted FEM"
READOUTS = (("transverse 5%", "global"), ("transverse 12%", "left"), ("transverse 12%", "right"))
SPECTRAL_BLOCKS = {"signed": 1.0, "rho": 1.0, "joint": 0.25, "log_power_self": 1.0}


class MatchedObservers:
    def __init__(self, historical, calibration, fitted_fem):
        self.historical = historical
        self.masses = historical.w
        self.offset = historical.offset
        self.scale = historical.scale
        coordinates = historical.xy
        native = coordinates.reshape(*GRID_SHAPE, 2)
        if not (
            np.all(native[:, :, 0] == native[0, :, 0])
            and np.all(native[:, :, 1] == native[:, :1, 1])
        ):
            raise ValueError("the saved physical support is no longer rectilinear")
        transverse_span = float(np.ptp(coordinates[:, 1].astype(float)))
        lengths = tuple(fraction * transverse_span for fraction in (0.04, 0.08, 0.16))
        lags = [(length, 0.0) for length in lengths] + [(0.0, length) for length in lengths]
        self.increment_geometry = rectangular_increment_geometry(
            coordinates, lags, origin_masses=self.masses
        )
        physical_geometry = rectangular_increment_geometry(
            coordinates,
            [(0.0, 0.05 * transverse_span), (0.0, 0.12 * transverse_span)],
            origin_masses=self.masses,
        )
        self.transverse_5, self.transverse_12 = physical_geometry.stencils
        self.x_midpoint = (float(native[0, 0, 0]) + float(native[0, -1, 0])) / 2
        withheld_origins = self.transverse_12.origin_indices.numpy()
        self.left_region = coordinates[withheld_origins, 0] < self.x_midpoint
        weights_12 = self.transverse_12.edge_weights.numpy()
        self.regional_weights = np.stack(
            (weights_12 * self.left_region, weights_12 * ~self.left_region)
        )
        self.regional_weights /= self.regional_weights.sum(axis=1, keepdims=True)
        self.supports = {
            "native_sites": len(self.masses),
            "six_displacement_origins": dict(
                zip(
                    LAGS,
                    [len(stencil.origin_indices) for stencil in self.increment_geometry.stencils],
                    strict=True,
                )
            ),
            "raw_transverse_span": transverse_span,
            "raw_x_midpoint": self.x_midpoint,
            "transverse_5pct_global_origins": len(self.transverse_5.origin_indices),
            "transverse_12pct_left_origins": int(self.left_region.sum()),
            "transverse_12pct_right_origins": int((~self.left_region).sum()),
            "transverse_12pct_left_valid_mass_fraction": float(weights_12[self.left_region].sum()),
        }
        scales = pd.read_csv(calibration, index_col=0).loc[list(LAGS), list(FIELDS)].to_numpy()
        if scales.shape != (len(LAGS), len(FIELDS)) or not np.all(
            np.isfinite(scales) & (scales > 0)
        ):
            raise ValueError("invalid frozen TRAIN increment RMS scales")
        self.increment_scales = torch.from_numpy(scales)

        # Use the frozen LatentFM spectral observer on every endpoint, regardless of training objective.
        fitted = torch.load(fitted_fem, map_location="cpu", weights_only=False)
        self.fem = fitted["state_dict"]
        self.queries = fixed_query_indices(len(coordinates), 4096, seed=100045).numpy()
        query_sha = hashlib.sha256(self.queries.tobytes()).hexdigest()
        if fitted["frozen_training_context"]["query_indices_sha256"] != query_sha:
            raise ValueError("the historical fitted spectral observer uses different queries")
        np.testing.assert_array_equal(self.fem["analysis_index"], np.arange(len(self.queries)))
        np.testing.assert_allclose(self.fem["normalization_scale"], self.scale)
        self.basis = (self.fem["mass"][:, None] * self.fem["basis"]).T
        self.bands = self.fem["filters"]
        self.band_weights = torch.ones(len(self.bands), dtype=self.bands.dtype) / len(self.bands)

    def transform(self, fields):
        standardized = (fields.astype(float) - self.offset) / self.scale
        increments = increment_features(
            torch.from_numpy(standardized),
            self.increment_geometry,
            self.increment_scales,
            QUERY_PAIRS,
        ).numpy()

        physical_up = torch.from_numpy(fields[:, :, [3, 4]].astype(float))
        delta_5 = increment_differences(physical_up, self.transverse_5)
        delta_12 = increment_differences(physical_up, self.transverse_12)
        product_5 = (delta_5[..., 0] * delta_5[..., 1]).numpy()
        product_12 = (delta_12[..., 0] * delta_12[..., 1]).numpy()
        global_weights = self.transverse_5.edge_weights.numpy()
        signed = np.column_stack((product_5 @ global_weights, product_12 @ self.regional_weights.T))

        samples = torch.from_numpy(standardized[:, self.queries])
        means = self.fem["piece_measures"] @ samples
        coefficients = self.basis @ (samples - means)
        floor = self.fem["power_floor"]
        log_power = torch.log1p(self.bands.square() @ coefficients.square() / floor).flatten(-2)
        log_power = log_power / self.fem["relation_self_scale"] / np.sqrt(floor.numel())
        return {
            "increments": increments,
            "signed": signed,
            "magnitude_5pct": abs(product_5) @ global_weights,
            "coefficients": coefficients.numpy(),
            "means": means.numpy(),
            "log_power": log_power.numpy(),
        }

    def reference_state_shape(self, truth):
        result = {}
        for index, (quantiles, alignment, diagram, _) in enumerate(self.historical.describe(truth)):
            result[f"state_{index}"] = quantiles
            result[f"alignment_{index}"] = alignment
            for dimension, classes in enumerate(diagram):
                result[f"shape_{index}_{dimension}"] = classes
        return result

    def state_shape(self, reference, members):
        target = [
            (
                reference[f"state_{i}"],
                reference[f"alignment_{i}"],
                [reference[f"shape_{i}_{dimension}"] for dimension in (0, 1)],
                None,
            )
            for i in range(len(self.historical.PAIRS))
        ]
        scores = [
            self.historical.compare(target, self.historical.describe(member)) for member in members
        ]
        return np.asarray(scores).mean(axis=(0, 1))[[0, 2]]

    def spectral_scores(self, reference, members):
        # sampled_scale expects a batch axis after the member axis.
        parts = sampled_scale(
            torch.from_numpy(members["coefficients"][:, None]),
            torch.from_numpy(reference["coefficients"]),
            FULL_QUERIES,
            filters=self.bands,
            scales=self.fem["band_scale"],
            mass=self.fem["mass"],
            power_floor=self.fem["power_floor"],
            band_weights=self.band_weights,
            self_descriptors=torch.from_numpy(members["log_power"][:, None]),
            target_self_descriptor=torch.from_numpy(reference["log_power"]),
            mean_kwargs={
                "draw_piece_means": torch.from_numpy(members["means"][:, None]),
                "target_piece_means": torch.from_numpy(reference["means"]),
                "piece_weights": self.fem["piece_measures"].sum(1),
                "mean_scales": self.fem["piece_mean_scale"],
                "mean_weight": 1.0,
            },
            mode="conditional",
            capture_score_components=True,
        )
        weighted = {
            key: float(parts[key].item()) * weight for key, weight in SPECTRAL_BLOCKS.items()
        }
        values = {(SPECTRAL, key, "score"): value for key, value in weighted.items()}
        for name in ("attraction", "separation"):
            values[SPECTRAL, "rho", name] = float(parts["score_breakdown"]["rho"][name].item())
        values[SPECTRAL, "weighted_total", "score"] = sum(weighted.values())
        return values

    def score_frame(self, truth, members, reference, features, state_shape):
        fields_mse = np.einsum("p,jpc->jc", self.masses, (members.astype(float) - truth) ** 2).mean(
            axis=0
        )
        scores = {
            (PHYSICAL, key, "mse"): float(value)
            for key, value in zip(FIELDS, fields_mse, strict=True)
        }
        native = score_increment_features(
            torch.from_numpy(features["increments"][:, None]),
            torch.from_numpy(reference["increments"]),
            FULL_QUERIES,
            field_count=len(FIELDS),
            capture_score_components=True,
        )
        for group, label in (
            ("self", "self average"),
            ("mutual", "mutual average"),
            ("increment", "balanced self + mutual"),
        ):
            for component, value in native["score_breakdown"][group].items():
                scores[NATIVE, label, component] = value.item()
        leaf = native["leaf_score_breakdown"]
        for query, terms in zip(
            QUERY_NAMES, (*leaf["self"].values(), *leaf["pair"].values()), strict=True
        ):
            for component, value in terms.items():
                scores[NATIVE, query, component] = value.item()
        scores.update(self.spectral_scores(reference, features))
        for name, value in zip(("State", "Shape"), state_shape, strict=True):
            scores[COHERENCE, name, "score"] = float(value)
        for task_region, estimate, target in zip(
            READOUTS, features["signed"].mean(axis=0), reference["signed"][0], strict=True
        ):
            scores[task_region + ("signed MAE",)] = float(abs(estimate - target))
        scores["transverse 5%", "global", "magnitude MAE"] = float(
            abs(features["magnitude_5pct"].mean() - reference["magnitude_5pct"][0])
        )
        return scores
