"""Matched, per-state increment curves for CPU assessment across datasets."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from ..coherence.increment_scale import (
    IncrementGeometry,
    IncrementStencil,
    increment_features,
    increment_query_pairs,
    score_increment_features,
)
from ..coherence.query_sampling import Draw, QueryBatch, pair_count

SCHEMA = "increment_panel_v1"


def periodic_grid_geometry(shape, shifts):
    """Complete uniform periodic grid, C-order axes, integer lattice offsets."""
    if not shape or any(type(n) is not int or n < 1 for n in shape):
        raise ValueError("expected positive grid dimensions")
    indices = torch.arange(int(np.prod(shape))).reshape(shape)
    size = indices.numel()
    stencils = []
    for offset in shifts:
        if (
            len(offset) != len(shape)
            or any(type(s) is not int for s in offset)
            or all(s % n == 0 for s, n in zip(offset, shape, strict=True))
        ):
            raise ValueError("expected nonzero integer lattice displacement")
        endpoints = torch.roll(indices, tuple(-s for s in offset), tuple(range(len(shape))))
        stencils.append(
            IncrementStencil(
                indices.flatten(),
                endpoints.reshape(-1, 1),
                torch.ones(size, 1, dtype=torch.float64),
                torch.full((size,), 1 / size, dtype=torch.float64),
            )
        )
    return IncrementGeometry(size, tuple(stencils))


@dataclass(frozen=True)
class Lag:
    direction: str
    distance: float
    weight: float
    origins: int


@dataclass(frozen=True)
class PanelSpec:
    dataset: str
    split: str
    sample_ids: tuple[str, ...]
    fields: tuple[str, ...]
    units: tuple[str, ...]
    support: str
    train_calibration: str
    distance_unit: str
    lags: tuple[Lag, ...]
    queries: QueryBatch

    @property
    def pairs(self):
        return increment_query_pairs(self.queries, len(self.fields))

    @property
    def labels(self):
        return tuple(
            f"self {self.fields[i]}" if i == j else f"{self.fields[i]}–{self.fields[j]}"
            for i, j in self.pairs
        )

    @property
    def exhaustive(self):
        n = len(self.fields)
        return all(
            len(group) == size and all(np.isclose(d.weight, 1 / size) for d in group)
            for group, size in (
                (self.queries.self_queries, n),
                (self.queries.pair_queries, pair_count(n)),
            )
        )

    def __post_init__(self):
        labels = (
            self.dataset,
            self.split,
            self.support,
            self.train_calibration,
            self.distance_unit,
            *self.fields,
            *self.units,
            *self.sample_ids,
            *(lag.direction for lag in self.lags),
        )
        if (
            any(not isinstance(label, str) or not label.strip() for label in labels)
            or not self.fields
            or len(set(self.fields)) != len(self.fields)
            or len(self.units) != len(self.fields)
            or not self.sample_ids
            or len(set(self.sample_ids)) != len(self.sample_ids)
            or any(not 0 <= a <= b < len(self.fields) for a, b in self.pairs)
            or len(set(self.labels)) != len(self.labels)
        ):
            raise ValueError("declare unique samples, fields, query labels, units and provenance")
        if (
            not self.lags
            or not np.isclose(sum(lag.weight for lag in self.lags), 1)
            or len({(lag.direction, lag.distance) for lag in self.lags}) != len(self.lags)
            or any(
                not np.isfinite(lag.distance)
                or lag.distance <= 0
                or lag.weight <= 0
                or type(lag.origins) is not int
                or lag.origins < 1
                for lag in self.lags
            )
        ):
            raise ValueError(
                "lags require distinct directed distances, origins and unit total mass"
            )


@dataclass(frozen=True)
class Prediction:
    """Values have axes [condition, member, ...]. Declare the member design explicitly."""

    values: np.ndarray
    mode: str
    member_manifest: str
    sample_ids: tuple[str, ...]


@dataclass(frozen=True)
class IncrementPanel:
    """Unweighted TRAIN-calibrated products V, with final axes [query, lag]."""

    spec: PanelSpec
    reference: np.ndarray
    models: dict[str, Prediction]

    def __post_init__(self):
        shape = (len(self.spec.sample_ids), len(self.spec.pairs), len(self.spec.lags))
        if self.reference.shape != shape or not self.models:
            raise ValueError("expected reference [conditions, queries, lags] and model curves")
        for name, model in self.models.items():
            x = model.values
            if model.sample_ids != self.spec.sample_ids:
                raise ValueError("model and reference sample IDs or order differ")
            if (
                not name.strip()
                or name == "reference"
                or not model.member_manifest.strip()
                or x.ndim != 4
                or x.shape[0:1] + x.shape[2:] != shape
                or model.mode not in ("paired", "conditional")
                or (x.shape[1] != 1 if model.mode == "paired" else x.shape[1] < 2)
            ):
                raise ValueError(
                    "paired requires one member, conditional requires independent draws"
                )
        for x in (self.reference, *(model.values for model in self.models.values())):
            if x.dtype.kind != "f" or not np.isfinite(x).all():
                raise ValueError("expected finite floating point curves")

        diagonal = len(self.spec.queries.self_queries)
        if any(
            (x[..., :diagonal, :] < 0).any()
            for x in (self.reference, *(model.values for model in self.models.values()))
        ):
            raise ValueError("Self energies must be nonnegative")

    def metadata(self):
        return {
            "schema": SCHEMA,
            "spec": asdict(self.spec),
            "models": [
                {
                    "name": name,
                    "mode": model.mode,
                    "member_manifest": model.member_manifest,
                    "members": model.values.shape[1],
                }
                for name, model in self.models.items()
            ],
        }

    def save(self, path):
        with Path(path).open("xb") as stream:
            np.savez_compressed(
                stream,
                metadata=json.dumps(self.metadata()),
                reference=self.reference,
                **{f"model_{i}": model.values for i, model in enumerate(self.models.values())},
            )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["metadata"]))
            if meta["schema"] != SCHEMA:
                raise ValueError("unsupported increment panel schema")
            spec = meta["spec"]
            for key in ("fields", "units", "sample_ids"):
                spec[key] = tuple(spec[key])
            spec["lags"] = tuple(Lag(**item) for item in spec["lags"])
            batch = spec["queries"]
            for key in ("self_queries", "pair_queries"):
                for item in batch[key]:
                    if item["inner_sign"] is not None:
                        item["inner_sign"] = tuple(item["inner_sign"])
                batch[key] = tuple(Draw(**item) for item in batch[key])
            spec["queries"] = QueryBatch(**batch)
            models = {}
            for i, item in enumerate(meta["models"]):
                values = data[f"model_{i}"]
                if item["name"] in models or values.shape[1] != item["members"]:
                    raise ValueError("inconsistent model manifest")
                models[item["name"]] = Prediction(
                    values, item["mode"], item["member_manifest"], spec["sample_ids"]
                )
            return cls(PanelSpec(**spec), data["reference"], models)

    def scores(self, name):
        """Return condition-level components. The shared owner applies each query weight once."""
        model = self.models[name]
        factor = torch.tensor([lag.weight for lag in self.spec.lags], dtype=torch.float64).sqrt()
        result = score_increment_features(
            torch.as_tensor(model.values, dtype=torch.float64).transpose(0, 1) * factor,
            torch.as_tensor(self.reference, dtype=torch.float64) * factor,
            self.spec.queries,
            field_count=len(self.spec.fields),
            mode=model.mode,
            capture_score_components=True,
        )
        groups = result["score_breakdown"]
        rows = {"Scale": groups["increment"], "Self": groups["self"]}
        if "mutual" in groups:
            rows["Mutual"] = groups["mutual"]
        leaves = result["leaf_score_breakdown"]
        rows.update(
            zip(self.spec.labels, (*leaves["self"].values(), *leaves["pair"].values()), strict=True)
        )
        return {
            key: {term: value.numpy() for term, value in terms.items()}
            for key, terms in rows.items()
        }


@torch.no_grad()
def measure_increment_panel(
    spec: PanelSpec,
    geometry: IncrementGeometry,
    scales,
    reference,
    models: dict[str, Prediction],
    *,
    chunk_size=4,
):
    """One common condition order. Read only chunk_size conditions of maps at a time."""
    expected = (len(spec.sample_ids), geometry.point_count, len(spec.fields))
    if chunk_size < 1 or reference.shape != expected:
        raise ValueError("expected positive chunk size and reference [conditions, points, fields]")
    if tuple(lag.origins for lag in spec.lags) != tuple(
        len(stencil.origin_indices) for stencil in geometry.stencils
    ):
        raise ValueError("lag support differs from geometry")
    weights = torch.tensor([lag.weight for lag in spec.lags], dtype=torch.float64)
    pairs = spec.pairs

    def observe(values):
        parts = []
        for start in range(0, len(spec.sample_ids), chunk_size):
            fields = torch.as_tensor(values[start : start + chunk_size], dtype=torch.float64)
            features = increment_features(fields, geometry, scales, pairs, lag_weights=weights)
            parts.append((features.cpu() / weights.sqrt()).numpy())
        return np.concatenate(parts)

    measured = {}
    for name, model in models.items():
        x = model.values
        if model.sample_ids != spec.sample_ids:
            raise ValueError("model and reference sample IDs or order differ")
        if x.ndim != 4 or x.shape[:1] + x.shape[2:] != expected:
            raise ValueError("expected model [conditions, members, points, fields]")
        measured[name] = Prediction(observe(x), model.mode, model.member_manifest, model.sample_ids)
    return IncrementPanel(spec, observe(reference), measured)
