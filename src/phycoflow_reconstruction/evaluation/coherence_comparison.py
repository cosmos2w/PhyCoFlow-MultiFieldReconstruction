"""Render matched physical fields and frozen State/Scale/Shape cache entries.

This module deliberately has no model, dataset, observer-fitting or scoring
dependency. The caller owns the observer and exports its already saved A/R/S
values and optional descriptors. Only the displayed physical-field RMSEs are
computed here, using the supplied positive physical weights.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA = "coherence_comparison_v1"
FAMILIES = ("State", "Scale", "Shape")
TERMS = ("attraction", "separation", "score")
COLORS = ("#677887", "#C46532", "#173C52")


@dataclass(frozen=True)
class CachedComparison:
    """One explicitly selected condition, its matched members and saved observer."""

    arrays: dict[str, np.ndarray]
    metadata: dict[str, Any]

    @property
    def members(self) -> int:
        return self.arrays["before"].shape[0]

    @property
    def weights(self) -> np.ndarray:
        values = self.arrays["physical_weights"]
        return np.broadcast_to(values[:, None], self.arrays["reference"].shape) \
            if values.ndim == 1 else values


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return value


def _finite(value: Any, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite")
    return array


def validate_comparison(
    arrays: Mapping[str, Any], metadata: Mapping[str, Any]
) -> CachedComparison:
    """Validate the cache's explicit scientific and display contracts.

    A single cache carries both endpoints, so sample/site/field/member ordering
    cannot be chosen independently at rendering. Exporters must establish this
    match before writing it. No missing separation or descriptor is inferred.
    """
    if metadata.get("schema") != SCHEMA:
        raise ValueError(f"metadata schema must be {SCHEMA}")
    for key in ("sample_id", "split", "selection", "physical_support", "model_law"):
        _text(metadata.get(key), key)
    law_ids = metadata.get("endpoint_law_ids")
    if not isinstance(law_ids, list) or len(law_ids) != 2:
        raise ValueError("two endpoint_law_ids are required for a matched output law")
    for value in law_ids:
        _text(value, "endpoint law identity")
    if law_ids[0] != law_ids[1]:
        raise ValueError("endpoint output laws differ; prepare a separately justified comparison")
    labels = metadata.get("endpoint_labels")
    if not isinstance(labels, list) or len(labels) != 2:
        raise ValueError("two endpoint_labels are required")
    for value in labels:
        _text(value, "endpoint label")
    if labels[0] == labels[1]:
        raise ValueError("endpoint labels must differ")
    fields, units = metadata.get("field_names"), metadata.get("field_units")
    if (not isinstance(fields, list) or not fields or len(set(fields)) != len(fields)
            or not isinstance(units, list) or len(units) != len(fields)):
        raise ValueError("unique field_names and one explicit field_unit per field are required")
    for name, values in (("field name", fields), ("field unit", units)):
        for value in values:
            _text(value, name)

    saved = {key: np.asarray(value) for key, value in arrays.items()}
    required = ("reference", "before", "after", "coordinates", "physical_weights", "member_ids")
    if any(key not in saved for key in required):
        raise ValueError(f"NPZ must contain {', '.join(required)}")
    reference = saved["reference"]
    if reference.ndim != 2 or reference.shape[1] != len(fields) or not len(reference):
        raise ValueError("reference must have shape [sites, fields]")
    before, after = saved["before"], saved["after"]
    if (before.ndim != 3 or before.shape[1:] != reference.shape or len(before) < 1
            or after.shape != before.shape):
        raise ValueError("before and after must match [members, sites, fields]")
    members = len(before)
    expected_mode = "deterministic" if members == 1 else "conditional"
    if metadata.get("member_mode") != expected_mode:
        raise ValueError("J1 requires deterministic mode; J>=2 requires conditional mode")
    if metadata.get("members_independent") is not (members > 1):
        raise ValueError("members_independent must declare genuine conditional draws (false for J1)")
    ids = saved["member_ids"]
    if ids.shape != (members,) or len(set(ids.tolist())) != members:
        raise ValueError("unique matched member_ids must have shape [members]")
    if ids.dtype.kind not in "USiu":
        raise ValueError("member_ids must be strings or integers")

    coordinates = _finite(saved["coordinates"], "coordinates")
    if coordinates.shape != (len(reference), 2):
        raise ValueError("display requires [sites, 2] coordinates; export a declared 2D slice/view")
    coordinate_labels = metadata.get("coordinate_labels")
    if not isinstance(coordinate_labels, list) or len(coordinate_labels) != 2:
        raise ValueError("two coordinate_labels including their units are required")
    for value in coordinate_labels:
        _text(value, "coordinate label")
    view = metadata.get("view", {})
    if view.get("kind") not in ("native_2d", "projection_2d", "slice_2d"):
        raise ValueError("declare native_2d, projection_2d or slice_2d view")
    _text(view.get("description"), "view.description")
    weights = _finite(saved["physical_weights"], "physical_weights")
    if weights.shape not in ((len(reference),), reference.shape) or np.any(weights < 0):
        raise ValueError("nonnegative physical_weights must have shape [sites] or [sites, fields]")
    expanded = np.broadcast_to(weights[:, None], reference.shape) if weights.ndim == 1 else weights
    if np.any(expanded.sum(axis=0) <= 0):
        raise ValueError("every field requires nonempty positive physical support")
    # Masked sites may contain NaN sentinels, but they never enter a map or RMSE.
    mask = expanded > 0
    for name, value in (("reference", reference), ("before", before), ("after", after)):
        active = value[mask] if value.ndim == 2 else value[:, mask]
        _finite(active, name + " on physical support")
    grid = saved.get("grid_index")
    if grid is not None and (
        grid.ndim != 2 or min(grid.shape) < 2 or grid.dtype.kind not in "iu"
        or grid.size != len(reference)
        or not np.array_equal(np.sort(grid.ravel()), np.arange(len(reference)))
    ):
        raise ValueError("grid_index must be a 2D permutation of every site index")
    observer = metadata.get("observer", {})
    for key in ("identity", "fit_split", "definition", "shape_domain"):
        _text(observer.get(key), "observer." + key)
    if observer["fit_split"].lower() != "train":
        raise ValueError("the observer must be frozen from TRAIN")
    if observer.get("frozen") is not True:
        raise ValueError("observer.frozen must be true")
    _text(metadata.get("score_scope"), "score_scope")
    score_ids = metadata.get("score_sample_ids")
    if (not isinstance(score_ids, list) or not score_ids or len(set(score_ids)) != len(score_ids)
            or metadata["sample_id"] not in score_ids):
        raise ValueError("declare score_sample_ids including the displayed condition")
    scores = metadata.get("scores")
    if not isinstance(scores, list) or not scores:
        raise ValueError("saved complete A/R/S scores are required")
    if {entry.get("family") for entry in scores} != set(FAMILIES):
        raise ValueError("scores must include State, Scale and Shape")
    for entry in scores:
        for key in ("label", "definition", "units"):
            _text(entry.get(key), "score." + key)
        for endpoint in ("before", "after"):
            values = _finite(entry.get(endpoint), entry["label"] + " " + endpoint)
            if values.shape != (3,):
                raise ValueError("every score endpoint requires [attraction, separation, score]")
            if values[0] < 0 or values[1] < 0:
                raise ValueError("attraction and positive separation must be nonnegative")
            if not np.isclose(values[0] - values[1], values[2], rtol=2e-5, atol=1e-7):
                raise ValueError("saved fair score must equal attraction minus positive separation")
            if members == 1 and values[1] != 0:
                raise ValueError("genuine J1 separation must be exactly zero")
    for item in metadata.get("diagnostics", []):
        if item.get("family") not in FAMILIES or item.get("kind") not in ("curves", "diagram"):
            raise ValueError("diagnostic requires State/Scale/Shape and curves/diagram kind")
        for key in ("label", "definition", "member_scope", "x_label", "y_label"):
            _text(item.get(key), "diagnostic." + key)
        if item["kind"] == "curves":
            x = _finite(saved[item["x"]], "diagnostic x")
            if x.ndim != 1 or not x.size:
                raise ValueError("curve x must be a nonempty vector")
            for endpoint in ("reference", "before", "after"):
                if _finite(saved[item[endpoint]], "curve").shape != x.shape:
                    raise ValueError("cached curves must match their x vector")
            if "x_tick_labels" in item and len(item["x_tick_labels"]) != len(x):
                raise ValueError("curve tick labels must match x")
        else:
            if item["family"] != "Shape":
                raise ValueError("persistence diagrams must belong to Shape")
            for endpoint in ("reference", "before", "after"):
                diagram = _finite(saved[item[endpoint]], "finite persistence diagram")
                if diagram.ndim != 2 or diagram.shape[1] != 2 or np.any(diagram[:, 0] > diagram[:, 1]):
                    raise ValueError("finite diagrams require [features, birth/death] with birth <= death")
    return CachedComparison(saved, dict(metadata))


def load_comparison(payload_path: str | Path, metadata_path: str | Path) -> CachedComparison:
    """Load pickle-free arrays and their explicit JSON display/observer contract."""
    with np.load(payload_path, allow_pickle=False) as payload:
        arrays = {key: payload[key].copy() for key in payload.files}
    return validate_comparison(arrays, json.loads(Path(metadata_path).read_text(encoding="utf-8")))


def field_error_summary(comparison: CachedComparison) -> dict[str, Any]:
    """Physical mean-map RMSE, expected-member RMSE and descriptive RMS spread.

    The latter is the finite ensemble's population spread, not an unbiased
    variance or signed-risk estimate. It is unavailable for genuine J1.
    """
    weights, reference = comparison.weights, comparison.arrays["reference"]
    mask = weights > 0
    summary = {}
    for endpoint in ("before", "after"):
        members = comparison.arrays[endpoint].astype(np.float64)
        mean = members.mean(axis=0)
        error = np.where(mask[None], members - reference, 0.0)
        mean_error = np.where(mask, mean - reference, 0.0)
        member_mse = (weights * np.square(error).mean(axis=0)).sum(axis=0) / weights.sum(axis=0)
        mean_mse = (weights * np.square(mean_error)).sum(axis=0) / weights.sum(axis=0)
        spread = np.where(mask[None], members - mean, 0.0)
        spread_mse = (weights * np.square(spread).mean(axis=0)).sum(axis=0) / weights.sum(axis=0)
        summary[endpoint] = {
            "displayed_mean_rmse": np.sqrt(mean_mse).tolist(),
            "expected_member_rmse": np.sqrt(member_mse).tolist(),
            "rms_member_spread": np.sqrt(spread_mse).tolist() if comparison.members > 1 else None,
        }
    return summary


def _save_figure(figure, output: Path, stem: str) -> dict[str, str]:
    import matplotlib.pyplot as plt

    for extension in ("pdf", "png"):
        figure.savefig(output / f"{stem}.{extension}", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return {extension: f"{stem}.{extension}" for extension in ("png", "pdf")}


def _draw_field(axis, comparison, values, field, **kwargs):
    coords = comparison.arrays["coordinates"]
    mask = comparison.weights[:, field] > 0
    grid = comparison.arrays.get("grid_index")
    if grid is None:
        artist = axis.scatter(coords[mask, 0], coords[mask, 1], c=values[mask],
                              s=6, linewidths=0, rasterized=True, **kwargs)
    else:
        artist = axis.pcolormesh(coords[grid, 0], coords[grid, 1],
                                 np.ma.array(values[grid], mask=~mask[grid]),
                                 shading="nearest", rasterized=True, **kwargs)
    axis.set_aspect("equal", adjustable="box")
    axis.tick_params(labelsize=6)
    return artist


def render_comparison(
    comparison: CachedComparison, output_dir: str | Path, *, fields: list[str] | None = None
) -> dict[str, Any]:
    """Write field maps, complete A/R/S and optional cached descriptor figures.

    Coordinates are used verbatim. An unstructured view is a point cloud,
    without invented adjacency, interpolation, rasterization for metrics or PH.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data, meta = comparison.arrays, comparison.metadata
    requested = meta["field_names"] if fields is None else fields
    if not requested or len(set(requested)) != len(requested):
        raise ValueError("select unique existing fields")
    if any(name not in meta["field_names"] for name in requested):
        raise ValueError("selected field is absent from cache")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    indices = [meta["field_names"].index(name) for name in requested]
    errors = field_error_summary(comparison)
    member_label = "J1 deterministic prediction" if comparison.members == 1 \
        else f"J{comparison.members} ensemble mean"
    figures = []
    for start in range(0, len(indices), 2):
        chunk = indices[start:start + 2]
        fig, axes = plt.subplots(len(chunk), 5, figsize=(14, 3.2 * len(chunk)),
                                 squeeze=False, layout="constrained")
        for row, field in enumerate(chunk):
            true = data["reference"][:, field]
            before = data["before"][:, :, field].astype(np.float64).mean(axis=0)
            after = data["after"][:, :, field].astype(np.float64).mean(axis=0)
            values = (true, before, after, before - true, after - true)
            mask = comparison.weights[:, field] > 0
            low = min(float(value[mask].min()) for value in values[:3])
            high = max(float(value[mask].max()) for value in values[:3])
            if low == high:
                low, high = low - .5, high + .5
            error_limit = max(*(float(np.abs(value[mask]).max()) for value in values[3:]), 1e-20)
            unit = meta["field_units"][field]
            titles = ("Reference", meta["endpoint_labels"][0], meta["endpoint_labels"][1],
                      (f'{meta["endpoint_labels"][0]} − reference\nRMSE '
                       f'{errors["before"]["displayed_mean_rmse"][field]:.4g}\n[{unit}]'),
                      (f'{meta["endpoint_labels"][1]} − reference\nRMSE '
                       f'{errors["after"]["displayed_mean_rmse"][field]:.4g}\n[{unit}]'))
            artists = []
            for col, value in enumerate(values):
                artists.append(_draw_field(axes[row, col], comparison, value, field,
                    cmap="viridis" if col < 3 else "RdBu_r",
                    vmin=low if col < 3 else -error_limit, vmax=high if col < 3 else error_limit))
                axes[row, col].set_title(titles[col], fontsize=8)
                axes[row, col].set_xlabel(meta["coordinate_labels"][0], fontsize=7)
            axes[row, 0].set_ylabel(meta["field_names"][field] + "\n" + meta["coordinate_labels"][1], fontsize=8)
            fig.colorbar(artists[0], ax=axes[row, :3], fraction=.025, pad=.015, label=unit)
            fig.colorbar(artists[3], ax=axes[row, 3:], fraction=.035, pad=.015, label=unit)
        fig.suptitle(f'{meta["sample_id"]} | {member_label}\n{meta["view"]["description"]}', fontsize=10)
        figures.append({"kind": "fields", **_save_figure(fig, output, f"fields_{start // 2 + 1:02d}")})

    scores = meta["scores"]
    fig, axes = plt.subplots(1, len(scores), figsize=(4 * len(scores), 3.7),
                             squeeze=False, layout="constrained")
    x = np.arange(3)
    for axis, entry in zip(axes[0], scores, strict=True):
        for offset, endpoint, label, color in zip((-.18, .18), ("before", "after"),
                                               meta["endpoint_labels"], COLORS[:2], strict=True):
            bars = axis.bar(x + offset, entry[endpoint], .34, label=label, color=color)
            axis.bar_label(bars, fmt="%.3g", padding=2, fontsize=7)
        axis.axhline(0, color=".4", lw=.7)
        axis.set_xticks(x, ("A: attraction", "R: separation", "S: fair score"), fontsize=7)
        axis.set_title(entry["family"] + ": " + entry["label"], fontsize=9)
        axis.set_ylabel(entry["units"], fontsize=8)
        axis.margins(y=.18)
        axis.grid(axis="y", alpha=.15)
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(f'{meta["score_scope"]} | J{comparison.members} | frozen observer\n'
                 'S = A − R; lower S is better; R alone is not an improvement criterion', fontsize=10)
    figures.append({"kind": "scores", **_save_figure(fig, output, "coherence_ars")})

    diagnostics = meta.get("diagnostics", [])
    for start in range(0, len(diagnostics), 3):
        chunk = diagnostics[start:start + 3]
        fig, axes = plt.subplots(1, len(chunk), figsize=(4.3 * len(chunk), 3.7),
                                 squeeze=False, layout="constrained")
        for axis, item in zip(axes[0], chunk, strict=True):
            for endpoint, label, color, marker in zip(
                ("reference", "before", "after"), ("Reference", *meta["endpoint_labels"]),
                (COLORS[2], COLORS[0], COLORS[1]), ("o", "s", "^"), strict=True
            ):
                values = data[item[endpoint]]
                if item["kind"] == "curves":
                    axis.plot(data[item["x"]], values, label=label, color=color, lw=1.5)
                else:
                    axis.scatter(values[:, 0], values[:, 1], label=label, color=color,
                                 marker=marker, s=27, alpha=.8)
            if item["kind"] == "diagram":
                points = np.concatenate([data[item[key]] for key in ("reference", "before", "after")])
                low, high = (float(points.min()), float(points.max())) if points.size else (0., 1.)
                axis.plot([low, high], [low, high], "--", color=".6", lw=.8)
                axis.set_aspect("equal", adjustable="box")
            elif "x_tick_labels" in item:
                axis.set_xticks(data[item["x"]], item["x_tick_labels"], fontsize=7)
            axis.set_title(item["family"] + ": " + item["label"], fontsize=9)
            axis.set_xlabel(item["x_label"], fontsize=8)
            axis.set_ylabel(item["y_label"], fontsize=8)
            axis.grid(alpha=.15)
            axis.tick_params(labelsize=7)
            axis.legend(fontsize=7)
        fig.suptitle(f'{meta["sample_id"]} | saved descriptor views\n'
                     'Definitions and member scope retained in comparison.json', fontsize=10)
        figures.append({"kind": "descriptors", **_save_figure(fig, output, f"descriptors_{start // 3 + 1:02d}")})
    result = {"schema": SCHEMA, "metadata": meta, "members": comparison.members,
              "display": "structured supplied grid" if "grid_index" in data else "unstructured point cloud",
              "field_errors": errors, "figures": figures,
              "additional_inference": False, "observer_scores_recomputed": False,
              "topology_computed": False,
              "j1_note": "separation is zero; unbiased member variance and signed risk are unavailable"
              if comparison.members == 1 else "all supplied members retained; maps show their mean"}
    (output / "comparison.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def render_cached_comparison(payload_path: str | Path, metadata_path: str | Path,
                             output_dir: str | Path, *, fields: list[str] | None = None):
    """Public file-based seam, also used by the CLI."""
    comparison = load_comparison(payload_path, metadata_path)
    result = render_comparison(comparison, output_dir, fields=fields)
    result["inputs"] = {
        role: {"path": str(Path(path).resolve()),
               "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest()}
        for role, path in (("payload", payload_path), ("metadata", metadata_path))
    }
    (Path(output_dir) / "comparison.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
