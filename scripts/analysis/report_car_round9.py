#!/usr/bin/env python3
"""Render a concise PDF-figure-only Round 9 report from cached readout data."""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def _configure_cli_export_cache(argv):
    """Set plotting/import caches before scientific modules load in PDF mode."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--pdf", action="store_true")
    parser.add_argument("--pdf-cache-dir", type=Path)
    options, _ = parser.parse_known_args(argv)
    if options.pdf and options.pdf_cache_dir is not None:
        root = options.pdf_cache_dir.resolve()
        for key, name in (("MPLCONFIGDIR", "matplotlib"), ("XDG_CACHE_HOME", "driver-cache"),
                          ("KEOPS_CACHE_FOLDER", "keops")):
            path = root / name
            path.mkdir(parents=True, exist_ok=True)
            os.environ[key] = str(path)


if __name__ == "__main__":
    _configure_cli_export_cache(sys.argv[1:])


ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D

from scripts.analysis.car_round8_cached_summary import checked_ref, ref
from scripts.analysis.report_car_round8 import native_grid, physical_native, physical_rmse
from scripts.posttraining.assess_car_round2_checkpoints import matched_rows
from scripts.posttraining.assess_car_round7 import read_row

TERMS = ("Attraction", "Separation", "Fair score")


def load(path):
    return json.loads(Path(path).read_text())


def _arms(data):
    return sorted({row["arm"] for row in data["endpoints"]})


def _color(index):
    return plt.get_cmap("tab10")(index % 10)


def _endpoint_series(data, arm):
    return sorted((row for row in data["endpoints"] if row["arm"] == arm), key=lambda row: row["epoch"])


def fidelity_figure(data, path):
    fields = data["validation"]["field_order"]
    fig, axes = plt.subplots(len(fields), 1, figsize=(10, 2.0 * len(fields) + 1.2), sharex=True)
    fig.subplots_adjust(left=.13, right=.97, bottom=.06, top=.87, hspace=.28)
    for index, field in enumerate(fields):
        ax = np.atleast_1d(axes)[index]
        for arm_index, arm in enumerate(_arms(data)):
            rows = _endpoint_series(data, arm)
            values = [row["metrics"]["field"][index] for row in rows]
            mean = np.asarray([item["member_ratio"] for item in values])
            interval = np.asarray([item["member_ratio_interval_95"] for item in values])
            ax.errorbar([row["epoch"] for row in rows], mean,
                yerr=np.maximum(0, np.stack((mean - interval[:, 0], interval[:, 1] - mean))),
                color=_color(arm_index), marker="o", markersize=3, capsize=2, label=arm)
        ax.axhline(1.1, color="#a33", linestyle="--", linewidth=.8)
        ax.axhline(1., color="0.55", linewidth=.7)
        ax.set_ylabel(f"{field}\nMSE / SOURCE")
    fig.suptitle("Matched VALIDATION100 member-MSE ratios; paired 95% intervals", y=.985)
    np.atleast_1d(axes)[-1].set_xlabel("Cumulative reporting epochs")
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=7, ncol=2, frameon=False, loc="upper center", bbox_to_anchor=(.5, .955))
    fig.savefig(path); plt.close(fig)


def _ars_page(data, keys, title):
    height = 3 * len(keys) + 1
    fig, axes = plt.subplots(len(keys), 3, figsize=(14, height), squeeze=False, sharex=True)
    fig.subplots_adjust(left=.11, right=.985, bottom=.7 / height,
                        top=1 - 1.7 / height, hspace=.42, wspace=.25)
    for row_index, (label, getter) in enumerate(keys):
        for column, term in enumerate(TERMS):
            ax = axes[row_index, column]
            for arm_index, arm in enumerate(_arms(data)):
                values = _endpoint_series(data, arm)
                numbers = [getter(row["metrics"])["candidate_minus_source"] for row in values]
                means = np.asarray([item["mean"][column] for item in numbers])
                intervals = np.asarray([item["interval_95"] for item in numbers])
                ax.errorbar([item["epoch"] for item in values], means,
                    yerr=np.maximum(0, np.stack((means - intervals[:, 0, column], intervals[:, 1, column] - means))),
                    color=_color(arm_index), marker="o", markersize=3, capsize=2, label=arm)
            ax.axhline(0, color="0.55", linewidth=.7)
            if column == 0: ax.set_ylabel(label + "\nΔ vs SOURCE")
            if row_index == 0: ax.set_title(term)
            if row_index == len(keys)-1: ax.set_xlabel("Cumulative reporting epochs")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=7, ncol=2, frameon=False, loc="upper center",
               bbox_to_anchor=(.5, 1 - .35 / height))
    fig.suptitle(title, y=1 - .1 / height)
    return fig


def _component_page(data, group, rows, title, description):
    """Plot saved component differences at observed ages, with paired intervals."""
    arms = _arms(data)
    markers = ("o", "s", "^", "D", "v", "P", "X", "<")
    fig, axes = plt.subplots(len(rows), 3, figsize=(14, 2.35 * len(rows) + 2), squeeze=False, sharex=True)
    legend_rows = max(1, math.ceil(len(arms) / 2))
    top = .82 - .025 * (legend_rows - 1)
    fig.subplots_adjust(left=.135, right=.985, bottom=.07, top=top, hspace=.45, wspace=.3)
    fig.suptitle(title, fontsize=13, y=.985)
    handles = [Line2D([], [], color=_color(index), marker=markers[index % len(markers)],
                      linestyle="none", markersize=5, label=arm) for index, arm in enumerate(arms)]
    if handles:
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .96),
                   ncol=2, fontsize=7, frameon=False)
    fig.text(.5, top + .045, description, ha="center", va="bottom", fontsize=8)
    observed_ages = sorted({row["epoch"] for row in data["endpoints"]})
    spacing = min(np.diff(observed_ages)) if len(observed_ages) > 1 else 50
    offsets = np.linspace(-.06 * spacing, .06 * spacing, len(arms)) if len(arms) > 1 else [0]
    for row_index, (key, label) in enumerate(rows):
        for column, term in enumerate(TERMS):
            ax = axes[row_index, column]
            found = False
            for arm_index, arm in enumerate(arms):
                values = [(row["epoch"], row["metrics"].get("components", {}).get(group, {}).get(key))
                          for row in _endpoint_series(data, arm)]
                values = [(age, item["candidate_minus_source"]) for age, item in values if item is not None]
                if not values:
                    continue
                found = True
                means = np.asarray([item["mean"][column] for _, item in values])
                intervals = np.asarray([item["interval_95"] for _, item in values])
                ax.errorbar([age + offsets[arm_index] for age, _ in values], means,
                    yerr=np.maximum(0, np.stack((means - intervals[:, 0, column], intervals[:, 1, column] - means))),
                    linestyle="none", color=_color(arm_index), marker=markers[arm_index % len(markers)],
                    markersize=4, capsize=2, linewidth=.9)
            ax.axhline(0, color="0.55", linewidth=.7)
            if not found:
                ax.text(.5, .5, "Unavailable in saved records", ha="center", va="center",
                        transform=ax.transAxes, fontsize=8, color="0.4")
            if column == 0:
                ax.set_ylabel(label + "\nΔ vs SOURCE", fontsize=9)
            if row_index == 0:
                ax.set_title(term)
            if row_index == len(rows) - 1:
                ax.set_xlabel("Observed reporting epoch")
            if observed_ages:
                ax.set_xticks(observed_ages)
                if len(observed_ages) == 1:
                    ax.set_xlim(observed_ages[0] - 25, observed_ages[0] + 25)
            ax.tick_params(labelsize=8)
    return fig


def _scale_factors(data):
    factors = [row["metrics"].get("component_metadata", {}).get("Scale blocks", {}).get("fixed_aggregation_factors")
               for row in data["endpoints"]]
    if not factors or any(value is None for value in factors):
        return None
    if any(value != factors[0] for value in factors[1:]):
        raise ValueError("matched Scale aggregation factors differ")
    return factors[0]


def score_figures(data, morphology_path, state_scale_path, *,
                  correlation_colorbar_label="Change in mean absolute correlation error"):
    morphology = [
        ("PH self", lambda metrics: metrics["components"]["PH Shape components"]["self.total"]),
        ("PH mutual", lambda metrics: metrics["components"]["PH Shape components"]["mutual.total"]),
        ("Position self", lambda metrics: metrics["position_by_kind"]["self"]),
        ("Position mutual", lambda metrics: metrics["position_by_kind"]["mutual"]),
    ]
    state_scale = [
        ("State", lambda metrics: metrics["families"]["State"]),
        ("Complete expanded Scale", lambda metrics: metrics["families"]["Complete expanded Scale"]),
    ]
    with PdfPages(morphology_path) as pdf:
        fig = _ars_page(data, morphology, "Matched PH and position: candidate minus SOURCE")
        pdf.savefig(fig); plt.close(fig)
        arms = [arm for arm in _arms(data) if not arm.startswith("SecondSeed_")] or _arms(data)
        common = set.intersection(*({row["epoch"] for row in _endpoint_series(data, arm)} for arm in arms))
        if common:
            age = max(common)
            rows = [next(row for row in _endpoint_series(data, arm) if row["epoch"] == age) for arm in arms]
            detail = [row["metrics"]["relation_context"] for row in rows]
            matrices = [np.asarray(row["scale"]["rho_absolute_error_mean_member"]["paired_delta"]["mean"])
                        for row in detail]
            if any(matrix.ndim != 2 or not np.isfinite(matrix).all() or matrix.shape != matrices[0].shape
                   for matrix in matrices):
                raise ValueError("invalid saved cross-field relation changes")
            fields = data["validation"]["field_order"]
            pairs = detail[0]["field_pair_indices"]
            if any(row["field_pair_indices"] != pairs for row in detail) or matrices[0].shape[1] != len(pairs):
                raise ValueError("matched field-pair order differs")
            labels = [fields[first] + "–" + fields[second] for first, second in pairs]
            limit = max(float(np.max(np.abs(matrix))) for matrix in matrices) or 1.
            fig, axes = plt.subplots(len(arms), 1, figsize=(13, 2.5 * len(arms)), squeeze=False,
                                     constrained_layout=True)
            for arm, matrix, ax in zip(arms, matrices, axes[:, 0], strict=True):
                panel = ax.imshow(matrix, cmap="coolwarm", vmin=-limit, vmax=limit, aspect="auto")
                ax.set_title(arm)
                ax.set_xticks(range(len(labels)), labels, rotation=35, ha="right")
                ax.set_yticks(range(len(matrix)), [f"Band {index+1}" for index in range(len(matrix))])
            fig.colorbar(panel, ax=axes[:, 0], label=correlation_colorbar_label)
            fig.suptitle(f"Unoptimized cross-field correlations at matched age {age}: candidate minus SOURCE")
            pdf.savefig(fig); plt.close(fig)
        fig = _component_page(data, "PH Shape components",
            [("self.finite", "PH self: finite"), ("self.essential", "PH self: essential"),
             ("mutual.finite", "PH mutual: finite"), ("mutual.essential", "PH mutual: essential")],
            "PH leaves: candidate minus SOURCE",
            "Saved leaves, paired condition 95% intervals; symbols offset by arm at each observed age.")
        pdf.savefig(fig); plt.close(fig)
    with PdfPages(state_scale_path) as pdf:
        fig = _ars_page(data, state_scale, "Matched State and Scale: candidate minus SOURCE")
        pdf.savefig(fig); plt.close(fig)
        fig = _component_page(data, "State groups", [("marginal", "Marginal"), ("mixed", "Mixed")],
            "State subspaces: candidate minus SOURCE",
            "Nonadditive weighted root distances; paired 95% intervals; symbols offset by arm at each observed age.")
        pdf.savefig(fig); plt.close(fig)
        factors = _scale_factors(data)
        blocks = [("signed", "Signed"), ("joint", "Joint"), ("log_power_self", "Log-power self"),
                  ("rho", "Rho"), ("third_order", "Third order")]
        if factors is not None:
            blocks = [(key, f"{label}\naggregate factor {factors[key]:.4g}") for key, label in blocks]
        fig = _component_page(data, "Scale blocks", blocks, "Scale blocks: candidate minus SOURCE",
            "Raw normalized A/R/S; joint factor includes 1/4; paired 95% intervals; symbols offset by arm."
            if factors is not None else
            "Raw normalized A/R/S; aggregate factors unavailable; paired 95% intervals; symbols offset by arm.")
        pdf.savefig(fig); plt.close(fig)


def training_figure(data, path):
    with PdfPages(path) as pdf:
        for arm, history in sorted(data["histories"].items()):
            raw, trailing = history["raw_epochs"], history["trailing_50_epochs"]
            ages = [row["epoch"] for row in raw]
            fig, axes = plt.subplots(4, 2, figsize=(14, 15), sharex=True, constrained_layout=True)
            for index, field in enumerate(history["fields"]):
                for ax, key in ((axes[0, 0], "online_source_ratio"), (axes[0, 1], "final_violation"),
                                (axes[1, 0], "control_violation"), (axes[1, 1], "multipliers")):
                    ax.plot(ages, [row[key][index] for row in raw], color=_color(index), alpha=.22, linewidth=.7)
                    ax.plot(ages, [row[index] for row in trailing[key]], color=_color(index), linewidth=1.2, label=field)
            axes[0, 0].axhline(1, color="0.5", linewidth=.7)
            axes[0, 0].axhline(1.1, color="#a33", linewidth=.7, linestyle="--")
            axes[0, 0].set_title("Sampled risk / TRAIN SOURCE")
            axes[0, 1].set_title("Final-budget violation")
            axes[1, 0].set_title("Temporary control violation")
            axes[1, 1].set_title("PI multipliers")
            axes[0, 0].legend(fontsize=7, ncol=3, frameon=True, facecolor="white", framealpha=1.)
            probe = data["train64"]["arms"].get(arm)
            if probe:
                for index, field in enumerate(history["fields"]):
                    axes[0, 0].scatter([point["epoch"] for point in probe["points"]],
                        [point["ratio"][index] for point in probe["points"]],
                        color=_color(index), marker="D", s=18, zorder=3)
                axes[0, 0].set_title("Sampled risk / TRAIN SOURCE; diamonds: fixed TRAIN64")
            for index, field in enumerate(history["fields"]):
                axes[2, 0].plot(ages, [row["filter_state"][index] for row in raw],
                                color=_color(index), linewidth=.8, label=field)
            axes[2, 0].set_title("PI filtered quantity: " + raw[-1]["filter_kind"])
            axes[2, 1].plot(ages, [row["scalars"].get("optimizer_lr", np.nan) for row in raw], color="#335f89")
            axes[2, 1].set_title("Actual epoch-mean learning rate")
            for name in sorted(trailing["scalars"]):
                if name.startswith("coherence_family/") and name.endswith("/weighted_contribution"):
                    line = axes[3, 0].plot(ages, trailing["scalars"][name], label=name.split("/")[1])[0]
                    axes[3, 0].plot(ages, [row["scalars"].get(name, np.nan) for row in raw],
                                    color=line.get_color(), alpha=.22, linewidth=.7)
            axes[3, 0].set_title("Sampled family losses")
            if axes[3, 0].lines: axes[3, 0].legend(fontsize=7, frameon=True, facecolor="white", framealpha=1.)
            for name, values in trailing["sampled_components"].items():
                if name.startswith("shape.") and name.endswith("/score/family_units"):
                    line = axes[3, 1].plot(ages, [np.nan if value is None else value for value in values],
                                           label=name.removesuffix("/score/family_units"))[0]
                    axes[3, 1].plot(ages, [(row["sampled_components"] or {}).get(name, np.nan) for row in raw],
                                    color=line.get_color(), alpha=.22, linewidth=.7)
            axes[3, 1].set_title("Sampled Shape components")
            if axes[3, 1].lines: axes[3, 1].legend(fontsize=7, frameon=True, facecolor="white", framealpha=1.)
            else: axes[3, 1].text(.5, .5, "No saved component prefix", ha="center", transform=axes[3, 1].transAxes)
            axes[3, 0].set_xlabel("Cumulative reporting epochs")
            axes[3, 1].set_xlabel("Cumulative reporting epochs")
            fig.suptitle(f"{arm}\nRisk/loss: raw epochs faint, causal 50-epoch means solid; PI filter/LR: raw epoch means")
            pdf.savefig(fig); plt.close(fig)
            if trailing["sampled_components"]:
                fig, axes = plt.subplots(3, 3, figsize=(15, 10), sharex=True, constrained_layout=True)
                for column, group in enumerate(("state.", "scale.", "shape.")):
                    for row_index, term in enumerate(("attraction", "separation", "score")):
                        ax = axes[row_index, column]
                        names = [name for name in sorted(trailing["sampled_components"])
                                 if name.startswith(group) and name.endswith(f"/{term}/family_units")]
                        for name in names:
                            values = trailing["sampled_components"][name]
                            label = name.split("/")[0].removeprefix(group)
                            line = ax.plot(ages, [np.nan if value is None else value for value in values],
                                           label=label)[0]
                            ax.plot(ages, [(item["sampled_components"] or {}).get(name, np.nan) for item in raw],
                                    color=line.get_color(), alpha=.2, linewidth=.6)
                        if row_index == 0:
                            ax.set_title(group.rstrip(".").title())
                            if names: ax.legend(fontsize=6, frameon=True, facecolor="white", framealpha=1.)
                        if column == 0: ax.set_ylabel(term.title())
                        if row_index == 2: ax.set_xlabel("Cumulative reporting epochs")
                fig.suptitle(f"{arm}: sampled component A/R/S in family units; raw faint, trailing means solid")
                pdf.savefig(fig); plt.close(fig)
        cost = data["cost"]
        fig, ax = plt.subplots(figsize=(10, 4), constrained_layout=True)
        labels, values, lower, upper = [], [], [], []
        if cost.get("gpu_charged_seconds_closed") is not None:
            labels.append("Round 9 GPU charge (bounded)"); values.append(cost["gpu_charged_seconds_closed"] / 3600)
            lower.append(cost["gpu_occupation_lower_bound_seconds_closed"] / 3600)
            upper.append(cost["gpu_occupation_upper_bound_seconds_closed"] / 3600)
        if cost.get("round8_and_round9_gpu_charged_seconds_closed") is not None:
            labels.append("Round 8 + 9 GPU charge (bounded)"); values.append(cost["round8_and_round9_gpu_charged_seconds_closed"] / 3600)
            lower.append(cost["round8_and_round9_gpu_occupation_lower_bound_seconds_closed"] / 3600)
            upper.append(cost["round8_and_round9_gpu_occupation_upper_bound_seconds_closed"] / 3600)
        if cost.get("cpu_scoring_receipts_known"):
            labels.append("Known scoring CPU process time"); values.append(cost["cpu_scoring_seconds_known"] / 3600)
            lower.append(values[-1]); upper.append(values[-1])
        for arm, seconds in sorted(cost.get("historical_control_prefix_gpu_seconds", {}).items()):
            if seconds is not None:
                labels.append(arm + " historical prefix GPU wall"); values.append(seconds / 3600)
                lower.append(values[-1]); upper.append(values[-1])
        if values:
            ax.barh(labels, values, color="#4f7792", xerr=[np.asarray(values)-lower, np.asarray(upper)-values],
                    error_kw={"capsize": 3})
            ax.set_xlabel("Hours; whiskers show occupation bounds.\nScopes overlap; do not add CPU to GPU wall.", fontsize=8)
        else:
            ax.text(.5, .5, "Cost records unavailable", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("Recorded computation scope")
        pdf.savefig(fig); plt.close(fig)


def example_figure(data, path):
    """Render two SOURCE-selected native frames with on-panel physical RMSE."""
    main_arms = [arm for arm in _arms(data) if not arm.startswith("SecondSeed_")]
    if not main_arms:
        main_arms = _arms(data)
    common = set.intersection(*({row["epoch"] for row in _endpoint_series(data, arm)} for arm in main_arms))
    if not common:
        raise ValueError("physical examples require at least one common assessed age")
    age = max(common)
    selected = {arm: next(row for row in _endpoint_series(data, arm) if row["epoch"] == age) for arm in main_arms}
    source_assessment = load(checked_ref(next(iter(selected.values()))["receipt"]))
    # Both R9 wrappers point to the matching R8-format completed assessment.
    legacy_ref = source_assessment.get("assessment") or source_assessment["historical_assessment"]
    legacy = load(checked_ref(legacy_ref))
    assessment = load(checked_ref(legacy["assessment"]))
    source_path = checked_ref(assessment["source_native"])
    source_bank = load(source_path)
    fields, units, ids = data["validation"]["field_order"], data["validation"]["field_units"], data["validation"]["sample_ids"]
    with PdfPages(path) as pdf:
        for policy in ("representative_median", "difficult_maximum"):
            sample_id = data["validation"]["example_selection"][policy]["sample_id"]
            ordinal = ids.index(sample_id)
            source_row = read_row(source_path, source_bank, ordinal)
            truth, source_members = physical_native(source_row)
            order, shape, extent = native_grid(source_row)
            mass = source_row["native_masses"].double().numpy()
            if not np.all(mass > 0):
                raise ValueError("example reconstruction requires the declared positive physical mask")
            models = [("SOURCE", source_members.mean(0))]
            for arm, endpoint in selected.items():
                child_path = checked_ref(endpoint["native_bank"])
                child_row = read_row(child_path, load(child_path), ordinal)
                matched_rows(source_row, child_row)
                _, members = physical_native(child_row)
                models.append((arm, members.mean(0)))
            fig, axes = plt.subplots(len(fields), len(models)+1, figsize=(3.0*(len(models)+1), 2.2*len(fields)),
                                     squeeze=False, constrained_layout=True)
            for field_index, field in enumerate(fields):
                values = np.concatenate((truth[:, field_index], models[0][1][:, field_index]))
                limits = (float(values.min()), float(values.max()))
                unit = "dataset units" if units[field_index] == "unknown" else units[field_index]
                panels = [("Reference", truth[:, field_index]), *[(label, value[:, field_index]) for label, value in models]]
                for column, (label, values) in enumerate(panels):
                    ax = axes[field_index, column]
                    panel = ax.imshow(values[order].reshape(shape), origin="lower", extent=extent, cmap="viridis", vmin=limits[0], vmax=limits[1], aspect="auto")
                    if column:
                        error = physical_rmse(values, truth[:, field_index], mass)
                        ax.set_title(f"{label} mean\nRMSE {error:.3g} [{unit}]", fontsize=8)
                    else:
                        ax.set_title("Reference", fontsize=8)
                        ax.set_ylabel(field)
                    ax.set_xticks([]); ax.set_yticks([])
                colorbar = fig.colorbar(panel, ax=axes[field_index, :], fraction=.018, pad=.015)
                colorbar.set_label(f"{field} [{unit}]", fontsize=8)
                colorbar.ax.tick_params(labelsize=7)
            fig.suptitle(f"{policy.replace('_', ' ').title()}: {sample_id}; age {age}; J4 ensemble means\nNative physical-mask weighted RMSE; shared reference/SOURCE color limits")
            pdf.savefig(fig); plt.close(fig)


def _format(value):
    if value is None: return "unavailable"
    return f"{float(value):.4g}"


def report_text(data, figure_paths, narrative=None):
    lines = ["# Round 9 Coherence and Fidelity Assessment", ""]
    if narrative:
        lines.extend([narrative.strip(), ""])
    else:
        lines.extend(["This evidence readout contains the completed endpoints listed below. The research decision and interpretation remain to be supplied after the declared matched comparisons are complete.", ""])
    lines.extend(["## Engineering", ""])
    engineering = data["engineering"]
    for item in engineering["qualifications"]:
        lines.extend([f"Qualification `{item['schema']}`: status {item['status']}; qualified {item['qualified']}; saved configuration reloaded {item['saved_config_reloaded']}. Component-recording and capture noninterference results are retained in the evidence index.", ""])
    if not engineering["qualifications"]:
        lines.extend(["No Round 9 qualification receipt was supplied to this readout.", ""])
    benchmark = engineering["round8_executor_benchmark"]
    if benchmark:
        means = benchmark["means"]
        epoch = means["complete_epoch_seconds"]
        memory = means["peak_allocated_gib"]
        lines.extend([f"The retained Round 8 matched fresh-SOURCE, first-epoch J2/B64 executor comparison measured {_format(epoch['separate_mean'])} seconds separate and {_format(epoch['factored_mean'])} seconds factored, a {100*epoch['reduction_fraction']:.2f}% reduction on {benchmark['device']['name']}; mean allocated peaks were {_format(memory['separate_mean'])} and {_format(memory['factored_mean'])} GiB. This is a warmup-state executor measurement, not a mature-state or cross-round speedup.", ""])
    else:
        lines.extend(["The retained Round 8 executor benchmark is unavailable in this readout.", ""])
    validation = data["validation"]
    lines.extend(["The common held-out panel contains 100 reused development VALIDATION conditions and four matched independent members per condition. The field point limit is 1.10 times the matched SOURCE member MSE; paired 95% intervals resample conditions 2,000 times and do not make the frames independent trajectories. TEST remains locked.", "",
        "## Field fidelity", "", "| Arm | Age (epochs) | " + " | ".join(validation["field_order"]) + " |", "|---|---:|" + "---:|" * len(validation["field_order"])])
    for endpoint in sorted(data["endpoints"], key=lambda x: (x["epoch"], x["arm"])):
        values = []
        for field in endpoint["metrics"]["field"]:
            interval = field["member_ratio_interval_95"]
            values.append(f"{_format(field['member_ratio'])} [{_format(interval[0])}, {_format(interval[1])}]")
        lines.append(f"| {endpoint['arm']} | {endpoint['epoch']} | " + " | ".join(values) + " |")
    lines.extend(["", "Each cell is the pooled member-MSE ratio and paired interval. The displayed 1.10 point rule applies separately to each field; an interval crossing the limit is shown rather than promoted into a new acceptance rule.", "",
        "The following values are candidate minus SOURCE ensemble-mean MSE and unbiased member variance, respectively, in each field's squared dataset units. Vector entries follow the field order above; paired intervals and the J4 member/mean/spread identity are retained in the evidence readout.", "",
        "| Arm | Age | Mean-output MSE change by field | Member variance change by field |", "|---|---:|---|---|"])
    for endpoint in sorted(data["endpoints"], key=lambda x: (x["epoch"], x["arm"])):
        risk = endpoint["metrics"]["risk_decomposition"]
        values = [" / ".join(_format(value) for value in risk[key]["candidate_minus_source"]["mean"])
                  for key in ("ensemble_mean_mse", "unbiased_member_variance")]
        lines.append(f"| {endpoint['arm']} | {endpoint['epoch']} | " + " | ".join(values) + " |")
    lines.extend(["",
        "## Coherence and position", "", "| Arm | Age | State A/R/S | Scale A/R/S | PH self A/R/S | PH mutual A/R/S | Position self A/R/S | Position mutual A/R/S |", "|---|---:|---|---|---|---|---|---|"])
    for endpoint in sorted(data["endpoints"], key=lambda x: (x["epoch"], x["arm"])):
        metrics = endpoint["metrics"]
        items = [metrics["families"]["State"], metrics["families"]["Complete expanded Scale"],
                 metrics["components"]["PH Shape components"]["self.total"],
                 metrics["components"]["PH Shape components"]["mutual.total"],
                 metrics["position_by_kind"]["self"], metrics["position_by_kind"]["mutual"]]
        values = [" / ".join(_format(value) for value in item["candidate_mean"]) for item in items]
        lines.append(f"| {endpoint['arm']} | {endpoint['epoch']} | " + " | ".join(values) + " |")
    lines.extend(["", "A is attraction, R is positive separation, and S = A − R is the fair score. The PDF figures show paired changes from SOURCE and their condition intervals, including the PH finite/essential leaves and Scale blocks. Mean-error/spread decompositions remain in the evidence readout.", "",
        "State marginal and mixed views are weighted root-distance subspaces on the existing common embedding. Their A/R/S values are nonadditive: they do not sum to total State. The plots retain the saved raw subspace values without dividing them again by the frozen TRAIN unit.", ""])
    state_metadata = [row["metrics"].get("component_metadata", {}).get("State groups", {})
                      for row in data["endpoints"]]
    available = [item for item in state_metadata if item.get("status") == "available"]
    if available:
        bindings = [(item["frozen_group_weights"], item["frozen_train_unit"]) for item in available]
        if any(value != bindings[0] for value in bindings[1:]):
            raise ValueError("matched State subspace weights or TRAIN unit differ")
        weights, unit = bindings[0]
        lines.extend([f"The frozen State subspace weights are marginal {_format(weights['marginal'])} and mixed {_format(weights['mixed'])}; the saved TRAIN unit is {_format(unit)}.", ""])
    missing = [f"{row['arm']} at {row['epoch']}" for row in data["endpoints"]
               if not all(key in row["metrics"].get("components", {}).get("State groups", {})
                          for key in ("marginal", "mixed"))]
    if missing:
        lines.extend(["State marginal/mixed detail is unavailable in the saved readout for " + ", ".join(missing) + ".", ""])
    factors = _scale_factors(data)
    if factors is not None:
        factor_text = ", ".join(f"{key}: {_format(factors[key])}" for key in ("signed", "joint", "log_power_self", "rho", "third_order"))
        lines.extend([f"Scale block curves are the saved raw normalized block A/R/S. The fixed aggregate factors are {factor_text}; the joint factor already includes one quarter. The curves themselves are not reweighted or renormalized.", ""])
    else:
        lines.extend(["Scale block curves retain the saved raw normalized A/R/S; fixed aggregate factors are unavailable in this readout.", ""])
    lines.extend(["The unoptimized cross-field correlation-error changes are shown by field pair and fixed spectral-basis band on the second morphology page at the latest common age. These bands are not physical wavelengths. Their full signed and absolute, bandwise paired intervals and power context remain in the evidence readout; no aggregate relation verdict is inferred.", "",
        "## Observed time to quality", ""])
    quality = data.get("time_to_quality", {"status": "unavailable"})
    if quality["status"] == "completed":
        lines.extend(["The preregistered morphology point rule requires all five field ratios at most 1.10, at least 5% lower PH fair score than SOURCE, and nonworsening direct PH attraction. The broader rule additionally requires nonworsening State and complete expanded Scale fair scores; position is reported separately above.", "",
            "| Arm | Benchmark | Qualifying observed ages | First observed / censor | Persists at later observed ages | Training-time lower bound | Recorded attributable GPU occupation |", "|---|---|---|---|---|---|---|"])
        missing_notes = []
        for arm, item in sorted(quality["arms"].items()):
            for name, label in (("morphology", "Morphology"), ("broader_SSS", "Broader SSS")):
                benchmark = item["benchmarks"][name]
                first = benchmark["first_observed_age"]
                disposition = (str(first) if first is not None else
                    f"right-censored at {benchmark['right_censored_at_age']}" if benchmark["status"] == "right_censored" else
                    f"indeterminate at {benchmark['time_observation_age']}")
                persistence = benchmark["persists_at_all_later_observed_ages"]
                persistence = ("yes" if persistence is True else "no" if persistence is False else
                               "indeterminate" if benchmark["later_observed_ages"] else "no later observation")
                seconds = benchmark["measured_training_seconds_lower_bound"]
                timing = (f"at least {_format(seconds/3600)} h ({benchmark['timed_complete_epochs']} recorded epochs)"
                          if seconds is not None else "unavailable")
                attribution = benchmark.get("attributable_gpu_occupation", {"status": "unavailable"})
                inclusive = (f"{_format(attribution['lower_seconds']/3600)}–{_format(attribution['upper_seconds']/3600)} h"
                             if attribution["status"] == "bounded" else "unavailable")
                observed = ", ".join(map(str, benchmark["qualifying_observed_ages"])) or "none"
                lines.append(f"| {arm} | {label} | {observed} | {disposition} | {persistence} | {timing} | {inclusive} |")
            if item["unobserved_scheduled_ages"]:
                missing_notes.append(f"{arm} has unobserved scheduled ages {item['unobserved_scheduled_ages']} through its latest assessment.")
        for note in missing_notes:
            lines.extend(["", note])
        lines.extend(["", "These are observed point thresholds on reused development VALIDATION, not population noninferiority claims. No crossing or persistence is inferred between observed checkpoints. Training time sums only saved complete-epoch wall durations through the first qualifying or censoring age; it is a lower bound that excludes diagnosis, evaluation and unknown historical work.", "",
            "Recorded attributable GPU-occupation bounds include closed shared preparation before learning, earlier trajectory attempts, and the observed assessment prefix; reused static controls also include their available historical parent lease. Shared preparation is included for each arm and must not be added across arms. SOURCE pretraining and older preparation and assessment costs are unavailable, so these bounds do not cover the complete end-to-end cost. Whole-campaign charges are reported separately below.", ""])
    else:
        lines.extend(["The preregistered time-to-quality readout is unavailable.", ""])
    lines.extend(["## Training, fixed probe and cost", ""])
    for arm, history in sorted(data["histories"].items()):
        lines.append(f"{arm}: {history['objective_condition_visits']:,} accepted objective-bearing condition visits ({_format(history['dataset_pass_equivalents'])} dataset-pass equivalents); {history['timed_complete_epochs']} complete-epoch time records totaling {_format(history['complete_epoch_wall_seconds']/3600)} hours. Latest segment's recorded device: {history.get('latest_lease_device') or 'unavailable'}; the full history can span earlier devices. The complete action and epoch histories remain in the recorded run.")
        lines.append("")
    if data["train64"]["arms"]:
        for arm, probe in sorted(data["train64"]["arms"].items()):
            lines.extend([f"{arm} fixed TRAIN64: observed ages {[point['epoch'] for point in probe['points']]}; maximum observed ratios by field {[_format(value) for value in probe['peak_ratio']]}, including SOURCE at zero. These observed maxima can use different ages across arms.", ""])
        for item in data["train64"]["common_age_comparisons"]:
            area = item["areas"]["positive_drift"]
            differences = [f"{_format(value)} [{_format(lo)}, {_format(hi)}]" for value, lo, hi in
                           zip(area["left_minus_right"], *area["paired_interval_95"], strict=True)]
            lines.extend([f"Fixed TRAIN64 {item['left']} minus {item['right']}: common ages {item['common_ages']}; positive-drift area differences by field with paired 95% intervals {differences}. Trapezoids use those common ages only, so a 0-to-100 comparison is coarse and cannot establish an intermediate peak reduction. Final-budget excess areas are in the evidence readout.", ""])
    else:
        lines.extend(["Fixed TRAIN64 drift and area measurements are not present in this readout.", ""])
    for arm, area in sorted(data["online_early_area"].items()):
        lines.extend([f"{arm} online journal, epochs {area['epochs'][0]}–{area['epochs'][1]}: positive-drift areas by field {[_format(value) for value in area['positive_drift_auc']]}; final-budget excess areas {[_format(value) for value in area['final_budget_violation_auc']]}. These changing-draw epoch means are separate from the fixed TRAIN64 panel.", ""])
    cost = data["cost"]
    if cost.get("gpu_charged_seconds_closed") is not None:
        lines.extend([f"Closed Round 9 GPU leases charge {_format(cost['gpu_charged_seconds_closed']/3600)} hours; occupation is bounded by {_format(cost['gpu_occupation_lower_bound_seconds_closed']/3600)} to {_format(cost['gpu_occupation_upper_bound_seconds_closed']/3600)} hours, of which {_format(cost['gpu_measured_exact_seconds_closed']/3600)} hours have exact closed-lease durations. Failed jobs account for {_format(cost['failed_job_charged_seconds']/3600)} charged hours. Known scoring CPU process time is {_format(cost.get('cpu_scoring_seconds_known', 0)/3600)} hours across {cost.get('cpu_scoring_receipts_known', 0)} of {cost.get('cpu_scoring_receipts_total', 0)} scoring receipts. Enclosed CPU wall time is already included in GPU occupation; separate CPU process time must not be added to it.", ""])
        for item in cost["gpu_bounded_leases"]:
            lines.extend([f"{item['label']}: {_format(item['lower_bound_seconds'])}–{_format(item['upper_bound_seconds'])} seconds of GPU occupation; {_format(item['charged_seconds'])} seconds charged. {item['cost_basis']}. A reconciled launcher closure does not by itself indicate a scientific failure.", ""])
        if cost.get("historical_round8_gpu_charged_seconds_closed") is not None:
            lines.extend([f"The historical Round 8 GPU ledger charges {_format(cost['historical_round8_gpu_charged_seconds_closed']/3600)} hours; combined closed Round 8 and Round 9 charge is {_format(cost['round8_and_round9_gpu_charged_seconds_closed']/3600)} hours and occupation is bounded by {_format(cost['round8_and_round9_gpu_occupation_lower_bound_seconds_closed']/3600)} to {_format(cost['round8_and_round9_gpu_occupation_upper_bound_seconds_closed']/3600)} hours. The historical total includes the retained control prefixes and earlier preparation and failures, so those prefixes must not be added again. Historical CPU work is unavailable in this ledger; cost status is {cost['status']}.", ""])
    else:
        lines.extend(["Round 9 GPU ledger cost is unavailable in this readout.", ""])
    if data["tasks"]:
        lines.extend(["Cached event and regional task changes are candidate minus SOURCE in frozen TRAIN task-normalizer units; lower is better. Intervals resample matched development conditions.", "", "| Arm | Age | Event change [95% CI] | Regional change [95% CI] |", "|---|---:|---:|---:|"])
        for task in data["tasks"]:
            entries = []
            for kind in ("event", "regional"):
                paired = task["paired"][kind]
                entries.append(f"{_format(paired['mean'])} [{_format(paired['interval_95'][0])}, {_format(paired['interval_95'][1])}]")
            lines.append(f"| {task['arm']} | {task['epoch']} | " + " | ".join(entries) + " |")
        lines.append("")
    if not data["tasks"]:
        lines.extend(["The declared terminal or independent-seed event and regional task readouts are not present in this evidence.", ""])
    lines.extend(["## Figures", ""])
    captions = [
        "Fieldwise SOURCE-relative member MSE at matched endpoint ages, with paired condition intervals.",
        "PH self/mutual and position attraction, separation and fair-score changes from SOURCE, followed by unoptimized cross-field correlation-error changes and the PH self/mutual finite/essential leaves.",
        "State and complete expanded Scale attraction, separation and fair-score changes from SOURCE, followed by nonadditive State marginal/mixed views and raw normalized Scale blocks with fixed aggregate factors.",
        "Sampled training risk/loss panels distinguish faint raw epochs and causal 50-epoch means; PI-filter and learning-rate panels show raw epoch means. These are distinct from held-out metrics. The final page separates GPU occupation and CPU work.",
        "SOURCE-selected representative and difficult native-field examples at one common age. Each reconstructed J4 ensemble-mean panel reports physically weighted RMSE against the displayed reference. Fieldwise color limits use reference and SOURCE values, with shared numerical colorbars; candidate values outside that range saturate. Coordinates are stretched for readability. Errors and values use dataset units; physical unit metadata are unavailable where the inherited unit is unknown. These ensemble-mean errors differ from the primary member-MSE budget.",
    ]
    for index, (path, caption) in enumerate(zip(figure_paths, captions, strict=True), 1):
        lines.extend([f"[Figure {index}: PDF master]({path})", "", caption, ""])
    lines.extend(["[Evidence index](evidence_index.json)", ""])
    return "\n".join(lines)


def render(readout_path, output, *, narrative=None):
    data = load(readout_path)
    if (data.get("schema") != "car_round9_learning_readout_v1" or data.get("status") != "completed"
            or data.get("test_locked") is not True or len(data["validation"]["sample_ids"]) != 100):
        raise ValueError("completed matched Round 9 cached readout required")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    figures = output / "figures"
    figures.mkdir()
    paths = ["figures/fidelity.pdf", "figures/morphology.pdf", "figures/state_scale.pdf",
             "figures/training_cost.pdf", "figures/physical_examples.pdf"]
    fidelity_figure(data, output / paths[0])
    score_figures(data, output / paths[1], output / paths[2])
    training_figure(data, output / paths[3])
    example_figure(data, output / paths[4])
    text = report_text(data, paths, narrative=narrative)
    (output / "ROUND9_REPORT.md").write_text(text)
    (output / "evidence_index.json").write_text(json.dumps({"schema": "car_round9_report_evidence_index_v1",
        "raw_readout": ref(readout_path), "figures": [{"path": path, "sha256": ref(output / path)["sha256"]} for path in paths],
        "test_locked": True}, indent=2) + "\n")
    return output / "ROUND9_REPORT.md"


def _typesetting_markdown(text):
    """Allocate table width to the complete arm names without changing values."""
    lines = []
    header = []
    for line in text.splitlines(keepends=True):
        stripped = line.strip()
        if stripped.startswith("|") and stripped.endswith("|"):
            cells = [part.strip() for part in stripped[1:-1].split("|")]
            if len(cells) >= 3 and all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells):
                if header == ["Outcome", "Measured finding", "Decision"]:
                    widths = [14, 49, 37]
                elif header and header[0] == "Selected static BaseShape":
                    widths = [22, 48, 15, 15]
                else:
                    widths = [24, 6] + [14] * (len(cells) - 2)
                cells = [(":" if cell.startswith(":") else "") + "-" * width
                         + (":" if cell.endswith(":") else "") for cell, width in zip(cells, widths, strict=True)]
                line = "|" + "|".join(cells) + "|\n"
            else:
                header = cells
        lines.append(line)
    return "".join(lines)


def export_main_pdf(markdown, *, cache_dir, typesetting_transform=None, markdown_format="markdown"):
    """Export the canonical report; keep linked PDF masters separate."""
    markdown = Path(markdown).resolve(strict=True)
    output = markdown.parent / "report.pdf"
    receipt = markdown.parent / "pdf_render_receipt.json"
    for path in (output, receipt):
        if path.exists():
            raise FileExistsError(path)
    cache_dir = Path(cache_dir).resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    build = Path(tempfile.mkdtemp(prefix="round9_pdf_export_", dir=cache_dir))
    env = os.environ.copy()
    for key, folder in (("TMPDIR", "tmp"), ("XDG_CACHE_HOME", "xdg-cache"),
                        ("XDG_CONFIG_HOME", "xdg-config"), ("TEXMFHOME", "texmf-home"),
                        ("TEXMFVAR", "texmf-var"), ("TEXMFCONFIG", "texmf-config"),
                        ("TEXMFCACHE", "texmf-cache"), ("TEXMFOUTPUT", "texmf-output")):
        path = build / folder
        path.mkdir()
        env[key] = str(path)
    header = build / "table_layout.tex"
    header.write_text("\\usepackage{etoolbox}\n"
                      "\\AtBeginEnvironment{longtable}{\\footnotesize\\setlength{\\tabcolsep}{3pt}}\n"
                      "\\setlength{\\emergencystretch}{3em}\n"
                      "\\let\\roundnineunderscore\\_\n"
                      "\\renewcommand{\\_}{\\roundnineunderscore\\allowbreak{}}\n"
                      "\\pdfglyphtounicode{Delta}{0394}\n"
                      "\\pdfglyphtounicode{increment}{0394}\n"
                      "\\DeclareUnicodeCharacter{2212}{\\ensuremath{-}}\n"
                      "\\DeclareUnicodeCharacter{0394}{\\ensuremath{\\Delta}}\n"
                      "\\DeclareUnicodeCharacter{2264}{\\ensuremath{\\leq}}\n"
                      "\\DeclareUnicodeCharacter{2265}{\\ensuremath{\\geq}}\n"
                      "\\DeclareUnicodeCharacter{2248}{\\ensuremath{\\approx}}\n")
    temporary_pdf = build / "report.pdf"
    typeset_source = build / "typeset_report.md"
    original_text = markdown.read_text()
    typeset_text = _typesetting_markdown(original_text)
    if typesetting_transform is not None:
        typeset_text = typesetting_transform(typeset_text)
    typeset_source.write_text(typeset_text)
    heading = re.search(r"^#\s+(.+?)\s*$", original_text, re.MULTILINE)
    title = (heading.group(1) if heading else "Round 9") + " - main report"
    command = ["pandoc", "--verbose", f"--from={markdown_format}", "--standalone", "--pdf-engine=pdflatex",
               "--pdf-engine-opt=-halt-on-error", "--pdf-engine-opt=-interaction=nonstopmode",
               "--variable=classoption:landscape", "--variable=geometry:margin=12mm",
               "--variable=fontsize:10pt", "--variable=colorlinks", "--metadata", f"title-meta:{title}",
               "--include-in-header", str(header),
               "--resource-path", str(markdown.parent), "--output", str(temporary_pdf), str(typeset_source)]
    try:
        result = subprocess.run(command, cwd=markdown.parent, env=env, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=180, check=False)
        (build / "pandoc.log").write_text(result.stdout)
        if result.returncode:
            raise RuntimeError(f"Round 9 PDF export failed; see {build / 'pandoc.log'}")
        if not temporary_pdf.is_file():
            raise RuntimeError(f"Round 9 PDF export produced no PDF; see {build / 'pandoc.log'}")
        with temporary_pdf.open("rb") as source, output.open("xb") as destination:
            shutil.copyfileobj(source, destination)
        receipt.write_text(json.dumps({"schema": "car_round9_pdf_render_v1", "status": "completed",
            "renderer": "pandoc", "pdf_engine": "pdflatex", "source_markdown": {"path": markdown.name,
            "sha256": ref(markdown)["sha256"]}, "main_pdf": {"path": output.name, "sha256": ref(output)["sha256"]},
            "build_log": os.path.relpath(build / "pandoc.log", markdown.parent),
            "figures": "separate linked PDF masters"}, indent=2) + "\n")
    except subprocess.TimeoutExpired as exc:
        log = exc.stdout or ""
        (build / "pandoc.log").write_text(log.decode(errors="replace") if isinstance(log, bytes) else log)
        raise RuntimeError(f"Round 9 PDF export timed out; see {build / 'pandoc.log'}") from exc
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--readout", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--narrative", type=Path, help="reviewed decision and interpretation in English Markdown")
    parser.add_argument("--pdf", action="store_true", help="also export the linked-figure main report as PDF")
    parser.add_argument("--pdf-cache-dir", type=Path, help="campaign cache directory for TeX, fonts and export logs")
    args = parser.parse_args()
    if args.pdf != (args.pdf_cache_dir is not None):
        parser.error("--pdf and --pdf-cache-dir must be supplied together")
    narrative = args.narrative.read_text() if args.narrative else None
    report = render(args.readout, args.output, narrative=narrative)
    print(report, flush=True)
    if args.pdf:
        print(export_main_pdf(report, cache_dir=args.pdf_cache_dir), flush=True)


if __name__ == "__main__":
    main()
