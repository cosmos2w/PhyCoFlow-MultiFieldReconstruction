#!/usr/bin/env python3
"""Portable Round 10 Markdown, PNG previews and vector PDF figure masters."""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from textwrap import fill

CODE=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(CODE/"src"),str(CODE)]
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

from scripts.analysis import car_round9_learning_readout as evidence
from scripts.analysis import report_car_round9 as figures
from scripts.analysis.car_round8_cached_summary import checked_ref, ref
from scripts.analysis.car_round8_learning_summary import family_arrays
from scripts.posttraining.assess_car_round2_checkpoints import matched_rows
from scripts.posttraining.assess_car_round7 import read_row

COLORS=("#2563A6","#D97706","#16827C","#8B5B88","#66723A")
EXAMPLE_POLICIES = ("representative_median", "difficult_maximum")
REGIONS = ("Lower left", "Lower right", "Upper left", "Upper right")


def training_pages(data,path):
    with PdfPages(path) as pdf:
        if not data["histories"]:
            fig, ax = plt.subplots(figsize=(8, 3), constrained_layout=True)
            ax.axis("off")
            ax.text(.5, .5, "Round 10 training histories are unavailable in this readout.", ha="center", va="center")
            pdf.savefig(fig); plt.close(fig)
        for arm,history in sorted(data["histories"].items()):
            raw=history["raw_epochs"]
            ages=[row["epoch"] for row in raw]
            fig,axes=plt.subplots(2,2,figsize=(13,9),constrained_layout=True)
            for i,field in enumerate(history["fields"]):
                for ax,key in ((axes[0,0],"online_source_ratio"),(axes[0,1],"multipliers")):
                    ax.plot(ages,[row[key][i] for row in raw],color=COLORS[i],alpha=.23,linewidth=.6)
                    ax.plot(ages,[row[i] for row in history["trailing_50_epochs"][key]],color=COLORS[i],label=field)
            axes[0,0].axhline(1.1,color=".35",ls="--",lw=.8)
            axes[0,0].set_title("Changing-draw TRAIN member MSE / TRAIN SOURCE")
            axes[0,1].set_title("PI multipliers")
            axes[0,0].legend(fontsize=8,ncol=3)
            for i,name in enumerate(sorted(history["trailing_50_epochs"]["scalars"])):
                if name.startswith("coherence_family/") and name.endswith(("_loss", "/weighted_contribution")):
                    label=name.removeprefix("coherence_family/").removesuffix("/weighted_contribution").removesuffix("_loss")
                    axes[1,0].plot(ages,history["trailing_50_epochs"]["scalars"][name],label=label)
            axes[1,0].set_title("Sampled family scores; no scalar ConFIG objective")
            if axes[1,0].lines:
                axes[1,0].legend(fontsize=8)
            for key,label in (("shape_mixture/effective_location_coefficient","Effective location coefficient"),
                              ("shape_mixture/ramp_fraction","Shape ramp fraction")):
                values=[(row["sampled_components"] or {}).get(key,np.nan) for row in raw]
                if np.isfinite(values).any():
                    axes[1,1].plot(ages,values,label=label)
            axes[1,1].set_title("Saved pre-action Shape schedule")
            if axes[1,1].lines:
                axes[1,1].legend(fontsize=8)
            for ax in axes.flat:
                ax.set_xlabel("Reporting epoch")
                ax.grid(alpha=.2)
            fig.suptitle(arm+"\nRaw epochs faint; causal trailing-50 means solid where shown")
            pdf.savefig(fig);plt.close(fig)
            fig,axes=plt.subplots(5,3,figsize=(14,15),constrained_layout=True)
            views=(("PH","raw_observer_units","Raw PH observer"),
                   ("PH","weighted_contribution","Effective weighted PH"),
                   ("Location","raw_observer_units","Raw location observer"),
                   ("Location","normalized_observer_units","TRAIN-unit-normalized location observer"),
                   ("Location","weighted_contribution","Effective weighted location"))
            for row_index,(component,suffix,label) in enumerate(views):
                for col,quantity in enumerate(("attraction","separation","score")):
                    ax=axes[row_index,col]
                    names=[name for name in history["trailing_50_epochs"]["sampled_components"]
                        if name.startswith("shape.") and name.endswith(f"/{quantity}/{suffix}")
                        and ((".ph." in name) if component=="PH" else (".position/" in name))]
                    if names:
                        values=[sum(row["sampled_components"][name] for name in names)
                                if row["sampled_components"] is not None
                                and all(name in row["sampled_components"] for name in names) else np.nan
                                for row in raw]
                        ax.plot(ages,values,color=COLORS[row_index%2],lw=.8)
                    else:
                        ax.text(.5,.5,"Component absent",ha="center",transform=ax.transAxes)
                    ax.set(title=f"{label}: {quantity}",xlabel="Reporting epoch")
                    ax.grid(alpha=.2)
            fig.suptitle(arm+"\nA/R/S from saved action rows; raw observer and weighted contributions use separate axes and declared units")
            pdf.savefig(fig);plt.close(fig)


def startup_page(data,path):
    entries=data.get("startup",{}).get("panels",[])
    labels=sorted({row["label"] for row in entries if row["epoch"]})
    if not labels:
        fig, ax = plt.subplots(figsize=(8, 3), constrained_layout=True)
        ax.axis("off")
        ax.text(.5, .5, "No nonzero-age startup probes are available in this readout.", ha="center", va="center")
        fig.savefig(path); plt.close(fig)
        return
    fig,axes=plt.subplots(5,1,figsize=(11,10),sharex=True,constrained_layout=True)
    for i,field in enumerate(data["validation"]["field_order"]):
        for j,label in enumerate(labels):
            rows=sorted([row for row in entries if row["label"]==label],key=lambda row:row["epoch"])
            ages=[0]+[row["epoch"] for row in rows]
            values=[1.]+[row["ratio"][i] for row in rows]
            axes[i].plot(ages,values,marker="o",color=COLORS[j%len(COLORS)],label=label)
        axes[i].axhline(1.1,color=".35",ls="--",lw=.8)
        axes[i].set_ylabel(field+"\nMSE / SOURCE")
        axes[i].grid(alpha=.2)
    if labels:axes[0].legend(fontsize=7)
    axes[-1].set_xlabel("Reporting epoch; fixed TRAIN800/J2 original observation law")
    fig.suptitle("Fixed startup probes; piecewise lines do not replace the complete online trajectory")
    fig.savefig(path);plt.close(fig)


def decomposition_page(data,path):
    selected=[]
    for arm in figures._arms(data):
        rows=figures._endpoint_series(data,arm)
        selected.append(rows[-1])
    fig,axes=plt.subplots(5,1,figsize=(13,11),sharex=True,constrained_layout=True)
    names=["SOURCE"]+[row["arm"]+f" (epoch {row['epoch']})" for row in selected]
    for i,field in enumerate(data["validation"]["field_order"]):
        values=[selected[0]["metrics"]["risk_decomposition"]]+[row["metrics"]["risk_decomposition"] for row in selected]
        mean=[];variance=[]
        for j,item in enumerate(values):
            side="source_mean" if j==0 else "candidate_mean"
            denominator=item["member_mse"]["source_mean"][i]
            mean.append(item["ensemble_mean_mse"][side][i]/denominator)
            variance.append(.75*item["unbiased_member_variance"][side][i]/denominator)
        axes[i].bar(range(len(names)),mean,color=COLORS[0],label="Ensemble-mean error")
        axes[i].bar(range(len(names)),variance,bottom=mean,color=COLORS[1],label="3/4 unbiased member variance")
        axes[i].axhline(1.1,color=".35",ls="--",lw=.8)
        axes[i].set_ylabel(field+"\n/ SOURCE member MSE")
        axes[i].grid(axis="y",alpha=.2)
    axes[0].legend(fontsize=8,ncol=2)
    axes[-1].set_xticks(range(len(names)),names,rotation=15,ha="right",fontsize=7)
    fig.suptitle("Native physical member-MSE decomposition; J4 mean error + 3/4 variance = member MSE\nEndpoint ages are explicit; historical and new learning costs differ")
    fig.savefig(path);plt.close(fig)


def _selected_example_endpoints(data, *, selected_arms=None, selected_epoch=None):
    """Load each displayed recipe's latest endpoint, or an explicitly matched age."""
    arms = [arm for arm in figures._arms(data) if not arm.startswith("SecondSeed_")]
    if not arms:
        arms = figures._arms(data)
    if selected_arms:
        if len(set(selected_arms)) != len(selected_arms) or not set(selected_arms).issubset(figures._arms(data)):
            raise ValueError("example arms must be distinct assessed recipe names")
        arms = list(selected_arms)
    if not arms:
        raise ValueError("physical examples need at least one endpoint")
    selected = {}
    for arm in arms:
        series = figures._endpoint_series(data, arm)
        if selected_epoch is None:
            row = series[-1]
        else:
            matching = [row for row in series if row["epoch"] == selected_epoch]
            if len(matching) != 1:
                raise ValueError("requested example age must be assessed once for every selected recipe")
            row = matching[0]
        age = row["epoch"]
        endpoint = evidence.load_endpoint(checked_ref(row["receipt"]))
        if endpoint["arm"] != arm or endpoint["epoch"] != age or endpoint["banks"]["native"]["ref"] != row["native_bank"]:
            raise ValueError("example endpoint identity differs from the readout")
        selected[arm] = endpoint
    first = next(iter(selected.values()))
    for endpoint in selected.values():
        if (endpoint["assessment"]["sample_ids"] != data["validation"]["sample_ids"]
                or endpoint["assessment"]["source_native"] != first["assessment"]["source_native"]):
            raise ValueError("example endpoints must share the declared cases and SOURCE bank")
    return selected


def _physical_rmse(prediction, reference, mass):
    prediction, reference, mass = (np.asarray(value, dtype=float) for value in (prediction, reference, mass))
    if (prediction.shape != reference.shape or mass.shape != reference.shape
            or not np.isfinite(mass).all() or (mass < 0).any() or mass.sum() <= 0):
        raise ValueError("physical RMSE needs a nonnegative, nonempty declared mask")
    active = mass > 0
    if not np.isfinite(prediction[active]).all() or not np.isfinite(reference[active]).all():
        raise ValueError("physical RMSE needs finite values on the declared mask")
    return float(np.sqrt(np.sum(mass[active] * (prediction[active] - reference[active]) ** 2)
                         / np.sum(mass[active])))


def regional_excursion_residuals(truth, models, coordinates, mass):
    """Mean member exceedance at the case's weighted truth median, minus reference.

    This is a native-grid descriptive diagnostic, not the frozen smooth Shape
    observer, and neither the threshold nor regions are model-selection rules.
    """
    truth, coordinates, mass = (np.asarray(value, dtype=float) for value in (truth, coordinates, mass))
    if (truth.ndim != 2 or coordinates.ndim != 2 or coordinates.shape[0] != len(truth)
            or coordinates.shape[1] < 2 or mass.shape != (len(truth),)
            or not np.isfinite(mass).all() or (mass < 0).any() or mass.sum() <= 0):
        raise ValueError("regional excursion inputs need aligned fields, coordinates and physical mask")
    active = mass > 0
    arrays = [np.asarray(values, dtype=float) for _, values in models]
    if (not np.isfinite(coordinates[active, :2]).all() or not np.isfinite(truth[active]).all()
            or any(value.ndim != 3 or value.shape[1:] != truth.shape or len(value) != 4
                   or not np.isfinite(value[:, active, :]).all() for value in arrays)):
        raise ValueError("regional excursion inputs must be finite on the physical mask")
    midpoint = (coordinates[active, :2].min(0) + coordinates[active, :2].max(0)) / 2
    right, upper = coordinates[:, 0] >= midpoint[0], coordinates[:, 1] >= midpoint[1]
    region_masks = (active & ~right & ~upper, active & right & ~upper,
                    active & ~right & upper, active & right & upper)
    thresholds = []
    residuals = np.full((len(models), truth.shape[1], len(REGIONS)), np.nan)
    for field in range(truth.shape[1]):
        values, weights = truth[active, field], mass[active]
        order = np.argsort(values, kind="stable")
        index = np.searchsorted(np.cumsum(weights[order]), weights.sum() / 2, side="left")
        threshold = float(values[order[index]])
        thresholds.append(threshold)
        for region, mask in enumerate(region_masks):
            total = mass[mask].sum()
            if total <= 0:
                continue
            target = float(np.sum(mass[mask] * (truth[mask, field] > threshold)) / total)
            for model, values in enumerate(arrays):
                fraction = float(np.mean(np.sum(mass[mask][None, :] * (values[:, mask, field] > threshold),
                                                axis=1) / total))
                residuals[model, field, region] = fraction - target
    return thresholds, residuals


def _example_cases(data, *, selected_arms=None, selected_epoch=None):
    """Load saved native J4 rows and same-condition A/R/S; never evaluate a model."""
    selected = _selected_example_endpoints(data, selected_arms=selected_arms, selected_epoch=selected_epoch)
    ids = data["validation"]["sample_ids"]
    first = next(iter(selected.values()))
    source_path = checked_ref(first["assessment"]["source_native"])
    source_bank = figures.load(source_path)
    family_values = {arm: family_arrays(endpoint)[0] for arm, endpoint in selected.items()}
    endpoint_epochs = {arm: endpoint["epoch"] for arm, endpoint in selected.items()}
    ages = set(endpoint_epochs.values())
    common_age = next(iter(ages)) if len(ages) == 1 else None
    cases = []
    for policy in EXAMPLE_POLICIES:
        sid = data["validation"]["example_selection"][policy]["sample_id"]
        if sid not in ids:
            raise ValueError("SOURCE-selected example is absent from the matched panel")
        ordinal = ids.index(sid)
        source_row = read_row(source_path, source_bank, ordinal)
        if source_row["sample_id"] != sid:
            raise ValueError("example prediction row differs from selected case")
        truth, members = figures.physical_native(source_row)
        models = [("SOURCE", members.mean(0))]
        member_models = [("SOURCE", members)]
        scores = {}
        for arm, endpoint in selected.items():
            child = read_row(endpoint["banks"]["native"]["path"], endpoint["banks"]["native"]["receipt"], ordinal)
            matched_rows(source_row, child)
            _, child_members = figures.physical_native(child)
            label = f"{arm} (epoch {endpoint['epoch']})"
            models.append((label, child_members.mean(0)))
            member_models.append((label, child_members))
            values = family_values[arm]
            for name in ("PH Shape", "Complete expanded Scale"):
                source_value = np.asarray(values["SOURCE"][name][ordinal], dtype=float)
                if "SOURCE" in scores and name in scores["SOURCE"] and not np.allclose(
                        scores["SOURCE"][name], source_value, rtol=1e-9, atol=1e-10):
                    raise ValueError("same-condition SOURCE scores differ across endpoints")
                scores.setdefault("SOURCE", {})[name] = source_value
                scores.setdefault(label, {})[name] = np.asarray(values["candidate"][name][ordinal], dtype=float)
        order, shape, extent = figures.native_grid(source_row)
        cases.append({"policy": policy, "sample_id": sid, "age": common_age,
                          "endpoint_epochs": endpoint_epochs, "truth": truth, "models": models,
                          "coordinates": source_row["coordinates_raw"].numpy(),
                          "mass": source_row["native_masses"].double().numpy(),
                          "order": order, "shape": shape, "extent": extent, "scores": scores,
                          "member_models": member_models})
    return cases


def example_pages(cases, fields, units, physical_path, regional_path, scores_path):
    """Draw all selected fields and linked diagnostics on the same saved cases."""
    if len(fields) != len(units):
        raise ValueError("example field names and units differ")
    compact = []
    with PdfPages(physical_path) as physical, PdfPages(regional_path) as regional, PdfPages(scores_path) as score_pdf:
        for case in cases:
            truth, models, mass = case["truth"], case["models"], case["mass"]
            if truth.ndim != 2 or truth.shape[1] != len(fields) or any(value.shape != truth.shape for _, value in models):
                raise ValueError("example fields differ from declared field order")
            mask, order, shape, extent = mass > 0, case["order"], case["shape"], case["extent"]
            age_label = f"epoch {case['age']}" if case["age"] is not None else "endpoint ages on panels"
            title = f"{case['policy'].replace('_', ' ').title()}: {case['sample_id']} | {age_label}"
            for start in range(0, len(fields), 2):
                indices = range(start, min(start + 2, len(fields)))
                fig, axes = plt.subplots(len(indices), len(models) + 1,
                    figsize=(3.15 * (len(models) + 1), 3.0 * len(indices)), squeeze=False,
                    constrained_layout=True)
                for row, field in enumerate(indices):
                    visible = [truth[mask, field], *(values[mask, field] for _, values in models)]
                    lo, hi = min(float(np.min(x)) for x in visible), max(float(np.max(x)) for x in visible)
                    if lo == hi:
                        lo, hi = lo - 0.5, hi + 0.5
                    unit = units[field] if units[field] and units[field] != "unknown" else "dataset units"
                    panels = [("Reference", truth[:, field]), *[(name, values[:, field]) for name, values in models]]
                    for column, (name, values) in enumerate(panels):
                        ax = axes[row, column]
                        image = np.ma.array(values[order].reshape(shape), mask=(~mask[order]).reshape(shape))
                        im = ax.imshow(image, origin="lower", extent=extent, cmap="viridis", vmin=lo,
                                       vmax=hi, aspect="auto")
                        label = "Reference" if column == 0 else (
                            f"{fill(name, 23)} mean\nRMSE {_physical_rmse(values, truth[:, field], mass):.4g} [{unit}]")
                        ax.set_title(label, fontsize=8)
                        ax.set_xticks([]); ax.set_yticks([])
                        if column == 0:
                            ax.set_ylabel(fields[field], fontsize=9)
                    colorbar = fig.colorbar(im, ax=axes[row, :], fraction=.016, pad=.012)
                    colorbar.set_label(f"{fields[field]} [{unit}]", fontsize=8)
                    colorbar.ax.tick_params(labelsize=7)
                fig.suptitle(title + " | physical-mask RMSE; J4 ensemble means", fontsize=11)
                physical.savefig(fig); plt.close(fig)
            member_models = case["member_models"]
            if ([name for name, _ in member_models] != [name for name, _ in models]
                    or any(not np.allclose(members.mean(0), values, rtol=1e-6, atol=1e-8)
                           for (_, members), (_, values) in zip(member_models, models, strict=True))):
                raise ValueError("regional member predictions differ from displayed physical means")
            thresholds, residuals = regional_excursion_residuals(truth, member_models, case["coordinates"], mass)
            fig, axes = plt.subplots(1, len(models), figsize=(3.1 * len(models), max(4.0, 0.65 * len(fields) + 2)),
                                     squeeze=False, constrained_layout=True)
            for index, (name, _) in enumerate(models):
                ax = axes[0, index]
                image = ax.imshow(np.ma.masked_invalid(residuals[index]), cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
                for field in range(len(fields)):
                    for region in range(len(REGIONS)):
                        value = residuals[index, field, region]
                        ax.text(region, field, f"{value:+.2f}" if np.isfinite(value) else "—",
                                ha="center", va="center", fontsize=7)
                ax.set_title(fill(name, 23), fontsize=8)
                ax.set_xticks(range(4), ("LL", "LR", "UL", "UR"), fontsize=8)
                labels = [f"{field}\nmedian {threshold:.3g} [{unit if unit and unit != 'unknown' else 'dataset units'}]"
                          for field, threshold, unit in zip(fields, thresholds, units, strict=True)]
                ax.set_yticks(range(len(fields)), labels if index == 0 else [""] * len(fields), fontsize=7)
            fig.colorbar(image, ax=axes.ravel().tolist(), shrink=.8, label="Area fraction difference vs reference")
            fig.suptitle(f"{case['policy'].replace('_', ' ').title()}: {case['sample_id']}\n"
                         f"{age_label} | mean member regional exceedance residuals", fontsize=9)
            regional.savefig(fig); plt.close(fig)
            fig, axes = plt.subplots(2, 3, figsize=(13, 7), squeeze=False, constrained_layout=True)
            names = [name for name, _ in models]
            for row, family in enumerate(("PH Shape", "Complete expanded Scale")):
                for col, term in enumerate(("Attraction", "Positive separation", "Fair score")):
                    ax = axes[row, col]
                    values = [case["scores"][name][family][col] for name in names]
                    ax.bar(range(len(names)), values, color=[COLORS[index % len(COLORS)] for index in range(len(names))])
                    ax.set_title(f"{family}: {term}", fontsize=9)
                    ax.set_xticks(range(len(names)), [fill(name, 18) for name in names], rotation=20, ha="right", fontsize=6)
                    ax.grid(axis="y", alpha=.2)
            fig.suptitle(title + " | saved same-condition J4 scores", fontsize=10)
            score_pdf.savefig(fig); plt.close(fig)
            compact.append({"policy": case["policy"], "sample_id": case["sample_id"], "epoch": case["age"],
                "endpoint_epochs": case.get("endpoint_epochs", {}),
                "regions": list(REGIONS), "thresholds": thresholds,
                "regional_residuals": {name: [[None if not np.isfinite(value) else float(value) for value in row]
                                            for row in residuals[index]]
                                    for index, (name, _) in enumerate(models)},
                "rmse_physical": {name: [_physical_rmse(values[:, i], truth[:, i], mass) for i in range(len(fields))]
                               for name, values in models},
                "scores": {name: {family: values.tolist() for family, values in parts.items()}
                        for name, parts in case["scores"].items()}})
    return compact


def split_master(path,folder):
    """Split vector PDF pages and render PNG previews with the installed Poppler tools."""
    info = subprocess.run(["pdfinfo", str(path)], check=True, capture_output=True, text=True).stdout
    match = re.search(r"(?m)^Pages:\s*(\d+)\s*$", info)
    if match is None or int(match.group(1)) < 1:
        raise ValueError(f"no readable pages in figure master {path}")
    outputs = []
    for page in range(1, int(match.group(1)) + 1):
        stem = f"{path.stem}_{page:02d}"
        pattern = folder / f".{stem}_%d.pdf"
        subprocess.run(["pdfseparate", "-f", str(page), "-l", str(page), str(path), str(pattern)],
                       check=True, capture_output=True, text=True)
        pdf = folder / f"{stem}.pdf"
        (folder / f".{stem}_{page}.pdf").rename(pdf)
        subprocess.run(["pdftoppm", "-png", "-singlefile", "-r", "122.4", str(pdf),
                        str(folder / stem)], check=True, capture_output=True, text=True)
        outputs.append((pdf, folder / f"{stem}.png"))
    return outputs


def _number(value):
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not np.isfinite(value):
        return "unavailable"
    return f"{value:.4g}"


def _triplet_change(item):
    if not isinstance(item, dict):
        return None
    change = item.get("candidate_minus_source", {})
    value = change.get("mean") if isinstance(change, dict) else None
    return value if isinstance(value, (list, tuple)) and len(value) == 3 else None


def _triplet_text(item):
    value = _triplet_change(item)
    if value is None:
        return "unavailable"
    interval = item["candidate_minus_source"].get("interval_95")
    fair_interval = ""
    if (isinstance(interval, list) and len(interval) == 2
            and all(isinstance(bound, list) and len(bound) == 3 for bound in interval)):
        fair_interval = f"; S [{_number(interval[0][2])}, {_number(interval[1][2])}]"
    return " / ".join(_number(element) for element in value) + fair_interval


def _complete_mean(rows, key):
    values = [row.get(key) for row in rows]
    return (float(np.mean(values)) if values and all(isinstance(value, (int, float)) and np.isfinite(value)
                                                    for value in values) else None)


def transfer_text(data):
    transfer = data.get("transfer")
    text = "## TRAIN-to-VALIDATION transfer\n\n"
    if not isinstance(transfer, dict) or not transfer.get("endpoints"):
        return text + "The fixed TRAIN800/J4 transfer assessment is not present in this readout.\n\n"
    text += ("Each entry is candidate minus its matched SOURCE under the same fixed observer: attraction / positive separation / fair score. "
             "Brackets describe the paired within-split fair-score interval. The last column subtracts the VALIDATION change from the TRAIN change; it is a descriptive cross-panel difference, with no independent cross-panel interval. "
             "VALIDATION is a reused development panel on the same trajectory.\n\n")
    text += "| Recipe | Epoch | Observer | TRAIN A / R / S | VALIDATION A / R / S | TRAIN − VALIDATION S |\n| --- | ---: | --- | --- | --- | ---: |\n"
    for row in sorted(transfer["endpoints"], key=lambda item:(item["arm"],item["epoch"])):
        train_families = row.get("metrics", {}).get("families", {})
        gap_info = row.get("validation_gap", {})
        for name in ("State", "Complete expanded Scale", "PH Shape", "Location / TRAIN unit"):
            train_item = train_families.get(name)
            gap_item = gap_info.get("families", {}).get(name, {}) if gap_info.get("status") == "available" else {}
            validation_item = {"candidate_minus_source": gap_item["validation"]} if "validation" in gap_item else None
            gap_values = gap_item.get("train_minus_validation")
            gap = gap_values[2] if isinstance(gap_values, list) and len(gap_values) == 3 else None
            text += (f"| `{row['arm']}` | {row['epoch']} | {name} | {_triplet_text(train_item)} | "
                     f"{_triplet_text(validation_item)} | {_number(gap)} |\n")
        if gap_info.get("status") == "unavailable":
            text += f"\nFor `{row['arm']}` at epoch {row['epoch']}, transfer gap status: {gap_info.get('reason', 'unavailable')}.\n\n"
    text += ("\nFor each TRAIN field, the J4 candidate mean-error and 3/4 unbiased member-variance contributions "
             "are divided by the matched TRAIN SOURCE member MSE; their sum is the TRAIN member-MSE ratio.\n\n")
    text += ("| Recipe | Epoch | Field | TRAIN ratio | TRAIN mean / 3/4 variance | VALIDATION ratio | TRAIN − VALIDATION ratio |\n"
             "| --- | ---: | --- | ---: | ---: | ---: | ---: |\n")
    for row in sorted(transfer["endpoints"], key=lambda item:(item["arm"],item["epoch"])):
        gap_info = row.get("validation_gap", {})
        ratio_gap = gap_info.get("member_mse_ratio", {}) if gap_info.get("status") == "available" else {}
        for index, field in enumerate(row.get("metrics", {}).get("field", [])):
            source = field.get("source", {}).get("member_mse")
            candidate = field.get("candidate", {})
            if isinstance(source, (int, float)) and np.isfinite(source) and source > 0:
                mean = candidate.get("ensemble_mean_mse")
                variance = candidate.get("unbiased_member_variance")
                mean = mean / source if isinstance(mean, (int, float)) else None
                variance = .75 * variance / source if isinstance(variance, (int, float)) else None
            else:
                mean = variance = None
            validation_ratios = ratio_gap.get("validation", [])
            ratio_differences = ratio_gap.get("train_minus_validation", [])
            val = validation_ratios[index] if index < len(validation_ratios) else None
            difference = ratio_differences[index] if index < len(ratio_differences) else None
            text += (f"| `{row['arm']}` | {row['epoch']} | {field.get('field', 'unknown')} | "
                     f"{_number(field.get('member_ratio'))} | {_number(mean)} / {_number(variance)} | "
                     f"{_number(val)} | {_number(difference)} |\n")
    return text + "\n"


def tasks_text(data):
    text = "## Unoptimized task evidence\n\n"
    if not data.get("tasks"):
        return text + "No completed, endpoint-bound task assessment is present in this readout.\n\n"
    text += ("Event and regional task changes are candidate minus SOURCE in frozen TRAIN task-normalizer units; "
             "negative values favor the candidate under the saved definitions. Intervals resample matched development conditions.\n\n")
    text += "| Recipe | Epoch | Event change [95% CI] | Regional change [95% CI] |\n| --- | ---: | ---: | ---: |\n"
    for task in sorted(data["tasks"], key=lambda row:(row["arm"],row["epoch"])):
        cells=[]
        for name in ("event", "regional"):
            paired=task.get("paired",{}).get(name,{})
            interval=paired.get("interval_95")
            bounds=(f" [{_number(interval[0])}, {_number(interval[1])}]"
                    if isinstance(interval,(list,tuple)) and len(interval)==2 else "")
            cells.append(_number(paired.get("mean"))+bounds)
        text+=f"| `{task['arm']}` | {task['epoch']} | {cells[0]} | {cells[1]} |\n"
    return text+"\n"


def cost_text(data):
    cost=data.get("cost",{})
    text="## Whole-round cost\n\n"
    hours=cost.get("occupied_gpu_hours")
    if hours is None:
        return text+"Round 10 GPU occupation is unavailable in this readout.\n\n"
    state=cost.get("status","unavailable")
    text+=(f"Recorded closed Round 10 leases occupy {_number(hours)} GPU-hours against the inclusive 64-hour cap; "
           f"accounting status is `{state}` and {cost.get('active_lease_count',0)} leases remain active. "
           f"Failed or paused leases account for {_number(cost.get('failed_or_paused_lease_seconds',0)/3600)} hours; "
           "a paused lease may include useful retained learning. GPU-enclosed CPU time is already charged to occupation.\n\n")
    if cost.get("active_lease_count"):
        text+=(f"Active reservations total {_number(cost.get('active_reserved_seconds',0)/3600)} GPU-hours; "
               "these are reservations, not completed consumption.\n\n")
    if cost.get("by_phase_seconds"):
        text+="| Closed lease phase | GPU-hours |\n| --- | ---: |\n"
        for phase,seconds in sorted(cost["by_phase_seconds"].items()):
            text+=f"| {phase} | {_number(seconds/3600)} |\n"
        text+="\n"
    text+=(f"Known CPU process time is {_number(cost.get('cpu_process_seconds_known',0)/3600)} hours; "
           f"{cost.get('cpu_missing_receipts',0)} applicable receipts lack CPU timing. "
           "CPU process time, GPU occupation and elapsed assessment tail are distinct quantities. SOURCE pretraining and historical preparation costs are outside this Round 10 ledger.\n\n")
    if "cpu_gpu_enclosed_seconds_known" in cost:
        text+=(f"The known CPU total includes {_number(cost['cpu_gpu_enclosed_seconds_known']/3600)} hours inside GPU leases "
               f"and {_number(cost.get('cpu_only_seconds_known',0)/3600)} hours of CPU-only work. "
               f"Measured work with unknown lease scope is {_number(cost.get('cpu_unknown_scope_seconds_known',0)/3600)} hours; "
               "unknown scope is not silently counted as GPU-enclosed work.\n\n")
    if data.get("histories"):
        text+="| Recipe | Timed complete epochs | Mean epoch wall seconds | Train seconds/epoch | Callback and reporting seconds/epoch |\n| --- | ---: | ---: | ---: | ---: |\n"
        for arm,history in sorted(data["histories"].items()):
            times=history.get("complete_epoch_times",[])
            text+=(f"| `{arm}` | {len(times)} | {_number(_complete_mean(times, 'wall_seconds'))} | "
                   f"{_number(_complete_mean(times, 'train_seconds'))} | "
                   f"{_number(_complete_mean(times, 'callback_and_reporting_seconds'))} |\n")
        text+=("\nComplete-epoch wall and train times include data wait; callbacks and reporting are shown separately when their existing timings are complete. "
               "No missing duration is inferred.\n\n")
        text+="| Recipe | Epochs with update / data-wait records | Mean update seconds/action | Mean data-wait seconds/action |\n| --- | ---: | ---: | ---: |\n"
        for arm,history in sorted(data["histories"].items()):
            rows=history.get("raw_epochs",[])
            update=[row.get("scalars",{}).get("update_seconds") for row in rows]
            wait=[row.get("scalars",{}).get("data_wait_seconds") for row in rows]
            def measured(values):
                return [value for value in values if isinstance(value,(int,float)) and np.isfinite(value)]
            update,wait=measured(update),measured(wait)
            text+=(f"| `{arm}` | {len(update)} / {len(wait)} of {len(rows)} | "
                   f"{_number(float(np.mean(update)) if update else None)} | "
                   f"{_number(float(np.mean(wait)) if wait else None)} |\n")
        text+=("\nThese are means of recorded epoch-mean action times; data wait includes batch-source wait and host-to-device enqueue without added GPU synchronization. "
               "Partial recording is labeled by coverage.\n\n")
    return text


def publication_summary(data):
    """Publish numerical decisions and journal identities; keep raw histories on DATA2."""
    compact = dict(data)
    compact["histories"] = {}
    for arm, history in data.get("histories", {}).items():
        compact["histories"][arm] = {
            key: value for key, value in history.items()
            if key not in {"raw_epochs", "trailing_50_epochs", "complete_epoch_times"}
        }
        compact["histories"][arm]["completed_reporting_epochs"] = len(history.get("raw_epochs", []))
    compact["publication_scope"] = (
        "Endpoint, startup, task and transfer summaries with hash-bound full-history locators; "
        "per-epoch arrays and complete action journals remain in the DATA2 readout and run logs."
    )
    return compact


def _pdf_typesetting_markdown(text):
    """Keep each preview and its evidence caption together in the main PDF."""
    pattern = r"(?m)^(!\[[^\]]*\]\([^\n)]+\.png\))\n\n(Figure \d+\.[^\n]+)$"
    def block(match):
        return ("```{=latex}\n\\begin{minipage}{\\linewidth}\n\\centering\n```\n\n"
                + match.group(1) + "{width=100% height=82%}\n\n"
                + "```{=latex}\n\\raggedright\n```\n\n" + match.group(2)
                + "\n\n```{=latex}\n\\end{minipage}\n```")
    transformed, count = re.subn(pattern, block, text)
    if count == 0:
        raise ValueError("no report figure and caption pairs found for PDF export")
    return transformed


def _page_caption(group, index, count, default):
    if group == "morphology":
        if index == 1:
            return "Matched unhalved PH and fixed-location A/R/S, candidate minus SOURCE. Native and selected location retain separate supports."
        if index < count:
            return "Mean absolute cross-field correlation-error changes by field pair and fixed spectral-basis band at the latest common age; bands are not physical wavelengths."
        return "Finite and essential PH leaves: candidate minus SOURCE attraction, positive separation and fair score, with paired condition intervals."
    return default


def render(args):
    data=json.loads(args.readout.read_text())
    if data.get("schema")!="car_round10_learning_readout_v1" or data.get("test_locked") is not True:
        raise ValueError("Round10 common-observer evidence required")
    narrative=args.narrative.read_text().strip()
    if not narrative:
        raise ValueError("a human-written evidence-based disposition narrative is required")
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=False)
    folder=output/"figures";folder.mkdir()
    scratch=args.scratch_dir.resolve();scratch.mkdir(parents=True,exist_ok=True)
    raw=scratch/output.name;raw.mkdir(exist_ok=False)
    groups=[("fidelity","Matched VALIDATION100/J4 field ratios; five point limits remain 1.10. Paired intervals describe uncertainty."),
            ("morphology","Common unhalved PH and fixed-location A/R/S; lower fair scores are better. Native and selected location retain separate supports."),
            ("state_scale","Direct attraction, positive separation and fair State/Scale blocks retain their declared aggregation factors."),
            ("training", "Complete saved training histories: sampled losses, member-risk feedback, raw and weighted Shape components. No scalar ConFIG objective is asserted."
             if data["histories"] else "Round 10 training histories are unavailable in this readout."),
            ("startup", "Fixed TRAIN800/J2 startup probes at ages0/50/100; matched original random observation law."
             if any(row["epoch"] for row in data.get("startup",{}).get("panels",[]))
             else "No nonzero-age startup probe results are available in this readout."),
            ("mean_spread","Mean-output error and member spread reconstruct native J4 member MSE on the same physical mask."),
            ("physical_examples","SOURCE-selected representative and adverse cases; reference, SOURCE and child J4 means share fieldwise scales. Each candidate panel states its literal endpoint age and physical-mask weighted RMSE in the declared field units."),
            ("regional_excursion","For the same cases, mean J4 native physical-area member exceedance minus reference in coordinate quadrants LL/LR/UL/UR (lower left/right, upper left/right). Each field uses that case's physical-mass-weighted reference median as a common threshold. The diagnostic uses the members behind the displayed means; it is distinct from the frozen smooth Shape observer and fair location score."),
            ("example_ph_scale","Saved PH and complete expanded Scale attraction, positive separation and fair score for the same cases, J4 members and literal endpoint ages as the physical maps. These are single-condition diagnostics, not population estimates; differing ages are not a same-age treatment comparison.")]
    figures.fidelity_figure(data,raw/"fidelity.pdf")
    figures.score_figures(data,raw/"morphology.pdf",raw/"state_scale.pdf",
                          correlation_colorbar_label="Δ mean |error|")
    training_pages(data,raw/"training.pdf")
    startup_page(data,raw/"startup.pdf")
    decomposition_page(data,raw/"mean_spread.pdf")
    examples=_example_cases(data,selected_arms=args.example_arm,selected_epoch=args.example_epoch)
    example_evidence=example_pages(examples,data["validation"]["field_order"],data["validation"]["field_units"],
                                   raw/"physical_examples.pdf",raw/"regional_excursion.pdf",raw/"example_ph_scale.pdf")
    pages=[]
    for group,caption in groups:
        group_pages=split_master(raw/f"{group}.pdf",folder)
        for index,(pdf,png) in enumerate(group_pages,1):
            pages.append({"group": group,"page": index,"pdf": pdf,"png": png,
                          "caption": _page_caption(group,index,len(group_pages),caption)})
    text="# Round 10: progressive fidelity protection and gradual positional Shape\n\n"
    text+=narrative+"\n\n"
    text+="The evidence uses matched VALIDATION100 IDs8000–8099, J4, fixed T256 observations, native physical field masks and the unchanged selected SSS geometry. VALIDATION supports development and selection; ten-block sensitivity and paired intervals do not establish a new physical regime. TEST remains locked.\n\n"
    text+="## Endpoint readout\n\n| Recipe | Epoch | Worst field ratio | PH fair gain vs SOURCE | Location fair | Complete Scale fair |\n| --- | --- | --- | --- | --- | --- |\n"
    for row in sorted(data["endpoints"],key=lambda row:(row["arm"],row["epoch"])):
        metrics=row["metrics"];families=metrics["families"]
        ph=families["PH Shape"];gain=100*(1-ph["candidate_mean"][2]/ph["source_mean"][2])
        text+=f"| `{row['arm']}` | {row['epoch']} | {max(item['member_ratio'] for item in metrics['field']):.5f} | {gain:.2f}% | {families['Location / TRAIN unit']['candidate_mean'][2]:.5f} | {families['Complete expanded Scale']['candidate_mean'][2]:.5f} |\n"
    text+="\n| Recipe | Epoch | Field | Member-MSE ratio | Margin to 1.10 |\n| --- | ---: | --- | ---: | ---: |\n"
    for row in sorted(data["endpoints"],key=lambda row:(row["arm"],row["epoch"])):
        for field,item in zip(data["validation"]["field_order"],row["metrics"]["field"],strict=True):
            ratio=item["member_ratio"]
            text+=f"| `{row['arm']}` | {row['epoch']} | {field} | {ratio:.5f} | {1.10-ratio:+.5f} |\n"
    text+="\n"+transfer_text(data)+tasks_text(data)+cost_text(data)
    text+="\n## Figure index\n\n| Figure | Evidence |\n| --- | --- |\n"
    for index,page in enumerate(pages,1):
        text+=f"| {index} | {page['group'].replace('_',' ')}; page {page['page']} |\n"
    for index,page in enumerate(pages,1):
        png=page["png"].relative_to(output).as_posix();pdf=page["pdf"].relative_to(output).as_posix()
        text+=f"\n![Round 10 {page['group'].replace('_',' ')} page {page['page']}]({png})\n\nFigure {index}. {page['caption']} [PDF master]({pdf}).\n"
    text+="\n## Evidence\n\nThe [numerical summary](evidence/numerical_summary.json) and [evidence index](evidence/index.json) identify literal checkpoints, prediction banks, complete histories, component definitions, task records and paired comparisons. Raw histories and machine evidence remain DATA2-owned; their local paths are provenance locators rather than portable publication dependencies.\n"
    (output/"report.md").write_text(text)
    evidence=output/"evidence";evidence.mkdir()
    (evidence/"numerical_summary.json").write_text(json.dumps(publication_summary(data),indent=2,allow_nan=False)+"\n")
    (evidence/"example_diagnostics.json").write_text(json.dumps({
        "schema": "car_round10_example_diagnostics_v1","field_order": data["validation"]["field_order"],
        "field_units": data["validation"]["field_units"],"examples": example_evidence,
        "regional_definition": "Mean J4 member native physical-area exceedance minus reference in four coordinate quadrants, at the per-field physical-mass-weighted reference median; diagnostic only, distinct from the fitted smooth Shape observer and its fair score."},indent=2,allow_nan=False)+"\n")
    (evidence/"index.json").write_text(json.dumps({"schema": "car_round10_report_evidence_index_v1",
        "readout": ref(args.readout),"narrative": ref(args.narrative),"test_locked": True,
        "figures": [{"pdf": page["pdf"].relative_to(output).as_posix(),"png": page["png"].relative_to(output).as_posix(),
                      "pdf_sha256": ref(page["pdf"])["sha256"],"png_sha256": ref(page["png"])["sha256"]} for page in pages]},indent=2)+"\n")
    if args.pdf:
        figures.export_main_pdf(output/"report.md",cache_dir=args.pdf_cache_dir,
                                typesetting_transform=_pdf_typesetting_markdown,
                                markdown_format="markdown-implicit_figures")
    print(output/"report.md",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--readout",type=Path,required=True)
    parser.add_argument("--narrative",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--scratch-dir",type=Path,required=True,help="campaign-owned directory for unsplit figure masters")
    parser.add_argument("--example-arm",action="append",help="assessed recipe to include in physical examples; repeat as needed")
    parser.add_argument("--example-epoch",type=int,help="optional common age assessed for every selected physical example; default uses each recipe's latest endpoint")
    parser.add_argument("--pdf",action="store_true")
    parser.add_argument("--pdf-cache-dir",type=Path)
    args=parser.parse_args()
    if args.pdf and args.pdf_cache_dir is None:parser.error("--pdf requires campaign-owned --pdf-cache-dir")
    render(args)


if __name__=="__main__":
    main()
