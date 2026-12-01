#!/usr/bin/env python3
"""Render bounded R11 evidence with the existing R9/R10 PDF/plot helpers.

`draft` writes an explicitly unfinished DATA2 template. `render` requires a
completed cached learning readout and a main-owned final input manifest; it
never infers adoption, runs a model, or monitors a job. `smoke` exercises only
the renderer against a completed historical readout in campaign cache.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from textwrap import fill
import time

CODE = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("CAR_REPO_ROOT", CODE)).resolve()
sys.path[:0] = [str(CODE / "src"), str(CODE)]
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import yaml

from phycoflow_reconstruction.evaluation.adaptive_campaign import atomic_json
from scripts.analysis import car_round9_learning_readout as history_engine
from scripts.analysis import report_car_round9 as prior
from scripts.analysis import report_car_round10 as legacy
from scripts.analysis.car_round8_cached_summary import checked_ref, ref
from scripts.analysis.car_round8_learning_summary import family_arrays
from scripts.posttraining.assess_car_round2_checkpoints import matched_rows
from scripts.posttraining.assess_car_round7 import read_row
from scripts.posttraining.prepare_car_round11 import RECIPES, campaign_path

FAMILIES = ("State", "Complete expanded Scale", "PH Shape", "Location / TRAIN unit")
CAPTIONS = {
    "fidelity": "Matched VALIDATION100/J4 native member-MSE ratios against that panel's SOURCE, with paired 95% intervals. The 1.03 and 1.05 point limits remain distinct; no interval-based acceptance gate is added.",
    "tradeoff": "Held-out PH fair-score improvement versus worst field member-MSE ratio at the literal assessed ages. Historical references and new treatments have different learning histories; these are development-panel tradeoffs.",
    "morphology": "Fixed PH and location attraction, positive separation and fair score, candidate minus SOURCE. PH finite/essential and self/mutual components retain their frozen definitions.",
    "state_scale": "State groups and complete Scale blocks retain their original A/R/S arithmetic and fixed aggregation factors. Complete Scale and raw joint Scale remain visible.",
    "training": "Complete saved changing-draw TRAIN histories, PI field feedback, LR and sampled family A/R/S. These histories do not define a scalar ConFIG objective.",
    "startup": "Fixed TRAIN800/J2 field-only startup banks at 50 and 100 under the original padded random-T192–384 law. Lines connect observations and do not replace the complete online history.",
    "mean_spread": "Native J4 member MSE equals ensemble-mean MSE plus three quarters of unbiased member variance on the same physical mask. Each side uses its matched SOURCE denominator.",
    "engineering": "Balanced independently restored complete epochs and measured allocated/reserved peak memory on the recorded device. Instrumented action times are excluded from the speed comparison.",
    "mechanism": "TRAIN800 independently restored one-action clones at SOURCE and mature Base300. Ordinary-minus-disabled finite physical-risk changes are shown for the action and independent latent/complement draws; this is not a learning trajectory or a VALIDATION retention test.",
    "physical_examples": "SOURCE-selected conditions and the nominated checkpoint's actual age. Plotted predictions are ensemble means; their physical-mask weighted RMSE is distinct from member-MSE risk. Every field panel displays that computed RMSE in decoded dataset units; unknown physical units are labeled explicitly.",
    "regional_excursion": "The same saved J4 members, physical mask and conditions: regional exceedance residuals at physical-mass-weighted reference medians. This diagnostic is distinct from the frozen smooth Shape observer.",
    "example_ph_scale": "Saved same-condition PH and complete Scale attraction, positive separation and fair scores for the members behind the reconstruction plots; these are condition diagnostics.",
}


def load(path):
    return json.loads(Path(path).read_text())


def bound(value):
    return load(checked_ref(value))


def number(value):
    return legacy._number(value)


def label(name):
    return fill(name.replace("_", " "), 37)


def template(campaign):
    return dict(schema="car_round11_report_inputs_v1", status="draft", campaign=str(campaign),
        decisions=dict(summary="REQUIRED: measured outcome and operational decision in English.",
            executor=dict(selected="undecided", reason="REQUIRED: action/recovery/timing/memory disposition."),
            terminal=dict(arm="Progressive100_MemberMSE05_BaseShape", epoch=None),
            preferred=dict(arm="Progressive100_MemberMSE05_BaseShape", epoch=None, checkpoint=None),
            formal_run=dict(recommendation="undecided", future_question="REQUIRED: one useful question, or why no further run is worthwhile.",
                reason="REQUIRED: evidence-based value proposition and material costs.", requested_endpoint_epoch=None,
                proposed_assessment_epochs=[], evidence=[])),
        engineering=None, cleanup_ledger=[], histories=[], startup=[], transfer=None, cost=None,
        limitations=["VALIDATION is reused for development and selection, not independent confirmation."],
        notes=dict(histories="Each item: {arm, epoch, training_result:{path,sha256}}. Use each recipe's actual terminal age, not the nominated age.",
            startup="Each item: {arm, receipt:{path,sha256}} for an R11 startup wrapper at 50 or 100.",
            transfer="Hash-bound JSON with endpoints in the R10 transfer-summary shape: {arm,epoch,metrics:{families,field},validation_gap}. Its age belongs to the selected recipe's terminal assessment.",
            cost="Hash-bound closed-cost summary using recorded occupation/CPU/tail fields; unknown values stay null.",
            cleanup_ledger="Rows: {seam, change, preserved, evidence:[{path,sha256}], decision}.",
            engineering="Hash-bound car_round11_engineering_readout_v1 from the main-owned reducer.",
            status="Only the coordinator sets status=final after supplying measured outcomes. Rendering never launches training."))


def draft(args):
    campaign = campaign_path(args.campaign)
    output = args.output_dir.resolve()
    if not output.is_relative_to(campaign / "reports"):
        raise ValueError("unfinished report drafts belong to the DATA2 campaign reports directory")
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output / "REPORT_INPUTS_DRAFT.json", template(campaign))
    (output / "REPORT_DRAFT.md").write_text("# Round 11 report draft - results pending\n\nThis is a renderer/input template, not a finished research report. No new learning, field retention, speedup or adoption claim is made here.\n\nThe final report will distinguish the nominated checkpoint's actual age from the selected recipe's terminal training and TRAIN800 assessment ages. It will preserve SOURCE/C8, the TEST lock, fixed member/support laws, complete State/Scale/PH A/R/S, field/dispersion/task tradeoffs and measured inclusive cost.\n\nFill `REPORT_INPUTS_DRAFT.json` with hash-bound completed evidence and the coordinator's decisions, save a new final input file, and render to a new DATA2 report version before selecting a portable publication.\n")
    print(output / "REPORT_INPUTS_DRAFT.json")


def _checkpoint(row):
    value = row.get("checkpoint")
    if isinstance(value, dict):
        return value
    raise ValueError("each displayed endpoint must bind its literal checkpoint")


def validate_final(data, inputs):
    if (data.get("schema") != "car_round11_learning_readout_v1" or data.get("status") != "completed"
            or not data.get("required_metrics_complete")
            or data.get("test_locked") is not True or inputs.get("schema") != "car_round11_report_inputs_v1"
            or inputs.get("status") != "final"):
        raise ValueError("completed R11 learning evidence and explicit final coordinator inputs are required")
    ids = data["validation"]["sample_ids"]
    if ids != [f"trajectory_000000:{index}" for index in range(8000, 8100)]:
        raise ValueError("the exact matched VALIDATION100 panel is required")
    endpoints = {(row["arm"], row["epoch"]): row for row in data["endpoints"]}
    if any((arm, 300) not in endpoints for arm in RECIPES):
        raise ValueError("both declared recipes must have their epoch300 learning assessment")
    decisions = inputs["decisions"]
    for text in (decisions.get("summary"), decisions.get("executor", {}).get("reason"),
                 decisions.get("formal_run", {}).get("future_question"), decisions.get("formal_run", {}).get("reason")):
        if not isinstance(text, str) or not text.strip() or "REQUIRED:" in text:
            raise ValueError("the coordinator must provide substantive English decisions")
    if decisions["executor"]["selected"] not in ("factored", "joint_selected_family_field"):
        raise ValueError("executor disposition must name the retained implementation")
    terminal, preferred = decisions["terminal"], decisions["preferred"]
    if (terminal["arm"] not in RECIPES or terminal["epoch"] not in (300, 500, 1000)
            or (terminal["arm"], terminal["epoch"]) not in endpoints):
        raise ValueError("selected recipe's actual assessed terminal age through1000 required")
    nominated = endpoints.get((preferred["arm"], preferred["epoch"]))
    if nominated is None or not 0 < preferred["epoch"] <= 1000:
        raise ValueError("nominate one literal already-assessed checkpoint through1000")
    checked_ref(preferred["checkpoint"])
    if _checkpoint(nominated)["sha256"] != preferred["checkpoint"]["sha256"]:
        raise ValueError("nominated checkpoint bytes differ from the assessed endpoint")
    proposal = decisions["formal_run"]
    if proposal["recommendation"] not in ("propose_continuation", "recommend_no_further_run"):
        raise ValueError("formal proposal needs an explicit continuation or no-further-run recommendation")
    if proposal["recommendation"] == "propose_continuation" and proposal["requested_endpoint_epoch"] != 2000:
        raise ValueError("the bounded formal proposal may request2000; it never authorizes a launch")
    for item in proposal.get("evidence", []):
        checked_ref(item)
    engineering = bound(inputs["engineering"])
    if engineering.get("schema") != "car_round11_engineering_readout_v1" or engineering.get("status") != "completed":
        raise ValueError("completed engineering readout required; adoption remains a separate decision")
    if not inputs.get("cleanup_ledger"):
        raise ValueError("the changed seams need a compact code-to-mathematics ledger")
    for row in inputs["cleanup_ledger"]:
        if any(not row.get(key) for key in ("seam", "change", "preserved", "evidence", "decision")):
            raise ValueError("each cleanup ledger row must state its actual change, preservation, evidence and decision")
        for item in row["evidence"]:
            checked_ref(item)
    transfer, cost = bound(inputs["transfer"]), bound(inputs["cost"])
    if not any(row["arm"] == terminal["arm"] and row["epoch"] == terminal["epoch"] for row in transfer.get("endpoints", [])):
        raise ValueError("complete TRAIN800 transfer belongs to the selected recipe's actual terminal age")
    if cost.get("active_lease_count", 0):
        raise ValueError("a final report needs a terminal R11 cost snapshot")
    return engineering, transfer, cost, nominated


def history_inputs(inputs):
    histories = {}
    for item in inputs["histories"]:
        result = bound(item["training_result"])
        if (result.get("schema") != "car_round11_training_result_v1" or not result.get("target_reached")
                or result["arm"] != item["arm"] or result["reporting_epoch"] != item["epoch"]):
            raise ValueError("terminal history input differs from its completed training result")
        histories[item["arm"]] = history_engine.training_history(dict(training=result, epoch=item["epoch"]))
        history = histories[item["arm"]]
        saved_rows = {int(row["epoch"]): row for row in history_engine.jsonl(checked_ref(history["history"]))}
        for row in history["raw_epochs"]:
            row["scalars"]["sampled_data_loss_diagnostic"] = saved_rows[row["epoch"]]["data_loss"]
    terminal = inputs["decisions"]["terminal"]
    if set(histories) != set(RECIPES) or len(histories[terminal["arm"]]["raw_epochs"]) != terminal["epoch"]:
        raise ValueError("both complete histories and selected terminal coverage are required")
    if any(len(value["raw_epochs"]) < 300 for value in histories.values()):
        raise ValueError("both initial comparisons must retain every completed epoch through300")
    return histories


def startup_inputs(inputs, fields):
    from scripts.analysis.car_round10_learning_readout import fixed_startup
    rows = []
    seen = set()
    for item in inputs["startup"]:
        wrapper = bound(item["receipt"])
        if wrapper.get("schema") != "car_round11_startup_fields_v1" or wrapper.get("status") != "completed":
            raise ValueError("completed original-law R11 startup wrapper required")
        rows.append((item["arm"], checked_ref(wrapper["legacy_engine_result"])))
        seen.add((item["arm"], wrapper["epoch"]))
    if seen != {(arm, age) for arm in RECIPES for age in (50, 100)}:
        raise ValueError("both recipes' original TRAIN800/J2 startup banks at50/100 are required")
    return fixed_startup(rows, fields)


def fidelity_pages(data, path):
    fields = data["validation"]["field_order"]
    with PdfPages(path) as pdf:
        for start in range(0, len(fields), 2):
            chosen = list(range(start, min(start+2, len(fields))))
            fig, axes = plt.subplots(len(chosen), 1, figsize=(12, 3.1*len(chosen)+1.2), sharex=True, squeeze=False)
            fig.subplots_adjust(top=.76, bottom=.12, left=.12, right=.98, hspace=.34)
            for index, ax in zip(chosen, axes[:, 0], strict=True):
                for arm_index, arm in enumerate(prior._arms(data)):
                    rows = prior._endpoint_series(data, arm)
                    means = np.asarray([row["metrics"]["field"][index]["member_ratio"] for row in rows])
                    ci = np.asarray([row["metrics"]["field"][index]["member_ratio_interval_95"] for row in rows])
                    ax.errorbar([row["epoch"] for row in rows], means,
                        yerr=np.maximum(0, np.stack((means-ci[:, 0], ci[:, 1]-means))),
                        marker="o", capsize=2, color=prior._color(arm_index), label=label(arm))
                for value, style in ((1., "-"), (1.03, ":"), (1.05, "--")):
                    ax.axhline(value, color=".4", linestyle=style, linewidth=.9)
                ax.set_ylabel(fields[index]+"\nmember MSE / SOURCE", fontsize=10)
                ax.tick_params(labelsize=9); ax.grid(alpha=.18)
            axes[-1, 0].set_xlabel("Assessed reporting epoch", fontsize=10)
            handles, labels = axes[0, 0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .96), ncol=2, fontsize=8.5, frameon=False)
            fig.suptitle("Native VALIDATION100/J4 field retention | dotted1.03, dashed1.05", fontsize=12)
            pdf.savefig(fig); plt.close(fig)


def score_pages(data, morphology, state_scale):
    # Keep the existing numerical plotters; split tall pages so labels remain readable.
    groups = [
        (morphology, [("PH self", lambda m: m["components"]["PH Shape components"]["self.total"]),
                      ("PH mutual", lambda m: m["components"]["PH Shape components"]["mutual.total"])], "PH A/R/S: candidate minus SOURCE"),
        (morphology, [("Position self", lambda m: m["position_by_kind"]["self"]),
                      ("Position mutual", lambda m: m["position_by_kind"]["mutual"])], "Unoptimized location A/R/S: candidate minus SOURCE"),
        (state_scale, [("State", lambda m: m["families"]["State"]),
                       ("Complete Scale", lambda m: m["families"]["Complete expanded Scale"])], "State and complete Scale A/R/S: candidate minus SOURCE")]
    with PdfPages(morphology) as shape_pdf, PdfPages(state_scale) as scale_pdf:
        for destination, keys, title in groups:
            fig = prior._ars_page(data, keys, title)
            _readable(fig)
            (shape_pdf if destination == morphology else scale_pdf).savefig(fig)
            plt.close(fig)
        components = [(shape_pdf, "PH Shape components", [("self.finite", "PH self finite"), ("self.essential", "PH self essential"),
            ("mutual.finite", "PH mutual finite"), ("mutual.essential", "PH mutual essential")]),
            (scale_pdf, "State groups", [("marginal", "State marginal"), ("mixed", "State mixed")]),
            (scale_pdf, "Scale blocks", [("signed", "Scale signed"), ("joint", "Scale raw joint"),
                ("log_power_self", "Scale log power"), ("rho", "Scale rho"), ("third_order", "Scale third order")])]
        for pdf, group, rows in components:
            for start in range(0, len(rows), 2):
                chosen = rows[start:start+2]
                factors = prior._scale_factors(data) if group == "Scale blocks" else None
                if factors:
                    chosen = [(key, f"{title}\naggregate factor {factors[key]:.4g}") for key, title in chosen]
                fig = prior._component_page(data, group, chosen, group+": unchanged fixed components", "Attraction / positive separation / fair score; paired condition intervals.")
                _readable(fig)
                pdf.savefig(fig); plt.close(fig)


def _readable(fig):
    fig.set_size_inches(12, 7)
    for ax in fig.axes:
        ax.tick_params(labelsize=9)
        ax.xaxis.label.set_fontsize(10); ax.yaxis.label.set_fontsize(10); ax.title.set_fontsize(11)
    for legend in fig.legends:
        for text in legend.get_texts():
            text.set_text(label(text.get_text())); text.set_fontsize(8.5)


def sampled_component_values(history, prefix, term):
    recorded = next((row["sampled_components"] for row in history["raw_epochs"] if row["sampled_components"]), {})
    names = [name for name in recorded
             if name.startswith(prefix) and name.endswith(f"/{term}/weighted_contribution")
             and (prefix != "shape." or ".ph." in name)]
    return [sum((row["sampled_components"] or {}).get(name, np.nan) for name in names)
            if names else np.nan for row in history["raw_epochs"]]


def training_pages(data, path):
    with PdfPages(path) as pdf:
        for arm, history in data["histories"].items():
            rows = history["raw_epochs"]
            ages = np.asarray([row["epoch"] for row in rows])
            epsilon = RECIPES[arm]
            fig, axes = plt.subplots(2, 2, figsize=(12, 7.4), constrained_layout=True)
            for index, field in enumerate(history["fields"]):
                axes[0, 0].plot(ages, [row["online_source_ratio"][index] for row in rows], label=field, lw=.8)
                axes[0, 1].plot(ages, [row["multipliers"][index] for row in rows], label=field, lw=.8)
            u = np.clip((ages-.5)/100, 0, 1)
            axes[0, 0].plot(ages, 1+epsilon*u*u*(3-2*u), color="black", ls=":", lw=1, label="released allowance (epoch midpoint)")
            axes[0, 0].axhline(1+epsilon, color=".4", ls="--", lw=.8)
            axes[0, 0].set_title("Changing-draw TRAIN member risk / TRAIN SOURCE")
            axes[0, 1].set_title("Saved PI multipliers")
            axes[1, 0].plot(ages, [row["scalars"].get("sampled_data_loss_diagnostic", np.nan) for row in rows], color="#d97706", lw=.8)
            axes[1, 0].set_title("Sampled TRAIN paired-endpoint diagnostic\nNo direct data-loss update")
            axes[1, 1].plot(ages, [row["scalars"].get("optimizer_lr", np.nan) for row in rows], color="#2563a6")
            axes[1, 1].set_title("Saved learning rate"); axes[1, 1].ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
            for ax in axes.flat:
                ax.set_xlabel("Reporting epoch"); ax.grid(alpha=.18); ax.tick_params(labelsize=8)
            for ax in (axes[0, 0], axes[0, 1]):
                ax.legend(fontsize=7, ncol=2)
            fig.suptitle(arm+" | complete raw histories; no scalar ConFIG objective", fontsize=11)
            pdf.savefig(fig); plt.close(fig)
            fig, axes = plt.subplots(3, 3, figsize=(12, 8), constrained_layout=True)
            for row_index, (prefix, title) in enumerate((("state.", "State"), ("scale.", "Complete Scale"), ("shape.", "PH"))):
                for column, term in enumerate(("attraction", "separation", "score")):
                    values = sampled_component_values(history, prefix, term)
                    axes[row_index, column].plot(ages, values, lw=.8)
                    axes[row_index, column].set(title=f"{title}: {term}", xlabel="Reporting epoch")
                    axes[row_index, column].grid(alpha=.18); axes[row_index, column].tick_params(labelsize=8)
            fig.suptitle(arm+" | sampled weighted A/R/S in explicit saved accumulation semantics", fontsize=11)
            pdf.savefig(fig); plt.close(fig)


def startup_pages(data, path):
    panels = data["startup"]["panels"]
    fields = data["validation"]["field_order"]
    with PdfPages(path) as pdf:
        for start in range(0, len(fields), 2):
            chosen = list(range(start, min(start+2, len(fields))))
            fig, axes = plt.subplots(len(chosen), 1, figsize=(12, 2.7*len(chosen)+1.2), squeeze=False, sharex=True, constrained_layout=True)
            for index, ax in zip(chosen, axes[:, 0], strict=True):
                for arm_index, arm in enumerate(RECIPES):
                    rows = sorted([row for row in panels if row["label"] == arm], key=lambda row: row["epoch"])
                    ax.plot([0]+[row["epoch"] for row in rows], [1.]+[row["ratio"][index] for row in rows], marker="o", label=label(arm), color=prior._color(arm_index))
                ax.axhline(1.03, color=".4", ls=":"); ax.axhline(1.05, color=".4", ls="--")
                ax.set_ylabel(fields[index]+"\nmember MSE / SOURCE"); ax.grid(alpha=.18)
            axes[0, 0].legend(fontsize=8, ncol=2)
            axes[-1, 0].set_xlabel("Reporting epoch | fixed TRAIN800/J2 original observation law")
            pdf.savefig(fig); plt.close(fig)


def decomposition_pages(data, path):
    rows = [prior._endpoint_series(data, arm)[-1] for arm in RECIPES]
    fields = data["validation"]["field_order"]
    with PdfPages(path) as pdf:
        for start in range(0, len(fields), 2):
            chosen = list(range(start, min(start+2, len(fields))))
            fig, axes = plt.subplots(len(chosen), 1, figsize=(12, 2.8*len(chosen)+1.7), squeeze=False, constrained_layout=True)
            for index, ax in zip(chosen, axes[:, 0], strict=True):
                values = [rows[0]["metrics"]["risk_decomposition"]]+[row["metrics"]["risk_decomposition"] for row in rows]
                mean, spread = [], []
                for side_index, value in enumerate(values):
                    key = "source_mean" if side_index == 0 else "candidate_mean"
                    denominator = value["member_mse"]["source_mean"][index]
                    mean.append(value["ensemble_mean_mse"][key][index]/denominator)
                    spread.append(.75*value["unbiased_member_variance"][key][index]/denominator)
                names = ["SOURCE"]+[label(row["arm"])+f"\nepoch {row['epoch']}" for row in rows]
                ax.bar(range(len(names)), mean, label="Ensemble-mean error", color="#2563a6")
                ax.bar(range(len(names)), spread, bottom=mean, label="3/4 unbiased member variance", color="#d97706")
                ax.axhline(1.03, color=".4", ls=":"); ax.axhline(1.05, color=".4", ls="--")
                ax.set_xticks(range(len(names)), names, fontsize=8); ax.set_ylabel(fields[index]+"\n/ SOURCE member MSE"); ax.grid(axis="y", alpha=.18)
            axes[0, 0].legend(fontsize=8, ncol=2)
            fig.suptitle("Native VALIDATION member MSE = ensemble-mean error + member spread", fontsize=12)
            pdf.savefig(fig); plt.close(fig)


def engineering_pages(engineering, path):
    timing = engineering["timing"]["methods"]
    methods = ("factored", "joint_selected_family_field")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for index, method in enumerate(methods):
        rows = timing[method]
        values = rows["clocks"]["wall_seconds"]["values"]
        axes[0].scatter([index-.06, index+.06], values, color=prior._color(index), s=50)
        axes[0].plot([index-.15, index+.15], [np.mean(values)]*2, color="black")
        for offset, key, title in ((-.17, "allocated_peak_bytes", "allocated"), (.17, "reserved_peak_bytes", "reserved")):
            axes[1].bar(index+offset, max(rows[key])/1024**3, width=.3, label=title if index == 0 else None, alpha=.8)
    for ax in axes:
        ax.set_xticks(range(2), [label(name) for name in methods], fontsize=9); ax.grid(axis="y", alpha=.18)
    axes[0].set_ylabel("Seconds per complete reporting epoch"); axes[0].set_title("Two independently restored epochs per executor")
    axes[1].set_ylabel("Maximum of observed peak GiB"); axes[1].set_title("Measured peak memory; same runtime device"); axes[1].legend()
    fig.savefig(path); plt.close(fig)


def mechanism_pages(engineering, path):
    mechanism = engineering["mechanism"]
    states = list(mechanism["states"])
    fig, axes = plt.subplots(len(states), 2, figsize=(12, 3.2*len(states)+1), squeeze=False, constrained_layout=True)
    for row_index, state in enumerate(states):
        for column, draw in enumerate(("action", "independent")):
            ax = axes[row_index, column]
            entry = mechanism["states"][state]["draws"][draw]["member_mse"]
            ax.bar(range(len(mechanism["field_order"])), entry["ordinary_minus_disabled"])
            ax.axhline(0, color=".4", lw=.8); ax.set_xticks(range(len(mechanism["field_order"])), mechanism["field_order"])
            ax.set_title(f"{state}: {draw} draws"); ax.set_ylabel("Ordinary minus disabled member MSE"); ax.grid(axis="y", alpha=.18)
    fig.suptitle("Independent fixed-state TRAIN800 actions | negative favors ordinary feedback", fontsize=12)
    fig.savefig(path); plt.close(fig)


def tradeoff_page(data, path):
    fig, ax = plt.subplots(figsize=(12, 6), constrained_layout=True)
    relative = all(abs(row["metrics"]["families"]["PH Shape"]["source_mean"][2]) > 1e-15 for row in data["endpoints"])
    for index, arm in enumerate(prior._arms(data)):
        rows = prior._endpoint_series(data, arm)
        points = []
        for row in rows:
            ph = row["metrics"]["families"]["PH Shape"]
            denominator = ph["source_mean"][2]
            gain = 100*(1-ph["candidate_mean"][2]/denominator) if relative else denominator-ph["candidate_mean"][2]
            points.append((max(field["member_ratio"] for field in row["metrics"]["field"]), gain))
        ax.plot([p[0] for p in points], [p[1] for p in points], marker="o", color=prior._color(index), label=label(arm))
        for row, (x, y) in zip(rows, points, strict=True):
            ax.annotate(str(row["epoch"]), (x, y), xytext=(4, 4), textcoords="offset points", fontsize=8)
    ax.axvline(1.03, color=".4", ls=":"); ax.axvline(1.05, color=".4", ls="--"); ax.axhline(0, color=".4", lw=.8)
    ax.set(xlabel="Worst native field member-MSE ratio / matched SOURCE",
           ylabel="PH fair-score improvement vs SOURCE [%]" if relative else "PH fair-score decrease (SOURCE minus candidate)",
           title="Measured held-out tradeoff; labels are actual assessed epochs")
    ax.grid(alpha=.18); ax.legend(fontsize=8, ncol=2)
    fig.savefig(path); plt.close(fig)


def load_endpoint(path):
    value = load(path)
    if value.get("schema") == "car_round11_validation_assessment_v1":
        from scripts.analysis.car_round11_learning_readout import load_endpoint as current
        return current(path)
    return history_engine.load_endpoint(path)


def example_cases(data, preferred):
    row = next(row for row in data["endpoints"] if row["arm"] == preferred["arm"] and row["epoch"] == preferred["epoch"])
    endpoint = load_endpoint(checked_ref(row["receipt"]))
    source_path = checked_ref(endpoint["assessment"]["source_native"])
    source_bank = load(source_path)
    ids = data["validation"]["sample_ids"]
    selection = data["validation"].get("example_selection") or endpoint["member"]["example_selection"]
    values = family_arrays(endpoint)[0]
    cases = []
    for policy in legacy.EXAMPLE_POLICIES:
        sid = selection[policy]["sample_id"]
        ordinal = ids.index(sid)
        source_row = read_row(source_path, source_bank, ordinal)
        child = read_row(endpoint["banks"]["native"]["path"], endpoint["banks"]["native"]["receipt"], ordinal)
        matched_rows(source_row, child)
        truth, source_members = prior.physical_native(source_row)
        _, child_members = prior.physical_native(child)
        child_label = f"{preferred['arm']} (epoch {preferred['epoch']})"
        order, shape, extent = prior.native_grid(source_row)
        scores = {name: {family: np.asarray(values[side][family][ordinal]) for family in ("PH Shape", "Complete expanded Scale")}
                  for name, side in (("SOURCE", "SOURCE"), (child_label, "candidate"))}
        cases.append(dict(policy=policy, sample_id=sid, age=preferred["epoch"], endpoint_epochs={preferred["arm"]: preferred["epoch"]},
            truth=truth, models=[("SOURCE", source_members.mean(0)), (child_label, child_members.mean(0))],
            member_models=[("SOURCE", source_members), (child_label, child_members)],
            coordinates=source_row["coordinates_raw"].numpy(), mass=source_row["native_masses"].double().numpy(),
            order=order, shape=shape, extent=extent, scores=scores))
    return cases


def engineering_text(engineering, inputs):
    action, timing = engineering["action"], engineering["timing"]
    text = "## Engineering decision and mathematical correspondence\n\n"+inputs["decisions"]["executor"]["reason"]+"\n\n"
    tolerance = action["tolerance"]
    text += "The action comparison uses its predeclared componentwise absolute-plus-relative criterion and separately records near-zero absolute errors. Relative-L2 values below are diagnostics; they are not all bounded by the relative coefficient in the componentwise rule. Instrumented action durations are excluded from the speed result. The exact saved tolerance declaration is "+"`"+json.dumps(tolerance, sort_keys=True)+"`.\n\n"
    text += "| State / replay | Quantity | Componentwise pass | Maximum absolute difference | Maximum leaf relative L2 |\n| --- | --- | --- | ---: | ---: |\n"
    for state, attempts in action["states"].items():
        for attempt, entry in attempts.items():
            for group, value in entry["groups"].items():
                text += f"| {state} / {attempt} | {group} | {value['passed']} | {number(value['max_abs'])} | {number(value['maximum_leaf_relative_l2'])} |\n"
    text += "\n| Executor | Complete epoch seconds (both repeats) | Peak allocated GiB (both) | Peak reserved GiB (both) |\n| --- | --- | --- | --- |\n"
    for name, row in timing["methods"].items():
        text += f"| `{name}` | {' / '.join(number(x) for x in row['clocks']['wall_seconds']['values'])} | {' / '.join(number(x/1024**3) for x in row['allocated_peak_bytes'])} | {' / '.join(number(x/1024**3) for x in row['reserved_peak_bytes'])} |\n"
    text += f"\nThe balanced complete-epoch reduction is {number(100*timing['measured_epoch_reduction_fraction'])}%. "+timing["interpretation"]+"\n\n"
    recovery = engineering["recovery"]
    text += f"Fresh-process recovery status is `{recovery.get('status')}`, qualified `{recovery.get('qualified')}`; saved-config reload, model/Adam/PI/RNG/cursors, ordered recording columns and loss accumulation are judged by the bound recovery receipt. Existing unaffected qualifications remain historical evidence.\n\n"
    text += "| Changed seam | Concrete change | Preserved mathematics / recording | Decision |\n| --- | --- | --- | --- |\n"
    for row in inputs["cleanup_ledger"]:
        text += f"| {row['seam']} | {row['change']} | {row['preserved']} | {row['decision']} |\n"
    text += "\n## Fixed-state feedback mechanism\n\n"+engineering["mechanism"]["interpretation"]+" "+engineering["mechanism"]["source_first_action_rationale"]+"\n\n"
    text += "| Literal state | Draw law | Field | Ordinary delta | Disabled delta | Ordinary minus disabled |\n| --- | --- | --- | ---: | ---: | ---: |\n"
    for state, entry in engineering["mechanism"]["states"].items():
        for draw, values in entry["draws"].items():
            row = values["member_mse"]
            for i, field in enumerate(engineering["mechanism"]["field_order"]):
                text += f"| {state} | {draw} | {field} | {number(row['ordinary_delta'][i])} | {number(row['feedback_disabled_delta'][i])} | {number(row['ordinary_minus_disabled'][i])} |\n"
    text += "\n| Literal state | Feedback policy | Field | Batches predicting descent / independently restored batches |\n| --- | --- | --- | ---: |\n"
    for state, entry in engineering["mechanism"]["states"].items():
        for policy, products in entry["first_order"].items():
            for index, field in enumerate(engineering["mechanism"]["field_order"]):
                text += f"| {state} | {policy} | {field} | {products['batches_with_negative_product'][index]} / {products['batch_count']} |\n"
    return text+"\nThese are model-field-unit squared errors on selected-plus-rotating-complement physical quadrature, not native VALIDATION errors. Negative batch risk-gradient products with the actual Adam displacement predict descent. All finite mean/spread decompositions and numerical products remain in the portable engineering summary. Independently restored batches are not a sequence of training updates.\n\n"


def endpoint_text(data):
    text = "## Held-out field and represented-law results\n\nVALIDATION100 is a reused development and selection panel from one correlated trajectory. J4/T256 observation/member identities, the native physical field mask and fixed selected SSS observer are retained. Paired and ten-block intervals quantify within-panel uncertainty, not independent training seeds.\n\n"
    text += "| Recipe | Epoch | Field | Member-MSE ratio | Declared point limit | Member RMSE in dataset units | Ensemble-mean RMSE | Spread contribution |\n| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |\n"
    for row in sorted(data["endpoints"], key=lambda x: (x["arm"], x["epoch"])):
        limit = 1+RECIPES[row["arm"]] if row["arm"] in RECIPES else 1.10
        decomposition = row["metrics"]["risk_decomposition"]
        for index, value in enumerate(row["metrics"]["field"]):
            mean = decomposition["ensemble_mean_mse"]["candidate_mean"][index]
            variance = decomposition["unbiased_member_variance"]["candidate_mean"][index]
            member = decomposition["member_mse"]["candidate_mean"][index]
            text += f"| `{row['arm']}` | {row['epoch']} | {data['validation']['field_order'][index]} | {number(value['member_ratio'])} | {limit:.2f} | {number(math.sqrt(max(0, member)))} | {number(math.sqrt(max(0, mean)))} | {number(.75*variance)} |\n"
    text += "\nMSE and spread contributions use squared decoded dataset-field units; RMSE uses decoded dataset-field units. Unknown unit names remain unknown. TRAIN SOURCE references and native VALIDATION denominators are distinct; the historical 1.10 rule is not a 3%/5% verdict.\n\n"
    text += "| Recipe | Epoch | All fields at 1.03 | All fields at 1.05 | Declared pooled point limit | Declared all-field pass |\n| --- | ---: | --- | --- | ---: | --- |\n"
    for row in sorted(data["endpoints"], key=lambda x: (x["arm"], x["epoch"])):
        decisions = row["field_statistics"]["point_decisions"]
        text += f"| `{row['arm']}` | {row['epoch']} | {decisions['1.03']['all_fields_pass']} | {decisions['1.05']['all_fields_pass']} | {number(decisions['declared']['point_limit'])} | {decisions['declared']['all_fields_pass']} |\n"
    text += "\nThe pooled point rule is inclusive; paired and original ten-block intervals are sensitivity summaries, not extra acceptance gates. Both interval sets and all predeclared paired recipe/age comparisons are retained in the portable numerical summary.\n\n"
    text += "| Recipe | Epoch | Family | SOURCE A / R / S | Candidate A / R / S | Change A / R / S [fair-score interval] |\n| --- | ---: | --- | --- | --- | --- |\n"
    for row in sorted(data["endpoints"], key=lambda x: (x["arm"], x["epoch"])):
        for name in FAMILIES:
            item = row["metrics"]["families"][name]
            text += f"| `{row['arm']}` | {row['epoch']} | {name} | {' / '.join(number(x) for x in item['source_mean'])} | {' / '.join(number(x) for x in item['candidate_mean'])} | {legacy._triplet_text(item)} |\n"
    return text+"\nAttraction, positive member separation and fair score retain A-minus-R semantics. No training-loss decrease, attraction-only decrease, PH gain or point field pass establishes complete physical-law recovery or posterior calibration. Complete Scale and unoptimized task/location costs remain part of the choice.\n\n"


def tasks_text(data):
    text = "## Unoptimized task evidence\n\nEvent and regional changes use the frozen TRAIN task-normalizer units; negative candidate-minus-SOURCE changes favor the candidate. Both matched-condition and original ten-block intervals are shown. These tasks are evaluated from cached members and remain distinct from the optimized observers.\n\n"
    text += "| Recipe | Epoch | Task | SOURCE raw mean | Candidate raw mean | Normalized change [paired 95%] | Original ten-block 95% |\n| --- | ---: | --- | ---: | ---: | --- | --- |\n"
    for endpoint in sorted(data["endpoints"], key=lambda x: (x["arm"], x["epoch"])):
        task = endpoint["tasks"]
        if task.get("status") != "completed":
            raise ValueError("final task reporting needs the completed endpoint task summary")
        for name, item in task["scores"].items():
            paired = item["candidate_minus_source_normalized"]["paired_conditions"]
            temporal = item["candidate_minus_source_normalized"]["ten_block"]
            bounds = lambda values: "["+", ".join(number(value) for value in values)+"]"
            text += f"| `{endpoint['arm']}` | {endpoint['epoch']} | {name} | {number(item['source_mean_raw'])} | {number(item['candidate_mean_raw'])} | {number(paired['mean'])} {bounds(paired['interval_95'])} | {bounds(temporal['interval_95'])} |\n"
    return text+"\n"


def cost_text(cost, histories):
    text = "## Inclusive training and assessment cost\n\n"
    text += f"Recorded R11 closed occupation is {number(cost.get('occupied_gpu_hours'))} GPU-hours against the inclusive 48-hour ceiling, with {cost.get('closed_lease_count', 'unavailable')} closed leases and {cost.get('active_lease_count', 'unavailable')} active leases. Failed/paused work remains charged. Known CPU process time is {number(cost.get('cpu_process_seconds_known'))} seconds, including {number(cost.get('cpu_gpu_enclosed_seconds_known'))} seconds inside GPU leases and {number(cost.get('cpu_only_seconds_known'))} seconds of standalone work. These CPU clocks are not added to GPU occupation. Missing quantities remain unavailable.\n\n"
    if cost.get("by_phase_seconds"):
        text += "| Closed lease phase | Occupied GPU-hours |\n| --- | ---: |\n"
        for phase, seconds in sorted(cost["by_phase_seconds"].items()):
            text += f"| {phase} | {number(seconds/3600)} |\n"
        text += "\n"
    if cost.get("by_device"):
        text += "| Recorded device UUID | Closed leases | Occupied GPU-hours |\n| --- | ---: | ---: |\n"
        for device, row in sorted(cost["by_device"].items()):
            text += f"| `{device}` | {row['closed_lease_count']} | {number(row.get('occupied_gpu_hours'))} |\n"
        text += "\nSimultaneous device durations add to occupation; this is not elapsed campaign wall time. Earlier GPU0 costs remain included, while the final continuation and assessments obey the later GPU1-only runtime restriction. Device metadata remains in the compact cost summary.\n\n"
    text += "| Recipe | Complete timed epochs | Mean epoch wall seconds | Mean train seconds | Mean callback/reporting seconds |\n| --- | ---: | ---: | ---: | ---: |\n"
    for name, history in histories.items():
        rows = history["complete_epoch_times"]
        text += f"| `{name}` | {len(rows)} | {number(legacy._complete_mean(rows, 'wall_seconds'))} | {number(legacy._complete_mean(rows, 'train_seconds'))} | {number(legacy._complete_mean(rows, 'callback_and_reporting_seconds'))} |\n"
    text += "\n| Recipe | Epochs with update / data-wait records | Mean update seconds/action | Mean data-wait seconds/action |\n| --- | ---: | ---: | ---: |\n"
    for name, history in histories.items():
        rows = history["raw_epochs"]
        update, wait = ([row.get("scalars", {}).get(key) for row in rows]
                        for key in ("update_seconds", "data_wait_seconds"))
        update, wait = ([value for value in values if isinstance(value, (int, float)) and np.isfinite(value)]
                        for values in (update, wait))
        text += f"| `{name}` | {len(update)} / {len(wait)} of {len(rows)} | {number(float(np.mean(update)) if update else None)} | {number(float(np.mean(wait)) if wait else None)} |\n"
    text += f"\nThe final assessment queue tail is {number(cost.get('cpu_queue_tail_seconds'))} seconds and is distinct from the initial epoch-300 sequence tails. Complete-epoch clocks include data wait; update and wait columns are means of recorded epoch-mean action times. Failed/paused leases account for {number(cost.get('failed_or_paused_lease_seconds'))} seconds, and failed CPU work with known scope for {number(cost.get('failed_cpu_seconds_known'))} seconds. Measured CPU work with unknown lease scope is {number(cost.get('cpu_unknown_scope_seconds_known'))} seconds and stays outside the known CPU total. Source pretraining and historical SOURCE cache creation are outside this R11 ledger; absent clocks and untimed report overhead are not reconstructed as zeros.\n\n"
    return text


def formal_proposal(data, inputs, nominated, histories):
    from phycoflow_reconstruction.training.run_store import load_project_checkpoint
    preferred, terminal, proposal = (inputs["decisions"][key] for key in ("preferred", "terminal", "formal_run"))
    path = checked_ref(preferred["checkpoint"])
    checkpoint = load_project_checkpoint(path)
    if checkpoint["global_step"] != preferred["epoch"]*12:
        raise ValueError("proposal checkpoint age differs from its literal saved state")
    endpoint = load_endpoint(checked_ref(nominated["receipt"]))
    cfg_path = checked_ref(endpoint["training"]["saved_config"])
    cfg = yaml.safe_load(cfg_path.read_text())
    group = checkpoint["optimizer"]["param_groups"][0]
    history = histories.get(terminal["arm"], {})
    seconds = legacy._complete_mean(history.get("complete_epoch_times", []), "wall_seconds")
    extra = (proposal["requested_endpoint_epoch"]-preferred["epoch"] if proposal["recommendation"] == "propose_continuation" else None)
    text = "# Round 11 formal-run proposal\n\n"+proposal["reason"]+"\n\n"
    text += f"Recommendation: **{proposal['recommendation'].replace('_', ' ')}**. The preferred assessed checkpoint is `{preferred['arm']}` at actual epoch {preferred['epoch']}, SHA-256 `{preferred['checkpoint']['sha256']}`. Its source checkpoint path is a local DATA2 provenance locator recorded in `evidence/index.json`.\n\n"
    text += f"The selected recipe actually trained through epoch {terminal['epoch']}; its complete TRAIN800 transfer assessment belongs to that terminal age. "
    text += ("The nominated earlier checkpoint has no additional implied TRAIN800 evaluation.\n\n" if preferred["epoch"] != terminal["epoch"] else "The nomination and terminal transfer ages agree.\n\n")
    budget = cfg["optimization"]["multitask"]["fidelity_budget"]
    text += f"The checkpoint retains relative member-MSE allowance {budget['relative_increase']:.0%}, its saved observations/members and physical support, AdamW LR {number(group['lr'])}, betas {group['betas']}, weight decay {number(group['weight_decay'])}, and the saved PI/multiplier, RNG, sampler and recording state. Model/Adam/PI/RNG state presence is verified in this literal checkpoint; this document does not reset or relabel its age.\n\n"
    optimization, coherence = cfg["optimization"], cfg["coherence"]
    sensors = cfg["observations"]["fields"]["T"]
    policy = optimization["multitask"]["external_policy"]["lagrangian"]
    text += f"The saved training law uses {optimization['steps_per_epoch']} accepted B{optimization['batch_size']} actions per reporting epoch, J{coherence['families']['global_distribution']['conditional_draws']} latent members, random T-observation counts {sensors['count_min']} to {sensors['count_max']}, {coherence['compute_budget']['point_count']} fixed selected points plus {budget['rotating_complement']['points']} rotating complement points, and {cfg['rollout']['steps']} {cfg['rollout']['solver']} stages. The {policy['control_release_epochs']}-epoch field-bound release and {optimization['lr_warmup']['epochs']}-epoch LR warmup are already completed at the nominated age; the saved full-TRAIN sampling law, frozen observer/reference hashes and complete recording definitions remain bound in the evidence index.\n\n"
    if any(key not in checkpoint for key in ("model", "optimizer", "external_policy", "rng_state", "scalable_runtime")):
        raise ValueError("proposal checkpoint lacks required exact-state recovery content")
    text += "Useful future question: "+proposal["future_question"]+"\n\n"
    if extra is not None:
        text += f"A continuation from actual epoch {preferred['epoch']} to {proposal['requested_endpoint_epoch']} would add {extra} reporting epochs. At the measured selected-recipe complete-epoch mean {number(seconds)} seconds, training alone forecasts {number(extra*seconds/3600 if seconds else None)} additional GPU-hours before generation, recovery and final CPU tail. Requested assessment ages are `{proposal.get('proposed_assessment_epochs', [])}`; retain the exact declared final bound, completed release and epoch-valued LR unless a separately named scientific question changes them.\n\n"
    text += "Retain SOURCE/C8 operationally and keep TEST locked. Any run beyond 1000 needs a separate user decision; this proposal launches and queues nothing.\n"
    return text


def _normal_paragraphs(text):
    # Main-owned prose can be wrapped in its draft; the saved publication uses
    # one unwrapped source line per paragraph without altering tables or lists.
    blocks = re.split(r"\n\s*\n", text.strip())
    return "\n\n".join(block if block.lstrip().startswith(("#", "|", "![", "```", "- ", "1. ")) else " ".join(block.splitlines()) for block in blocks)+"\n"


def _preview_main(pdf, output, scratch):
    folder = output / "figures/report_pages"
    folder.mkdir()
    pages = legacy.split_master(pdf, scratch)
    text = "# Main report page previews\n\nEvery page of the selected report PDF is shown below. These previews are generated after the PDF and are not recursively included in it.\n"
    records = []
    for index, (page_pdf, png) in enumerate(pages, 1):
        destination = folder / f"report_page_{index:02d}.png"
        destination.write_bytes(png.read_bytes())
        relative = destination.relative_to(output).as_posix()
        text += f"\n![Round 11 main report page {index}]({relative})\n\nPage {index}. Main report page {index}. [PDF master](report.pdf#page={index}).\n"
        records.append(dict(page=index, png=relative, png_sha256=ref(destination)["sha256"]))
    (output / "PAGE_PREVIEWS.md").write_text(text)
    return records


def _validate_outputs(output):
    from PIL import Image
    for path in output.rglob("*.png"):
        with Image.open(path) as im:
            im.verify()
    subprocess.run([sys.executable, str(ROOT / "tools/docs/check_markdown_links.py"), str(output),
        "--root", str(output), "--portable"], check=True)


def render(args):
    campaign = campaign_path(args.campaign)
    data, inputs = load(args.readout), load(args.inputs)
    engineering, transfer, cost, nominated = validate_final(data, inputs)
    if Path(inputs["campaign"]).resolve(strict=True) != campaign:
        raise ValueError("report manifest belongs to another campaign")
    data = deepcopy(data)
    data["histories"] = history_inputs(inputs)
    data["startup"] = startup_inputs(inputs, data["validation"]["field_order"])
    data["transfer"], data["cost"] = transfer, cost
    output = args.output.resolve()
    publication = ROOT / "UpdatePlans/_Reports/Coherence_Adaptive_Repair/Round_11"
    if not (output.is_relative_to(campaign / "reports") or output == publication):
        raise ValueError("render to a DATA2 report version or the selected ordinary R11 publication")
    for scratch in (args.scratch_dir.resolve(), args.pdf_cache_dir.resolve()):
        if not scratch.is_relative_to(campaign / "cache"):
            raise ValueError("render scratch and PDF cache must be campaign-owned DATA2 cache")
    output.mkdir(parents=True, exist_ok=False)
    figures = output / "figures"; figures.mkdir()
    raw = args.scratch_dir.resolve() / output.name; raw.mkdir(parents=True, exist_ok=False)
    groups = ("fidelity", "tradeoff", "morphology", "state_scale", "training", "startup", "mean_spread", "engineering", "mechanism", "physical_examples", "regional_excursion", "example_ph_scale")
    fidelity_pages(data, raw / "fidelity.pdf")
    tradeoff_page(data, raw / "tradeoff.pdf")
    score_pages(data, raw / "morphology.pdf", raw / "state_scale.pdf")
    training_pages(data, raw / "training.pdf")
    startup_pages(data, raw / "startup.pdf")
    decomposition_pages(data, raw / "mean_spread.pdf")
    engineering_pages(engineering, raw / "engineering.pdf")
    mechanism_pages(engineering, raw / "mechanism.pdf")
    cases = example_cases(data, inputs["decisions"]["preferred"])
    example_evidence = legacy.example_pages(cases, data["validation"]["field_order"], data["validation"]["field_units"],
        raw / "physical_examples.pdf", raw / "regional_excursion.pdf", raw / "example_ph_scale.pdf")
    pages = []
    for group in groups:
        for index, (pdf, png) in enumerate(legacy.split_master(raw / f"{group}.pdf", figures), 1):
            pages.append(dict(group=group, page=index, pdf=pdf.relative_to(output).as_posix(), png=png.relative_to(output).as_posix(), caption=CAPTIONS[group]))
    text = "# Round 11: tighter member-MSE protection and fresh-gradient execution\n\n"+inputs["decisions"]["summary"]+"\n\n"
    preferred, terminal = inputs["decisions"]["preferred"], inputs["decisions"]["terminal"]
    text += f"The preferred measured checkpoint is `{preferred['arm']}` at epoch {preferred['epoch']}; the selected recipe's actual training terminal is epoch {terminal['epoch']}. SOURCE/C8 remains the operational reference and TEST stays locked. [Formal-run proposal](FORMAL_RUN_PROPOSAL.md).\n\n"
    text += inputs["decisions"].get("learning_review", "")
    text += engineering_text(engineering, inputs)+endpoint_text(data)+legacy.transfer_text(data)+tasks_text(data)+cost_text(cost, data["histories"])
    if preferred["epoch"] != terminal["epoch"]:
        text += "The complete TRAIN800 result describes the terminal learned state, not the nominated earlier checkpoint. No extra inference is implied for that earlier nomination.\n\n"
    text += "## Material limitations\n\n"+"\n\n".join(inputs.get("limitations", []))+"\n\n"
    text += "## Figure index\n\n| Figure | Evidence / page |\n| --- | --- |\n"
    for index, page in enumerate(pages, 1):
        text += f"| {index} | {page['group'].replace('_', ' ')} / {page['page']} |\n"
    for index, page in enumerate(pages, 1):
        text += f"\n![Round 11 {page['group'].replace('_', ' ')} page {page['page']}]({page['png']})\n\nFigure {index}. {page['caption']} [PDF master]({page['pdf']}).\n"
    evidence = output / "evidence"; evidence.mkdir()
    supporting = []
    for item in inputs.get("supporting_evidence", []):
        source = checked_ref(item["source"])
        destination = evidence / source.name
        destination.write_bytes(source.read_bytes())
        supporting.append(dict(title=item["title"], source=item["source"],
            path=destination.relative_to(output).as_posix(), sha256=ref(destination)["sha256"]))
    text += "\n## Evidence and page inspection\n\nThe [compact numerical summary](evidence/numerical_summary.json) and [evidence index](evidence/index.json) bind exact configurations, checkpoints, prediction banks, complete histories, engineering and task records. Raw paths in JSON are local DATA2 provenance locators, not portable Markdown dependencies. [Every main PDF page](PAGE_PREVIEWS.md) has a relative PNG preview.\n"
    for item in supporting:
        text += f"\n[{item['title']}]({item['path']}).\n"
    (output / "report.md").write_text(_normal_paragraphs(text))
    (output / "FORMAL_RUN_PROPOSAL.md").write_text(_normal_paragraphs(formal_proposal(data, inputs, nominated, data["histories"])))
    compact = legacy.publication_summary(data)
    atomic_json(evidence / "numerical_summary.json", compact)
    atomic_json(evidence / "engineering_summary.json", engineering)
    atomic_json(evidence / "cost_summary.json", cost)
    atomic_json(evidence / "transfer_summary.json", transfer)
    atomic_json(evidence / "example_diagnostics.json", dict(schema="car_round11_example_diagnostics_v1", examples=example_evidence,
        field_order=data["validation"]["field_order"], field_units=data["validation"]["field_units"]))
    index = dict(schema="car_round11_report_evidence_index_v1", readout=ref(args.readout), inputs=ref(args.inputs), renderer=ref(Path(__file__)),
        engineering=inputs["engineering"], cost=inputs["cost"], transfer=inputs["transfer"],
        preferred=preferred, terminal=terminal, test_locked=True, supporting_evidence=supporting,
        figures=[dict(**page, pdf_sha256=ref(output / page["pdf"])["sha256"], png_sha256=ref(output / page["png"])["sha256"]) for page in pages])
    atomic_json(evidence / "index.json", index)
    prior.export_main_pdf(output / "report.md", cache_dir=args.pdf_cache_dir,
        typesetting_transform=legacy._pdf_typesetting_markdown, markdown_format="markdown-implicit_figures")
    preview_dir = raw / "main_pdf_pages"; preview_dir.mkdir()
    main_pages = _preview_main(output / "report.pdf", output, preview_dir)
    index.update(main_pdf=ref(output / "report.pdf"), main_pdf_pages=main_pages,
        visual_acceptance="Coordinator must inspect the actual rendered final pages; automatic file checks are not visual acceptance.")
    atomic_json(evidence / "index.json", index)
    (output / "pdf_render_receipt.json").rename(raw / "pdf_render_receipt.json")
    _validate_outputs(output)
    print(output / "report.md")


def smoke(args):
    campaign = campaign_path(args.campaign)
    output = args.output_dir.resolve()
    if not output.is_relative_to(campaign / "cache"):
        raise ValueError("historical renderer smoke must stay in campaign cache")
    output.mkdir(parents=True, exist_ok=False)
    folder = output / "figures"; folder.mkdir()
    data = load(args.historical_readout)
    if data.get("status") != "completed" or data.get("test_locked") is not True:
        raise ValueError("completed historical evidence required for renderer-only smoke")
    data = deepcopy(data)
    # One historical recipe is enough to exercise rendering without redoing analysis.
    chosen = next(row for row in data["endpoints"] if row["arm"] == "Progressive100_BaseShape" and row["epoch"] == 1000)
    data["endpoints"] = [chosen]
    fidelity_pages(data, output / "historical_fidelity.pdf")
    cases = legacy._example_cases(data, selected_arms=[chosen["arm"]], selected_epoch=chosen["epoch"])
    legacy.example_pages(cases[:1], data["validation"]["field_order"], data["validation"]["field_units"],
        output / "historical_examples.pdf", output / "historical_regions.pdf", output / "historical_scores.pdf")
    text = "# Renderer smoke using completed historical R10 evidence\n\nThis is a CPU-only renderer qualification in R11 cache. It is not an R11 learning result, an adoption decision or a final publication. Prospective 1.03/1.05 lines are reference lines on historical data.\n"
    for name in ("historical_fidelity", "historical_examples", "historical_regions", "historical_scores"):
        for index, (pdf, png) in enumerate(legacy.split_master(output / f"{name}.pdf", folder), 1):
            text += f"\n![Historical renderer smoke {name} page {index}]({png.relative_to(output).as_posix()})\n\nFigure {len(re.findall(r'Figure ', text))+1}. Historical cached evidence; renderer smoke only. [PDF master]({pdf.relative_to(output).as_posix()}).\n"
    (output / "report.md").write_text(text)
    prior.export_main_pdf(output / "report.md", cache_dir=campaign / "cache" / (output.name+"_pdf_cache"),
        typesetting_transform=legacy._pdf_typesetting_markdown, markdown_format="markdown-implicit_figures")
    previews = campaign / "cache" / (output.name+"_main_pdf_pages")
    previews.mkdir(exist_ok=False)
    _preview_main(output / "report.pdf", output, previews)
    _validate_outputs(output)
    atomic_json(output / "smoke_receipt.json", dict(schema="car_round11_report_renderer_smoke_v1", status="completed",
        historical_readout=ref(args.historical_readout), report=ref(output / "report.pdf"), inference_performed=False,
        publication=False, created_unix=time.time()))
    print(output / "report.pdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    draft_parser = sub.add_parser("draft")
    draft_parser.add_argument("--campaign", type=Path, required=True)
    draft_parser.add_argument("--output-dir", type=Path, required=True)
    render_parser = sub.add_parser("render")
    for name in ("campaign", "readout", "inputs", "output", "scratch-dir", "pdf-cache-dir"):
        render_parser.add_argument("--"+name, type=Path, required=True)
    smoke_parser = sub.add_parser("smoke")
    for name in ("campaign", "historical-readout", "output-dir"):
        smoke_parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    {"draft": draft, "render": render, "smoke": smoke}[args.command](args)


if __name__ == "__main__":
    main()
