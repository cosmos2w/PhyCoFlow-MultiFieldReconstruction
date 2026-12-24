"""Measured dataset diversity and numerical release figures, without model claims."""

import json
import math
import shutil
import sys
from pathlib import Path

import h5py
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib.units import inch
from reportlab.platypus import PageBreak, SimpleDocTemplate

from cases.canonical_extension.data import file_sha256
from cases.canonical_extension.training import write_json
from cases.canonical_extension.training_data import CanonicalData

# Reuse the existing paper typography, figure and table layout in a report-only process.
sys.path.insert(0, str(Path(__file__).parents[1] / "kolmogorov"))
from scale_report import Manuscript, savefig


class ExtensionManuscript(Manuscript):
    def finish(self, *, title):
        (self.output / "manuscript.md").write_text("\n".join(self.markdown))

        def footer(canvas, doc):
            canvas.setFont("Paper", 7)
            canvas.drawString(
                0.7 * inch, 0.4 * inch, "PhyCoFlow | KS and Brusselator | Research report"
            )
            canvas.drawRightString(7.55 * inch, 0.4 * inch, str(doc.page))

        SimpleDocTemplate(
            str(self.output / "manuscript.pdf"),
            pagesize=(8.27 * inch, 11.69 * inch),
            rightMargin=0.7 * inch,
            leftMargin=0.7 * inch,
            topMargin=0.65 * inch,
            bottomMargin=0.7 * inch,
            title=title,
            author="PhyCoFlow research workspace",
        ).build(self.story, onFirstPage=footer, onLaterPages=footer)


def training_summary(data):
    ids = data.splits["train"]
    temporal, spectra, examples = [], [], []
    n = data.metadata["n"]
    minimum, maximum = float("inf"), -float("inf")
    with h5py.File(data.path) as h:
        for j, row in enumerate(ids):
            fields = np.asarray(h["fields"][row], dtype=np.float64).reshape(
                data.nt, -1, len(data.spec.field_names)
            )
            minimum, maximum = min(minimum, float(fields.min())), max(maximum, float(fields.max()))
            if data.case == "ks":
                temporal.append(0.5 * np.mean(fields[..., 0] ** 2, axis=1))
                power = np.mean(
                    np.abs(np.fft.rfft(fields[..., 0], axis=-1, norm="forward")) ** 2, axis=0
                )
                power[1:-1] *= 2
                spectra.append(power)
                if j < 6:
                    examples.append(fields[..., 0])
            else:
                temporal.append(np.std(fields, axis=1))
                final = fields[-1].reshape(n, n, 2).transpose(2, 0, 1)
                power = np.abs(np.fft.fft2(final, norm="forward")) ** 2
                wave = np.fft.fftfreq(n) * n
                shell = np.floor(np.hypot(wave[:, None], wave[None, :])).astype(int)
                spectra.append(
                    np.stack([np.bincount(shell.ravel(), weights=p.ravel()) for p in power])
                )
                if j < 3:
                    examples.append(fields[[data.nt // 2, data.nt - 1]].reshape(2, n, n, 2))
            if (j + 1) % 32 == 0:
                print(f"{data.case} training diversity: {j + 1}/{len(ids)} ICs", flush=True)
    return {
        "temporal": np.asarray(temporal),
        "spectra": np.asarray(spectra),
        "examples": np.asarray(examples),
        "minimum": minimum,
        "maximum": maximum,
        "trajectory_ids": [data.readers["train"].trajectory_ids[i] for i in ids],
    }


def build_data_report(configs, output, *, failed_ks_audit=None, failed_ks_sha256=None):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(
            "preserve existing dataset report; choose a separately labeled version"
        )
    if set(configs) != {"ks", "brusselator"}:
        raise ValueError("both canonical dataset configurations required")
    data = {case: CanonicalData(**{**cfg, "device": "cpu"}) for case, cfg in configs.items()}
    output.mkdir(parents=True, exist_ok=True)
    try:
        summary = {case: training_summary(d) for case, d in data.items()}
        engineering = any(d.engineering_only for d in data.values())
        audits = {}
        provenance = output / "provenance"
        provenance.mkdir()
        for case, d in data.items():
            for suffix in (".manifest.json", ".sources.json"):
                shutil.copy2(d.path.with_suffix(suffix), provenance / f"{case}_dataset{suffix}")
            if configs[case].get("audit_path"):
                path = Path(configs[case]["audit_path"])
                audits[case] = json.loads(path.read_text())
                for suffix in (".json", ".protocol.json", ".sources.json"):
                    shutil.copy2(path.with_suffix(suffix), provenance / f"{case}_audit{suffix}")
        if failed_ks_audit is not None:
            path = Path(failed_ks_audit)
            if file_sha256(path) != failed_ks_sha256:
                raise ValueError("failed KS audit checksum mismatch")
            failed = json.loads(path.read_text())
            if failed["passed"] is not False:
                raise ValueError("the failed-attempt artifact must actually record failure")
            audits["ks_failed"] = failed
            shutil.copy2(path, provenance / "ks_failed_audit.json")
            for suffix, key in (
                (".protocol.json", "protocol_sha256"),
                (".sources.json", "source_archive_sha256"),
            ):
                if file_sha256(path.with_suffix(suffix)) != failed[key]:
                    raise ValueError("failed audit provenance checksum mismatch")
                shutil.copy2(path.with_suffix(suffix), provenance / f"ks_failed_audit{suffix}")
        plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
        figs = {}
        if audits:
            fig, axes = plt.subplots(1, 2, figsize=(9, 3.1), constrained_layout=True)
            for ax, case in zip(axes, ("ks", "brusselator")):
                for name, color in (
                    ("time_refinement", "#167D8D"),
                    ("space_refinement", "#CB7A29"),
                ):
                    a = audits[case]
                    cfg = a["config"]
                    values = np.asarray(a["comparisons"][name]["per_frame_trajectory_field"])
                    times = cfg["burn_in"] + np.arange(len(values)) * cfg["save_dt"]
                    ax.semilogy(
                        times,
                        np.maximum(values.max((1, 2)), 1e-15),
                        color=color,
                        label=name.replace("_", " "),
                    )
                if case == "ks" and "ks_failed" in audits:
                    a = audits["ks_failed"]
                    cfg = a["config"]
                    values = np.asarray(
                        a["comparisons"]["time_refinement"]["per_frame_trajectory_field"]
                    )
                    ax.semilogy(
                        cfg["burn_in"] + np.arange(len(values)) * cfg["save_dt"],
                        np.maximum(values.max((1, 2)), 1e-15),
                        color="#B64249",
                        label="failed dt=0.025",
                    )
                ax.axhline(0.05, color="black", ls="--", lw=0.8, label="maximum-cell limit")
                ax.set(
                    title=case.upper() if case == "ks" else "Brusselator",
                    xlabel="Physical time",
                    ylabel="Worst IC/field normalized RMS difference",
                )
                ax.legend(fontsize=6, frameon=False)
            figs["audit"] = savefig(fig, output, "numerical_refinement")
        fields = summary["ks"]["examples"]
        fig, axes = plt.subplots(
            math.ceil(len(fields) / 3), 3, figsize=(9, 5.2), squeeze=False, constrained_layout=True
        )
        limit = float(np.abs(fields).max())
        for ax, field, identifier in zip(axes.flat, fields, summary["ks"]["trajectory_ids"]):
            im = ax.imshow(
                field,
                origin="lower",
                aspect="auto",
                extent=(
                    0,
                    data["ks"].metadata["domain_length"],
                    float(data["ks"].times[0]),
                    float(data["ks"].times[-1]),
                ),
                cmap="RdBu_r",
                vmin=-limit,
                vmax=limit,
            )
            ax.set(title=f"IC {identifier}", xlabel="x", ylabel="t")
        for ax in list(axes.flat)[len(fields) :]:
            ax.set_axis_off()
        fig.colorbar(im, ax=list(axes.flat), shrink=0.85, label="Physical u")
        figs["ks"] = savefig(fig, output, "ks_training_examples")
        fields = summary["brusselator"]["examples"]
        fig, axes = plt.subplots(
            len(fields), 4, figsize=(10, 2.25 * len(fields)), squeeze=False, constrained_layout=True
        )
        for row, example in enumerate(fields):
            for column, (time_index, field_index) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
                ax = axes[row, column]
                values = fields[..., field_index]
                im = ax.imshow(
                    example[time_index, ..., field_index],
                    origin="lower",
                    extent=(0, 20, 0, 20),
                    cmap="viridis",
                    vmin=float(values.min()),
                    vmax=float(values.max()),
                )
                actual_frame = (
                    data["brusselator"].nt // 2 if time_index == 0 else data["brusselator"].nt - 1
                )
                ax.set_title(
                    f"IC {summary['brusselator']['trajectory_ids'][row]}: {'uv'[field_index]}, t={float(data['brusselator'].times[actual_frame]):g}",
                    fontsize=7,
                )
                ax.set(xlabel="x", ylabel="y")
                fig.colorbar(im, ax=ax, shrink=0.8)
        figs["brusselator"] = savefig(fig, output, "brusselator_training_examples")
        fig, axes = plt.subplots(2, 2, figsize=(9, 6), constrained_layout=True)

        def band(ax, x, y, color, label):
            ax.plot(x, y.mean(0), color=color, label=label)
            ax.fill_between(x, *np.quantile(y, [0.1, 0.9], axis=0), color=color, alpha=0.17)

        band(axes[0, 0], data["ks"].times, summary["ks"]["temporal"], "#167D8D", "training ICs")
        axes[0, 0].set(
            xlabel="Physical time",
            ylabel="Mean energy",
            title="(a) KS energy distribution across ICs",
        )
        k = (
            np.arange(summary["ks"]["spectra"].shape[-1])
            * 2
            * np.pi
            / data["ks"].metadata["domain_length"]
        )
        band(
            axes[0, 1],
            k[1:],
            summary["ks"]["spectra"][:, 1:],
            "#167D8D",
            "space-time averaged spectrum",
        )
        axes[0, 1].set(
            xscale="log",
            yscale="log",
            xlabel="Angular spatial wavenumber",
            ylabel="Fourier power",
            title="(b) KS temporal-average spatial spectrum",
        )
        for j, (name, color) in enumerate((("u", "#167D8D"), ("v", "#CB7A29"))):
            band(
                axes[1, 0],
                data["brusselator"].times,
                summary["brusselator"]["temporal"][..., j],
                color,
                name,
            )
            s = summary["brusselator"]["spectra"][:, j]
            k = np.arange(s.shape[-1]) * 2 * np.pi / 20
            band(axes[1, 1], k[1:], s[:, 1:], color, name)
        axes[1, 0].set(
            xlabel="Physical time",
            ylabel="Spatial standard deviation",
            title="(c) Brusselator pattern contrast",
        )
        axes[1, 1].set(
            xscale="log",
            yscale="log",
            xlabel="Shell angular wavenumber",
            ylabel="Shell-summed power",
            title="(d) Brusselator final-state spectrum",
        )
        axes[1, 0].legend(frameon=False)
        axes[1, 1].legend(frameon=False)
        figs["statistics"] = savefig(fig, output, "training_diversity_statistics")
        paper = ExtensionManuscript(output)
        title = "KS and Brusselator: audited canonical data for sparse reconstruction"
        paper.paragraph(title, "TitlePaper")
        paper.paragraph(
            "Dataset and numerical-methods report | "
            + (
                "ENGINEERING FIXTURES ONLY"
                if engineering
                else "256-point/grid development datasets"
            )
        )
        paper.heading("Scope and numerical release")
        paper.paragraph(
            "This report characterizes actual generated training trajectories and matched numerical refinements. It is not reconstruction evidence and does not establish that coherence post-training improves accuracy. The study tests reconstruction, not forecasting. Independent random initial-condition perturbations define split units; adjacent frames and grid points are not independent samples."
        )
        paper.table(
            ["Quantity", "KS", "Brusselator"],
            [
                [
                    "Logical field layout",
                    str(data["ks"].logical_shape) + ", one u field",
                    str(data["brusselator"].logical_shape) + ", u and v",
                ],
                [
                    "IC split: train / validation / test",
                    " / ".join(
                        str(len(data["ks"].splits[s])) for s in ("train", "validation", "test")
                    ),
                    " / ".join(
                        str(len(data["brusselator"].splits[s]))
                        for s in ("train", "validation", "test")
                    ),
                ],
                [
                    "Stored frames / solver dt",
                    f"{data['ks'].nt} / {data['ks'].metadata['dt']:g}",
                    f"{data['brusselator'].nt} / {data['brusselator'].metadata['dt']:g}",
                ],
                [
                    "Domain / boundaries",
                    "L=60; periodic space, finite time",
                    "L=20 square; periodic space",
                ],
                [
                    "Fixed physical parameters",
                    "u_t + u u_x + u_xx + u_xxxx = 0",
                    "A=1, B=3, D_u=1, D_v=0.1",
                ],
            ],
        )
        if audits:
            paper.figure(
                figs["audit"],
                "Figure 1. Full-window matched-IC refinement. Curves show maximum error over the 12 audit ICs and fields at each saved time. Release additionally requires the mean of every comparison to be at most 1%. The maximum-cell threshold is 5%; no threshold was relaxed after the failed KS attempt.",
            )
            rows = []
            for key, a in audits.items():
                rows.append(
                    [
                        key,
                        f"{a['comparisons']['time_refinement']['mean']:.3g}",
                        f"{a['comparisons']['time_refinement']['max']:.3g}",
                        "PASS" if a["passed"] else "FAIL",
                    ]
                )
            paper.table(["Attempt", "Time mean", "Time max", "Recorded gate"], rows)
        paper.story.append(PageBreak())
        paper.heading("KS: diversity of complete trajectories")
        paper.figure(
            figs["ks"],
            "Figure 2. First training ICs in identifier order, with a common physical-u color scale. The vertical axis is physical time, not a second spatial dimension. No example was selected for reconstruction performance.",
        )
        paper.paragraph(
            "This small engineering fixture checks the report software, not production-resolution numerical accuracy."
            if engineering
            else "KS uses dealiased Fourier ETDRK4 with a resolution-independent continuous Fourier perturbation of the existing notebook's initial field. The primary data use 256 spatial points; the numerical audit compares 512 points at the same continuous IC. The successful refinement uses dt=0.00625; the earlier dt=0.025 full-window pathwise audit failed and its dataset was withheld. These are new, explicitly versioned data, not a reproduction of absent historical payload checksums."
        )
        paper.story.append(PageBreak())
        paper.heading("Brusselator: coupled-field pattern diversity")
        paper.figure(
            figs["brusselator"],
            "Figure 3. First three training ICs, showing both concentrations at the middle and final saved times. Color limits are shared within each field across all displayed ICs/times. The reconstruction task observes sparse u only; v remains unobserved.",
        )
        paper.paragraph(
            "This small engineering fixture checks figure generation and cannot establish production numerical convergence."
            if engineering
            else "The solver uses periodic spectral diffusion and RK4 reaction in a Strang split, in float64 before float32 storage. All ICs share A=1, B=3, D_u=1, D_v=0.1 and the same perturbation-amplitude family. Differences are independent perturbation realizations, not parameter diversity. Concentration positivity and full-window spatial/time refinement passed on the released production dataset. The finite transient window is not presented as a stationary ensemble."
        )
        paper.story.append(PageBreak())
        paper.heading("Ensemble characterization and limits")
        paper.figure(
            figs["statistics"],
            "Figure 4. Solid curves are means over all training ICs; bands are empirical 10th--90th percentiles, not confidence intervals. KS spectra are averaged over each trajectory's recorded times. Brusselator spectra use the final saved state; its contrast curves show the full transient window. Only training data enter these summaries.",
        )
        paper.paragraph(
            "Diversity is established here within one fixed-parameter IC family per system. It does not prove parameter, forcing, boundary-condition or sensor-distribution transfer. All normalizers use training statistics only. Subsequent reconstruction reports must distinguish physical accuracy from matching the descriptors explicitly optimized during post-training, retain Data and PDE controls, and average diffusion draws and frames within trajectories before uncertainty estimates."
        )
        paper.heading("Reproducibility and primary numerical reference")
        paper.paragraph(
            "The provenance directory contains dataset manifests, executed generation source archives and numerical-audit artifacts. Raw ensemble summaries accompany the figures in data_summary.json. The HDF5 content checksums below, rather than a family-name string alone, identify the exact datasets."
        )
        for case, d in data.items():
            paper.paragraph(f"{case}: SHA256 {d.dataset_sha256}")
        paper.paragraph(
            "KS ETDRK4 reference: [Kassam and Trefethen, Fourth-order time-stepping for stiff PDEs (2005)](https://people.maths.ox.ac.uk/trefethen/fourth-order.pdf). The implementation also reuses the existing workspace KS/Brusselator notebooks and canonical HDF5 reader contracts."
        )
        paper.finish(title=title)
        receipt = {
            "engineering_only": engineering,
            "training_trajectories": {case: len(d.splits["train"]) for case, d in data.items()},
            "dataset_sha256": {case: d.dataset_sha256 for case, d in data.items()},
            "pdf_sha256": file_sha256(output / "manuscript.pdf"),
            "reconstruction_claim": False,
        }
        raw = {
            case: {
                k: (v.tolist() if isinstance(v, np.ndarray) else v)
                for k, v in values.items()
                if k != "examples"
            }
            for case, values in summary.items()
        }
        write_json(output / "data_summary.json", raw)
        write_json(output / "receipt.json", receipt)
        return receipt
    finally:
        for d in data.values():
            d.close()
