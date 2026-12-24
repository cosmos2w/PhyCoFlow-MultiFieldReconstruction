"""Training-only visual and quantitative diversity report; no model fitting."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import torch
from canonical_benchmark import file_sha256, write_json
from physical_metrics import derivative
from reportlab.lib.units import inch
from reportlab.platypus import PageBreak, SimpleDocTemplate
from scale_audit import fields
from scale_metrics import periodic_resample
from scale_report import Manuscript, savefig


def spatial_cosine(a):
    """Pairwise spatial cosine; zero-norm fields have no defined similarity."""
    a = np.asarray(a, dtype=np.float64).reshape(len(a), -1)
    norms = np.linalg.norm(a, axis=1)
    if np.any(norms < 1e-12):
        raise ValueError("spatial similarity needs nonzero fields")
    a = a / norms[:, None]
    return np.clip(a @ a.T, -1, 1)


@torch.no_grad()
def x_aligned_similarity(values, device):
    """Maximize spatial cosine over all integer periodic x shifts, not y shifts."""
    a = torch.as_tensor(values, dtype=torch.float64, device=device)
    norms = a.flatten(1).norm(dim=1)
    if bool((norms < 1e-12).any()):
        raise ValueError("translation comparison needs nonzero fields")
    f = torch.fft.rfft(a, dim=-1)
    cross = torch.einsum("iyk,jyk->ijk", f, f.conj())
    dots = torch.fft.irfft(cross, n=a.shape[-1], dim=-1)
    return (dots.max(-1).values / (norms[:, None] * norms[None, :])).clamp(-1, 1).cpu().numpy()


@torch.no_grad()
def extract(dataset, audit_path, output, device):
    audit = json.loads(audit_path.read_text())
    with h5py.File(dataset) as h:
        train = h["splits/train"][:].astype(int)
        times = h["time"][:]
        if not bool(h.attrs["complete"]):
            raise ValueError("a complete DNS corpus is required")
        if set(train) & (set(h["splits/validation"][:]) | set(h["splits/test"][:])):
            raise ValueError("training and held-out IDs overlap")
        rows = audit["training_statistics"]
        if {r["trajectory"] for r in rows} != set(train):
            raise ValueError("cached physical audit must contain exactly the training split")
        expected = {(int(i), float(t)) for i in train for t in times}
        if {(r["trajectory"], r["time"]) for r in rows} != expected or len(rows) != len(expected):
            raise ValueError("audit must have one row per training trajectory/time")
        old = audit["files"][str(dataset)]
        stat = dataset.stat()
        if (old["size"], old["mtime_ns"]) != (stat.st_size, stat.st_mtime_ns):
            raise ValueError("audit and DNS dataset identities differ")
        frames = np.linspace(0, len(times) - 1, 5).astype(int)
        lags = np.array([0, 1, 2, 4, 8, 16, 30, 60])
        lags = lags[lags < len(times)]
        middle, evolution, features, lag_scores, first_similarity = [], [], [], [], None
        for count, trajectory in enumerate(train):
            a = fields(h, int(trajectory), slice(None), device)
            w = derivative(a[:, 1], -1) - derivative(a[:, 0], -2)
            middle.append(torch.cat((a[frames[2]], w[frames[2]][None])).float().cpu().numpy())
            evolution.append(w[frames].float().cpu().numpy())
            features.append(periodic_resample(w[frames, None], 32).flatten(1).cpu().numpy())
            flat = w.flatten(1)
            normalized = flat / flat.norm(dim=1, keepdim=True)
            scores = normalized @ normalized.T
            lag_scores.append([float(scores.diagonal(offset=int(lag)).mean()) for lag in lags])
            if count == 0:
                first_similarity = scores.cpu().numpy()
            if count % 16 == 0:
                print(f"training data characterized: {count + 1}/{len(train)}", flush=True)
        middle, evolution = np.stack(middle), np.stack(evolution)
        features = np.stack(features).reshape(len(train) * len(frames), -1)
        centered = features - features.mean(0)
        gram = centered @ centered.T / (len(features) - 1)
        eigenvalues, eigenvectors = np.linalg.eigh(gram)
        eigenvalues = np.maximum(eigenvalues[::-1], 0)
        eigenvectors = eigenvectors[:, ::-1]
        explained = eigenvalues / eigenvalues.sum()
        scores = eigenvectors[:, :2] * np.sqrt(eigenvalues[:2] * (len(features) - 1))
        raw = spatial_cosine(middle[:, 3])
        fluctuations = spatial_cosine(middle[:, 3] - middle[:, 3].mean(0))
        # Analytic numerical sanity checks, independent of the measured result.
        np.testing.assert_allclose(spatial_cosine([[1, 0], [-1, 0]]), [[1, -1], [-1, 1]])
        np.testing.assert_allclose(np.diag(raw), 1, atol=1e-12)
        np.testing.assert_allclose(np.array(lag_scores)[:, 0], 1, atol=1e-12)
        assert np.isclose(explained.sum(), 1)
        arrays = {
            "train": train,
            "times": times,
            "frames": frames,
            "lags": lags,
            "middle": middle,
            "evolution": evolution,
            "lag_scores": lag_scores,
            "first_similarity": first_similarity,
            "pca_scores": scores,
            "explained": explained,
            "raw_similarity": raw,
            "fluctuation_similarity": fluctuations,
            "seeds": h["seed"][train],
            "conditions": h["conditions"][train],
        }
        np.savez_compressed(output / "training_diversity_data.npz", **arrays)
        pair = np.triu_indices(len(train), 1)
        nearest = raw.copy()
        np.fill_diagonal(nearest, -np.inf)
        summary = {
            "scope": "training split only; no fitting, forecasting or held-out field access",
            "dataset": str(dataset),
            "dataset_stat": {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns},
            "dataset_identity": json.loads(h.attrs["identity"]),
            "audit_sha256": file_sha256(audit_path),
            "training_trajectories": len(train),
            "stored_frames_per_trajectory": len(times),
            "independent_IC_seeds": len(np.unique(h["seed"][train])),
            "distinct_middle_field_hashes": len(
                {hashlib.sha256(x.tobytes()).hexdigest() for x in middle}
            ),
            "raw_pair_similarity_quantiles": np.quantile(raw[pair], [0.1, 0.5, 0.9]).tolist(),
            "fluctuation_pair_similarity_quantiles": np.quantile(
                fluctuations[pair], [0.1, 0.5, 0.9]
            ).tolist(),
            "nearest_neighbor_similarity_quantiles": np.quantile(
                nearest.max(1), [0.1, 0.5, 0.9]
            ).tolist(),
            "pca_two_components_fraction": float(explained[:2].sum()),
            "pca_90_percent_components": int(np.searchsorted(explained.cumsum(), 0.9) + 1),
            "lag_similarity_medians": np.median(lag_scores, axis=0).tolist(),
            "sampled_frames": frames.tolist(),
            "checks": "exact training-only audit coverage, dataset/audit identity, signed-cosine analytic case, unit self-similarity and PCA variance normalization passed",
        }
        write_json(output / "summary.json", summary)
    return arrays, summary, audit


def field_grid(values, titles, output, name, *, cols, limit, size, row_labels=None):
    fig, axes = plt.subplots(
        len(values) // cols, cols, figsize=size, squeeze=False, constrained_layout=True
    )
    for i, (ax, value, title) in enumerate(zip(axes.flat, values, titles)):
        mesh = ax.imshow(
            value,
            origin="lower",
            cmap="RdBu_r",
            vmin=-limit,
            vmax=limit,
            extent=(0, 2 * np.pi, 0, 2 * np.pi),
        )
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title, fontsize=8)
        if row_labels is not None and i % cols == 0:
            ax.set_ylabel(row_labels[i // cols], fontsize=8)
    fig.colorbar(
        mesh, ax=axes.ravel().tolist(), shrink=0.65, label="Vorticity ω (dimensionless)", pad=0.015
    )
    return savefig(fig, output, name)


def render(arrays, summary, audit, output):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    a = arrays
    train, times, frames = a["train"], a["times"], a["frames"]
    n = len(train)
    omega_limit = float(np.quantile(np.abs(a["evolution"]), 0.995))
    doc = Manuscript(output)

    def page(title):
        doc.story.append(PageBreak())
        doc.heading(title)

    def para(text):
        doc.paragraph(text)

    doc.paragraph("How diverse is our training dataset?", "TitlePaper")
    para(
        "A training-only visual audit of 256×256 Kolmogorov flow. This companion report shows actual DNS states—not model predictions or generated illustrations."
    )
    doc.table(
        ["Dataset attribute", "Training subset used here"],
        [
            [
                "Independent initial-condition seeds",
                f"{n}: {int(a['seeds'][0])}–{int(a['seeds'][-1])}",
            ],
            [
                "Stored states",
                f"{n} trajectories × {len(times)} frames = {n * len(times):,} correlated snapshots",
            ],
            [
                "Physical domain and fields",
                "[0,2π)², periodic; velocity u,v and pressure p; derived vorticity ω",
            ],
            ["Fixed regime", "Re=40; forcing (sin(4y),0); 40 time units of burn-in"],
            [
                "Saved observation window",
                f"t={times[0]:g}–{times[-1]:g}, spacing {times[1] - times[0]:g}",
            ],
        ],
    )
    chosen = np.linspace(0, n - 1, 12).astype(int)
    p = field_grid(
        a["middle"][chosen, 3],
        [f"ID {train[i]}" for i in chosen],
        output,
        "overview",
        cols=4,
        limit=omega_limit,
        size=(8, 5.1),
    )
    doc.figure(
        p,
        f"Twelve equally spaced trajectory IDs at the common time t={times[frames[2]]:g}. This deterministic sample is not selected by appearance. All vorticity galleries use one shared ±{omega_limit:.2f} scale, the pooled 99.5th percentile of |ω| over all training trajectories at five times; extreme values saturate.",
    )
    para(
        "The relevant diversity is variation in vortex placement, flow organization, amplitude statistics and temporal evolution within one dynamical regime. More pixels or more correlated frames do not themselves establish more independent physical realizations."
    )

    page("1. Diversity across velocity, pressure and vorticity")
    chosen6 = np.linspace(0, n - 1, 6).astype(int)
    fig, axes = plt.subplots(6, 4, figsize=(8, 8.4), constrained_layout=True)
    for col, field in enumerate(("u", "v", "p", "ω")):
        limit = omega_limit if col == 3 else float(np.abs(a["middle"][:, col]).max())
        for row, i in enumerate(chosen6):
            mesh = axes[row, col].imshow(
                a["middle"][i, col], origin="lower", cmap="RdBu_r", vmin=-limit, vmax=limit
            )
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
            if col == 0:
                axes[row, col].set_ylabel(f"ID {train[i]}", fontsize=8)
            if row == 0:
                axes[row, col].set_title(field)
        fig.colorbar(
            mesh, ax=axes[:, col].tolist(), orientation="horizontal", shrink=0.9, pad=0.015
        )
    doc.figure(
        savefig(fig, output, "multifield"),
        "Six equally spaced IDs at t=55. Color scales are shared down each column; u,v,p limits include every middle-time training value. Pressure is the DNS pressure field, not an observed sensor channel. Similar broad bands coexist with different localized structures.",
    )
    para(
        "ω=∂xv−∂yu measures local rotation and makes spatial differences easier to see. Identical plotting limits prevent amplitude normalization from making weak and strong states appear artificially similar."
    )

    page("2. Physical-statistic coverage and finite-time drift")
    rows = sorted(audit["training_statistics"], key=lambda r: (r["trajectory"], r["time"]))
    keys = ("kinetic_energy", "enstrophy", "palinstrophy", "energy_injection")
    grids = {
        key: np.array([[r[key] for r in rows if r["trajectory"] == i] for i in train])
        for key in keys
    }
    fig, axes = plt.subplots(2, 2, figsize=(8, 5.5), constrained_layout=True)
    for ax, key in zip(axes.flat, keys):
        values = grids[key]
        q = np.quantile(values, [0.1, 0.5, 0.9], axis=0)
        for i in chosen6:
            ax.plot(times, values[i], color="#117A8B", alpha=0.25, lw=0.65)
        ax.fill_between(
            times, q[0], q[2], color="#117A8B", alpha=0.15, label="10–90% across trajectories"
        )
        ax.plot(times, q[1], color="#117A8B", label="Median")
        ax.set(
            xlabel="DNS time",
            ylabel=key.replace("_", " "),
            title=key.replace("_", " ").capitalize(),
        )
    axes[0, 0].legend(fontsize=6.5, frameon=False)
    doc.figure(
        savefig(fig, output, "physical_coverage"),
        "All 128 training trajectories contribute at every saved time. Thin lines show the same six fixed IDs as the field panels. The shaded ranges describe ensemble spread, not confidence intervals or independent-frame uncertainty.",
    )
    doc.table(
        ["Statistic", "Snapshot 10% / 50% / 90%", "Trajectory-time-mean 10% / 50% / 90%"],
        [
            [
                k.replace("_", " "),
                " / ".join(f"{v:.3g}" for v in np.quantile(grids[k], [0.1, 0.5, 0.9])),
                " / ".join(f"{v:.3g}" for v in np.quantile(grids[k].mean(1), [0.1, 0.5, 0.9])),
            ]
            for k in keys
        ],
    )
    para(
        "Kinetic energy is ½⟨u²+v²⟩; enstrophy is ½⟨ω²⟩; palinstrophy is ½⟨|∇ω|²⟩; injection is ⟨u sin(4y)⟩. Brackets denote a spatial mean. These are existing repository diagnostics, not coherence losses."
    )
    para(
        f"Mean kinetic energy changes from {grids['kinetic_energy'][:, 0].mean():.3f} to {grids['kinetic_energy'][:, -1].mean():.3f}. The saved ensemble is therefore presented as finite-time data, not asserted to be fully stationary."
    )

    page("3. Quantifying spatial differences")
    fig, axes = plt.subplots(2, 2, figsize=(8, 6), constrained_layout=True)
    pc = np.asarray(a["pca_scores"]).reshape(n, 5, 2)
    colors = np.tile(times[frames], n)
    mesh = axes[0, 0].scatter(pc[..., 0], pc[..., 1], c=colors, cmap="viridis", s=9, alpha=0.65)
    for i in chosen6:
        axes[0, 0].plot(pc[i, :, 0], pc[i, :, 1], lw=0.7, alpha=0.5, color="0.3")
    axes[0, 0].set(
        xlabel="PC1 score", ylabel="PC2 score", title="640 training states in a linear projection"
    )
    fig.colorbar(mesh, ax=axes[0, 0], label="DNS time", shrink=0.8)
    axes[0, 1].plot(
        np.arange(1, min(81, len(a["explained"]))), np.cumsum(a["explained"])[:80], color="#117A8B"
    )
    axes[0, 1].axhline(0.9, color="0.5", ls="--")
    axes[0, 1].set(
        xlabel="Number of principal components",
        ylabel="Cumulative variance fraction",
        title="PCA representation capacity",
        ylim=(0, 1.02),
    )
    pair = np.triu_indices(n, 1)
    for key, label, color in (
        ("raw_similarity", "Raw vorticity", "#CA6702"),
        ("fluctuation_similarity", "Ensemble-mean-subtracted", "#117A8B"),
        ("x_aligned_similarity", "Raw, best periodic x shift", "#775599"),
    ):
        axes[1, 0].hist(
            a[key][pair],
            bins=np.linspace(-1, 1, 41),
            density=True,
            histtype="step",
            lw=1.5,
            label=label,
            color=color,
        )
    axes[1, 0].set(
        xlabel="Spatial cosine similarity",
        ylabel="Pair density",
        title=f"{n * (n - 1) // 2:,} different-trajectory pairs at t=55",
    )
    axes[1, 0].legend(fontsize=6.5, frameon=False)
    mesh = axes[1, 1].imshow(
        a["fluctuation_similarity"], origin="lower", vmin=-1, vmax=1, cmap="RdBu_r"
    )
    axes[1, 1].set(
        xlabel="Trajectory index",
        ylabel="Trajectory index",
        title="Fluctuation similarity: all trajectories",
    )
    fig.colorbar(mesh, ax=axes[1, 1], shrink=0.8)
    doc.figure(
        savefig(fig, output, "spatial_diversity"),
        "PCA uses 32×32 Fourier-low-pass vorticity at five evenly spaced times per trajectory, centered across the 640 states without feature whitening. Similarities use full 256×256 middle-time vorticity. Pair observations share trajectories and are not independent statistical replicates.",
    )
    para(
        f"The first two principal components explain {100 * summary['pca_two_components_fraction']:.1f}% of this filtered-field variance; {summary['pca_90_percent_components']} components explain 90%. This is descriptive compression—not an estimate of attractor dimension or evidence for discrete flow classes."
    )
    rawq, flq = (
        summary["raw_pair_similarity_quantiles"],
        summary["fluctuation_pair_similarity_quantiles"],
    )
    para(
        f"Raw pairwise similarity has 10/50/90% quantiles {rawq[0]:.3f}/{rawq[1]:.3f}/{rawq[2]:.3f}; after subtracting the common ensemble mean they are {flq[0]:.3f}/{flq[1]:.3f}/{flq[2]:.3f}. All {summary['distinct_middle_field_hashes']} middle-time field arrays are bitwise distinct; bitwise uniqueness alone is not evidence against near-duplicates."
    )
    aligned = summary["x_aligned_pair_similarity_quantiles"]
    para(
        f"Allowing the best of all 256 integer-grid periodic x shifts raises pairwise similarity quantiles to {aligned[0]:.3f}/{aligned[1]:.3f}/{aligned[2]:.3f}. "
        "This is a separate comparison on raw fields, not on ensemble-mean-subtracted fluctuations. The x shift preserves the forcing sin(4y). No y shifts, deformations or continuous subpixel registration are optimized. The ring-like PCA projection is not evidence for different physical regimes; spatial phase can contribute to its geometry."
    )

    page("4. Temporal variation is not independent-data multiplication")
    four = np.linspace(0, n - 1, 4).astype(int)
    p = field_grid(
        a["evolution"][four].reshape(-1, *a["evolution"].shape[-2:]),
        [f"t={t:g}" for _ in four for t in times[frames]],
        output,
        "temporal_fields",
        cols=5,
        limit=omega_limit,
        size=(8, 5),
        row_labels=[f"ID {train[i]}" for i in four],
    )
    doc.figure(
        p,
        "Four fixed training trajectories at five saved times. These are recorded DNS states, not forecasts or model rollouts. The same vorticity color scale is used throughout the report.",
    )
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.65), constrained_layout=True)
    q = np.quantile(a["lag_scores"], [0.1, 0.5, 0.9], axis=0)
    lag_t = a["lags"] * (times[1] - times[0])
    axes[0].fill_between(lag_t, q[0], q[2], color="#117A8B", alpha=0.2)
    axes[0].plot(lag_t, q[1], "o-", color="#117A8B", ms=3)
    axes[0].set(
        xlabel="Saved-time separation",
        ylabel="Mean spatial cosine",
        title="Within-trajectory vorticity similarity",
        ylim=(-0.1, 1.05),
    )
    mesh = axes[1].imshow(
        a["first_similarity"],
        origin="lower",
        extent=(times[0], times[-1], times[0], times[-1]),
        vmin=-1,
        vmax=1,
        cmap="RdBu_r",
    )
    axes[1].set(xlabel="DNS time", ylabel="DNS time", title=f"Time-pair similarity: ID {train[0]}")
    fig.colorbar(mesh, ax=axes[1], shrink=0.85)
    doc.figure(
        savefig(fig, output, "temporal_similarity"),
        "For each trajectory and lag, spatial cosine is averaged over all available starting times. Curves show the median and 10–90% trajectory range. Long lags have fewer time pairs; this is not a stationary-process autocorrelation estimate.",
    )
    para(
        f"Adjacent saved frames have median within-trajectory similarity {summary['lag_similarity_medians'][1]:.4f}. There are {n:,} independent initial-condition draws—not {n * len(times):,} independent turbulent realizations. No effective sample-size estimate is claimed."
    )

    page("5. Spectral and amplitude diversity")
    fig, axes = plt.subplots(2, 3, figsize=(8, 5.7), constrained_layout=True)
    spectra = np.array(audit["training_spectra"])
    q = np.quantile(spectra, [0.1, 0.5, 0.9], axis=0)
    k = np.arange(spectra.shape[1])
    axes[0, 0].fill_between(k[1:], q[0, 1:], q[2, 1:], color="#117A8B", alpha=0.2)
    axes[0, 0].loglog(k[1:], q[1, 1:], color="#117A8B")
    axes[0, 0].set(
        xlabel="Shell wavenumber k",
        ylabel="Shell-summed kinetic energy",
        title="Trajectory-time-mean spectra",
        ylim=(1e-12, 1),
    )
    for ax, col, label in zip(
        [axes[0, 1], axes[0, 2], axes[1, 0], axes[1, 1]], range(4), ("u", "v", "p", "ω")
    ):
        vals = a["middle"][:, col]
        edges = np.linspace(float(vals.min()), float(vals.max()), 101)
        density = np.array([np.histogram(v, bins=edges, density=True)[0] for v in vals])
        q = np.quantile(density, [0.1, 0.5, 0.9], axis=0)
        x = (edges[1:] + edges[:-1]) / 2
        ax.fill_between(x, q[0], q[2], color="#117A8B", alpha=0.2)
        ax.plot(x, density.mean(0), color="#117A8B")
        ax.set(
            xlabel=f"{label} (dimensionless)",
            ylabel="Spatial value density",
            title=f"{label} distributions at t=55",
        )
    eu = (a["middle"][:, 0] ** 2).mean((1, 2))
    ev = (a["middle"][:, 1] ** 2).mean((1, 2))
    axes[1, 2].hist(eu / (eu + ev), bins=16, color="#117A8B", alpha=0.75)
    axes[1, 2].set(
        xlabel="⟨u²⟩ / ⟨u²+v²⟩",
        ylabel="Training trajectories",
        title="Streamwise kinetic-energy fraction",
    )
    doc.figure(
        savefig(fig, output, "spectral_amplitude_diversity"),
        "Spectrum: median and 10–90% range of 128 per-trajectory time averages, from the existing full-window audit. PDFs: ensemble-mean density with 10–90% per-trajectory density ranges at the common middle time; every pixel is included, but pixels are not independent samples. The energy-component fraction is descriptive, not a complete test of isotropy.",
    )
    para(
        "Different fields can share very similar spectra or amplitude distributions while placing vortices differently. These panels complement the spatial atlas rather than replace it. No inertial-range slope or fully developed high-Reynolds-number turbulence claim is inferred from these spectra."
    )

    for chunk in range(2):
        page(
            f"{6 + chunk}. Complete training atlas: trajectories {train[64 * chunk]}–{train[64 * (chunk + 1) - 1]}"
        )
        ids = np.arange(64 * chunk, 64 * (chunk + 1))
        p = field_grid(
            a["middle"][ids, 3],
            [f"{train[i]}" for i in ids],
            output,
            f"atlas_{chunk + 1}",
            cols=8,
            limit=omega_limit,
            size=(8, 8.3),
        )
        doc.figure(
            p,
            "Every training trajectory appears exactly once across the two atlas pages, in dataset-ID order, at t=55. Tiles show full-resolution vorticity using the shared scale. This exhaustive middle-time view prevents selecting only visually striking examples.",
        )
        if chunk == 1:
            para(
                "Bottom line: the dataset contains spatial, statistical and temporal variation within its specified regime, while sharing forcing-imprinted structure and substantial short-lag redundancy. It does not establish diversity across Reynolds numbers, forcing laws, boundaries, observation noise, or three-dimensional flow."
            )

    page("8. Scope, checks and reproducibility")
    para(
        "No training or evaluation pipeline was modified. No validation/test fields were used. Stored split IDs were read only to check disjointness, and all field reads were restricted to the 128 training trajectories. Physical coverage and spectra reuse the existing training-only DNS audit after checking its exact trajectory/time coverage and dataset file identity."
    )
    para(
        "Initial conditions are distinct seeded low-mode perturbations of the same laminar vorticity profile. Their perturbation RMS is fixed at 0.5, with randomized phases and coefficients; 40 time units of DNS evolution precede the saved window. Thus the diversity arises from different initial conditions and subsequent nonlinear dynamics, not a broad parameter sweep."
    )
    para(
        "The 7,808 saved training states include the two endpoint frames per trajectory. The reconstruction training sampler uses interior frames only (59 per trajectory, 7,552 eligible states). This report deliberately characterizes the full stored training subset; t=40 and t=70 are context, not claims about snapshots sampled by the post-training loop."
    )
    para(
        "The earlier 512×512 check was a matched resolution audit using 12 training initial conditions, not extra independent training data. This report concerns the primary 256×256 corpus only."
    )
    para(
        "Numerical checks: exact training-only audit coverage, dataset/audit identity, a signed-cosine analytic case, unit self-similarities, and normalized PCA explained variance. Middle-time energy/enstrophy were additionally checked against the cached full-grid audit. Similarity is sensitive to translations, and PCA discards modes beyond its 32-grid support. These limitations prevent interpreting the plots as a proof of exhaustive dynamical coverage."
    )
    doc.table(
        ["Artifact", "Purpose"],
        [
            ["training_diversity.pdf / .md", "Report and readable source text"],
            ["training_diversity_data.npz", "Training-only derived fields and numeric plot arrays"],
            ["summary.json", "Coverage counts, quantitative diversity summaries and checks"],
            [
                "provenance.json",
                "Dataset identity, source hashes, figure rules and audit reference",
            ],
            ["*.png / *.pdf", "Individual raster and vector figures"],
        ],
    )
    para(
        "Reproduce from /home/zituoc/PhyCoFlow using .venv/bin/python code/PhyCoFlow-MultiFieldReconstruction-main/cases/kolmogorov/training_diversity_report.py. Add --refresh to recompute the derived cache. Dataset location: "
        + summary["dataset"]
        + ". Large source datasets remain in scratch; the derived report artifacts are kept with this PDF."
    )
    (output / "training_diversity.md").write_text("\n".join(doc.markdown))

    def footer(canvas, page):
        canvas.setFont("Paper", 7)
        canvas.drawString(
            0.7 * inch, 0.4 * inch, "PhyCoFlow | Training dataset diversity | Training split only"
        )
        canvas.drawRightString(7.55 * inch, 0.4 * inch, str(page.page))

    SimpleDocTemplate(
        str(output / "training_diversity.pdf"),
        pagesize=(8.27 * inch, 11.69 * inch),
        leftMargin=0.7 * inch,
        rightMargin=0.7 * inch,
        topMargin=0.6 * inch,
        bottomMargin=0.65 * inch,
        title="Diversity of the Kolmogorov training dataset",
        author="PhyCoFlow research workspace",
    ).build(doc.story, onFirstPage=footer, onLaterPages=footer)
    print(output / "training_diversity.pdf", flush=True)


def main():
    root = Path("/home/zituoc/PhyCoFlow")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("/scratch/zituoc/phycoflow-scaleup.lG3n7e/kolmogorov_scale256.h5"),
    )
    parser.add_argument(
        "--audit", type=Path, default=root / "docs/kolmogorov-scaleup-results/dns_audit.json"
    )
    parser.add_argument("--output", type=Path, default=root / "docs/kolmogorov-training-diversity")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=True)
    cache = args.output / "training_diversity_data.npz"
    if cache.exists() and not args.refresh:
        arrays = dict(np.load(cache))
        summary = json.loads((args.output / "summary.json").read_text())
        audit = json.loads(args.audit.read_text())
        stat = args.dataset.stat()
        if summary["dataset_stat"] != {
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        } or summary["audit_sha256"] != file_sha256(args.audit):
            raise ValueError("cached dataset/audit changed; explicitly refresh")
    else:
        arrays, summary, audit = extract(args.dataset, args.audit, args.output, args.device)
    if "x_aligned_similarity" not in arrays:
        probe = np.arange(64, dtype=float).reshape(8, 8)
        probe -= probe.mean()
        check = x_aligned_similarity(np.stack([probe, np.roll(probe, 3, axis=1)]), args.device)
        np.testing.assert_allclose(check, 1, atol=1e-12)
        arrays["x_aligned_similarity"] = x_aligned_similarity(arrays["middle"][:, 3], args.device)
        np.testing.assert_allclose(np.diag(arrays["x_aligned_similarity"]), 1, atol=1e-12)
        if np.any(arrays["x_aligned_similarity"] + 1e-12 < arrays["raw_similarity"]):
            raise AssertionError("maximized similarity cannot fall below zero-shift similarity")
        pair = np.triu_indices(len(arrays["train"]), 1)
        summary["x_aligned_pair_similarity_quantiles"] = np.quantile(
            arrays["x_aligned_similarity"][pair], [0.1, 0.5, 0.9]
        ).tolist()
        summary["translation_check"] = (
            "exactly shifted analytic fields match; diagonal unity; alignment never reduces raw cosine"
        )
        np.savez_compressed(cache, **arrays)
        write_json(args.output / "summary.json", summary)
    # Direct field-to-audit checks protect units, channel ordering and frame indexing.
    for i, trajectory in enumerate(arrays["train"]):
        row = next(
            r
            for r in audit["training_statistics"]
            if r["trajectory"] == trajectory and r["time"] == arrays["times"][arrays["frames"][2]]
        )
        sample = arrays["middle"][i].astype(np.float64)
        np.testing.assert_allclose(
            0.5 * (sample[:2] ** 2).sum(0).mean(), row["kinetic_energy"], rtol=1e-6
        )
        np.testing.assert_allclose(0.5 * (sample[3] ** 2).mean(), row["enstrophy"], rtol=1e-6)
    render(arrays, summary, audit, args.output)
    sources = [
        Path(__file__),
        Path(__file__).with_name("physical_metrics.py"),
        Path(__file__).with_name("scale_metrics.py"),
        Path(__file__).with_name("scale_audit.py"),
        Path(__file__).with_name("scale_report.py"),
    ]
    write_json(
        args.output / "provenance.json",
        {
            "dataset": summary["dataset"],
            "dataset_stat": summary["dataset_stat"],
            "audit_sha256": summary["audit_sha256"],
            "source_sha256": {str(p): file_sha256(p) for p in sources},
            "derived_data_sha256": file_sha256(cache),
            "figure_rules": "fixed equally spaced trajectory IDs; complete 128-ID atlas; shared vorticity colors; training split only",
            "checks": "training-only audit and middle-time energy/enstrophy agreement plus analytic similarity and PCA checks passed",
        },
    )


if __name__ == "__main__":
    main()
