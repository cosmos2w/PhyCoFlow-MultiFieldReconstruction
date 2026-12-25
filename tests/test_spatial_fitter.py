"""Spatial calibration from ordinary scalable SSS profiles and native parents."""

import json
import math
from contextlib import closing
from pathlib import Path

import h5py
import pytest
import torch
import yaml
from helpers.coherence import _base_config, _post_config, _write_fixture

from phycoflow_reconstruction.cli import _load_case_config
from phycoflow_reconstruction.config import load_config
from phycoflow_reconstruction.config.load import deep_merge
from phycoflow_reconstruction.data.factory import open_field_dataset
from phycoflow_reconstruction.models import build_model
from phycoflow_reconstruction.training.model_lifecycle import add_training_aux_state
from phycoflow_reconstruction.training.monitoring import TrainingMonitor
from phycoflow_reconstruction.training.post_training import run_post_training
from phycoflow_reconstruction.training.run_store import config_digest, file_sha256
from scripts.posttraining.fit_spatial_scale import fit_config, main


def test_combustion_template_inherits_parent_and_resolves_case_paths(tmp_path):
    profile = Path("cases/turbulent_combustion/configs/posttrain/field_constrained_sss.yaml")
    source = load_config(profile)
    source["model"] = {"name": "coordinate_mlp", "hidden_dim": 8, "fourier_bands": 2}
    source["dataset"]["path"] = "fields.h5"
    (tmp_path / "resolved_config.yaml").write_text(yaml.safe_dump(source))
    config = fit_config(
        profile,
        tmp_path,
        37,
        ["runtime.device=cpu", "coherence.scalable_anchored_coherence.spatial_fields=[T, CO]"],
        case_dir=tmp_path,
    )
    assert config["model"] == source["model"]
    assert config["dataset"]["path"] == str(tmp_path / "fields.h5")
    settings = config["coherence"]["scalable_anchored_coherence"]
    assert settings["scale_objective"] == "spatial"
    assert settings["spatial_fields"] == ["T", "CO"]
    assert settings["spatial_weight"] == 0.1


@pytest.mark.parametrize(
    "deterministic,periodic",
    [(True, False), (False, False), (True, True), (False, True)],
    ids=["irregular_deterministic", "basis_conditional", "fft_deterministic", "fft_conditional"],
)
def test_fit_train_and_resume_on_point_model(tmp_path, monkeypatch, deterministic, periodic):
    pytest.importorskip("gudhi")
    monkeypatch.setattr(TrainingMonitor, "_plot", lambda self: None)
    torch.manual_seed(13)
    path = tmp_path / "fields.h5"
    _write_fixture(path)
    parent = _base_config(path)
    parent["dataset"]["coordinate_dim"] = 2
    measure = "native_rectilinear_area"
    if periodic:
        parent["dataset"].update(grid_shape=[4, 4], grid_mapping_verified=True)
        measure = "uniform_periodic_grid"
    elif deterministic:
        # No native lattice. The case supplies a compact set of weighted points.
        with h5py.File(path, "r+") as handle:
            del handle.attrs["grid_shape"]
            handle["coordinates"][1:15, 0, 0, 0] += 0.15
        measure = {
            "provider": "explicit_weights",
            "weights": list(range(1, 17)),
            "receipt": {"source": "fixture"},
        }
    if deterministic:
        parent["model"] = {"name": "coordinate_mlp", "hidden_dim": 8, "fourier_bands": 2}

    # A tiny native checkpoint exercises strict loading without training a parent.
    source = tmp_path / "parent"
    (source / "checkpoints").mkdir(parents=True)
    (source / "resolved_config.yaml").write_text(yaml.safe_dump(parent))
    (source / "status.json").write_text('{"status":"completed"}')
    with closing(open_field_dataset(parent["dataset"])) as dataset:
        model = build_model(parent["model"], dataset.data_spec)
        checkpoint = {
            "model_name": parent["model"]["name"],
            "model": model.state_dict(),
            "data_spec": {"field_names": ["u", "v"]},
            "normalization": {
                "method": "mean_std",
                "offset": torch.zeros(2),
                "scale": torch.ones(2),
            },
            "config_sha256": config_digest(parent),
        }
        add_training_aux_state(checkpoint, model)
        torch.save(checkpoint, source / "checkpoints/last.pt")

    profile = _post_config(path, source)
    for key in ("model", "observations", "case"):
        del profile[key]
    profile["dataset"] = {"physical_measure": measure}
    profile["coherence"]["families"] = {}
    profile = deep_merge(profile, load_config("configs/defaults/field_constrained_sss.yaml"))
    coherence = profile["coherence"]
    scale = coherence["families"]["multiscale_spectrum"]
    scale["bands"]["count"] = 1
    if periodic:
        scale["geometry"].update(
            operator="knn_graph", k_neighbors=3, periodic=True, periods=[4 / 3, 4 / 3]
        )
        coherence["scalable_anchored_coherence"].update(
            spatial_operator="periodic_fft", spatial_wavelength_cells=[2, 5]
        )
        profile["optimization"]["multitask"]["fidelity_budget"].update(
            reference_law="training_selected_complement_v1",
            rotating_complement={"points": 4, "seed": 25},
        )
    else:
        # Legacy profiles inherit the coherence cap for calibration.
        coherence.pop("source_calibration")
    topology = coherence["families"]["topology"]
    topology["geometry"]["grid_shape"] = [4, 4]
    topology["persistence"]["projections"] = 4
    profile["optimization"].update(epochs=12, steps_per_epoch=1, sampling="full_pass", batch_size=1)
    profile["evaluation"].update(external_assessment=True, preview={"enabled": False})
    profile["observation_consistency"] = {"mode": "hard", "final_clamp": True}
    profile["runtime"]["progress"] = False
    profile["checkpointing"] = {"selection_metric": "reconstruction_mse"}
    template = tmp_path / "profile.yaml"
    template.write_text(yaml.safe_dump(profile))
    out = tmp_path / "fit"
    args = ["--config", str(template), "--source", str(source), "--out", str(out)]
    if not deterministic:
        args.extend(["--override", "coherence.scalable_anchored_coherence.spatial_fields=[v]"])
    main(args)
    fitted = _load_case_config(out / "posttrain.yaml", tmp_path, "fixture", [])
    coherence = fitted["coherence"]
    settings = coherence["scalable_anchored_coherence"]
    assert settings["spatial_fields"] == (["u", "v"] if deterministic else ["v"])
    assert settings["spatial_operator"] == ("periodic_fft" if periodic else "scale_basis")
    assert not fitted["inherit_base_config"]
    assert coherence["source_calibration"]["prefit_artifact"]["sha256"] == file_sha256(
        out / "scalable_coherence.pt"
    )
    report = json.loads((out / "fit.json").read_text())
    assert report["case"] == "fixture" and report["split"] == "train"
    assert len(report["batches"]) == 1
    assert len(report["batches"][0]["sample_ids"]) == 1
    assert all(math.isfinite(v) and v > 0 and settings[k] == v for k, v in report["fit"].items())
    refit = fit_config(
        out / "posttrain.yaml", source, 43,
        ["coherence.scalable_anchored_coherence.spatial_fields=[u]"], case_dir=tmp_path,
    )
    assert "prefit_artifact" not in refit["coherence"]["source_calibration"]
    assert refit["coherence"]["scalable_anchored_coherence"]["spatial_fields"] == ["u"]

    kwargs = {"case_dir": tmp_path, "max_steps": 1, "capture_score_components": True}
    child = run_post_training(fitted, **kwargs)
    artifacts = child / "artifacts"
    cost = json.loads((artifacts / "scalable_fit_cost.json").read_text())
    assert cost["source_forward_count"] == 0
    fidelity = json.loads((artifacts / "fidelity_budget_reference.json").read_text())
    assert fidelity["binding"].get("full_grid_point_rollout", False) is periodic
    if periodic:
        assert fidelity["risk_reference_panel"]["support"] == "selected_plus_rotating_complement"
    assert json.loads((artifacts / "source_self_check.json").read_text())["passed"]
    family = torch.load(artifacts / "multiscale_spectrum_family.pt", weights_only=True)
    assert family["calibration"]["query_points"] == 8
    run_post_training(fitted, resume=child, **kwargs)
    coupling = (child / "metrics/training_coupling.jsonl").read_text().splitlines()
    assert len(coupling) == 2
    for line in coupling:
        spatial = json.loads(line)["spatial_scale"]
        assert spatial["operator"] == ("periodic_fft" if periodic else "scale_basis")
        assert spatial["query_points"] == (16 if periodic else 8)
        assert spatial["members"] == (1 if deterministic else 2)
    if periodic:
        assert json.loads(coupling[0])["spatial_scale"]["shared_site_max_abs"] == 0
    scores = [
        json.loads(line)
        for line in (child / "logs/score_components.jsonl").read_text().splitlines()
    ]
    assert [row["step"] for row in scores] == [1, 2]
    assert all(
        math.isfinite(row["values"]["scale.spatial_scale/score/family_units"]) for row in scores
    )
