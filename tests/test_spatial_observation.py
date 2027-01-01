"""Common SSS observation through the public post-training entry point."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
import yaml
from helpers.coherence import _base_config, _post_config, _write_fixture

from phycoflow_reconstruction.config import load_config
from phycoflow_reconstruction.config.load import deep_merge
from phycoflow_reconstruction.config.validate import validate_config
from phycoflow_reconstruction.data.training_batches import fixed_query_indices
from phycoflow_reconstruction.training.base_training import run_base_training
from phycoflow_reconstruction.training.coherence_sampling import _coherence_query_seed
from phycoflow_reconstruction.training.post_training import _query_digest, run_post_training
from phycoflow_reconstruction.training.run_store import load_project_checkpoint
from phycoflow_reconstruction.training.spatial_observation import resolve_spatial_config


def test_spatial_default_preserves_historical_resumes(tmp_path):
    config = {"coherence": {"scalable_anchored_coherence": {"scale_objective": "increment"}}}
    saved = tmp_path / "resolved_config.yaml"
    saved.write_text(yaml.safe_dump(config))
    assert resolve_spatial_config(config, tmp_path) is config
    fresh = resolve_spatial_config(config, None)
    assert fresh["coherence"]["scalable_anchored_coherence"]["spatial_fraction"] == 1
    assert "spatial_fraction" not in config["coherence"]["scalable_anchored_coherence"]
    saved.write_text(yaml.safe_dump(fresh))
    assert resolve_spatial_config(config, tmp_path) == fresh
    legacy = {"coherence": {"scalable_anchored_coherence": {"scale_objective": "composite"}}}
    assert resolve_spatial_config(legacy, None) is legacy


@pytest.mark.parametrize(
    "fraction, native, periodic, explicit, full_fit, structured",
    [
        (None, False, False, False, True, True),
        (0.3, False, False, False, True, True),
        (None, True, False, False, True, True),
        (None, False, False, False, False, False),
        (0.3, False, False, False, False, False),
        (None, True, False, False, True, False),
        (None, False, True, False, True, False),
        (0.3, False, False, True, False, False),
        (None, True, False, False, False, False),
        (None, False, True, False, False, False),
    ],
    ids=[
        "domain_point_paired",
        "domain_point_conditional_sampled",
        "domain_grid_conditional",
        "point_paired_full",
        "point_conditional_fraction",
        "grid_conditional_full",
        "periodic_local",
        "independent_support_counts",
        "legacy_grid_selected_prefit",
        "legacy_periodic_selected_prefit",
    ],
)
def test_increment_spatial_training(
    tmp_path, fraction, native, periodic, explicit, full_fit, structured
):
    pytest.importorskip("gudhi")
    path = tmp_path / "fixture.h5"
    _write_fixture(path)
    external = structured and not native and fraction is None
    if structured:
        with h5py.File(path, "r+") as handle:
            mask = np.ones((4, 4), bool)
            mask[1, 1] = False
            area = mask * np.linspace(1, 2, 16).reshape(4, 4)
            if not external:
                handle["sss_geometry/valid"] = mask
                handle["sss_geometry/area"] = area
            coords = handle["coordinates"][:]
            coords[..., 0] += 0.03 * coords[..., 1] ** 2
            handle["coordinates"][:] = coords
    base = _base_config(path)
    base["dataset"]["coordinate_dim"] = 3 if periodic else 2
    if native:
        base["model"] = {
            "name": "diffusion_pde",
            "formulation": "edm",
            "base_channels": 8,
            "channel_multipliers": [1, 2],
            "num_res_blocks": 1,
            "time_embed_dim": 16,
            "attention_levels": [],
            "dropout": 0.0,
            "model_ema_enabled": False,
        }
        base["evaluation"]["generation_steps"] = 2
    elif fraction is None:
        base["model"] = {"name": "coordinate_mlp", "hidden_dim": 8, "fourier_bands": 2}
    case = tmp_path / "case"
    source = run_base_training(base, case_dir=case)
    post = _post_config(path, source)
    post["model"] = base["model"]
    post["dataset"].update(
        coordinate_dim=base["dataset"]["coordinate_dim"],
        physical_measure="native_rectilinear_area",
        grid_mapping_verified=True,
    )
    post["coherence"]["families"] = {}
    post = deep_merge(post, load_config("configs/defaults/field_constrained_sss.yaml"))
    post["optimization"].update(epochs=10, steps_per_epoch=2, sampling="full_pass", batch_size=1)
    post["coherence"]["compute_budget"].update(point_count=8, batch_size=1)
    families = post["coherence"]["families"]
    families["multiscale_spectrum"]["bands"]["count"] = 1
    families["topology"]["geometry"]["grid_shape"] = [4, 4]
    families["topology"]["persistence"]["projections"] = 4
    settings = post["coherence"]["scalable_anchored_coherence"]
    settings.update(scale_objective="increment", increment_displacements=[[1, 0], [0, 1]])
    post["evaluation"].update(
        query_points=None, batch_size=1, external_assessment=True, preview={"enabled": False}
    )
    post["observation_consistency"] = {"mode": "hard", "final_clamp": True}
    if native:
        post["rollout"] = {"steps": 2, "solver": "heun"}
        post["observation_consistency"]["mode"] = "native"
        post["evaluation"]["generation_steps"] = 2
    post["checkpointing"] = {"epochs": [1, 2], "selection_metric": "reconstruction_mse"}
    post["runtime"].update(progress=False, strict_algorithms=True)
    for value in (False, 0, -1, 1.1, float("nan"), "0.5"):
        settings["spatial_fraction"] = value
        with pytest.raises(ValueError, match="spatial_fraction"):
            validate_config(post)
    settings["spatial_fraction"] = 1.0
    families["topology"]["geometry"]["periodic"] = True
    with pytest.raises(ValueError, match="nonperiodic"):
        validate_config(post)
    families["topology"]["geometry"].pop("periodic")
    settings.pop("spatial_fraction")
    if not native and not full_fit and fraction is None:
        settings["condition_query_groups"] = 8
        # Paired SOURCE preflight must also request the native state before
        # selecting the independent field-risk sites and their complement.
        post["optimization"]["multitask"]["fidelity_budget"].update(
            reference_law="training_selected_complement_v1",
            rotating_complement={"points": 4, "seed": 25},
        )
    if fraction is not None:
        settings["spatial_fraction"] = fraction
    if periodic:
        post["dataset"]["physical_measure"] = {
            "provider": "uniform_periodic_grid",
            "periods": [4, 4],
        }
        families["topology"]["geometry"].update(periodic=True, periods=[4 / 3, 4 / 3])
        if not full_fit:
            families["multiscale_spectrum"]["geometry"].update(
                periodic=True, periods=[4 / 3, 4 / 3], operator="knn_graph", k_neighbors=4
            )
        families["topology"]["geometry"]["antialias_downsample"] = True
        settings["increment_position"] = {"bins": [2, 2], "locality": 1.0}
    if fraction is not None:
        settings["increment_position"] = {"bins": [2, 2], "locality": 0.25}
    if explicit:
        post["coherence"]["compute_budget"].pop("point_count")
        post["coherence"]["prefit"] = {"point_count": 8}
        post["optimization"]["multitask"]["fidelity_budget"].update(
            selected_point_count=6,
            reference_law="training_selected_complement_v1",
            rotating_complement={"points": 4, "seed": 25},
        )
    if full_fit:
        post["coherence"]["compute_budget"].pop("point_count")
        post["dataset"]["grid_shape"] = [4, 4]
        post["coherence"]["prefit"] = {"point_count": "native"}
        post["optimization"]["multitask"]["fidelity_budget"]["selected_point_count"] = "native"
        settings["increment_position"] = {"bins": [2, 2], "locality": 1.0}
        settings["spatial_fraction"] = 1.0
    if structured:
        domain_config = load_config("configs/defaults/structured_domain_sss.yaml")
        post["dataset"]["physical_measure"] = {
            **domain_config["dataset"]["physical_measure"],
            "placement": "cell",
            "units": "m",
            "crs": "local",
            "colocated": True,
        }
        topology = domain_config["coherence"]["families"]["topology"]
        families["topology"]["geometry"]["native_masked"] = topology["geometry"]["native_masked"]
        settings["increment_displacements"] = [[0.5, 0], [0, 0.5]]
        settings["spatial_fraction"] = fraction or 1.0
    if external:
        from phycoflow_reconstruction.data.physical_measure import write_structured_geometry

        original = path.read_bytes()
        write_structured_geometry(
            case / "geometry.h5",
            model_coordinates=coords.reshape(4, 4, 3),
            valid=mask,
            xy=coords.reshape(4, 4, 3)[..., :2],
            area=area,
            placement="cell",
            units="m",
            crs="local",
            colocated=True,
        )
        post["runtime"]["prefit_frame_chunk_size"] = 3
        measure = post["dataset"]["physical_measure"]
        measure["geometry_path"] = "geometry.h5"
        post["dataset"] = {"physical_measure": measure, "grid_mapping_verified": True}
        child = case / "child.yaml"
        child.write_text(yaml.safe_dump(post, sort_keys=False))
        launcher = case / "run.py"
        launcher.write_text(
            "from pathlib import Path\nimport torch\n"
            "from phycoflow_reconstruction.cli import run_case_cli\n"
            f"torch.set_num_threads({torch.get_num_threads()})\n"
            "raise SystemExit(run_case_cli('fixture', Path(__file__).parent))\n"
        )

        def cli(*args):
            return subprocess.check_output(
                [sys.executable, str(launcher), "post-train", *args], text=True
            )

        fresh = ("--config", "child.yaml")
        assert '"valid_points": 15' in cli(*fresh, "--check-support")
        assert '"passed": true' in cli(*fresh, "--check-source")
        split = Path(cli(*fresh, "--stop-at-epoch", "1").strip().splitlines()[-1])
        post = load_config(split / "resolved_config.yaml")
        assert post["dataset"]["path"] == str(path)
        assert post["dataset"]["physical_measure"]["geometry_path"] == str(case / "geometry.h5")
        assert path.read_bytes() == original
        assert post["dataset"]["grid_shape"] == [4, 4]
        # An unchanged case alias can point to an identical relocated file.
        sidecar = case / "geometry.h5"
        moved = sidecar.rename(case / "relocated.h5")
        sidecar.symlink_to(moved)
    elif structured:
        # The SOURCE fixture predates structured post-training. No invalid target may reach the child.
        with h5py.File(path, "r+") as handle:
            handle["fields"][:, :, 5] = np.nan
        from phycoflow_reconstruction.training.source_preflight import (
            preflight_post_training_source,
        )

        report = preflight_post_training_source(post)
        assert report["passed"]
        assert report["batches"][0]["model_queries"] == (16 if native else 15)
    if not external:
        split = run_post_training(post, case_dir=case, stop_at_epoch=1)
    if periodic or explicit or full_fit:
        from phycoflow_reconstruction.data.factory import open_field_dataset
        from phycoflow_reconstruction.evaluation.full_domain_sss import load_observer

        dataset = open_field_dataset(post["dataset"], split="validation")
        try:
            from phycoflow_reconstruction.training.spatial_observation import (
                inspect_increment_support,
            )

            train = open_field_dataset(post["dataset"], split="train")
            try:
                check = inspect_increment_support(train, post)
                assert check["prefit_frames"] == 1
                assert check["native_points"] == 16
                if explicit:
                    assert (check["prefit_points"], check["fidelity_selected"]) == (8, 6)
            finally:
                train.close()
            saved = load_observer(split, dataset)
            if external:
                _check_increment_identity(split, post, dataset)
            if full_fit:
                assert (
                    check["prefit_points"]
                    == check["fidelity_selected"]
                    == (15 if structured else 16)
                )
                assert saved["core"]["provenance"]["definition_version"] == "native_state_shape_v1"
                assert not any(key.startswith("scale.") for key in saved["core"]["units"])
                spectrum = torch.load(
                    split / "artifacts/multiscale_spectrum_family.pt", weights_only=True
                )
                assert spectrum["version"] == "increment_only_v1" and "calibration" not in spectrum
                path = split / "run_manifest.json"
                original = path.read_bytes()
                damaged = json.loads(original)
                damaged["sss_spatial_support"]["prefit"]["support_sha256"] = "0" * 64
                try:
                    path.write_text(json.dumps(damaged))
                    with pytest.raises(ValueError, match="frozen native prefit"):
                        load_observer(split, dataset)
                finally:
                    path.write_bytes(original)
            assert saved["position"].geometry is saved["design"].full().edges
            assert saved["position"].locality == settings["increment_position"]["locality"]
            if structured:
                from phycoflow_reconstruction.evaluation.full_domain_sss import measure_full_domain
                from phycoflow_reconstruction.evaluation.increment_panel import Prediction

                y = dataset[0].values[None].numpy()
                y[:, 5] = np.nan
                x = y[:, None].copy()
                x[:, :, 5] = 1e30
                ids = ("validation:0",)
                _, scores, _ = measure_full_domain(
                    y,
                    {"identity": Prediction(x, "paired", "fixture", ids)},
                    **saved,
                    dataset="fixture",
                    split="validation",
                    sample_ids=ids,
                    distance_unit="m",
                    include_field_mse=True,
                )
                for score in scores["identity"].values():
                    np.testing.assert_allclose(score, 0, atol=1e-10)
            else:
                assert len(saved["position"].geometry.stencils[0].origin_indices) == (
                    16 if periodic else 12
                )
        finally:
            dataset.close()
    manifest = json.loads((split / "run_manifest.json").read_text())
    assert (
        manifest["increment_sha256"]
        == torch.load(split / "artifacts/increment_scale.pt", weights_only=True)["sha256"]
    )
    binding = manifest["sss_spatial_support"]
    assert binding["native_points"] == 16 and binding["fraction"] == (fraction or 1)
    if external:
        cli("--resume", str(split), "--stop-at-epoch", "2")
    else:
        subprocess.run(
            [
                sys.executable,
                "-c",
                """
import sys
from pathlib import Path
import torch
from phycoflow_reconstruction.training.post_training import _query_digest, run_post_training
from phycoflow_reconstruction.config import load_config
# Match the live parent even when its thread count differs from the shell.
# Changing the CPU reduction order can change low bits of Adam moments.
torch.set_num_threads(int(sys.argv[3]))
child = Path(sys.argv[1])
config = load_config(child / 'resolved_config.yaml')
run_post_training(config, case_dir=sys.argv[2], resume=child, stop_at_epoch=2)
""",
                str(split),
                str(case),
                str(torch.get_num_threads()),
            ],
            check=True,
        )
    direct = run_post_training(post, case_dir=case, stop_at_epoch=2)
    if full_fit:
        receipt = json.loads((direct / "artifacts/scalable_fit_cost.json").read_text())
        assert receipt["source_forward_count"] == 0
        assert Path(receipt["loaded_from"]["path"]) == split / "artifacts/scalable_coherence.pt"
    left, right = (load_project_checkpoint(run / "checkpoints/last.pt") for run in (split, direct))

    def history(run):
        rows = [
            {
                k: v
                for k, v in json.loads(line).items()
                if "seconds" not in k and not k.endswith("_time")
            }
            for line in (run / "logs/history.jsonl").read_text().splitlines()
        ]

        # The local file hash includes wall time. Verify that hash for
        # each run, then compare the actual calibration content across runs.
        artifact = (run / "artifacts/fidelity_budget_reference.json").read_bytes()
        reference = json.loads(artifact)
        reference.pop("calibration_seconds", None)
        for row in rows:
            executor = row.get("round7_executor", {})
            if executor.get("reference_law") == "training_selected_complement_v1":
                assert (
                    executor.pop("field_reference_sha256") == hashlib.sha256(artifact).hexdigest()
                )
        return rows, reference

    def plans(run):
        return [
            json.loads(line)["sss_spatial_support"]
            for line in (run / "metrics/training_coupling.jsonl").read_text().splitlines()
        ]

    if explicit:
        first = json.loads((split / "metrics/training_coupling.jsonl").read_text().splitlines()[0])
        reference = json.loads((split / "artifacts/fidelity_budget_reference.json").read_text())
        fit = torch.load(split / "artifacts/topology_family.pt", weights_only=True)
        fit_sites = fixed_query_indices(16, 8, seed=_coherence_query_seed(post))
        field_sites = fixed_query_indices(16, 6, seed=_coherence_query_seed(post))
        assert (
            fit["frozen_training_context"]["query_indices_sha256"]
            == hashlib.sha256(fit_sites.numpy().tobytes()).hexdigest()
        )
        assert reference["risk_reference_panel"]["draw_manifest"][0][
            "query_sha256"
        ] == _query_digest(field_sites[None])
        assert first["sss_spatial_support"]["state_draws"] == 5
    observed = plans(split)
    assert observed == plans(direct)
    assert observed[0] == observed[1] and observed[2] == observed[3]
    assert (observed[0]["sha256"] == observed[2]["sha256"]) == (fraction is None)
    assert observed[0]["state_draws"] == (5 if fraction else 15 if structured else 16)
    if structured:
        assert observed[0]["shape_valid_sites"] == observed[0]["unique_sites"] == 15
    else:
        assert observed[0]["edges_per_lag"] == (
            [16, 16] if periodic else [12, 12] if fraction is None else [4, 4]
        )
    if "increment_position" in settings:
        assert (
            observed[0]["increment_position"]
            == binding["increment_position"]
            == settings["increment_position"]
        )
    assert history(split) == history(direct)
    assert json.loads((split / "logs/recording_definitions.json").read_text()) == json.loads(
        (direct / "logs/recording_definitions.json").read_text()
    )
    for key in ("model", "optimizer"):
        torch.testing.assert_close(left[key], right[key], rtol=0, atol=0)
    assert left["scalable_runtime"]["spatial"] == right["scalable_runtime"]["spatial"] == binding


def _check_increment_identity(run, config, dataset):
    from phycoflow_reconstruction.data.factory import open_field_dataset
    from phycoflow_reconstruction.evaluation.full_domain_sss import load_observer
    from phycoflow_reconstruction.training.increment_observer import prepare_increment_observer

    path = run / "artifacts/increment_scale.pt"
    manifest_path = run / "run_manifest.json"
    original, receipt = path.read_bytes(), manifest_path.read_bytes()
    manifest = json.loads(receipt)
    checkpoint = load_project_checkpoint(run / "checkpoints/last.pt")
    frozen = torch.load(path, weights_only=True)
    assert frozen["sha256"] == checkpoint["scalable_runtime"]["increment_sha256"]
    from phycoflow_reconstruction.training.run_store import RunStore

    with pytest.raises(ValueError, match="checkpoint increment"):
        RunStore(run, config).save_checkpoint(
            "wrong",
            {"scalable_runtime": dict(checkpoint["scalable_runtime"], increment_sha256="0" * 64)},
        )
    assert not (run / "checkpoints/wrong.pt").exists()
    alternate = open_field_dataset(config["dataset"])
    try:
        # The calibration selects every tenth frame. Reverse the two-frame TRAIN
        # order to fit a genuinely different population on exactly the same mesh.
        alternate._items.reverse()
        path.unlink()
        prepare_increment_observer(alternate, config, "cpu", path)
        swapped = torch.load(path, weights_only=True)
        assert swapped["binding"]["support"] == frozen["binding"]["support"]
        assert not torch.equal(swapped["scales"], frozen["scales"])
        with pytest.raises(ValueError, match="run manifest"):
            load_observer(run, dataset)
        with pytest.raises(ValueError, match="run manifest"):
            prepare_increment_observer(
                alternate, config, "cpu", path, manifest=manifest, checkpoint=checkpoint
            )
        with pytest.raises(ValueError, match="checkpoint"):
            prepare_increment_observer(
                alternate,
                config,
                "cpu",
                path,
                manifest=dict(manifest, increment_sha256=swapped["sha256"]),
                checkpoint=checkpoint,
            )
        torch.save(dict(frozen, scales=frozen["scales"] * 2), path)
        with pytest.raises(ValueError, match="TRAIN calibration mismatch"):
            load_observer(run, dataset)
        path.write_bytes(original)
        manifest.pop("increment_sha256")
        manifest_path.write_text(json.dumps(manifest))
        with pytest.raises(ValueError, match="run manifest"):
            load_observer(run, dataset)
        frozen.pop("manifest_bound")
        torch.save(frozen, path)
        assert load_observer(run, dataset)["train_calibration"] == frozen["sha256"]
        swapped.pop("manifest_bound")
        torch.save(swapped, path)
        with pytest.raises(ValueError, match="checkpoint"):
            load_observer(run, dataset)
    finally:
        alternate.close()
        path.write_bytes(original)
        manifest_path.write_bytes(receipt)
