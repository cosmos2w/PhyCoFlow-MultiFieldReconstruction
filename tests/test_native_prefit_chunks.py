"""Replay full-domain prefit over several TRAIN and SOURCE batch boundaries."""

import h5py
import numpy as np
import pytest
import torch
from helpers.coherence import _post_config, _write_fixture

from phycoflow_reconstruction.coherence import build_enabled_families
from phycoflow_reconstruction.config import load_config
from phycoflow_reconstruction.config.load import deep_merge
from phycoflow_reconstruction.data.factory import open_field_dataset
from phycoflow_reconstruction.models import build_model
from phycoflow_reconstruction.training.increment_observer import prepare_increment_observer
from phycoflow_reconstruction.training.scalable_fitting import _digest
from phycoflow_reconstruction.training.scalable_prefit import prepare_scalable_artifacts


@pytest.mark.parametrize("model_name", ["coordinate_mlp", "pointcloud_ffm", "diffusion_pde"])
def test_replay_native_prefit(tmp_path, model_name):
    pytest.importorskip("gudhi")
    path = tmp_path / "fixture.h5"
    _write_fixture(path)
    with h5py.File(path, "r+") as h:
        del h["time"], h["fields"]
        h["time"] = np.arange(90)
        h["fields"] = np.random.default_rng(123).normal(size=(3, 90, 16, 1, 1, 2)).astype("f4")
        h["fields"][:, :, 5] = np.nan
        mask = np.ones((4, 4), bool)
        mask[1, 1] = False
        h["sss_geometry/valid"] = mask
        h["sss_geometry/area"] = mask * np.arange(1, 17).reshape(4, 4)
    cfg = _post_config(path, tmp_path)
    cfg["coherence"] = {}
    cfg = deep_merge(cfg, load_config("configs/defaults/structured_domain_sss.yaml"))
    cfg["dataset"].update(grid_shape=[4, 4], coordinate_dim=2, grid_mapping_verified=True)
    cfg["dataset"]["physical_measure"].update(
        colocated=True, placement="cell", units="m", crs="local"
    )
    cfg["coherence"]["families"]["topology"]["geometry"]["grid_shape"] = [4, 4]
    cfg["coherence"]["scalable_anchored_coherence"].update(
        increment_displacements=[[0.5, 0]],
        increment_position={"bins": [2, 2], "locality": 1.0},
        shape_batches=1,
        save_source_panel=True,
        source_sensor_count=3,
        spatial_fraction=0.3 if model_name == "pointcloud_ffm" else 1.0,
    )
    cfg["observation_consistency"] = {"mode": "hard", "final_clamp": True}
    if model_name == "coordinate_mlp":
        cfg["model"] = {"name": model_name, "hidden_dim": 8, "fourier_bands": 2}
    elif model_name == "diffusion_pde":
        cfg["model"] = {
            "name": model_name,
            "formulation": "edm",
            "base_channels": 8,
            "channel_multipliers": [1, 2],
            "num_res_blocks": 1,
            "time_embed_dim": 16,
            "attention_levels": [],
            "dropout": 0.0,
            "model_ema_enabled": False,
        }
        cfg["rollout"] = {"steps": 2, "solver": "heun"}
        cfg["observation_consistency"]["mode"] = "native"
    ds = open_field_dataset(cfg["dataset"])
    try:
        torch.manual_seed(133)
        model = build_model(cfg["model"], ds.data_spec)
        families = build_enabled_families(cfg["coherence"], ds.data_spec, ds.normalizer)
        families["topology"].domain_mask = ds.domain.mask
        checks = []
        for size in (12, 1, 4):
            cfg["runtime"]["prefit_frame_chunk_size"] = size
            output = tmp_path / str(size)
            output.mkdir()
            geometry, scales, digest = prepare_increment_observer(ds, cfg, "cpu", output / "inc.pt")
            state = torch.get_rng_state()
            core, _, report = prepare_scalable_artifacts(
                model,
                ds,
                families,
                cfg,
                source_sha256="a" * 64,
                device=torch.device("cpu"),
                artifact_path=output / "core.pt",
                native_support=ds.domain.design(geometry).full(),
            )
            assert torch.equal(state, torch.get_rng_state())
            panel = torch.load(output / "source_panel.pt", weights_only=True)
            assert report["microbatch_size"] == (1 if model_name == "diffusion_pde" else 8)
            assert len(set(panel["sample_ids"])) == 9
            assert panel["reference"].shape == (9, 15, 2)
            assert torch.isfinite(panel["members"]).all()
            for name in ("coordinates", "masses", "query_indices"):
                assert panel[name].stride(0) == 0
            if model.capabilities.generative:
                assert not torch.equal(panel["members"][:, 0], panel["members"][:, 1])
            checks.append(_digest([scales, digest, panel, core]))
        assert len(set(checks)) == 1
    finally:
        ds.close()
