"""Shifted DNS screening compares paired seeds/times and the actual viscosity."""

import json

import pytest
from test_kolmogorov_family_posttrain import tiny_experiment
from test_kolmogorov_physics import load_case_module


def test_regime_audit_checks_full_paired_refinement_and_detects_changed_payload(
    tmp_path, monkeypatch
):
    exp, canonical, _ = tiny_experiment(tmp_path, monkeypatch)
    generate = load_case_module("regime_dataset").generate_regime_dataset
    paths = []
    for label, n, dt in (("primary", 16, 0.01), ("half", 16, 0.005), ("fine", 32, 0.005)):
        path = tmp_path / f"{label}.h5"
        generate(
            path,
            exp.cfg["dataset"],
            reynolds=30,
            n=n,
            seeds=[61000, 61001],
            batch_size=2,
            burn_in=0.02,
            duration=0.04,
            save_dt=0.02,
            dt=dt,
            device="cpu",
        )
        import h5py

        with h5py.File(path, "r") as h:
            metadata = json.loads(h["metadata/json"][()])
        canonical.write_json(
            path.with_suffix(".manifest.json"),
            {
                "sha256": canonical.file_sha256(path),
                "metadata": metadata,
                "generation_complete": True,
            },
        )
        paths.append(path)
    audit = load_case_module("regime_audit").audit_regime
    result = audit(*paths, tmp_path / "audit.json", reynolds=30, device="cpu")
    assert len(result["rows"]) == 2 * 3 * 2
    assert {r["comparison"] for r in result["rows"]} == {"time_step", "spatial_grid"}
    assert result["stored_arrays_finite"] is True
    assert result["reconstruction_evaluated"] is False
    assert result["thresholds"] == {"mean_relative_l2": 0.01, "maximum_relative_l2": 0.05}
    assert set(result["summaries"]) == {"time_step", "spatial_grid"}
    for summary in result["summaries"].values():
        for metric in ("velocity_relative_l2", "vorticity_relative_l2"):
            assert summary[metric]["mean"] >= 0
            assert summary[metric]["maximum"] >= summary[metric]["mean"]
    with pytest.raises(ValueError, match="Reynolds"):
        audit(*paths, tmp_path / "wrong.json", reynolds=60, device="cpu")
    with h5py.File(paths[1], "r+") as h:
        h["seed"][0] = 99999
    with pytest.raises(ValueError, match="checksum"):
        audit(*paths, tmp_path / "changed.json", reynolds=30, device="cpu")
    # A manufactured poor refinement must produce a recorded failed screen.
    with h5py.File(paths[1], "r+") as h:
        h["seed"][0] = 61000
        values = h["fields"][:]
        values[..., 0] *= 1.2
        h["fields"][...] = values
    manifest_path = paths[1].with_suffix(".manifest.json")
    manifest = json.loads(manifest_path.read_text())
    manifest["sha256"] = canonical.file_sha256(paths[1])
    canonical.write_json(manifest_path, manifest)
    poor = audit(*paths, tmp_path / "poor.json", reynolds=30, device="cpu")
    assert poor["passed_numerical_screen"] is False
    assert (tmp_path / "poor.json").exists()
    # Consistent-looking grid ratios cannot override the actual stored field shape.
    for path in paths:
        with h5py.File(path, "r+") as h:
            shape = json.loads(h.attrs["grid_shape"])
            h.attrs["grid_shape"] = json.dumps([s // 2 for s in shape])
        manifest_path = path.with_suffix(".manifest.json")
        manifest = json.loads(manifest_path.read_text())
        manifest["sha256"] = canonical.file_sha256(path)
        canonical.write_json(manifest_path, manifest)
    with pytest.raises(ValueError, match="grid|shape"):
        audit(*paths, tmp_path / "wrong_grid.json", reynolds=30, device="cpu")
