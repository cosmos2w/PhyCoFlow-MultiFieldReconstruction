"""The same TRAIN calibration must serve both AE-256 parent architectures."""

import math

import pytest
import torch
import yaml

from cases.active_emulsion.fit_spatial_scale import (
    CASE_DIR,
    fit_coefficients,
    fit_config,
    validate_profile,
)
from phycoflow_reconstruction.cli import _load_case_config
from phycoflow_reconstruction.config import load_config, validate_config
from phycoflow_reconstruction.training import scalable_prefit
from phycoflow_reconstruction.training.run_store import file_sha256


def test_calibration_preserves_scale_rms_with_a_short_final_batch():
    scale = torch.tensor([[3.0, 1.0], [1.0, -1.0]], dtype=torch.float64)
    raw = torch.tensor([[-2.0, 0.5], [-0.1, 0.8]], dtype=torch.float64)
    records = [
        {
            "sample_ids": ids,
            "power_squared_sum": power,
            "scale2": float(a @ a),
            "spatial2": float(b @ b),
            "cross": float(a @ b),
        }
        for a, b, ids, power in zip(scale, raw, (["a", "b"], ["c"]), (0.04, 0.02), strict=True)
    ]
    fit = fit_coefficients(records, 0.1)
    assert fit["spatial_s"] == pytest.approx(math.sqrt(0.06 / 3))
    added = 0.1 * fit["spatial_r"] * raw / fit["spatial_s"]
    torch.testing.assert_close(added.norm(), 0.1 * scale.norm())
    torch.testing.assert_close((fit["spatial_c"] * (scale + added)).norm(), scale.norm())

    for key, value in (("power_squared_sum", 0.0), ("spatial2", 0.0), ("cross", float("nan"))):
        with pytest.raises(ValueError):
            fit_coefficients([{**records[0], key: value}], 0.1)


@pytest.mark.parametrize("profile,model", [("gl", "gl_rbf_cq"), ("latent", "latent_fm_stage2")])
def test_calibration_inherits_the_parent_and_round_trips(tmp_path, profile, model):
    template = CASE_DIR / f"configs/posttrain/ae256_{profile}_spatial.yaml"
    parent = load_config(CASE_DIR.parents[1] / f"configs/models/{model}.yaml")
    if profile == "latent":
        parent["model"]["stage1_checkpoint"] = "encoder.pt"
    fields = ["phi", "vx", "vy"]
    parent.update(
        case="active_emulsion",
        dataset={
            "path": "fields.h5",
            "split": "train",
            "grid_shape": [256, 256],
            "field_names": fields,
            "coordinate_dim": 3,
            "grid_mapping_verified": True,
            "augmentation": {"kind": "periodic_translate_rot90", "vector_fields": ["vx", "vy"]},
            "normalization": "mean_std",
            "reconstruction_unit": "snapshot",
        },
        observations={
            "protocol": "structured_stride",
            "phase": 4,
            "spatial_downsample_ratio": 8,
            "shared_locations": True,
            "fields": {field: {"count": 1024} for field in fields},
        },
    )
    source = tmp_path / "resolved_config.yaml"
    source.write_text(yaml.safe_dump(parent))
    config = fit_config(template, tmp_path, 77, ["runtime.device=cpu"])
    assert config["runtime"]["seed"] == 77 and config["runtime"]["device"] == "cpu"
    settings = config["coherence"]["scalable_anchored_coherence"]
    assert settings["reference_seed"] == 77 and settings["scale_objective"] == "spatial"
    settings.update(spatial_s=0.002, spatial_r=0.015, spatial_c=1.04)
    calibrated = tmp_path / "posttrain.yaml"
    calibrated.write_text(yaml.safe_dump(config))
    assert _load_case_config(calibrated, CASE_DIR, "active_emulsion", []) == config

    # Keep the original field-constrained policy even if shared defaults evolve.
    policy = config["optimization"]["multitask"]
    assert policy["fidelity_budget"]["relative_increase"] == 0.03
    feedback = policy["external_policy"]["lagrangian"]
    assert set(feedback) == {"epoch_calibrated_pi"}
    assert feedback["epoch_calibrated_pi"]["gamma"] == 11.621005062848388
    if profile == "latent":
        with pytest.raises(ValueError, match="condition_encoder and velocity"):
            validate_config({**config, "trainable": {"scope": "full_model"}})
    else:
        with pytest.raises(ValueError, match="RFF prior"):
            validate_config({**config, "model": {**config["model"], "prior": "iid"}})
        for mode in ("none", "native"):
            with pytest.raises(ValueError, match="pointwise final clamp"):
                _load_case_config(
                    calibrated, CASE_DIR, "active_emulsion", [f"observation_consistency.mode={mode}"]
                )

    for override, error in [
        ("coherence.families.global_distribution.conditional_draws=3", "two draws"),
        ("coherence.scalable_anchored_coherence.spatial_s=0", "spatial_s"),
        ("coherence.scalable_anchored_coherence.spatial_fields=[unknown]", "spatial_fields"),
        ("dataset.augmentation.vector_fields=[vx, vx]", "vector_fields"),
    ]:
        with pytest.raises(ValueError, match=error):
            _load_case_config(calibrated, CASE_DIR, "active_emulsion", [override])

    # The case wrapper preserves the recipe. The generic score resolves fields by name.
    for override, error in [
        ("observation_consistency.final_clamp=false", "final clamp"),
        ("dataset.field_names=[vx, vy, phi]", "periodic 256x256"),
        ("dataset.augmentation.vector_fields=[phi, vx]", "vector_fields"),
    ]:
        with pytest.raises(ValueError, match=error):
            validate_profile(_load_case_config(calibrated, CASE_DIR, "active_emulsion", [override]))

    parent["dataset"]["split"] = "validation"
    source.write_text(yaml.safe_dump(parent))
    with pytest.raises(ValueError):
        fit_config(template, tmp_path, 77, [])


def test_spatial_coefficients_require_the_same_reference_fit(tmp_path, monkeypatch):
    path = tmp_path / "scalable_coherence.pt"
    provenance = {"source_checkpoint_sha256": "a" * 64, "config_sha256": "b" * 64}
    torch.save({"provenance": provenance}, path)
    declaration = {"path": str(path), "sha256": file_sha256(path)}
    # Only the fallback decision is under test. The reference body is validated separately.
    monkeypatch.setattr(scalable_prefit, "validate_scalable_artifacts", lambda *_: None)

    def reuse(objective, identity):
        config = {"coherence": {"scalable_anchored_coherence": {"scale_objective": objective}}}
        return scalable_prefit._reuse_prefit(
            declaration, config, identity, seed=42, indexes=[0], source_rollout={}
        )

    assert reuse("spatial", provenance)["provenance"] == provenance
    changed = {**provenance, "source_checkpoint_sha256": "c" * 64}
    assert reuse("composite", changed) is None
    for key in provenance:
        with pytest.raises(ValueError, match="Recalibrate"):
            reuse("spatial", {**provenance, key: "c" * 64})
