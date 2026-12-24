"""Configuration contract for the opt-in epoch-resolved Shape mixture."""

import pytest
from test_progressive_fidelity_budget import _scheduled_config

from phycoflow_reconstruction.config.validate import validate_config


def _mixture_config():
    config = _scheduled_config()
    scalable = config["coherence"]["scalable_anchored_coherence"]
    scalable["position_artifact"] = {"path": "/tmp/position.json", "sha256": "a" * 64}
    scalable["shape_mixture"] = {"version": "ph_location_epoch_smoothstep_v1",
                                 "ph_coefficient": 1.0, "location_coefficient": 0.2,
                                 "ramp_epochs": 100.0}
    return config


def test_declared_shape_mixture_and_ph_only_validate():
    config = _mixture_config()
    validate_config(config)
    scalable = config["coherence"]["scalable_anchored_coherence"]
    scalable["shape_mixture"]["location_coefficient"] = 0.0
    scalable.pop("position_artifact")
    validate_config(config)
    scalable.pop("shape_mixture")
    validate_config(config)


@pytest.mark.parametrize("key,value", [
    ("ph_coefficient", -0.1), ("ph_coefficient", float("nan")),
    ("location_coefficient", -0.1), ("location_coefficient", True),
    ("location_coefficient", float("inf")), ("ramp_epochs", 0),
    ("ramp_epochs", -1), ("ramp_epochs", "100"), ("ramp_epochs", float("nan")),
])
def test_declared_shape_mixture_rejects_invalid_parameters(key, value):
    config = _mixture_config()
    config["coherence"]["scalable_anchored_coherence"]["shape_mixture"][key] = value
    with pytest.raises(ValueError, match="shape_mixture"):
        validate_config(config)


@pytest.mark.parametrize("case", ["absent_position", "bad_position", "disabled_scalable",
                                   "version", "missing", "extra", "null"])
def test_declared_shape_mixture_requires_usable_declaration(case):
    config = _mixture_config()
    scalable = config["coherence"]["scalable_anchored_coherence"]
    if case == "absent_position": scalable.pop("position_artifact")
    elif case == "bad_position": scalable["position_artifact"]["sha256"] = "bad"
    elif case == "disabled_scalable": scalable["enabled"] = False
    elif case == "version": scalable["shape_mixture"]["version"] = "other"
    elif case == "missing": scalable["shape_mixture"].pop("ramp_epochs")
    elif case == "extra": scalable["shape_mixture"]["unexpected"] = 0.0
    else: scalable["shape_mixture"] = None
    with pytest.raises(ValueError, match="position_artifact|shape_mixture"):
        validate_config(config)
