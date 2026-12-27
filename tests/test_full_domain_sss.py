import numpy as np
import pytest
import torch
from test_frozen_coherence_observer import make_observer

from phycoflow_reconstruction.coherence.increment_position import IncrementPosition
from phycoflow_reconstruction.coherence.increment_scale import rectangular_increment_geometry
from phycoflow_reconstruction.coherence.spatial_support import SpatialDesign
from phycoflow_reconstruction.evaluation.full_domain_sss import (
    measure_full_domain,
    render_full_domain,
)
from phycoflow_reconstruction.evaluation.increment_panel import Lag, Prediction


@pytest.mark.parametrize("regional", [False, True])
def test_native(tmp_path, regional):
    obs, draws, families, core = make_observer("conditional")
    coords = obs.coordinates[0]
    geometry = rectangular_increment_geometry(coords, ((1.0, 0.0),))
    design = SpatialDesign.rectangular(
        coords,
        torch.tensor([1.0, 2.0, 2.0, 1.0]).repeat(4)
        * torch.tensor([1.0, 2.0, 2.0, 1.0]).repeat_interleave(4),
        geometry,
        (4, 4),
    )
    ids = ("v0", "v1")
    y = obs.reference.numpy()
    models = {
        "truth": Prediction(y[:, None], "paired", "identity", ids),
        "candidate": Prediction(draws.transpose(0, 1).numpy(), "conditional", "fixture", ids),
    }
    position = (
        IncrementPosition.build(coords, design.full().edges, {"bins": [2, 2], "locality": 1})
        if regional
        else None
    )
    result = measure_full_domain(
        y,
        models,
        position=position,
        families=families,
        core=core,
        design=design,
        scales=torch.ones(1, 2),
        lags=(Lag("x", 1.0, 1.0, 12),),
        support="full",
        train_calibration="fixture",
        dataset="fixture",
        split="validation",
        sample_ids=ids,
        distance_unit="m",
    )
    for v in result[1]["truth"].values():
        np.testing.assert_allclose(v, 0, atol=1e-10)
    s = result[1]["candidate"]
    np.testing.assert_allclose(s["Scale"], (s["Self"] + s["Mutual"]) / 2)
    if regional:
        assert result[0].roots.shape == (1, 4)
        assert not np.allclose(
            s["Scale"], result[0].global_projection().scores("candidate")["Scale"]["score"]
        )
    render_full_domain(result, tmp_path / "report", before="truth", after="candidate")
