"""Common State and Shape losses for the combustion spatial-support comparison."""

from __future__ import annotations

from pathlib import Path

import torch

from phycoflow_reconstruction.coherence import shape_compute, state_compute
from phycoflow_reconstruction.coherence.query_sampling import SHAPE_SAMPLING_VERSION, QueryBatch
from phycoflow_reconstruction.training.run_store import file_sha256
from phycoflow_reconstruction.training.scalable_fitting import validate_scalable_artifacts

_PREFIT = Path(
    "cases/turbulent_combustion/runs/02_Posttrained/_Campaigns/"
    "PointOperators_IncrementScale_Train768/runs/formal/DeepONet_IncrementScale_Train768/"
    "20261225T013246Z_c4d4acce/artifacts/scalable_coherence.pt"
)
_PREFIT_SHA256 = "121575b626bc43e5c81a6f3e321674bf496a58478d0675a5a97f472772594c16"
_FIELDS = ("CH4", "CO", "T", "U_1", "p")
_GRID_SHAPE = (32, 128)


class SpatialObservers:
    """Use the same frozen DeepONet TRAIN/SOURCE observers for all endpoints.

    Both methods receive members [J,B,P,5] and a reference [B,P,5] in the
    shared combustion model normalization. J=1 uses a paired score and J=2
    uses the fair conditional score for two independent reconstructions.
    """

    def __init__(self, device):
        path = Path(__file__).resolve().parents[2] / _PREFIT
        if file_sha256(path) != _PREFIT_SHA256:
            raise ValueError(f"unexpected combustion observer artifact hash for {path}")
        artifact = torch.load(path, map_location="cpu", weights_only=True)
        provenance = artifact["provenance"]
        validate_scalable_artifacts(artifact, provenance)
        self._bank = artifact["state_bank"]
        self._pool = shape_compute.LazyPooledShape.from_state_dict(artifact["shape_artifact"])
        if tuple(provenance["field_order"]) != _FIELDS:
            raise ValueError("unexpected combustion observer field order")
        if self._pool.domain != (_GRID_SHAPE, None, False) or self._pool.position is not None:
            raise ValueError("expected pooled persistence on the unmasked 32 x 128 lattice")
        self._bank["directions"] = self._bank["directions"].to(device=device, dtype=torch.float32)
        self.identity = {
            "field_order": list(_FIELDS),
            "input_units": "model_units",
            "normalizer_sha256": provenance["normalizer_sha256"],
            "prefit": {
                "path": _PREFIT.as_posix(),
                "sha256": _PREFIT_SHA256,
                "content_sha256": artifact["sha256"],
                "source_model": "DeepONet",
                "source_checkpoint_sha256": provenance["source_checkpoint_sha256"],
                "split": provenance["split"],
                "condition_count": len(provenance["sample_ids"]),
                "support_sha256": provenance["support_sha256"],
            },
            "state": {
                "paired": state_compute.PAIRED_VERSION,
                "conditional": state_compute.VERSION,
                "directions_sha256": self._bank["sha256"],
                "direction_count": len(self._bank["directions"]),
                "channel_weights": "uniform",
                "marginal_weight": 1.0,
                "mixed_weight": 1.0,
            },
            "shape": {
                "paired": shape_compute.PAIRED_VERSION,
                "conditional": shape_compute.VERSION,
                "sampling": SHAPE_SAMPLING_VERSION,
                "grid_shape": list(_GRID_SHAPE),
                "row_axis": 1,
                "column_axis": 0,
                "prefit_raster_mapping": "sparse_idw_then_physical_cell_overlap_v1",
                "smoothing_sigma": 0.0,
                "self_weight": 1.0,
                "mutual_weight": 1.0,
            },
        }

    def state(self, members, reference, mass):
        """Score the exact marginal and mixed State embedding with matched point masses."""
        mode = self._mode(members, reference)
        if mass.shape != reference.shape[1:2]:
            raise ValueError("State requires one point-mass vector shared across endpoints")
        with torch.autocast(device_type=members.device.type, enabled=False):
            result, _ = state_compute.score_family(
                members.float(), reference.detach().float(), mass, mass, self._bank, mode=mode
            )
        return result.scalar_loss

    def shape(self, members, reference, batch: QueryBatch):
        """Score sampled self and mutual persistence on a preprojected row-major lattice."""
        mode = self._mode(members, reference)
        height, width = _GRID_SHAPE
        if reference.shape[1] != height * width:
            raise ValueError("Shape requires a flattened 32 x 128 topology lattice")

        def raster(values):
            return values.transpose(1, 2).reshape(len(values), len(_FIELDS), height, width).float()

        with torch.autocast(device_type=members.device.type, enabled=False):
            values = self._pool.score(
                raster(members[0]),
                raster(members[1]) if mode == "conditional" else None,
                raster(reference.detach()),
                batch,
                mode=mode,
            )
        return (values["self"] + values["mutual"]).mean()

    @staticmethod
    def _mode(members, reference):
        if (
            members.ndim != 4
            or len(members) not in (1, 2)
            or members.shape[1:] != reference.shape
            or min(reference.shape[:2]) < 1
            or reference.shape[-1] != len(_FIELDS)
        ):
            raise ValueError("expected matched members [J,B,P,5], reference [B,P,5], and J=1 or J=2")
        return "paired" if len(members) == 1 else "conditional"
