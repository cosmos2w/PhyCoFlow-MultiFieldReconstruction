"""Train-only residual calibration; frozen canonical source machinery is reused."""

import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch

from cases.canonical_extension.data import file_sha256
from cases.canonical_extension.training import CanonicalExperiment, write_json
from cases.canonical_residual.model import KSResidualDiffusion, strong_conditioning


def residual_sources():
    project = Path(__file__).resolve().parents[2]
    paths = list(Path(__file__).parent.glob("*.py"))
    paths += list((project / "cases/canonical_extension").glob("*.py"))
    paths += [project / "cases/kolmogorov" / n for n in ("scale_model.py", "scale_metrics.py")]
    paths += list((project / "src/phycoflow_reconstruction").rglob("*.py"))
    return {str(p.relative_to(project)): p.read_text() for p in sorted(paths)}


def archive_hash(archive):
    return hashlib.sha256(json.dumps(archive, sort_keys=True).encode()).hexdigest()


@torch.no_grad()
def calibrate_residual_scale(data, output, *, batch_size=4):
    """Uncentered full-field RMS on every training IC, never held-out targets."""
    if data.case != "ks" or batch_size < 1:
        raise ValueError("residual calibration requires KS and positive batch size")
    output = Path(output)
    sources = residual_sources()
    identity = {
        "case": data.case,
        "split": "train",
        "training_ids": data.splits["train"],
        "dataset_sha256": data.dataset_sha256,
        "audit_sha256": data.audit_sha256,
        "normalizer_sha256": data.normalizer.digest(),
        "sensor_protocol": data.protocol.to_dict(),
        "batch_size": batch_size,
        "physical_times": data.times.cpu().double().tolist(),
        "source_code_hash": archive_hash(sources),
        "policy": "RMS(target - observation-only Fourier/cubic interpolation), no centering",
    }
    checksum = output.with_suffix(".sha256.json")
    archive_path = output.with_suffix(".sources.json")
    if output.exists():
        record = json.loads(output.read_text())
        if (
            not checksum.exists()
            or json.loads(checksum.read_text())["sha256"] != file_sha256(output)
            or record["identity"] != identity
            or not record["complete"]
            or not archive_path.exists()
            or archive_hash(json.loads(archive_path.read_text())) != identity["source_code_hash"]
        ):
            raise ValueError("residual calibration identity or checksum changed")
        return record
    geometry = SimpleNamespace(case="ks", num_fields=1)
    squared, count, sample_ids = 0.0, 0, []
    for batch in data.evaluation_batches("train", batch_size=batch_size):
        _, _, context = strong_conditioning(geometry, batch, data.times)
        field = context.flatten(2).transpose(1, 2)
        squared += float((field.double() - batch.target_fields.double()).square().sum())
        count += field.numel()
        sample_ids.extend(batch.sample_ids)
    if (
        not count
        or len(sample_ids) != len(data.splits["train"])
        or len(set(sample_ids)) != len(sample_ids)
    ):
        raise ValueError("complete distinct training-IC calibration required")
    scale = math.sqrt(squared / count)
    if not math.isfinite(scale) or scale <= 1e-12:
        raise ValueError("inactive or nonfinite residual scale; retain the interpolation control")
    record = {
        "complete": True,
        "identity": identity,
        "scale": scale,
        "squared_sum": squared,
        "count": count,
        "sample_ids": sample_ids,
    }
    write_json(archive_path, sources)
    write_json(output, record)
    write_json(checksum, {"sha256": file_sha256(output)})
    return record


class ResidualExperiment(CanonicalExperiment):
    """Reuse source/checkpoint/evaluation APIs with explicit residual-unit binding."""

    def __init__(self, cfg, data, output):
        coefficient = cfg["residual_native_retention"]
        if data.case != "ks" or not math.isfinite(coefficient) or coefficient < 0:
            raise ValueError("KS residual experiment requires a nonnegative finite retention")
        output = Path(output)
        resolved = output / "resolved_config.json"
        if (
            resolved.exists()
            and "residual_adapter" not in json.loads(resolved.read_text())["config"]
        ):
            raise ValueError("preserve the existing non-residual source identity")
        calibration_path = output / "residual_calibration.json"
        calibration = calibrate_residual_scale(data, calibration_path, batch_size=cfg["batch_size"])
        scale = calibration["scale"]
        # Native diffusion loss uses standardized residuals. Alignment reports
        # full-field MSE, so convert the retained native loss to those units.
        # This is s^2 * [residual_MSE + coefficient * native_loss], not the old
        # full-field-MSE + 0.1 * standardized-native-loss unit mismatch.
        settings = {
            **cfg,
            "native_retention": coefficient * scale**2,
            "residual_scale": scale,
            "residual_adapter": {
                "name": "KSResidualDiffusion_v1",
                "source_code_hash": calibration["identity"]["source_code_hash"],
                "calibration_sha256": file_sha256(calibration_path),
                "alignment_units": "full-field MSE + residual_native_retention * scale^2 * native_loss",
                "control": "observation-only Fourier-space/nonperiodic-cubic-time interpolation",
            },
        }
        super().__init__(settings, data, output)

    def make_model(self):
        torch.manual_seed(self.cfg["seed"])
        return KSResidualDiffusion(
            self.data.logical_shape,
            times=self.data.times,
            residual_scale=self.cfg["residual_scale"],
            **self.cfg["model"],
        ).to(self.data.device)
