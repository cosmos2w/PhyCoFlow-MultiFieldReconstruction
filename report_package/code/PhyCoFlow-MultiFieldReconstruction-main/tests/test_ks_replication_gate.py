"""Authenticate a four-source engineering acquisition before its source gate."""

import hashlib
import json
import runpy
from pathlib import Path

import pytest
import torch


def test_real_four_source_gate_authenticates_phases_and_rejects_incomplete_cohort(tmp_path):
    from test_canonical_extension_post import source_experiment

    from cases.canonical_replication.ks_source import acquire_source
    from cases.canonical_residual.training import ResidualExperiment

    workspace = Path(__file__).resolve().parents[3]
    collect_gate = runpy.run_path(
        str(workspace / "docs/ks-residual-replication-v1/source_gate.py")
    )["collect_gate"]
    parent = source_experiment(tmp_path, temporal_ratio=2)
    configurations = []
    for seed in (143, 144, 145, 146):
        cfg = {k: v for k, v in parent.cfg.items() if k != "native_retention"}
        cfg.update(seed=seed, residual_native_retention=0.1)
        source = ResidualExperiment(cfg, parent.data, tmp_path / f"seed{seed}")
        acquire_source(source)
        path = tmp_path / f"cfg{seed}.json"
        path.write_text(
            json.dumps(
                {
                    "output": str(source.output),
                    "training": cfg,
                    "data": {
                        "path": str(parent.data.path),
                        "case": "ks",
                        "temporal_ratio": 2,
                        "engineering_only": True,
                    },
                }
            )
        )
        configurations.append(
            {
                "seed": seed,
                "path": str(path),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    result = collect_gate(configurations)
    assert set(result["screen"]["sources"]) == {"143", "144", "145", "146"}
    assert result["engineering_only"] is True
    assert result["row_count"] == 24
    assert all(
        result["source_identities"][str(s)]["source_updates"] == 2 for s in (143, 144, 145, 146)
    )

    # A completion JSON alone must not certify an interrupted optimizer budget.
    resume = tmp_path / "seed143/Base/resume.pt"
    saved = resume.read_bytes()
    state = torch.load(resume, map_location="cpu", weights_only=False)
    state["step"] = 0
    torch.save(state, resume)
    with pytest.raises(ValueError, match="optimizer completion"):
        collect_gate(configurations)
    resume.write_bytes(saved)

    # Re-sealing an evaluation must not permit a different checkpoint/sampler.
    root = tmp_path / "seed143"
    evaluation = root / "validation_v1/Base.json"
    sidecar = evaluation.with_suffix(".sha256.json")
    status_path = root / "source_status.json"
    acquisition_path = root / "acquisition_status.json"
    originals = {p: p.read_bytes() for p in (evaluation, sidecar, status_path, acquisition_path)}
    value = json.loads(evaluation.read_text())
    value["identity"]["sampling_steps"] += 1
    evaluation.write_text(json.dumps(value))
    sidecar.write_text(json.dumps({"sha256": hashlib.sha256(evaluation.read_bytes()).hexdigest()}))
    status = json.loads(status_path.read_text())
    status["evaluations"]["Base"] = value
    status_path.write_text(json.dumps(status))
    acquisition = json.loads(acquisition_path.read_text())
    acquisition["source_status_sha256"] = hashlib.sha256(status_path.read_bytes()).hexdigest()
    acquisition_path.write_text(json.dumps(acquisition))
    with pytest.raises(ValueError, match="evaluation identity"):
        collect_gate(configurations)
    for path, content in originals.items():
        path.write_bytes(content)

    missing = tmp_path / "seed146/source_status.json"
    missing.unlink()
    with pytest.raises(FileNotFoundError, match="seed146/source_status.json"):
        collect_gate(configurations)
    parent.data.close()
