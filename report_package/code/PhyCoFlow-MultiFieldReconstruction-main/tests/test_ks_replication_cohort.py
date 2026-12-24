"""A real weak four-source acquisition stops before any recipe calibration."""

import hashlib
import json
from pathlib import Path

from test_canonical_extension_post import source_experiment


def test_weak_source_cohort_prevents_all_post_preparation(tmp_path, monkeypatch):
    docs = Path(__file__).resolve().parents[3] / "docs/ks-residual-replication-v1"
    monkeypatch.syspath_prepend(str(docs))
    from cohort import prepare_cohort, run_cohort_source

    from cases.canonical_replication.ks_source import acquire_source
    from cases.canonical_residual.training import ResidualExperiment

    parent = source_experiment(tmp_path, temporal_ratio=2)
    configurations = []
    try:
        for seed in (143, 144, 145, 146):
            cfg = {k: v for k, v in parent.cfg.items() if k != "native_retention"}
            cfg.update(seed=seed, residual_native_retention=0.1)
            source = ResidualExperiment(cfg, parent.data, tmp_path / f"seed{seed}")
            acquire_source(source)
            path = tmp_path / f"cfg{seed}.json"
            path.write_text(
                json.dumps(
                    {
                        "training": cfg,
                        "output": str(source.output),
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
        result = prepare_cohort(configurations, {}, tmp_path / "cohort")
        assert result["state"] == "source_screen_failed"
        assert result["proceed"] is False
        gate = json.loads((tmp_path / "cohort/source_gate.json").read_text())
        assert len(gate["screen"]["sources"]) == 4
        assert gate["screen"]["failed_sources"]
        assert not list(tmp_path.glob("seed*/replication_post_v1"))
        import pytest

        with pytest.raises(ValueError, match="source screen"):
            run_cohort_source(configurations, {}, tmp_path / "cohort", 143)
        assert not list(tmp_path.glob("seed*/replication_post_v1"))
    finally:
        parent.data.close()
