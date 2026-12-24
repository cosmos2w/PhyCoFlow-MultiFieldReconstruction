"""Authenticate the existing filtered source and seal one user-requested study."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT / "code/PhyCoFlow-MultiFieldReconstruction-main"
sys.path[:0] = [str(PROJECT), str(PROJECT / "src")]

from cases.canonical_extension.training import write_json
from cases.canonical_extension.training_data import CanonicalData
from cases.canonical_filtered.experiment import FilteredExperiment
from cases.filtered_matched.plan import build_search
from cases.filtered_matched.run import sha


def main():
    here = Path(__file__).resolve().parent
    destination = here / "execution-v1"
    if destination.exists():
        raise FileExistsError("Preserve the existing execution release")
    for name, count in (("engineering-tests.txt", 10), ("runner-tests.txt", 7)):
        log = (here / name).read_text()
        if (
            sum(line.startswith("PASSED ") for line in log.splitlines()) != count
            or "FAILED " in log
        ):
            raise ValueError("Completed engineering checks required: " + name)
    receipt_path = (
        ROOT
        / "docs/brusselator-filtered-source-preparation-v1/source-import-v1/receipt.json"
    )
    receipt = json.loads(receipt_path.read_text())
    source = Path(receipt["source_output"])
    if (source / "filtered_matched_v1").exists():
        raise FileExistsError("Preserve existing post-training outputs")
    if (
        receipt["imported_checkpoint_sha256"]
        != "13e6e1b64cf47c1df96923d10c47cb1b814387ecbcb464dd14df6bef7bb356af"
    ):
        raise ValueError("Wrong design source")
    files = dict(receipt["files"])
    audit_path = (
        ROOT / "docs/brusselator-filtered-source-preparation-v1/audit-plan-v1.json"
    )
    files.update(json.loads(audit_path.read_text())["files"])
    prior_release = (
        ROOT / "docs/brusselator-filtered-replication-v1/execution-v1/release.json"
    )
    files.update(json.loads(prior_release.read_text())["files"])
    for path, digest in files.items():
        if sha(path) != digest:
            raise ValueError("Historical input changed: " + path)
    cfg_path = ROOT / "docs/canonical-extension-source-v1/brusselator_seed142.json"
    cfg = json.loads(cfg_path.read_text())
    cfg["training"] = json.loads((source / "resolved_config.json").read_text())[
        "config"
    ]
    cfg["output"] = str(source)
    cfg["study"] = "brusselator_filtered_matched_v1"
    data = CanonicalData(**{**cfg["data"], "device": "cpu"})
    try:
        experiment = FilteredExperiment(cfg["training"], data, source)
        if experiment.config_hash != receipt["config_hash"]:
            raise ValueError("Filtered source configuration changed")
        model = experiment.load_model(source / "Base/best.pt")
        del model
        if [
            data.readers["validation"].trajectory_ids[i]
            for i in data.splits["validation"]
        ] != [str(i) for i in range(70192, 70224)]:
            raise ValueError("Source validation cohort changed")
    finally:
        data.close()
    for path, digest in receipt["files"].items():
        if sha(path) != digest:
            raise ValueError("Source preparation changed the frozen import")
    settings_path = ROOT / "docs/canonical-extension-source-v1/post_settings.json"
    settings = json.loads(settings_path.read_text())
    settings = {
        k: settings[k]
        for k in (
            "steps",
            "lr",
            "validate_every",
            "checkpoint_every",
            "calibration_batches",
            "auxiliary",
        )
    }
    for path in [
        receipt_path,
        audit_path,
        prior_release,
        cfg_path,
        settings_path,
        here / "protocol.md",
        Path(__file__),
        here / "engineering-tests.txt",
        here / "runner-tests.txt",
    ]:
        files[str(path)] = sha(path)
    for path in (PROJECT / "cases/filtered_matched").glob("*.py"):
        files[str(path)] = sha(path)
    for path in (PROJECT / "tests").glob("test_filtered_matched*.py"):
        files[str(path)] = sha(path)
    for path, digest in files.items():
        if sha(path) != digest:
            raise ValueError("Input changed while sealing: " + path)
    release = {
        "type": "brusselator_filtered_matched_v1",
        "source_config": cfg,
        "post_settings": settings,
        "plan": build_search(inactive_families=[]),
        "maximum_updates": 14700,
        "files": files,
        "resources": {
            "account": "cnteef",
            "partition": "gpu-h100",
            "h100": 1,
            "cpus": 12,
            "memory_gib": 125,
            "maximum_hours": 4,
        },
        "authorization": "User: OK, then go on and test the br test, just like the previous 2 cases.",
        "automatic_resubmission": False,
        "confirmation_claim": False,
    }
    destination.mkdir()
    release_path = destination / "release.json"
    write_json(release_path, release)
    digest = sha(release_path)
    shell = f"""#!/bin/bash
#SBATCH --job-name=phycoflow-br-post-v1
#SBATCH --account=cnteef
#SBATCH --partition=gpu-h100
#SBATCH --gres=gpu:h100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=125G
#SBATCH --time=04:00:00
#SBATCH --no-requeue
#SBATCH --chdir={PROJECT}
#SBATCH --output=/scratch/zituoc/phycoflow-scaleup.lG3n7e/br-filtered-matched-v1-%j.log
set -euo pipefail
exec {ROOT}/.venv/bin/python -u -m cases.filtered_matched.run --release {release_path} --release-sha256 {digest}
"""
    (destination / "run.sh").write_text(shell)
    write_json(
        destination / "preparation.json",
        {
            "release_sha256": digest,
            "files": len(files),
            "source_preserved": True,
            "source_config_hash": receipt["config_hash"],
            "candidates": 49,
            "maximum_updates": 14700,
            "run_script_sha256": sha(destination / "run.sh"),
            "job_submitted": False,
            "confirmation_claim": False,
        },
    )
    print(
        json.dumps(
            {"release": str(release_path), "sha256": digest, "inputs": len(files)}
        )
    )


if __name__ == "__main__":
    main()
