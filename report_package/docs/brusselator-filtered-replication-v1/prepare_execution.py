"""Seal the checked single-allocation executable; never submit a scheduler job."""

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def main():
    out = HERE / "execution-v1"
    if out.exists():
        raise FileExistsError("preserve sealed execution release")
    preparation = HERE / "preparation-v1"
    prior = json.loads((preparation / "receipt.json").read_text())
    plan_path, imports_path = preparation / "plan.json", preparation / "imports.json"
    assert (
        sha(plan_path) == prior["plan_sha256"]
        and sha(imports_path) == prior["imports_sha256"]
    )
    plan, imports = (
        json.loads(plan_path.read_text()),
        json.loads(imports_path.read_text()),
    )
    files = plan["files"].copy()
    engineering = json.loads((HERE / "collection-engineering-v1.json").read_text())
    assert (
        engineering["engineering_only"] and engineering["verified"]["raw_rows"] == 4608
    )
    assert (
        engineering["verified"]["contrasts_with_intervals"] == 385
        and not engineering["real_report_created"]
    )
    files.update(engineering["files"])
    names = (
        "launch.py",
        "test_launch.py",
        "collect_replication.py",
        "test_collect_replication.py",
        "verify_replication.py",
        "test_verify_replication.py",
        "frozen_analysis.py",
        "test_frozen_analysis.py",
        "collection-engineering-v1.json",
        "preparation-review-v1.json",
        "prepare_execution.py",
    )
    for path in [
        plan_path,
        imports_path,
        preparation / "receipt.json",
        *[HERE / n for n in names],
    ]:
        files[str(path)] = sha(path)
    for record in imports:
        raw = Path(plan["output"]) / f"seed{record['seed']}/raw"
        assert sha(raw / "Base/best.pt") == record["imported_checkpoint_sha256"]
        assert sha(raw / "Base/complete.json") == record["imported_completion_sha256"]
        assert not (raw / "alignment_v1").exists()
        for path in (
            raw / "Base/best.pt",
            raw / "Base/complete.json",
            raw / "resolved_config.json",
            raw / "sources.json",
        ):
            files[str(path)] = sha(path)
    for path, expected in files.items():
        if sha(path) != expected:
            raise ValueError("prepared execution input changed: " + path)
    release = {
        "type": "brusselator_filtered_replication_execution_v1",
        "plan": str(plan_path),
        "imports": str(imports_path),
        "plan_digest": digest(plan),
        "imports_digest": digest(imports),
        "files": files,
        "resources": plan["proposed_allocation"],
        "maximum_updates": 22000,
        "automatic_submission": False,
        "automatic_resubmission": False,
        "requires_new_resource_authorization": True,
        "confirmation_claim": False,
    }
    out.mkdir()
    write(out / "release.json", release)
    release_sha = sha(out / "release.json")
    launcher = HERE / "launch.py"
    launcher_sha = sha(launcher)
    script = f'''#!/bin/bash
#SBATCH --job-name=phycoflow-br-filtered-v1
#SBATCH --account=cnteef
#SBATCH --partition=gpu-h100
#SBATCH --gres=gpu:h100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=125G
#SBATCH --time=04:00:00
#SBATCH --no-requeue
#SBATCH --chdir={ROOT}/code/PhyCoFlow-MultiFieldReconstruction-main
#SBATCH --output=/scratch/zituoc/phycoflow-scaleup.lG3n7e/br-filtered-replication-v1-%j.log
set -euo pipefail
exec {ROOT}/.venv/bin/python -u -c '
import hashlib, runpy, sys
from pathlib import Path
p = Path("{launcher}")
if hashlib.sha256(p.read_bytes()).hexdigest() != "{launcher_sha}":
    raise RuntimeError("replication launcher changed")
sys.argv = [str(p), "--release", "{out / "release.json"}", "--release-sha256", "{release_sha}"]
runpy.run_path(str(p), run_name="__main__")
'
'''
    (out / "run.sh").write_text(script)
    write(
        out / "submission-plan.json",
        {
            "command": ["sbatch", "--parsable", str(out / "run.sh")],
            "script_sha256": sha(out / "run.sh"),
            "release_sha256": release_sha,
            "launcher_sha256": launcher_sha,
            "sources": [143, 144, 145, 146],
            "source142_excluded_from_primary": True,
            "resources": plan["proposed_allocation"],
            "maximum_updates": 22000,
            "submitted": False,
            "requires_new_resource_authorization": True,
        },
    )
    print(
        json.dumps(
            {
                "release_sha256": release_sha,
                "script_sha256": sha(out / "run.sh"),
                "inputs": len(files),
                "submitted": False,
            }
        )
    )


if __name__ == "__main__":
    main()
