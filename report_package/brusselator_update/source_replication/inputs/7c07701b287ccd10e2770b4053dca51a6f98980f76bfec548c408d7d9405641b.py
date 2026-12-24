"""Exercise production-sized synthetic collection and the real incomplete boundary."""

import json
import tempfile
from pathlib import Path

from collect_replication import sha, write_report
from engineering_artifacts import fixture, write
from verify_replication import verify_report

HERE = Path(__file__).resolve().parent


def main():
    destination = HERE / "collection-engineering-v1.json"
    if destination.exists():
        raise FileExistsError("preserve existing engineering observation")
    root = Path(tempfile.mkdtemp(prefix="phycoflow-br-replication-"))
    plan, imports = fixture(root, trajectories=32)
    plan_path, imports_path = root / "plan.json", root / "imports.json"
    write(plan_path, plan)
    write(imports_path, imports)
    receipt = write_report(
        plan_path,
        imports_path,
        root / "report",
        plan_sha256=sha(plan_path),
        imports_sha256=sha(imports_path),
    )
    verified = verify_report(root / "report", receipt["analysis_sha256"])
    assert (
        verified["raw_rows"] == 4608
        and verified["means"] == 1650
        and verified["contrasts_with_intervals"] == 385
    )
    write(root / "report/independent-verification.json", verified)
    preparation = HERE / "preparation-v1"
    real_receipt = json.loads((preparation / "receipt.json").read_text())
    try:
        write_report(
            preparation / "plan.json",
            preparation / "imports.json",
            root / "real_report",
            plan_sha256=real_receipt["plan_sha256"],
            imports_sha256=real_receipt["imports_sha256"],
        )
    except FileNotFoundError as error:
        assert (
            "seed143/source_status.json" in str(error)
            and not (root / "real_report").exists()
        )
        boundary = str(error)
    else:
        raise AssertionError("real incomplete trial must not produce a report")
    inputs = [
        HERE / name
        for name in (
            "collect_replication.py",
            "verify_replication.py",
            "frozen_analysis.py",
            "engineering_artifacts.py",
            "engineering_check.py",
        )
    ]
    result = {
        "engineering_only": True,
        "synthetic_root": str(root),
        "verified": verified,
        "real_incomplete_boundary": boundary,
        "real_report_created": False,
        "new_model_runs": 0,
        "gpu_submissions": 0,
        "files": {str(p): sha(p) for p in inputs},
        "synthetic_report_receipt_sha256": sha(root / "report/receipt.json"),
        "synthetic_verification_sha256": sha(
            root / "report/independent-verification.json"
        ),
    }
    write(destination, result)
    print(
        json.dumps(
            {
                k: v
                for k, v in result.items()
                if k not in ("files", "real_incomplete_boundary")
            }
        )
    )


if __name__ == "__main__":
    main()
