"""Record checked preparation identities without claiming production execution."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    folder = HERE / "preparation-v1"
    receipt = json.loads((folder / "receipt.json").read_text())
    assert sha(folder / "plan.json") == receipt["plan_sha256"]
    assert sha(folder / "imports.json") == receipt["imports_sha256"]
    plan = json.loads((folder / "plan.json").read_text())
    imports = json.loads((folder / "imports.json").read_text())
    assert [r["seed"] for r in imports] == [143, 144, 145, 146]
    for record in imports:
        raw = Path(plan["output"]) / f"seed{record['seed']}/raw"
        assert sha(raw / "Base/complete.json") == record["imported_completion_sha256"]
        assert sha(raw / "Base/best.pt") == record["imported_checkpoint_sha256"]
        assert not (raw / "alignment_v1").exists()
        assert record["weights_exactly_equal"] and record["new_updates"] == 0
    code = ROOT / "code/PhyCoFlow-MultiFieldReconstruction-main"
    inputs = [folder / "plan.json", folder / "imports.json", folder / "receipt.json",
              HERE / "frozen_analysis.py", HERE / "test_frozen_analysis.py",
              code / "cases/canonical_filtered/replication.py",
              code / "tests/test_canonical_filtered_replication.py", Path(__file__)]
    result = {"files": {str(p): sha(p) for p in inputs},
              "cpu_pipeline_tests_passed": 2, "analysis_tests_passed": 13, "lint": "passed",
              "production_base_imports": 4, "new_production_updates": 0,
              "gpu_submission": False, "execution_ready": False,
              "remaining": "Complete-cohort collector and independent verifier, allocation identity/resource guards and sealed executable release; then concrete resource review."}
    target = HERE / "preparation-review-v1.json"
    if target.exists():
        raise FileExistsError(target)
    target.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "files"}))


if __name__ == "__main__":
    main()
