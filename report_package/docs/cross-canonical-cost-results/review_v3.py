"""Reconcile the cost CSV and scheduler inventory independently of rendering."""
import csv
import hashlib
import json
import math
from pathlib import Path

BASE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    snapshot = BASE / "v3"
    report = snapshot / "report"
    allocation = BASE / "allocation-v3"
    for folder in (snapshot, report):
        receipt = json.loads((folder / "receipt.json").read_text())
        for name, digest in receipt["artifacts"].items():
            assert sha(folder / name) == digest, name
    rows = list(csv.DictReader((snapshot / "phases.csv").open()))
    assert len(rows) == len({Path(r["path"]).resolve() for r in rows}) == 674
    groups = list(csv.DictReader((snapshot / "summary.csv").open()))
    for group in groups:
        members = [r for r in rows if all(r[k] == group[k] for k in ("case", "category"))]
        assert len(members) == int(group["completed_runs"])
        assert sum(int(r["executed_updates"]) for r in members) == int(group["executed_updates"])
        assert sum(r["selected_zero"] == "True" for r in members) == int(group["selected_zero_runs"])
        assert math.isclose(sum(float(r["recorded_phase_seconds"]) for r in members), float(group["recorded_phase_seconds"]), rel_tol=1e-12)
    jobs = list(csv.DictReader((allocation / "sacct.psv").open(), delimiter="|"))
    assert {j["JobIDRaw"] for j in jobs} == {"18037781", "18104837", "18146153", "18146188"}
    assert all(j["State"] == "COMPLETED" and j["ExitCode"] == "0:0" for j in jobs)
    assert all("gres/gpu:h100=1" in j["AllocTRES"].split(",") for j in jobs)
    seconds = sum(int(j["ElapsedRaw"]) for j in jobs)
    a = json.loads((allocation / "analysis.json").read_text())
    assert seconds == 98227 and math.isclose(seconds / 3600, a["total_allocated_h100_hours"])
    noops = [r for r in rows if r["selected_zero"] == "True"]
    result = {
        "phase_count": len(rows), "recorded_phase_hours": sum(float(r["recorded_phase_seconds"]) for r in rows) / 3600,
        "selected_noops": len(noops), "noop_updates_spent": sum(int(r["executed_updates"]) for r in noops),
        "noop_phase_hours": sum(float(r["recorded_phase_seconds"]) for r in noops) / 3600,
        "allocated_h100_hours": seconds / 3600, "allocation_seconds": seconds,
        "analysis_sha256": sha(snapshot / "analysis.json"), "pdf_sha256": sha(report / "manuscript.pdf"),
        "allocation_analysis_sha256": sha(allocation / "analysis.json"), "allocation_raw_sha256": sha(allocation / "sacct.psv"),
        "review_script_sha256": sha(Path(__file__)), "visually_reviewed_pages": [1, 2, 3],
        "visual_result": "All pages inspected; tables, figure and text readable without clipping.",
        "limits": "Independent CSV/group and scheduler arithmetic; renderer separately reconciles raw phase records. Historical checkpoint observations retained. Allocation and phase times overlap; no full campaign cost claim."
    }
    target = report / "review-receipt.json"
    if target.exists():
        raise FileExistsError(target)
    target.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
