"""Extend the immutable phase ledger by the completed KS/Brusselator trials."""

import csv
import hashlib
import json
import math
import shutil
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

FOLDER = Path(__file__).resolve().parent
DOCS = FOLDER.parent
ROOT = Path("/scratch/zituoc/phycoflow-scaleup.lG3n7e")


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    old = FOLDER / "v2"
    out = FOLDER / "v3"
    expected = "a71f468b2079a94aa8f5d4dcd87d9983f0892b37ac3ab23dd0828eb2accfbc5d"
    if sha(old / "analysis.json") != expected:
        raise ValueError("earlier cost snapshot changed")
    a = json.loads((old / "analysis.json").read_text())
    if len(a["completed_phases"]) != 622 or a["pending_declared_phases"]:
        raise ValueError("require the complete earlier inventory")
    for value in a["inputs"].values():
        if sha(old / value["copy"]) != value["sha256"]:
            raise ValueError("old provenance changed")
    ks_path = DOCS / "ks-residual-matched-post-results/source142-v1/analysis.json"
    br_path = DOCS / "brusselator-sampler-results/source142-v1/analysis.json"
    if (
        sha(ks_path)
        != "32a42f39e0aa6008abe04e1b1f48332a5058acce934cd7597e85a9df53a65ed7"
        or sha(br_path)
        != "ebf5aef0b770e3c18823e79154510747d7c0c352ea2701c322de865097bcee85"
    ):
        raise ValueError("completed new study changed")
    ks, br = json.loads(ks_path.read_text()), json.loads(br_path.read_text())
    out.mkdir(exist_ok=False)
    shutil.copytree(old / "provenance", out / "provenance")
    start = datetime.now(timezone.utc).isoformat()

    def archive(path, digest=None):
        value = sha(path)
        if digest is not None and digest != value:
            raise ValueError("new cost input changed: " + str(path))
        copy = Path("provenance") / (value + ".json")
        shutil.copyfile(path, out / copy)
        a["inputs"][str(path)] = {"sha256": value, "copy": str(copy)}
        return json.loads(path.read_text())

    archive(ks_path)
    archive(br_path)
    new_rows = []

    def add(path, case, category, source_root, budget, digest):
        value = archive(path, digest)
        if (
            value.get("complete") is not True
            or value["steps"] != budget
            or not 0 <= value["selected_step"] <= budget
            or not math.isfinite(value["seconds"])
            or value["seconds"] < 0
        ):
            raise ValueError("invalid completed phase")
        checkpoint = path.parent / "best.pt"
        if sha(checkpoint) != value["best_sha256"]:
            raise ValueError("completed checkpoint changed")
        new_rows.append(
            {
                "path": str(path),
                "case": case,
                "source_seed": 142,
                "category": category,
                "profile": str(path.parent.relative_to(source_root)),
                "executed_updates": budget,
                "selected_update": value["selected_step"],
                "selected_zero": value["selected_step"] == 0,
                "recorded_phase_seconds": value["seconds"],
                "checkpoint_sha256": value["best_sha256"],
                "checkpoint_authentication": "stored completion digest matched",
            }
        )

    paths = [
        Path(path)
        for path in ks["inputs"]
        if "matched_post_v1" in path and path.endswith("complete.json")
    ]
    if len(paths) != 49:
        raise ValueError("require all 49 KS candidate phases")
    for path in sorted(paths):
        add(
            path,
            "ks_residual",
            "direct_posttraining",
            ROOT / "ks_residual_source_v1/seed142",
            300,
            ks["inputs"][str(path)],
        )
    if not math.isclose(
        sum(row["recorded_phase_seconds"] for row in new_rows),
        ks["costs"]["candidate_phase_seconds"],
        rel_tol=1e-12,
    ):
        raise ValueError("KS phase total differs from verified report")
    for name, budget in (
        ("Align32", 1500),
        ("Align8_updates", 1500),
        ("Align8_calls", 5500),
    ):
        source = ROOT / "brusselator_sampler_alignment_v1"
        path = source / name / "alignment_v1/Data/complete.json"
        add(
            path,
            "brusselator",
            "source_acquisition",
            source,
            budget,
            br["input_sha256"][str(path)],
        )
        if (
            new_rows[-1]["recorded_phase_seconds"]
            != br["costs"][name]["recorded_training_seconds"]
        ):
            raise ValueError("sampler phase differs from verified report")
    rows = a["completed_phases"] + new_rows
    if (
        len(rows) != 674
        or len({str(Path(row["path"]).resolve()) for row in rows}) != 674
    ):
        raise ValueError("phase inventory has duplicates or omissions")
    grouped = defaultdict(
        lambda: {
            "completed_runs": 0,
            "executed_updates": 0,
            "selected_zero_runs": 0,
            "recorded_phase_seconds": 0.0,
        }
    )
    for row in rows:
        group = grouped[row["case"], row["category"]]
        group["completed_runs"] += 1
        group["executed_updates"] += row["executed_updates"]
        group["selected_zero_runs"] += row["selected_zero"]
        group["recorded_phase_seconds"] += row["recorded_phase_seconds"]
    summary = [
        {"case": case, "category": category, **value}
        for (case, category), value in sorted(grouped.items())
    ]
    a.update(
        completed_phases=rows,
        summary=summary,
        parent_snapshot_sha256=expected,
        added_phases=52,
        scope=a["scope"]
        + " Added 49 KS residual matched-search phases and three Brusselator source-alignment phases; zero-update imports add no training phase.",
        observation_started_utc=start,
        observation_finished_utc=datetime.now(timezone.utc).isoformat(),
    )
    for name, values in (
        ("phases", rows),
        ("teacher_routes", a["teacher_routes"]),
        ("summary", summary),
    ):
        with (out / f"{name}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
    (out / "analysis.json").write_text(json.dumps(a, indent=2) + "\n")
    shutil.copyfile(__file__, out / "extend_v3.py")
    receipt = {
        "analysis_sha256": sha(out / "analysis.json"),
        "collector_sha256": sha(Path(__file__)),
        "artifacts": {p.name: sha(p) for p in out.glob("*.csv")},
        "completed_phase_count": 674,
        "pending_declared_phase_count": 0,
        "campaign_complete": True,
    }
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(
        json.dumps(
            {
                "completed_phases": len(rows),
                "recorded_phase_hours": sum(r["recorded_phase_seconds"] for r in rows)
                / 3600,
                "new_phases": len(new_rows),
            }
        )
    )


if __name__ == "__main__":
    main()
