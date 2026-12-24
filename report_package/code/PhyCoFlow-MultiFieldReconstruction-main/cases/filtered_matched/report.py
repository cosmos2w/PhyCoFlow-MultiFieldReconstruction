"""Authenticate completed filtered post-training and save independent analysis."""

import csv
import hashlib
import json
import math
from pathlib import Path

from cases.filtered_matched.analysis import analyze
from cases.filtered_matched.collection import METRICS, collect_validation
from cases.filtered_matched.verify import verify_records


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def finish_report(output, lock):
    output = Path(output)
    status = json.loads((output / "execution-completion.json").read_text())
    names = {c["id"] for c in lock["plan"]["candidates"]}
    if status["phase"] != "all_candidates_complete" or set(status["completed_candidates"]) != names:
        raise ValueError("All candidate execution receipts required before analysis")
    release = json.loads((output / "execution-release.json").read_text())
    if sha(output / "execution-release.json") != status["release_sha256"]:
        raise ValueError("Completed execution release digest differs")
    inputs = dict(release["files"])
    for path, digest in inputs.items():
        if sha(path) != digest:
            raise ValueError("Released input changed: " + path)
    collected = collect_validation(lock)
    inputs.update(collected["inputs"])
    records, gates = {}, {}

    def read(path):
        inputs[str(path)] = sha(path)
        return json.loads(Path(path).read_text())

    records["Base"] = read(output / "validation/Base.json")
    if (
        read(output / "validation/Base.sha256.json")["sha256"]
        != inputs[str(output / "validation/Base.json")]
    ):
        raise ValueError("Frozen Base evaluation changed")
    for candidate in lock["plan"]["candidates"]:
        name, arm = candidate["id"], candidate["arm"]
        label = "Data" if arm == "Data" else f"{arm}_w{candidate['weight']:g}"
        child = output / f"lr{candidate['lr']:g}" / label
        evaluation_path = output / "validation" / f"{name}.json"
        records[name] = read(evaluation_path)
        gate = read(child / "memory_gate.json")
        if (
            gate["passed"] is not True
            or gate["optimizer_step"] != 1
            or gate["candidate"] != name
            or gate["job"] != status["job"]
            or gate["source_sha256"] != lock["source_sha256"]
            or gate["post_hash"] != collected["completions"][name]["post_hash"]
            or not 0 < gate["peak_allocated_bytes"] <= gate["total_device_bytes"] - 14 * 1024**3
        ):
            raise ValueError("Candidate memory gate changed")
        expected_receipt = {
            "complete_sha256": inputs[str(child / "complete.json")],
            "evaluation_sha256": inputs[str(evaluation_path)],
            "memory_gate_sha256": inputs[str(child / "memory_gate.json")],
        }
        if status["completed_candidates"][name] != expected_receipt:
            raise ValueError("Candidate execution receipt changed")
        gates[name] = gate
    for filename in (
        "execution-completion.json",
        "execution-release.json",
        "collection-lock.json",
        "activity_gate.json",
        "activity_gate.sha256.json",
        "calibration_timing.json",
        "candidate_timings.json",
        "runtime.json",
        "allocation.json",
    ):
        read(output / filename)
    activity = json.loads((output / "activity_gate.json").read_text())
    if (
        read(output / "activity_gate.sha256.json")["sha256"]
        != inputs[str(output / "activity_gate.json")]
        or activity["complete"] is not True
        or activity["inactive_families"]
        or activity["source_sha256"] != lock["source_sha256"]
    ):
        raise ValueError("Completed activity gate changed")
    for rate, digest in activity["calibrations"].items():
        path = output / f"lr{float(rate):g}" / "calibration.json"
        calibration = read(path)
        if sha(path) != digest or calibration["inactive_families"]:
            raise ValueError("Calibrated family activity changed")
    analysis_expected = {
        k: lock["expected_evaluation"][k]
        for k in ("case", "source_seed", "split", "trajectory_ids", "frames", "draws")
    }
    analysis = analyze(lock["plan"], records, analysis_expected)
    if analysis["selection"]["confirmation_claim"] or analysis["confirmation_claim"]:
        raise ValueError("Development scope changed")
    verified = verify_records(lock["plan"], analysis_expected, records, analysis)
    timings = json.loads((output / "candidate_timings.json").read_text())
    if set(timings) != names or any(
        not math.isfinite(t) or t < 0 for row in timings.values() for t in row.values()
    ):
        raise ValueError("Recorded candidate timings changed")
    costs = {
        "updates": sum(c["steps"] for c in collected["completions"].values()),
        "selected_noops": sum(c["noop"] for c in collected["completions"].values()),
        "training_phase_seconds": math.fsum(
            c["seconds"] for c in collected["completions"].values()
        ),
        "candidate_invocations": timings,
        "calibration": json.loads((output / "calibration_timing.json").read_text()),
        "limits": "Source acquisition is historical; phase/invocation/allocation timers overlap and must not be added.",
    }
    payload = {
        "complete": True,
        "engineering_only": release["source_config"]["data"].get("engineering_only", False),
        "release_sha256": status["release_sha256"],
        "allocation": status["job"],
        "plan": lock["plan"],
        "expected": analysis_expected,
        "analysis": analysis,
        "records": records,
        "completions": collected["completions"],
        "costs": costs,
        "inputs": inputs,
        "confirmation_claim": False,
        "source_screen": "Four-source acquisition comparison was uncertain for physical improvement; this post-training study does not retroactively pass it.",
    }
    payload["archives"] = {
        path: json.loads(Path(path).read_text()) for path in inputs if path.endswith(".json")
    }
    for path, digest in inputs.items():
        if sha(path) != digest:
            raise ValueError("Input changed while producing report")
    destination = output / "report-v1"
    destination.mkdir()
    analysis_path = destination / "analysis.json"
    analysis_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    verified.update(
        analysis_sha256=sha(analysis_path),
        verifier_sha256=sha(Path(__file__).with_name("verify.py")),
        source_seed=142,
        confirmation_claim=False,
    )
    (destination / "independent-verification.json").write_text(
        json.dumps(verified, indent=2) + "\n"
    )
    render(payload, destination)
    manifest = {p.name: sha(p) for p in destination.iterdir() if p.is_file()}
    (destination / "sha256.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return {
        "report": str(destination),
        "analysis_sha256": sha(analysis_path),
        "verification_sha256": sha(destination / "independent-verification.json"),
        "row_count": sum(len(r["rows"]) for r in records.values()),
        **verified,
    }


def render(payload, destination):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    analysis, costs = payload["analysis"], payload["costs"]
    with (destination / "candidates.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "candidate",
                "strategy",
                "arm",
                "lr",
                "weight",
                "mse_guard",
                "selected_step",
                "spent_updates",
                *METRICS,
            ]
        )
        for c in analysis["selection"]["candidates"]:
            complete = payload["completions"][c["id"]]
            writer.writerow(
                [
                    c["id"],
                    c["strategy"],
                    c["arm"],
                    c["lr"],
                    c["weight"],
                    c["mse_guard_passed"],
                    complete["selected_step"],
                    complete["steps"],
                    *[c["means"][m] for m in METRICS],
                ]
            )
    rows = [
        "# Filtered Brusselator matched post-training",
        "",
        "Single-source validation development; no confirmation claim. The source-acquisition physical advantage remains uncertain.",
        "",
        f"Completed {len(payload['completions'])} candidates and {costs['updates']} updates; retained {costs['selected_noops']} selected no-ops.",
        "",
        "| Selected role | Candidate | MSE | Native v-gradient error |",
        "|---|---|---:|---:|",
    ]
    for role, name in analysis["roles"].items():
        means = analysis["means"][name]
        rows.append(
            f"| {role} | {name} | {means['normalized_mse']:.6g} | {means['v_gradient_error']:.6g} |"
        )
    rows += [
        "",
        "![Selected physical effects](physical-effects.png)",
        "",
        "Intervals resample 32 paired ICs after averaging three frames and two draws; they omit strategy/checkpoint selection uncertainty, source variation and multiplicity.",
        "",
        "PDE uses privileged paired temporal derivatives. All methods use the identical fixed filter; targets and native evaluation metrics are unchanged.",
        "",
        "Candidate counts are equal for coherence and PDE; the search axes and compute costs differ. All 17 metrics and failed MSE safeguards are retained in JSON/CSV.",
    ]
    if payload["engineering_only"]:
        rows.insert(2, "**SYNTHETIC ENGINEERING FIXTURE — no scientific results.**")
    (destination / "README.md").write_text("\n".join(rows) + "\n")
    pairs = list(analysis["contrasts"])
    fig, ax = plt.subplots(figsize=(10, 5.5), layout="constrained")
    for i, pair in enumerate(pairs):
        metric = analysis["contrasts"][pair]["v_gradient_error"]
        value, interval = metric["relative_change_percent"], metric["relative_change_ci95_percent"]
        if value is not None and interval is not None:
            ax.plot(interval, [i, i], color="#287C8E", linewidth=2)
            ax.plot(value, i, "o", color="#173D51")
    ax.set_yticks(range(len(pairs)), [p.replace(" strategy", "") for p in pairs])
    ax.axvline(0, color="gray", linewidth=1)
    ax.set_xlabel("Native v-gradient error change (%) — negative favors left method")
    ax.set_title(
        "Synthetic engineering check"
        if payload["engineering_only"]
        else "Filtered Brusselator · source 142 · validation"
    )
    ax.invert_yaxis()
    fig.savefig(destination / "physical-effects.png", dpi=180)
    fig.savefig(destination / "physical-effects.pdf")
    plt.close(fig)
