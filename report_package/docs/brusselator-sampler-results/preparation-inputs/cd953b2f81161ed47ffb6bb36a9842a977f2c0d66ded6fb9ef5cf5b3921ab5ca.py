"""Render the complete fixed sampler comparison; no training or submission."""

import argparse
import csv
import json
import shutil
from pathlib import Path

from analysis import ARMS, ENDPOINTS, METRICS
from collect import collect, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if sha(args.plan) != args.plan_sha256:
        raise ValueError("report plan checksum mismatch")
    if args.output.exists():
        raise FileExistsError("preserve prior report")
    plan = json.loads(args.plan.read_text())
    result = collect(plan)
    out = args.output
    out.mkdir(parents=True)
    inputs = out / "inputs"
    inputs.mkdir()
    copies = {}
    for path, digest in result["input_sha256"].items():
        if Path(path).suffix not in {".pt", ".npz", ".h5"}:
            destination = inputs / (digest + Path(path).suffix)
            shutil.copyfile(path, destination)
            if sha(destination) != digest:
                raise ValueError("input changed during archival")
            copies[path] = str(destination.relative_to(out))
    result["input_copies"] = copies
    result["plan_sha256"] = args.plan_sha256
    result["report_source"] = {
        name: sha(Path(__file__).with_name(name))
        for name in ("analysis.py", "collect.py", "report.py")
    }
    code = out / "report-code"
    code.mkdir()
    for name in result["report_source"]:
        shutil.copyfile(Path(__file__).with_name(name), code / name)
    shutil.copyfile(args.plan, out / "plan.json")
    (out / "analysis.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    a = result["analysis"]
    with (out / "metrics.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(["arm", *METRICS])
        for arm in ARMS:
            writer.writerow([arm, *[a["means"][arm][m] for m in METRICS]])
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    arms = [arm for arm in ARMS if arm != "Frozen8_replay"]
    fig, axes = plt.subplots(
        1, 2, figsize=(10, 5), sharey=True, constrained_layout=True
    )
    for ax, metric, label in zip(
        axes, ENDPOINTS, ("Normalized MSE", "Native v-gradient error")
    ):
        ax.barh(
            arms,
            [a["means"][arm][metric] for arm in arms],
            color=[
                "#176B77"
                if arm == "Align32"
                else "#8CB5AE"
                if "Smoothing" in arm
                else "#8794A1"
                for arm in arms
            ],
        )
        ax.set_xlabel(label)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].invert_yaxis()
    fig.suptitle("Brusselator sampler trial — one-source validation means")
    fig.savefig(out / "native_endpoints.png", dpi=200)
    fig.savefig(out / "native_endpoints.pdf")
    plt.close(fig)
    paragraphs = [
        "# Brusselator sampler-alignment validation trial",
        "All three declared adaptation budgets and their full validation cohorts are complete. This is source-development evidence from one selected source, not fresh confirmation or coherence/PDE post-training evidence.",
        "![Native endpoints](native_endpoints.png)",
        "Each mean averages three frames and two draws within each of 32 validation ICs. The second identical Frozen8 replay was verified exactly and is omitted from the plot. All 55 native/common-band metrics remain in metrics.csv and analysis.json.",
        "| Prospective screen | Mean ordering | Apparent advantage uncertain |",
        "|---|---|---|",
    ]
    for name, value in a["screens"].items():
        paragraphs.append(
            f"| {name.replace('_', ' ')} | {'pass' if value['mean_order_passed'] else 'fail'} | {value['apparent_advantage_uncertain']} |"
        )
    paragraphs += [
        "",
        "Alignment requires strictly lower native v-gradient error and no higher MSE than both Frozen32 and Align8_updates. The training-call screen applies that ordering separately against Align8_calls. Raw-source competitiveness requires no higher MSE or v-gradient error than archived Data+Smoothing32. Smoothed outputs do not replace raw Align32 in any screen.",
        "Paired IC-bootstrap differences and 95% intervals use 10,000 resamples, seed 20260908. Apparent advantages with an endpoint interval including zero are labelled uncertain. Intervals condition on the selected source and omit checkpoint-selection and source-replication uncertainty. A passed mean ordering does not automatically promote a source.",
        "| Arm | Spent updates | Selected update | No-op | Recorded training seconds | Training batch forward calls | Denoiser calls / IC |",
        "|---|---:|---:|---|---:|---:|---:|",
    ]
    for arm, c in result["costs"].items():
        paragraphs.append(
            f"| {arm} | {c['spent_updates']} | {c['selected_step']} | {c['noop']} | {c['recorded_training_seconds']:.2f} | {c['training_batch_forward_calls']} | {c['denoiser_calls_per_IC_two_draws_three_frames']} |"
        )
    paragraphs += [
        "",
        "The forward-call match excludes backward work, validation, optimizer steps and elapsed time. The eight-step 5,500-update arm has 23 selection checkpoints, versus seven in each 1,500-update arm. Recorded training timers exclude some setup, evaluation and interrupted work; the last invocation duration excludes the separate pilot. Immutable invocation events, source acquisition references and no-op costs are retained. These are not full campaign costs or controlled inference latency measurements.",
        "The archived smoothing control has its distinct previous 300-update Data adaptation. New frozen imports have zero additional source updates. PDE diagnostics use privileged paired temporal derivatives; common-band residuals retain reference floors and cannot replace failed native endpoints. Sensor restoration follows the model contract and engineering checks; this evaluator does not save a separate measured observation-error column.",
        "Further source replication, training-gradient audit, matched post-training and fresh confirmation require the later recorded protocols. No new method selection, margin or automatic allocation follows from this report.",
    ]
    (out / "manuscript.md").write_text(
        "\n\n".join(paragraphs[:4]) + "\n\n" + "\n".join(paragraphs[4:]) + "\n"
    )
    receipt = {
        "collection_complete": True,
        "visual_inspection": "pending",
        "confirmation_claim": False,
        "artifacts": {
            str(p.relative_to(out)): sha(p) for p in out.rglob("*") if p.is_file()
        },
    }
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"output": str(out), "screens": a["screens"]}))


if __name__ == "__main__":
    main()
