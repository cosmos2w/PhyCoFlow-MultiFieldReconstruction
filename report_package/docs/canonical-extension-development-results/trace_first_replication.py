"""Trace the adverse first Brusselator replication; no reselection or model execution."""
import hashlib
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    out = Path(__file__).parent / "first-replication-v1"
    receipt = json.loads((out / "receipt.json").read_text())
    assert sha(out / "analysis.json") == receipt["analysis_sha256"]
    analysis = json.loads((out / "analysis.json").read_text())
    destination = out / "brusselator-trace"
    if destination.exists():
        raise FileExistsError("preserve the existing trace")
    inputs = {}

    def read(p):
        inputs[str(p)] = sha(p)
        return json.loads(p.read_text())

    root = Path("/scratch/zituoc/phycoflow-scaleup.lG3n7e/canonical_extension_sources_v1/brusselator")
    results = {}
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4), sharex=True, sharey=True, constrained_layout=True)
    for seed, ax in zip((142, 143), axes):
        run = root / f"seed{seed}"
        calibration = read(run / "post_v1/calibration.json")
        assert sha(run / "post_v1/calibration.json") == read(run / "post_v1/calibration.sha256.json")["sha256"]
        completion = read(run / "post_v1/B_w1/complete.json")
        history = read(run / "post_v1/B_w1/history.json")
        best = min(history, key=lambda v: v["validation_mse"])
        assert best["step"] == completion["selected_step"] and best["validation_mse"] == completion["best_validation_mse"]
        assert calibration["source_sha256"] == completion["source_sha256"]
        assert completion["source_sha256"] == read(run / "Base/complete.json")["best_sha256"]
        rms = {k: float(np.sqrt(np.mean([v["norms"][k]**2 for v in calibration["records"]]))) for k in ("Data", "B")}
        assert all(np.isclose(rms[k], calibration["rms_norms"][k], rtol=1e-12) for k in rms)
        assert np.isclose(calibration["scales"]["B"], rms["Data"] / rms["B"], rtol=1e-12)
        values = {}
        for arm in ("Data", "B"):
            status = read(run / "development_v1/status.json")
            path = Path(status["evaluations"][arm]["path"])
            assert sha(path) == status["evaluations"][arm]["sha256"]
            record = read(path)
            ids = sorted({r["trajectory_id"] for r in record["rows"]})
            values[arm] = np.array([np.mean([r["metrics"]["v_gradient_error"] for r in record["rows"] if r["trajectory_id"] == i]) for i in ids])
        delta = values["B"] - values["Data"]
        ratios = values["B"] / values["Data"]
        results[seed] = {"selected_step": completion["selected_step"], "spent_updates": completion["steps"],
                         "calibrated_B_scale": calibration["scales"]["B"], "lambda": completion["weight"],
                         "calibration_RMS": rms, "ICs_B_worse": int((delta > 0).sum()),
                         "IC_ids": ids, "Data_IC_means": values["Data"].tolist(), "B_IC_means": values["B"].tolist(),
                         "median_paired_ratio": float(np.median(ratios)),
                         "paired_ratio_range": [float(ratios.min()), float(ratios.max())]}
        ax.scatter(values["Data"], values["B"], color="#197B83", s=20, alpha=.75)
        ax.plot([0, 40], [0, 40], color="gray", ls="--", lw=1)
        ax.set(xlim=(0, 40), ylim=(0, 40), title=f"Source {seed}: B selected at {completion['selected_step']}", xlabel="Data: IC-average v-gradient error")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("B: IC-average v-gradient error")
    destination.mkdir()
    fig.savefig(destination / "paired_gradient.png", dpi=200)
    fig.savefig(destination / "paired_gradient.pdf")
    plt.close(fig)
    archive = destination / "inputs"
    archive.mkdir()
    for name, digest in inputs.items():
        assert sha(Path(name)) == digest
        shutil.copyfile(name, archive / (digest + ".json"))
    result = {"sources": results, "input_sha256": inputs, "analysis_sha256": receipt["analysis_sha256"],
              "confirmation_claim": False, "causal_mechanism_established": False,
              "source_code_sha256": sha(Path(__file__))}
    (destination / "trace.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({s: {k: v for k, v in r.items() if not k.endswith("means") and k != "IC_ids"} for s, r in results.items()}, indent=2))


if __name__ == "__main__":
    main()
