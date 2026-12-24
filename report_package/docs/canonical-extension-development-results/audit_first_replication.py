"""Audit completed seeds 142/143; retain per-source means without interim selection."""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import h5py
import numpy as np

WORK = Path(__file__).resolve().parents[2]
CODE = WORK / "code/PhyCoFlow-MultiFieldReconstruction-main"
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / "src"))
from cases.canonical_extension.analysis import evaluation_means
from cases.canonical_extension.development_report import load_cohorts
from cases.canonical_extension.supplement_report import load_supplement


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    root = Path("/scratch/zituoc/phycoflow-scaleup.lG3n7e")
    source = root / "canonical_extension_sources_v1"
    selections = root / "canonical_extension_selections_v1"
    out = Path(__file__).parent / "first-replication-v1"
    if out.exists():
        raise FileExistsError("preserve the replication snapshot")
    cohorts = load_cohorts(source, selections, cases=("ks", "brusselator"), seeds=(142, 143))
    supplementary, inputs, _ = load_supplement(source, cohorts, (142, 143))
    inputs[str(Path(__file__).resolve())] = sha(__file__)
    result = {"source_seeds": [142, 143], "planned_source_seeds": [142, 143, 144, 145, 146],
              "cohort_complete": False, "confirmation_claim": False, "new_selection_performed": False,
              "scope": "first fixed-weight source replication; per-source development-test means only",
              "cases": {}, "input_sha256": inputs}
    total_rows = 0
    for case, cohort in cohorts.items():
        selected = cohort["selection"]["selection"]
        selection_path = selections / f"{case}.json"
        inputs[str(selection_path)] = sha(selection_path)
        filter_path = root / "canonical_extension_supplement_selections_v1" / f"{case}.json"
        inputs[str(filter_path)] = sha(filter_path)
        assert sha(filter_path) == json.loads(filter_path.with_suffix(".sha256.json").read_text())["sha256"]
        primary = selected["primary_metric"]
        chosen = selected["primary_candidate"]
        entry = {"frozen_primary_candidate": chosen, "primary_metric": primary,
                 "per_source": {}, "coverage": {}, "selected_steps": {}}
        for seed in (142, 143):
            run = source / case / f"seed{seed}"
            resolved = cohort["resolved"][seed]
            inputs[str(run / "resolved_config.json")] = sha(run / "resolved_config.json")
            cfg_hash = hashlib.sha256(json.dumps(resolved, sort_keys=True).encode()).hexdigest()
            cfg = json.loads((WORK / f"docs/canonical-extension-source-v1/{case}_seed{seed}.json").read_text())
            with h5py.File(cfg["data"]["path"], "r") as f:
                indices = f["splits/test"][:].tolist()
                assert indices == resolved["splits"]["test"]
                ids = [str(int(f["trajectory_id"][i])) for i in indices]
            assert len(ids) == len(set(ids)) == 32
            frames = [None] if case == "ks" else [1, 120, 239]
            expected = {(seed, i, f, d) for i in ids for f in frames for d in (0, 1)}
            means = {}
            entry["coverage"][seed], entry["selected_steps"][seed] = {}, {}
            for kind, records in (("primary", cohort["records"]), ("supplement", supplementary[case])):
                status_path = run / ("development_v1" if kind == "primary" else "supplement_v1") / "status.json"
                status = json.loads(status_path.read_text())
                assert status["complete"] is True and status["source_seed"] == seed
                inputs[str(status_path)] = sha(status_path)
                if kind == "primary":
                    assert set(status["evaluations"]) == set(selected["arms"]) | {"Interpolation", "Native", "Base", "Data"}
                else:
                    assert status["filter_selection_sha256"] == sha(filter_path)
                means[kind] = {}
                for arm, series in records.items():
                    record, = [r for r in series if r["identity"]["source_seed"] == seed]
                    ident = record["identity"]
                    cells = {(r["source_seed"], r["trajectory_id"], r["frame"], r["draw"]) for r in record["rows"]}
                    assert cells == expected and len(record["rows"]) == len(expected)
                    assert ident["trajectory_ids"] == ids and ident["frames"] == frames and ident["draws"] == 2
                    assert ident["config_hash"] == cfg_hash and ident["dataset_sha256"] == resolved["dataset_sha256"]
                    assert ident["normalization_sha256"] == resolved["normalizer"]
                    assert ident["sensor_protocol"] == resolved["sensor_protocol"] and ident["sampling_steps"] == 8
                    assert all(np.isfinite(v) for r in record["rows"] for v in r["metrics"].values())
                    label = ident["checkpoint"]
                    if kind == "primary":
                        expected_label = ("Interpolation" if arm == "Interpolation" else
                                          f"{arm}/best.pt" if arm in {"Native", "Base"} else
                                          "post_v1/Data/best.pt" if arm == "Data" else
                                          f"post_v1/{arm}_w{selected['arms'][arm]['weight']:g}/best.pt")
                        assert label == expected_label, (case, seed, arm, label, expected_label)
                    if ident["checkpoint_sha256"] is not None:
                        checkpoint = run / label
                        assert sha(checkpoint) == ident["checkpoint_sha256"]
                        complete_path = checkpoint.parent / "complete.json"
                        complete = json.loads(complete_path.read_text())
                        assert complete["complete"] is True and complete["best_sha256"] == ident["checkpoint_sha256"]
                        assert complete["selected_step"] == ident["selected_step"]
                        inputs[str(complete_path)] = sha(complete_path)
                        inputs[str(checkpoint)] = ident["checkpoint_sha256"]
                    path = status["evaluations"][arm]["path"]
                    inputs[path] = status["evaluations"][arm]["sha256"]
                    means[kind][arm] = evaluation_means(record)
                    entry["coverage"][seed][f"{kind}/{arm}"] = len(expected)
                    entry["selected_steps"][seed][f"{kind}/{arm}"] = ident["selected_step"]
                    total_rows += len(expected)
            # Raw supplementary replay must reproduce every primary metric.
            for arm in means["supplement"]:
                if arm in means["primary"]:
                    for metric, value in means["primary"][arm].items():
                        assert np.isclose(value, means["supplement"][arm][metric], rtol=1e-12, atol=1e-14)
            contrasts = {}
            for ref in ("Data", "PDE", "Data+Smoothing"):
                baseline = means["primary"].get(ref, means["supplement"].get(ref))
                contrasts[ref] = {metric: means["primary"][chosen][metric] / baseline[metric] - 1
                                  for metric in ("normalized_mse", primary)}
            entry["per_source"][seed] = {"means": means, "frozen_candidate_relative_change": contrasts}
        result["cases"][case] = entry
    result["verified_evaluation_rows"] = total_rows
    out.mkdir()
    archive = out / "inputs"
    archive.mkdir()
    copies = {}
    for path, digest in inputs.items():
        assert sha(path) == digest
        if Path(path).suffix not in {".pt", ".npz"}:
            dest = archive / (digest + Path(path).suffix)
            shutil.copyfile(path, dest)
            assert sha(dest) == digest
            copies[path] = str(dest.relative_to(out))
    result["input_copies"] = copies
    result["limitations"] = ["two of five source seeds; no interim reselection or pooled inference",
                             "same 32 development-test ICs across source seeds, not 64 independent ICs",
                             "old 21 coherence versus 3 PDE strategy search opportunities",
                             "dataset bytes not rehashed here; IDs read from source-pinned dataset paths",
                             "no model rerun; numeric means recomputed from authenticated evaluation rows"]
    (out / "analysis.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    receipt = {"analysis_sha256": sha(out / "analysis.json"), "verified_evaluation_rows": total_rows,
               "input_artifacts": len(inputs), "copied_artifacts": len(copies), "confirmation_claim": False}
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"receipt": receipt, "contrasts": {c: {s: e["frozen_candidate_relative_change"] for s, e in v["per_source"].items()} for c, v in result["cases"].items()}}, indent=2))


if __name__ == "__main__":
    main()
