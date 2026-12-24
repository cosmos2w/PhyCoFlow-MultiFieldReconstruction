"""Authenticate a completed development cohort without computing performance contrasts."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import h5py
import numpy as np

WORK = Path(__file__).resolve().parents[2]
CODE = WORK / "code/PhyCoFlow-MultiFieldReconstruction-main"
sys.path[:0] = [str(CODE), str(CODE / "src")]
from cases.canonical_extension.development_report import load_cohorts
from cases.canonical_extension.supplement_report import load_supplement


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True, choices=range(142, 147))
    parser.add_argument("--cases", nargs="+", choices=("ks", "brusselator"),
                        default=["ks", "brusselator"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("preserve the existing verification record")
    root = Path("/scratch/zituoc/phycoflow-scaleup.lG3n7e")
    sources = root / "canonical_extension_sources_v1"
    selections = root / "canonical_extension_selections_v1"
    # Require both phases before loading outcomes or creating any output.
    for case in args.cases:
        for phase in ("development_v1", "supplement_v1"):
            path = sources / case / f"seed{args.seed}" / phase / "status.json"
            if not path.exists() or json.loads(path.read_text()).get("complete") is not True:
                raise RuntimeError(f"incomplete cohort: {path}")
    cohorts = load_cohorts(sources, selections, cases=tuple(args.cases), seeds=(args.seed,))
    supplementary, inputs, _ = load_supplement(sources, cohorts, (args.seed,))
    inputs[str(Path(__file__).resolve())] = sha(__file__)
    coverage = {}
    for case, cohort in cohorts.items():
        run = sources / case / f"seed{args.seed}"
        resolved = cohort["resolved"][args.seed]
        cfg_path = WORK / f"docs/canonical-extension-source-v1/{case}_seed{args.seed}.json"
        cfg = json.loads(cfg_path.read_text())
        for path in (cfg_path, run / "resolved_config.json", selections / f"{case}.json"):
            inputs[str(path)] = sha(path)
        config_hash = hashlib.sha256(json.dumps(resolved, sort_keys=True).encode()).hexdigest()
        with h5py.File(cfg["data"]["path"], "r") as dataset:
            indices = dataset["splits/test"][:].tolist()
            assert indices == resolved["splits"]["test"]
            ids = [str(int(dataset["trajectory_id"][i])) for i in indices]
        assert len(ids) == len(set(ids)) == 32
        frames = [None] if case == "ks" else [1, 120, 239]
        expected = {(args.seed, i, frame, draw) for i in ids for frame in frames for draw in (0, 1)}
        selection = cohort["selection"]["selection"]
        filter_path = root / "canonical_extension_supplement_selections_v1" / f"{case}.json"
        filter_record = json.loads(filter_path.read_text())
        assert sha(filter_path) == json.loads(filter_path.with_suffix(".sha256.json").read_text())["sha256"]
        inputs[str(filter_path)] = sha(filter_path)
        expected_primary = set(selection["arms"]) | {"Interpolation", "Native", "Base", "Data"}
        expected_supplement = {"Base", "Data", "PDE", "Data+Smoothing"} | {
            selection[key] for key in ("primary_candidate", "best_single", "best_proper_subset", "full_combination")
            if selection.get(key) is not None
        }
        if case == "ks" and filter_record["identity"]["settings"]["include_fourier_cubic"]:
            expected_supplement.add("FourierCubic")
        coverage[case] = {}
        for kind, records in (("primary", cohort["records"]), ("supplement", supplementary[case])):
            phase = "development_v1" if kind == "primary" else "supplement_v1"
            status_path = run / phase / "status.json"
            status = json.loads(status_path.read_text())
            assert status["complete"] is True and status["source_seed"] == args.seed
            assert set(status["evaluations"]) == set(records)
            assert set(records) == (expected_primary if kind == "primary" else expected_supplement)
            if kind == "supplement":
                assert status["filter_selection_sha256"] == sha(filter_path)
            inputs[str(status_path)] = sha(status_path)
            coverage[case][kind] = {}
            for arm, series in records.items():
                record, = series
                ident = record["identity"]
                assert record["complete"] is True and ident["split"] == "test"
                cells = {(r["source_seed"], r["trajectory_id"], r["frame"], r["draw"]) for r in record["rows"]}
                assert cells == expected and len(record["rows"]) == len(expected)
                assert ident["trajectory_ids"] == ids and ident["frames"] == frames and ident["draws"] == 2
                assert ident["config_hash"] == config_hash and ident["dataset_sha256"] == resolved["dataset_sha256"]
                assert ident["normalization_sha256"] == resolved["normalizer"]
                assert ident["sensor_protocol"] == resolved["sensor_protocol"] and ident["sampling_steps"] == 8
                assert all(np.isfinite(v) for row in record["rows"] for v in row["metrics"].values())
                label = ident["checkpoint"]
                if kind == "primary":
                    expected_label = ("Interpolation" if arm == "Interpolation" else
                                      f"{arm}/best.pt" if arm in {"Native", "Base"} else
                                      "post_v1/Data/best.pt" if arm == "Data" else
                                      f"post_v1/{arm}_w{selection['arms'][arm]['weight']:g}/best.pt")
                    assert label == expected_label
                if ident["checkpoint_sha256"] is not None:
                    checkpoint = run / label
                    assert sha(checkpoint) == ident["checkpoint_sha256"]
                    complete_path = checkpoint.parent / "complete.json"
                    complete = json.loads(complete_path.read_text())
                    assert complete["complete"] is True and complete["best_sha256"] == ident["checkpoint_sha256"]
                    assert complete["selected_step"] == ident["selected_step"]
                    inputs[str(checkpoint)] = ident["checkpoint_sha256"]
                    inputs[str(complete_path)] = sha(complete_path)
                artifact = status["evaluations"][arm]
                inputs[artifact["path"]] = artifact["sha256"]
                coverage[case][kind][arm] = len(expected)
        for arm in set(cohort["records"]) & set(supplementary[case]):
            original = cohort["records"][arm][0]
            replay = supplementary[case][arm][0]
            replay_rows = {(r["trajectory_id"], r["frame"], r["draw"]): r for r in replay["rows"]}
            for row in original["rows"]:
                repeated = replay_rows[(row["trajectory_id"], row["frame"], row["draw"])]
                assert all(np.isclose(value, repeated["metrics"][key], rtol=1e-6, atol=1e-12)
                           for key, value in row["metrics"].items())
    for path, digest in inputs.items():
        assert sha(path) == digest, path
    result = {
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_seed": args.seed, "coverage": coverage,
        "verified_evaluation_rows": sum(n for case in coverage.values() for kind in case.values() for n in kind.values()),
        "input_artifacts": len(inputs), "input_sha256": inputs,
        "performance_analysis_performed": False, "new_selection_performed": False,
        "confirmation_claim": False,
        "limitations": ["dataset IDs inspected; dataset bytes not rehashed",
                        "no model rerun or performance analysis",
                        "verification covers only the named case/source cohorts"],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "input_sha256"}, indent=2))


if __name__ == "__main__":
    main()
