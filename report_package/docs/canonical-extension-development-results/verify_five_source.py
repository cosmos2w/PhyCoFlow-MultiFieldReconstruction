"""Reconcile full-cohort report means and selected bootstrap intervals from raw rows."""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).parent / "five-source-v3"
ROOT = Path("/scratch/zituoc/phycoflow-scaleup.lG3n7e/canonical_extension_sources_v1")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def close(actual, expected):
    assert np.isclose(actual, expected, rtol=1e-10, atol=1e-12), (actual, expected)


def main():
    result = json.loads((OUT / "analysis.json").read_text())
    receipt = json.loads((OUT / "receipt.json").read_text())
    assert sha(OUT / "analysis.json") == receipt["analysis_sha256"]
    assert sha(OUT / "manuscript.pdf") == receipt["pdf_sha256"]
    assert result["source_seeds"] == [142, 143, 144, 145, 146]
    assert set(result["cases"]) == {"ks", "brusselator"}
    for name, digest in receipt["unchanged_artifacts"].items():
        assert sha(OUT / name) == digest
    means_checked = rows_checked = contrasts_checked = 0
    selected_intervals = {}
    primary_arrays = {}
    input_hashes = {}
    for kind, section, phase in (("primary", result, "development_v1"),
                                 ("supplement", result["supplement"], "supplement_v1")):
        for path, digest in section["input_sha256"].items():
            assert sha(path) == digest
            input_hashes[path] = digest
        for case in result["cases"]:
            assert not section["missing_source_cohorts"][case]
            arrays = defaultdict(lambda: defaultdict(list))
            for seed in result["source_seeds"]:
                status = json.loads((ROOT / case / f"seed{seed}" / phase / "status.json").read_text())
                assert status["complete"] is True and status["source_seed"] == seed
                assert set(status["evaluations"]) == set(section["means"][case])
                expected = {(seed, str(i), f, d) for i in range(70224, 70256)
                            for f in ([None] if case == "ks" else [1, 120, 239]) for d in (0, 1)}
                for arm, entry in status["evaluations"].items():
                    assert sha(entry["path"]) == entry["sha256"]
                    record = json.loads(Path(entry["path"]).read_text())
                    rows = record["rows"]
                    cells = {(r["source_seed"], r["trajectory_id"], r["frame"], r["draw"]) for r in rows}
                    assert cells == expected and len(rows) == len(expected)
                    rows_checked += len(rows)
                    for metric in section["means"][case][arm]:
                        by_ic = defaultdict(list)
                        for row in rows:
                            by_ic[row["trajectory_id"]].append(row["metrics"][metric])
                        arrays[arm][metric].append([np.mean(by_ic[str(i)]) for i in range(70224, 70256)])
            for arm, metrics in section["means"][case].items():
                for metric, value in metrics.items():
                    arrays[arm][metric] = np.asarray(arrays[arm][metric])
                    assert arrays[arm][metric].shape == (5, 32)
                    close(arrays[arm][metric].mean(), value)
                    means_checked += 1
            if kind == "primary":
                primary_arrays[case] = arrays
    for case, arms in result["effects"].items():
        for arm, refs in arms.items():
            for ref, metrics in refs.items():
                for metric, effect in metrics.items():
                    a = primary_arrays[case][arm][metric].mean()
                    b = primary_arrays[case][ref][metric].mean()
                    close(effect["absolute_difference"], a - b)
                    if b != 0:
                        close(effect["relative_change"], a / b - 1)
                    else:
                        assert effect["relative_change"] is None
                    contrasts_checked += 1
    rng = np.random.default_rng(202709)
    ss = rng.integers(5, size=(20000, 5))
    tt = rng.integers(32, size=(20000, 32))
    # Resampling multiplicities provide a separate arithmetic path from indexed draws.
    sw = (ss[:, :, None] == np.arange(5)).sum(1) / 5
    tw = (tt[:, :, None] == np.arange(32)).sum(1) / 32
    for case, chosen, physical in (("ks", "A+C", "derivative_composite_error"),
                                   ("brusselator", "B", "v_gradient_error")):
        for ref in ("Data", "PDE"):
            for metric in ("normalized_mse", physical):
                a, b = (primary_arrays[case][arm][metric] for arm in (chosen, ref))
                sa, sb = (np.einsum("bs,st,bt->b", sw, x, tw) for x in (a, b))
                effect = result["effects"][case][chosen][ref][metric]
                assert effect["bootstrap_seed"] == 202709 and effect["bootstrap_draws"] == 20000
                assert effect["counts"]["sources"] == 5 and effect["counts"]["trajectories"] == 32
                for key, value in zip(("low", "high"), np.quantile(sa / sb - 1, [.025, .975])):
                    close(effect[key], value)
                for key, value in zip(("difference_low", "difference_high"), np.quantile(sa - sb, [.025, .975])):
                    close(effect[key], value)
                selected_intervals[f"{case}/{chosen}/{ref}/{metric}"] = effect
    csv_rows = list(csv.DictReader((OUT / "contrasts.csv").open()))
    assert len(csv_rows) == contrasts_checked
    for row in csv_rows:
        effect = result["effects"][row["case"]][row["arm"]][row["reference"]][row["metric"]]
        for key in ("relative_change", "low", "high", "absolute_difference", "difference_low", "difference_high"):
            if effect[key] is None:
                assert row[key] == ""
            else:
                close(float(row[key]), effect[key])
    record = {"report_pdf_sha256": receipt["pdf_sha256"], "analysis_sha256": receipt["analysis_sha256"],
              "verification_script_sha256": sha(__file__), "verified_evaluation_rows": rows_checked,
              "report_input_artifacts": len(input_hashes), "means_recomputed": means_checked,
              "primary_point_contrasts_recomputed": contrasts_checked,
              "independently_recomputed_bootstrap_intervals": selected_intervals,
              "all_other_bootstrap_intervals_recomputed": False,
              "model_rerun": False, "dataset_bytes_rehashed": False, "confirmation_claim": False}
    target = OUT / "numerical-verification.json"
    assert not target.exists(), "preserve prior verification"
    target.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in record.items() if k != "independently_recomputed_bootstrap_intervals"}, indent=2))


if __name__ == "__main__":
    main()
