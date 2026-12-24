"""One-time explicit adaptation of the archived KS matched analysis to Brusselator."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT / "code/PhyCoFlow-MultiFieldReconstruction-main"
DEST = PROJECT / "cases/filtered_matched"
METRICS = ("normalized_mse", "u_normalized_mse", "u_gradient_error", "u_laplacian_error",
           "v_normalized_mse", "v_gradient_error", "v_laplacian_error", "reaction_rate_error",
           "mean_concentration_error", "positivity_violation_fraction", "positivity_violation_mse",
           "paired_pde_residual_mse", "integral_balance_squared", "target_paired_pde_residual_mse",
           "target_integral_balance_squared", "integral_balance_error", "spectrum_relative_error")


def omit(text, first, last):
    start = text.index(first)
    end = text.index(last, start)
    return text[:start] + text[end:]


def main():
    collection = (PROJECT / "cases/canonical_matched/collection.py").read_text()
    collection = collection.replace("cases.canonical_matched", "cases.filtered_matched")
    start, end = collection.index("METRICS = ("), collection.index("\n\n\ndef collect_validation")
    collection = collection[:start] + "METRICS = " + repr(METRICS) + collection[end:]
    collection = collection.replace('expected["case"] != "ks"', 'expected["case"] != "brusselator"')
    collection = collection.replace('expected["frames"] != [None]', 'len(expected["frames"]) != 3 or len(set(expected["frames"])) != 3')
    collection = collection.replace("KS validation", "Brusselator validation")
    collection = collection.replace('(i, None, draw) for i in expected["trajectory_ids"] for draw in range(2)', '(i, frame, draw) for i in expected["trajectory_ids"] for frame in expected["frames"] for draw in range(2)')
    collection = omit(collection, '            if not math.isclose(\n', '        row_count += len(rows)')
    (DEST / "collection.py").open("x").write(collection)
    for name in ("analysis", "verify"):
        text = (ROOT / f"docs/ks-residual-matched-post-results/{name}.py").read_text()
        text = text.replace("cases.canonical_matched", "cases.filtered_matched")
        text = text.replace("B_SF", "B").replace("KS", "Brusselator")
        text = text.replace("expected['case'] != 'ks'", "expected['case'] != 'brusselator'")
        text = text.replace("expected['frames'] != [None]", "len(expected['frames']) != 3 or len(set(expected['frames'])) != 3")
        text = text.replace("{'Base', 'Interpolation'}", "{'Base'}")
        text = text.replace("roles.update(Base='Base', Interpolation='Interpolation')", "roles.update(Base='Base')")
        text = text.replace("('Coherence strategy', 'Interpolation'), ", "")
        text = text.replace("(i, None, d) for i in expected['trajectory_ids'] for d in (0, 1)", "(i, f, d) for i in expected['trajectory_ids'] for f in expected['frames'] for d in (0, 1)")
        text = text.replace("(i, None, d) for i in ids for d in (0, 1)", "(i, f, d) for i in ids for f in expected['frames'] for d in (0, 1)")
        text = omit(text, "            if not math.isclose(values['derivative_composite_error'],", "        arrays[name]" if name == "analysis" else "        values = [[")
        text = text.replace("if r['trajectory_id'] == i) / 2", "if r['trajectory_id'] == i) / 6")
        text = text.replace("(cells[i, None, 0]['metrics'][m] + cells[i, None, 1]['metrics'][m]) / 2", "math.fsum(cells[i, f, d]['metrics'][m] for f in expected['frames'] for d in (0, 1)) / 6")
        text = text.replace("derivative_composite_error", "v_gradient_error")
        text = text.replace("paired IC after averaging two draws", "paired IC after averaging three frames and two draws")
        if name == "verify":
            text = text[:text.index("\n\ndef main():")]
            text = text.replace("import argparse\n", "")
            text = text.replace("PROJECT = Path(__file__).resolve().parents[2]", "PROJECT = Path(__file__).resolve().parents[3]")
        (DEST / f"{name}.py").open("x").write(text)


if __name__ == "__main__":
    main()
