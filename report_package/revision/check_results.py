"""Check the branch copy and aggregate the published combustion validation rows."""
import csv
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
branch = root.parent / "code/Canonical-Zituo"
meta = json.loads((root / "branch.json").read_text())
tree = json.loads((root / "git_tree.json").read_text())
assert tree["sha"] == meta["commit"] and not tree["truncated"]
n = 0
for entry in tree["tree"]:
    if entry["type"] != "blob":
        continue
    data = (branch / entry["path"]).read_bytes()
    assert hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() == entry["sha"], entry["path"]
    n += 1
assert n == meta["verified_files"]
base = branch / "UpdatePlans/Coherence_Manuscript_Foundation/Premise_Visualization_Study/Posttraining_Results/evidence"


def read(name):
    with (base / (name + ".csv")).open(encoding="utf-8-sig") as f:
        return [r for r in csv.DictReader(f) if r.get("split", "VALIDATION") == "VALIDATION"]


metrics, fields, panel = map(read, ("coherence_summary", "field_fidelity", "panel_effects"))
models = {r["model"] for r in metrics}
keys = {r["key"] for r in panel}
assert len(models) == 7 and len(keys) == 23
for rows, column, count in [(metrics, "key", 3), (fields, "field", 5), (panel, "key", 23)]:
    assert len(rows) == len({(r["model"], r[column]) for r in rows}) == 7 * count
    assert all(sum(r["model"] == m for r in rows) == count for m in models)


def wins(rows, key):
    return sum(float(r["post"]) < float(r["pre"]) for r in rows if r["key"] == key)


scores = {k: wins(metrics, k) for k in ("State", "Scale", "Shape")}
assert scores == {"State": 7, "Scale": 4, "Shape": 7}
joint = sum(wins(panel, k) == 7 for k in keys)
assert joint == 12 and wins(panel, "pressure_velocity_increment50") == 2
contrast = [r for r in panel if r["key"] == "M-C_other_in_rich_power_difference"]
gains = [100 * (1 - float(r["post"]) / float(r["pre"])) for r in contrast]
assert [round(f(gains), 1) for f in (min, max)] == [9.3, 67.0]
assert all(float(r["lo"]) > 0 for r in contrast)
worst = max(100 * (float(r["posttrained"]) / float(r["pretrained"]) - 1) for r in fields)
assert round(worst, 2) == 4.81
timing = read("duration")
assert all(int(r["epochs"]) == 2000 for r in timing) and len(timing) == 7
costs = [float(r["seconds_per_epoch"]) for r in timing]
assert [round(f(costs), 2) for f in (min, max)] == [5.14, 97.45]
print(f"{n} branch files verified. Validation reductions: {scores}.")
print(f"All-model MAE reductions: {joint}/{len(keys)}. Largest field RMSE rise: {worst:.2f}%.")
print("Published summaries only. No training or resampling performed.")
