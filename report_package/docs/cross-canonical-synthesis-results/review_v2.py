"""Bind completed visual review and the independently verified clean replay."""
import hashlib
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    report = BASE / "v2"
    replay = Path("/tmp/phycoflow-synthesis-v2-replay-20260908")
    verified = json.loads((report / "numerical-verification.json").read_text())
    replay_verified = json.loads((replay / "numerical-verification.json").read_text())
    for record, folder in ((verified, report), (replay_verified, replay)):
        assert record["pdf_sha256"] == sha(folder / "manuscript.pdf")
        assert record["new_ks_contrasts_and_intervals_exactly_preserved"] == 150
        assert record["new_br_comparisons_and_intervals_exactly_preserved"] == 220
    files = ["manuscript.md", "effects.json", "effects.csv", "new-evidence.json",
             "physical_effects.png", "ks_matched_effects.png"]
    for name in files:
        assert (report / name).read_bytes() == (replay / name).read_bytes(), name
    result = {
        "pdf_sha256": sha(report / "manuscript.pdf"),
        "numerical_verification_sha256": sha(report / "numerical-verification.json"),
        "receipt_sha256": sha(report / "receipt.json"),
        "visually_reviewed_pages": [1, 2, 3, 4, 5, 6],
        "visual_result": "All pages readable; figures, tables and captions fit without clipping.",
        "clean_replay": {name: sha(report / name) for name in files},
        "replay_numerical_verification_sha256": sha(replay / "numerical-verification.json"),
        "review_script_sha256": sha(Path(__file__)),
        "new_selection": False, "new_confirmation": False,
        "limits": "Integration of authenticated existing studies; no new model or solver runs, bootstrap draws, source replication or confirmation."
    }
    target = report / "review-receipt.json"
    if target.exists():
        raise FileExistsError(target)
    target.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
