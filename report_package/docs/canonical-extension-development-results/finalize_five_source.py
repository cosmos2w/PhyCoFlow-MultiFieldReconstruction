"""Archive verified report inputs and record the completed nine-page visual review."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

OUT = Path(__file__).parent / "five-source-v3"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    target = OUT / "review-receipt.json"
    if target.exists():
        raise FileExistsError("preserve completed report review")
    analysis = json.loads((OUT / "analysis.json").read_text())
    numerical = json.loads((OUT / "numerical-verification.json").read_text())
    assert sha(OUT / "manuscript.pdf") == numerical["report_pdf_sha256"]
    assert sha(OUT / "analysis.json") == numerical["analysis_sha256"]
    inputs = {**analysis["input_sha256"], **analysis["supplement"]["input_sha256"]}
    archive = OUT / "verified-inputs"
    archive.mkdir()
    copies, excluded = {}, {}
    for name, digest in inputs.items():
        path = Path(name)
        assert sha(path) == digest
        if path.suffix in {".json", ".py", ".md", ".csv"}:
            dest = archive / (digest + path.suffix)
            shutil.copyfile(path, dest)
            assert sha(dest) == digest
            copies[name] = {"sha256": digest, "copy": str(dest.relative_to(OUT))}
        else:
            excluded[name] = digest
    pages = {str(n): sha(Path(f"/tmp/phycoflow-five-source-v3-review/page-{n}.png")) for n in range(1, 10)}
    verifier = Path(__file__).with_name("verify_five_source.py")
    assert sha(verifier) == numerical["verification_script_sha256"]
    shutil.copyfile(verifier, OUT / verifier.name)
    shutil.copyfile(__file__, OUT / Path(__file__).name)
    receipt = {"reviewed_at_utc": datetime.now(timezone.utc).isoformat(),
               "pdf_sha256": sha(OUT / "manuscript.pdf"), "analysis_sha256": sha(OUT / "analysis.json"),
               "numerical_verification_sha256": sha(OUT / "numerical-verification.json"),
               "pages_visually_inspected": list(range(1, 10)), "rendered_page_sha256": pages,
               "visual_result": "readable; no clipped plots/tables, overlapping captions or footer collisions",
               "input_copies": copies, "hashed_but_not_copied": excluded,
               "limitations": ["NPZ example arrays retained at their authenticated source paths",
                               "dataset bytes not rehashed; models not rerun",
                               "eight selected-method intervals independently reproduced; remaining intervals authenticated only"],
               "confirmation_claim": False}
    target.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"copied_inputs": len(copies), "hashed_only_inputs": len(excluded),
                      "review_receipt_sha256": sha(target)}, indent=2))


if __name__ == "__main__":
    main()
