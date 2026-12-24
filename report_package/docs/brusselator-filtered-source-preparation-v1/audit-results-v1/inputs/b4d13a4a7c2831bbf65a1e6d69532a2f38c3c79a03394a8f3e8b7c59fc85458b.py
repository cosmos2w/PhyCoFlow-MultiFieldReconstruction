"""Freeze inputs for the fixed, zero-update CPU gradient audit."""

import hashlib
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FOLDER = Path(__file__).resolve().parent
CODE = PROJECT_ROOT / "code/PhyCoFlow-MultiFieldReconstruction-main"
SOURCE = Path("/scratch/zituoc/phycoflow-scaleup.lG3n7e/brusselator_sampler_alignment_v1/Align8_calls")


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    destination = FOLDER / "audit-plan-v1.json"
    if destination.exists():
        raise FileExistsError("preserve the frozen audit plan")
    release_path = PROJECT_ROOT / "docs/brusselator-sampler-alignment-v1/release.json"
    if sha(release_path) != "53d2357be594740e86a89419a8607922d60905cd48172aa935dce3eed61e6245":
        raise ValueError("sampler release changed")
    files = json.loads(release_path.read_text())["files"].copy()
    inputs = {
        "source_config": PROJECT_ROOT / "docs/canonical-extension-source-v1/brusselator_seed142.json",
        "post_settings": PROJECT_ROOT / "docs/canonical-extension-source-v1/post_settings.json",
        "resolved_config": SOURCE / "resolved_config.json",
        "completion": SOURCE / "alignment_v1/Data/complete.json",
        "trial_status": SOURCE / "trial_status.json",
        "checkpoint": SOURCE / "alignment_v1/Data/best.pt",
    }
    if sha(inputs["checkpoint"]) != "c7cf52fc6c144fd58ea9e46d8778e730d80edfa6f46834f5a27656df5ea87e15":
        raise ValueError("completed Align8_calls checkpoint changed")
    for path, expected in files.items():
        if sha(path) != expected:
            raise ValueError("sampler dependency changed: " + path)
    additions = [*inputs.values(), release_path, Path(__file__), FOLDER / "audit.py",
                 FOLDER / "audit-protocol-v1.md", CODE / "cases/canonical_filtered/endpoint.py",
                 CODE / "cases/canonical_filtered/diagnostic.py",
                 CODE / "tests/test_canonical_filtered_diagnostic.py"]
    files.update({str(path): sha(path) for path in additions})
    plan = {
        "scope": "post-hoc source-design diagnostic, prospectively fixed before its training gradients",
        "case": "brusselator", "source_seed": 142,
        **{name: str(path) for name, path in inputs.items()},
        "batch_seeds": [700000, 700001, 700002], "noise_seeds": [800000, 800001, 800002],
        "batch_size": 4, "sampling_steps": 8, "grid": 32, "native_retention": 0.1,
        "variants": ["raw", "filtered"], "objectives": ["MSE", "Data", "PDE", "A", "B", "C"],
        "device": "cpu", "threads": 2, "maximum_seconds": 3600, "gradient_updates": 0,
        "output": "/scratch/zituoc/phycoflow-scaleup.lG3n7e/brusselator_filtered_gradient_audit_v1",
        "files": files, "confirmation_claim": False, "source_promoted": False,
    }
    destination.write_text(json.dumps(plan, indent=2) + "\n")
    print(json.dumps({"plan": str(destination), "sha256": sha(destination), "inputs": len(files)}))


if __name__ == "__main__":
    main()
