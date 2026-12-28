"""Route CI from the changed paths and check case parameter files cheaply."""

from __future__ import annotations

import argparse
import ast
import json
import os
import subprocess
from pathlib import Path, PurePosixPath
from runpy import run_path

CHECKS = ("full", "publications", "parameters", "ci_rules", "helper_syntax")
PUBLICATION_CHECKS = {
    ".gitattributes",
    ".gitignore",
    "tests/test_markdown_link_checker.py",
    "tests/test_workspace_layout.py",
}
RUNTIME_PREFIXES = (
    "src/",
    "tests/",
    "scripts/data/",
    "scripts/pretraining/",
    "scripts/posttraining/",
    "scripts/qualification/",
    "scripts/smoke/",
)
DEPENDENCY_FILES = {
    "environment.yml",
    "environment.yaml",
    "pyproject.toml",
    "pytest.ini",
    "setup.cfg",
    "setup.py",
    "uv.lock",
    "poetry.lock",
}
PARAMETER_SUFFIXES = {".yaml", ".yml", ".json"}
DOCUMENT_SUFFIXES = {".md", ".rst", ".adoc"}
EXECUTABLE_SUFFIXES = {".py", ".sh", ".bash"}


def is_parameter_file(path: str) -> bool:
    parts = PurePosixPath(path).parts
    return PurePosixPath(path).suffix in PARAMETER_SUFFIXES and (
        path.startswith(("configs/", "benchmarks/"))
        or (len(parts) >= 4 and parts[0] == "cases" and parts[2] == "configs")
    )


def classify(paths: list[str] | None) -> set[str]:
    if paths is None:
        # A manual run or an unavailable base must not silently skip contracts.
        return {"full", "publications", "ci_rules"}

    checks: set[str] = set()
    for path in paths:
        suffix = PurePosixPath(path).suffix
        if path in PUBLICATION_CHECKS or path.startswith(("UpdatePlans/", "tools/docs/")):
            checks.add("publications")
        elif path.startswith((".github/workflows/", "tools/ci/")):
            checks.update(("ci_rules", "full"))
        elif is_parameter_file(path):
            checks.add("parameters")
        elif suffix in DOCUMENT_SUFFIXES:
            continue
        elif (
            path in DEPENDENCY_FILES
            or path.startswith(("requirements", "constraints"))
            or path.startswith(RUNTIME_PREFIXES)
            or (path.startswith("cases/") and suffix in EXECUTABLE_SUFFIXES)
        ):
            checks.add("full")
        elif suffix in EXECUTABLE_SUFFIXES:
            checks.add("helper_syntax")
    return checks


def check_parameters() -> None:
    # Load the shared YAML composition code without importing the package's
    # model contracts, which require PyTorch.
    root = Path(__file__).resolve().parents[2]
    load_config = run_path(str(root / "src/phycoflow_reconstruction/config/load.py"))["load_config"]

    tracked = subprocess.check_output(["git", "ls-files", "-z", "--", "configs", "cases", "benchmarks"])
    paths = [path for path in tracked_paths(tracked) if is_parameter_file(path)]
    for path in paths:
        if Path(path).suffix == ".json":
            json.loads(Path(path).read_text(encoding="utf-8"))
        else:
            load_config(path)
    print(f"Checked {len(paths)} tracked parameter files and their YAML defaults.")


def tracked_paths(raw: bytes) -> list[str]:
    return [os.fsdecode(path) for path in raw.split(b"\0") if path]


def check_helper_syntax(paths: list[str]) -> None:
    for raw_path in paths:
        path = Path(raw_path)
        if not path.is_file():
            continue
        if path.suffix == ".py":
            ast.parse(path.read_bytes(), filename=raw_path)
        elif path.suffix in {".sh", ".bash"}:
            subprocess.run(["bash", "-n", "--", raw_path], check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("classify", "parameters", "helper-syntax"))
    parser.add_argument("--changed-files", type=Path)
    args = parser.parse_args()
    paths = None if args.changed_files is None else tracked_paths(args.changed_files.read_bytes())
    if args.mode == "classify":
        checks = classify(paths)
        for name in CHECKS:
            print(f"{name}={str(name in checks).lower()}")
    elif args.mode == "parameters":
        check_parameters()
    else:
        if paths is None:
            parser.error("helper-syntax requires --changed-files")
        check_helper_syntax(paths)


if __name__ == "__main__":
    main()
