"""Install or verify the relative links described by a case's run_catalog.json."""

import argparse
import hashlib
import json
import os
import re
from pathlib import Path


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def relative_path(value):
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError(f"expected a relative POSIX path, got {value!r}")
    path = Path(value)
    if path.is_absolute() or not path.parts or ".." in path.parts or str(path) != value:
        raise ValueError(f"expected a canonical relative path, got {value!r}")
    return path


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def catalog_links(root, verify_hash):
    with (root / "run_catalog.json").open(encoding="utf-8") as stream:
        catalog = json.load(stream, object_pairs_hook=unique_keys)
    links = {}
    entries = set()
    for group in ("endpoints", "collections"):
        if not isinstance(catalog, dict) or not isinstance(catalog.get(group), list):
            raise ValueError(f"catalog must contain an array named {group!r}")
        for record in catalog[group]:
            if not isinstance(record, dict):
                raise ValueError(f"expected an object in {group}")
            entry = relative_path(record["entry"])
            tier, *names = entry.parts
            if entry in entries:
                raise ValueError(f"duplicate catalog entry: {entry}")
            entries.add(entry)
            if group == "collections":
                if tier != "03_Archive" or not names:
                    raise ValueError(f"expected an archive collection: {entry}")
                target = root / relative_path(record["target"])
                if not target.is_dir():
                    raise ValueError(f"missing collection directory: {target}")
                destination = (root / entry.parent).resolve() / entry.name
                if destination.is_relative_to(target.resolve()):
                    raise ValueError(f"collection would link to itself or its ancestor: {entry}")
                links[root / entry] = target
                continue
            valid_entry = (tier in ("01_Pretrained", "02_Posttrained") and len(names) == 1
                           or tier == "03_Archive" and len(names) >= 2)
            if not valid_entry:
                raise ValueError(f"invalid endpoint category or depth: {entry}")
            run = root / relative_path(record["run"])
            checkpoint = root / relative_path(record["checkpoint"])
            if not (run / "resolved_config.yaml").is_file():
                raise ValueError(f"missing native resolved_config.yaml for {entry}: {run}")
            checkpoints = run / "checkpoints"
            if (not checkpoint.is_relative_to(checkpoints)
                    or not checkpoint.is_file()
                    or not checkpoint.resolve().is_relative_to(checkpoints.resolve())):
                raise ValueError(f"expected an existing checkpoint inside {checkpoints}: {checkpoint}")
            if type(record["epoch"]) is not int or record["epoch"] < 0:
                raise ValueError(f"invalid reporting epoch for {entry}")
            if not isinstance(record["role"], str) or not record["role"].strip():
                raise ValueError(f"missing endpoint role for {entry}")
            expected = record["sha256"]
            if not isinstance(expected, str) or not re.fullmatch("[a-fA-F0-9]{64}", expected):
                raise ValueError(f"invalid SHA-256 for {entry}")
            if verify_hash and file_digest(checkpoint) != expected.lower():
                raise ValueError(f"checkpoint digest mismatch: {checkpoint}")
            links[root / entry / "run"] = run
            links[root / entry / "checkpoint.pt"] = checkpoint
    for entry in entries:
        if any(parent in entries for parent in entry.parents):
            raise ValueError(f"nested catalog entry: {entry}")
    return links


def verify_link(link, target, required):
    expected = os.path.relpath(target, link.parent)
    if link.is_symlink():
        if os.readlink(link) != expected:
            raise ValueError(f"conflicting link: {link} (expected {expected})")
    elif link.exists() or required:
        raise ValueError(f"expected a relative symlink: {link} -> {expected}")
    return expected


def apply_catalog(root, install, verify_hash):
    root = root.resolve(strict=True)
    links = catalog_links(root, verify_hash)
    directories = set()
    for link in links:
        directories.update(root / parent for parent in link.relative_to(root).parents if parent.parts)
    ordered_dirs = sorted(directories, key=lambda path: (len(path.parts), path))
    for path in ordered_dirs:
        if path.is_symlink() or ((path.exists() or not install) and not path.is_dir()):
            raise ValueError(f"expected an ordinary catalog directory: {path}")
    expected = {link: verify_link(link, target, required=not install) for link, target in links.items()}
    if install:
        for path in ordered_dirs:
            path.mkdir(exist_ok=True)
        for link, relative_target in expected.items():
            try:
                link.symlink_to(relative_target)
            except FileExistsError:
                verify_link(link, links[link], required=True)
    return len(links)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("install", "check"))
    parser.add_argument("--root", type=Path, required=True, help="case runs directory")
    parser.add_argument("--hash", action="store_true", help="verify checkpoint SHA-256 digests")
    args = parser.parse_args()
    try:
        count = apply_catalog(args.root, args.action == "install", args.hash)
    except (KeyError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(f"{args.action} complete: {count} catalog links")


if __name__ == "__main__":
    main()
