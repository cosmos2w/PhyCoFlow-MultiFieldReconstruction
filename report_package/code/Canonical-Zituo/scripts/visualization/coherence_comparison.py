#!/usr/bin/env python3
"""Render dataset-generic matched field and frozen coherence caches on CPU."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from phycoflow_reconstruction.evaluation.coherence_comparison import render_cached_comparison


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", type=Path, required=True, help="pickle-free NPZ, see docs/Coherence_Visualization.md")
    parser.add_argument("--metadata", type=Path, required=True, help="coherence_comparison_v1 JSON")
    parser.add_argument("--output-dir", type=Path, required=True, help="new output directory; never overwrite")
    parser.add_argument("--fields", nargs="+", help="explicit subset of existing field names")
    args = parser.parse_args()
    result = render_cached_comparison(args.payload, args.metadata, args.output_dir, fields=args.fields)
    print(json.dumps({"output_dir": str(args.output_dir), "members": result["members"],
                      "figures": len(result["figures"]), "additional_inference": False}))


if __name__ == "__main__":
    main()
