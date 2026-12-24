"""PDF layout check using explicitly synthetic records; no model or data loading."""

from pathlib import Path

from analyze import analyze_records
from report import render
from test_analyze import records

data, expected = records()
result = {
    "analysis": analyze_records(data, expected, ratio=1.05),
    "inputs": {},
    "completed": {
        phase: {"steps": steps, "selected_step": 250, "noop": False, "seconds": 1.0}
        for phase, steps in [("Native", 8000), ("Base", 1500)]
    },
}
render(result, Path(__file__).parent / "engineering-v1", engineering=True)
