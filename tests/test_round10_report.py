"""CPU checks for report diagnostics built from cached, matched predictions."""

import subprocess

import numpy as np
import pytest
from PIL import Image

from scripts.analysis import report_car_round10 as report


def _example():
    coords = np.stack(np.meshgrid(np.arange(3), np.arange(3), indexing="xy"), axis=-1).reshape(-1, 2)
    truth = np.column_stack((coords.sum(axis=1), 2 * coords[:, 0] - coords[:, 1])).astype(float)
    mass = np.ones(9)
    mass[-1] = 0.0
    source = truth + 1
    child = truth.copy()
    child[0, 0] += 3
    child[:, 1] += .5
    child[-1] = 10_000  # Outside the declared mask and absent from errors and color limits.
    offsets = np.array([-.3, -.1, .1, .3])[:, None, None]
    member_models = [("SOURCE", source[None] + offsets), ("Candidate", child[None] + offsets)]
    scores = {
        "SOURCE": {"PH Shape": np.array([2., .5, 1.5]), "Complete expanded Scale": np.array([3., .75, 2.25])},
        "Candidate": {"PH Shape": np.array([1.8, .4, 1.4]), "Complete expanded Scale": np.array([2.9, .6, 2.3])},
    }
    return {"policy": "representative_median", "sample_id": "trajectory_000000:8000", "age": 500,
            "truth": truth, "models": [("SOURCE", source), ("Candidate", child)],
            "member_models": member_models,
            "coordinates": coords, "mass": mass, "order": np.arange(9), "shape": (3, 3),
            "extent": [0., 2., 0., 2.], "scores": scores}


def test_regional_excursion_and_masked_rmse_use_the_displayed_predictions():
    example = _example()
    thresholds, values = report.regional_excursion_residuals(
        example["truth"], example["member_models"], example["coordinates"], example["mass"])
    assert thresholds[0] == 2.0  # Weighted lower median on the eight active cells.
    assert values[1, 0, 0] == pytest.approx(1.0)  # Candidate adds the low-left exceedance.
    assert report._physical_rmse(example["models"][1][1][:, 0], example["truth"][:, 0], example["mass"]) == pytest.approx(np.sqrt(9 / 8))
    assert report._physical_rmse(example["models"][0][1][:, 0], example["truth"][:, 0], example["mass"]) == pytest.approx(1.0)
    invalid = example["mass"].copy()
    invalid[0] = -1
    with pytest.raises(ValueError, match="mask"):
        report.regional_excursion_residuals(example["truth"], example["member_models"], example["coordinates"], invalid)


def test_example_figures_have_matching_cases_rmse_and_portable_previews(tmp_path):
    example = _example()
    paths = [tmp_path / f"{name}.pdf" for name in ("physical", "regional", "scores")]
    evidence = report.example_pages([example], ["pressure", "temperature"], ["Pa", "K"], *paths)
    assert evidence[0]["sample_id"] == example["sample_id"]
    assert evidence[0]["rmse_physical"]["SOURCE"] == pytest.approx([1.0, 1.0])
    assert evidence[0]["scores"]["Candidate"]["PH Shape"] == pytest.approx([1.8, .4, 1.4])
    text = subprocess.run(["pdftotext", "-layout", str(paths[0]), "-"], check=True,
                          capture_output=True, text=True).stdout
    assert text.count("RMSE") == 5  # One title plus one label on each reconstruction panel.
    assert "trajectory_000000:8000" in text and "Pa" in text and "K" in text
    for path in paths:
        info = subprocess.run(["pdfinfo", str(path)], check=True, capture_output=True, text=True).stdout
        assert "Pages:" in info
    figure_dir = tmp_path / "figures"
    figure_dir.mkdir()
    pages = report.split_master(paths[0], figure_dir)
    assert len(pages) == 1
    pdf, png = pages[0]
    assert pdf.name == "physical_01.pdf" and png.name == "physical_01.png"
    with Image.open(png) as preview:
        preview.verify()


def _triplet(mean):
    return {"candidate_minus_source": {"mean": mean,
            "interval_95": [[value - .1 for value in mean], [value + .1 for value in mean]]}}


def test_report_text_keeps_transfer_tasks_and_unfinished_cost_distinct():
    family = {"State": _triplet([-.1, .1, -.2]), "PH Shape": _triplet([-.2, .2, -.4])}
    validation = {"State": _triplet([-.03, .01, -.04]), "PH Shape": _triplet([-.1, .1, -.2])}
    data = {
        "endpoints": [{"arm": "Candidate", "epoch": 500, "metrics": {"families": validation}}],
        "transfer": {"endpoints": [{"arm": "Candidate", "epoch": 500,
            "metrics": {"families": family, "field": [{"field": "pressure", "member_ratio": 1.05,
                "source": {"member_mse": 2.0}, "candidate": {"ensemble_mean_mse": 1.6,
                "unbiased_member_variance": 2 / 3}}]},
            "validation_gap": {"status": "available", "families": {
                "State": {"validation": validation["State"]["candidate_minus_source"],
                          "train_minus_validation": [-.07, .09, -.16]},
                "PH Shape": {"validation": validation["PH Shape"]["candidate_minus_source"],
                             "train_minus_validation": [-.1, .1, -.2]}},
                "member_mse_ratio": {"validation": [1.02], "train_minus_validation": [.03]}}}]},
        "tasks": [{"arm": "Candidate", "epoch": 500,
                   "paired": {"event": {"mean": -.2, "interval_95": [-.3, -.1]},
                              "regional": {"mean": .4, "interval_95": [.2, .6]}}}],
        "cost": {"status": "active_cost_not_final", "occupied_gpu_hours": 4.,
                 "active_lease_count": 1, "active_reserved_seconds": 3600,
                 "failed_or_paused_lease_seconds": 60, "cpu_process_seconds_known": 360,
                 "cpu_missing_receipts": 1, "by_phase_seconds": {"training": 14400}},
        "histories": {},
    }
    transfer = report.transfer_text(data)
    assert "TRAIN-to-VALIDATION" in transfer and "-0.16" in transfer
    assert "descriptive cross-panel difference" in transfer and "unavailable" in transfer
    assert "1.05 | 0.8 / 0.25 | 1.02 | 0.03" in transfer
    tasks = report.tasks_text(data)
    assert "-0.2 [-0.3, -0.1]" in tasks and "0.4 [0.2, 0.6]" in tasks
    cost = report.cost_text(data)
    assert "active_cost_not_final" in cost and "reservations, not completed consumption" in cost
    assert "1 applicable receipts lack CPU timing" in cost
    data["transfer"]["endpoints"][0]["validation_gap"] = {"status": "unavailable", "reason": "no aligned observer"}
    transfer = report.transfer_text(data)
    assert "no aligned observer" in transfer and "-0.16" not in transfer


def test_report_bundle_uses_relative_preview_and_pdf_pairs(tmp_path, monkeypatch):
    import json
    import re
    from types import SimpleNamespace

    import matplotlib.pyplot as plt

    def placeholder(path):
        fig, axis = plt.subplots()
        axis.plot([0, 1], [0, 1])
        fig.savefig(path)
        plt.close(fig)

    monkeypatch.setattr(report.figures, "fidelity_figure", lambda data, path: placeholder(path))
    monkeypatch.setattr(report.figures, "score_figures",
                        lambda data, ph, scale, **kwargs: (placeholder(ph), placeholder(scale)))
    monkeypatch.setattr(report, "startup_page", lambda data, path: placeholder(path))
    monkeypatch.setattr(report, "decomposition_page", lambda data, path: placeholder(path))
    representative = _example()
    adverse = {**_example(), "policy": "difficult_maximum", "sample_id": "trajectory_000000:8099"}
    monkeypatch.setattr(report, "_example_cases", lambda data, **kwargs: [representative, adverse])
    families = {"PH Shape": {"source_mean": [2., .5, 1.5], "candidate_mean": [1.8, .4, 1.4]},
                "Location / TRAIN unit": {"candidate_mean": [1., .2, .8]},
                "Complete expanded Scale": {"candidate_mean": [3., 1., 2.]}}
    data = {"schema": "car_round10_learning_readout_v1", "test_locked": True,
            "validation": {"field_order": ["pressure", "temperature"], "field_units": ["Pa", "K"]},
            "histories": {}, "endpoints": [{"arm": "Candidate", "epoch": 500,
                "metrics": {"families": families, "field": [{"member_ratio": 1.02}, {"member_ratio": 1.08}]}}],
            "startup": {"panels": []}, "tasks": [], "cost": {"status": "unavailable"}}
    readout, narrative = tmp_path / "readout.json", tmp_path / "narrative.md"
    readout.write_text(json.dumps(data))
    narrative.write_text("Fixture disposition: retain SOURCE while candidate evidence is reviewed.\n")
    output = tmp_path / "publication"
    report.render(SimpleNamespace(readout=readout, narrative=narrative, output=output,
                                  scratch_dir=tmp_path / "scratch", example_arm=None, example_epoch=None,
                                  pdf=False, pdf_cache_dir=None))
    markdown = (output / "report.md").read_text()
    pngs = re.findall(r"!\[[^]]+\]\(([^)]+\.png)\)", markdown)
    pdfs = re.findall(r"\[PDF master\]\(([^)]+\.pdf)\)", markdown)
    assert len(pngs) == len(pdfs) >= 9
    assert "representative" in markdown and "adverse" in markdown
    assert "Round 10 training histories are unavailable in this readout." in markdown
    assert "No nonzero-age startup probe results are available in this readout." in markdown
    assert "raw_masters" not in {path.name for path in output.iterdir()}
    for png, pdf in zip(pngs, pdfs, strict=True):
        assert not png.startswith("/") and not pdf.startswith("/")
        with Image.open(output / png) as preview:
            preview.verify()
        assert (output / pdf).is_file()
    examples = json.loads((output / "evidence/example_diagnostics.json").read_text())["examples"]
    assert [row["sample_id"] for row in examples] == [representative["sample_id"], adverse["sample_id"]]
    from tools.docs.check_markdown_links import check_document
    assert not check_document(output / "report.md", tmp_path, portable=True)["issues"]


def test_pdf_keeps_each_evidence_caption_on_the_image_page(tmp_path):
    """Exercise the actual Pandoc/TeX path, including figures near a page boundary."""
    import json

    folder = tmp_path / "figures"
    folder.mkdir()
    for number, color in ((1, "red"), (2, "blue")):
        Image.new("RGB", (900, 700), color).save(folder / f"figure{number}.png")
        (folder / f"figure{number}.pdf").write_bytes(b"separate-master-placeholder")
    markdown = tmp_path / "report.md"
    original = ("# Fixture\n\n"
        "![First](figures/figure1.png)\n\nFigure 1. First evidence caption. [PDF master](figures/figure1.pdf).\n\n"
        "![Second](figures/figure2.png)\n\nFigure 2. Second evidence caption. [PDF master](figures/figure2.pdf).\n")
    markdown.write_text(original)
    pdf = report.figures.export_main_pdf(markdown, cache_dir=tmp_path / "cache",
        typesetting_transform=report._pdf_typesetting_markdown, markdown_format="markdown-implicit_figures")
    images = subprocess.run(["pdfimages", "-list", str(pdf)], check=True, capture_output=True, text=True).stdout
    pages = [int(fields[0]) for line in images.splitlines()
             if (fields := line.split()) and len(fields) > 2 and fields[2] == "image"]
    assert len(pages) == 2
    for page, caption in zip(pages, ("Figure 1. First evidence caption.", "Figure 2. Second evidence caption."), strict=True):
        contents = subprocess.run(["pdftotext", "-f", str(page), "-l", str(page), str(pdf), "-"],
                                  check=True, capture_output=True, text=True).stdout
        assert caption in contents
    receipt = json.loads((tmp_path / "pdf_render_receipt.json").read_text())
    log = (tmp_path / receipt["build_log"]).read_text()
    assert "Float too large" not in log
    assert markdown.read_text() == original


def test_unavailable_startup_probe_page_is_not_an_empty_chart(tmp_path):
    pdf = tmp_path / "startup.pdf"
    report.startup_page({"startup": {"panels": []}}, pdf)
    contents = subprocess.run(["pdftotext", str(pdf), "-"], check=True, capture_output=True, text=True).stdout
    assert "No nonzero-age startup probes are available" in contents


def test_morphology_caption_matches_optional_correlation_page():
    assert "correlation-error" in report._page_caption("morphology", 2, 3, "unused")
    assert "PH leaves" in report._page_caption("morphology", 3, 3, "unused")
    assert "PH leaves" in report._page_caption("morphology", 2, 2, "unused")


def test_example_selection_preserves_each_literal_endpoint_age(monkeypatch):
    sample_ids = ["trajectory_000000:8000"]
    data = {"validation": {"sample_ids": sample_ids}, "endpoints": [
        {"arm": "NewShape", "epoch": 300, "receipt": "new300", "native_bank": "new300"},
        {"arm": "NewShape", "epoch": 500, "receipt": "new500", "native_bank": "new500"},
        {"arm": "HistoricalShape", "epoch": 300, "receipt": "old300", "native_bank": "old300"},
    ]}
    bound = {row["receipt"]: {"arm": row["arm"], "epoch": row["epoch"],
              "banks": {"native": {"ref": row["native_bank"]}},
              "assessment": {"sample_ids": sample_ids, "source_native": "source"}}
             for row in data["endpoints"]}
    monkeypatch.setattr(report, "checked_ref", lambda value: value)
    monkeypatch.setattr(report.evidence, "load_endpoint", lambda value: bound[value])
    latest = report._selected_example_endpoints(data)
    assert {arm: endpoint["epoch"] for arm, endpoint in latest.items()} == {"NewShape": 500, "HistoricalShape": 300}
    common = report._selected_example_endpoints(data, selected_epoch=300)
    assert {endpoint["epoch"] for endpoint in common.values()} == {300}
    with pytest.raises(ValueError, match="requested example age"):
        report._selected_example_endpoints(data, selected_epoch=500)


def test_publication_keeps_full_history_identities_without_raw_payloads():
    history = {"run": "/data2/campaign/run", "history": {"path": "/data2/campaign/run/logs/history.jsonl", "sha256": "saved"},
               "component_recording_definitions": {"path": "/data2/campaign/run/logs/definitions.json", "sha256": "typed"},
               "raw_epochs": [{"epoch": 1}, {"epoch": 2}], "trailing_50_epochs": {"large": [1, 2]},
               "complete_epoch_times": [{"epoch": 1, "wall_seconds": 80}], "timed_complete_epochs": 1}
    data = {"histories": {"Progressive100_BaseShape": history}, "endpoints": [{"epoch": 500}]}
    compact = report.publication_summary(data)
    published = compact["histories"]["Progressive100_BaseShape"]
    assert published["history"] == history["history"]
    assert published["component_recording_definitions"] == history["component_recording_definitions"]
    assert published["completed_reporting_epochs"] == 2
    assert not {"raw_epochs", "trailing_50_epochs", "complete_epoch_times"}.intersection(published)
    assert compact["endpoints"] == data["endpoints"]
    assert len(history["raw_epochs"]) == 2  # Figure input remains complete.
