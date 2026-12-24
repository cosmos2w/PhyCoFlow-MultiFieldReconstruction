"""CPU-only contracts for the optional Round 9 main-report export."""

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.analysis import report_car_round9 as report


def test_pdf_cli_sets_plotting_caches_before_imports(tmp_path, monkeypatch):
    for name in ("MPLCONFIGDIR", "XDG_CACHE_HOME", "KEOPS_CACHE_FOLDER"):
        monkeypatch.delenv(name, raising=False)
    home = os.environ.get("HOME")
    report._configure_cli_export_cache(["--pdf", "--pdf-cache-dir", str(tmp_path)])
    for name in ("MPLCONFIGDIR", "XDG_CACHE_HOME", "KEOPS_CACHE_FOLDER"):
        assert Path(os.environ[name]).is_dir() and Path(os.environ[name]).is_relative_to(tmp_path)
    assert os.environ.get("HOME") == home


def test_pdf_export_uses_explicit_cache_and_preserves_report(tmp_path, monkeypatch):
    output = tmp_path / "report"
    output.mkdir()
    markdown = output / "ROUND9_REPORT.md"
    text = ("# Synthetic layout fixture\n\n| Arm | Age | Value |\n|---|---:|---|\n"
            "| SecondSeed_ProgressiveBudget_BaseShape | 100 | A − R |\n\n"
            "[Figure](figures/state_scale.pdf) · [Evidence](evidence_index.json)\n")
    markdown.write_text(text)
    calls = []

    def render(command, **kwargs):
        calls.append((command, kwargs))
        Path(command[command.index("--output") + 1]).write_bytes(b"%PDF-1.4 synthetic fixture\n")
        return SimpleNamespace(returncode=0, stdout="rendered fixture")

    monkeypatch.setattr(report.subprocess, "run", render)
    pdf = report.export_main_pdf(markdown, cache_dir=tmp_path / "campaign-cache")
    command, options = calls[0]
    assert "--pdf-engine=pdflatex" in command and options["cwd"] == output.resolve()
    assert options["env"].get("HOME") == os.environ.get("HOME")
    for variable in ("TMPDIR", "XDG_CACHE_HOME", "XDG_CONFIG_HOME", "TEXMFHOME", "TEXMFVAR",
                     "TEXMFCONFIG", "TEXMFCACHE", "TEXMFOUTPUT"):
        assert Path(options["env"][variable]).is_relative_to(tmp_path / "campaign-cache")
    source = Path(command[-1]).read_text()
    assert "SecondSeed_ProgressiveBudget_BaseShape | 100 | A − R" in source
    assert "[Figure](figures/state_scale.pdf) · [Evidence](evidence_index.json)" in source
    assert "|------------------------|------:|--------------|" in source
    assert markdown.read_text() == text
    receipt = json.loads((output / "pdf_render_receipt.json").read_text())
    assert receipt["pdf_engine"] == "pdflatex" and receipt["main_pdf"]["path"] == "report.pdf"
    assert receipt["source_markdown"]["path"] == markdown.name and pdf.read_bytes().startswith(b"%PDF")
    assert (output / receipt["build_log"]).resolve().read_text() == "rendered fixture"
    with pytest.raises(FileExistsError):
        report.export_main_pdf(markdown, cache_dir=tmp_path / "campaign-cache")


def test_pdf_export_keeps_failure_log_without_publishing_pdf(tmp_path, monkeypatch):
    markdown = tmp_path / "ROUND9_REPORT.md"
    markdown.write_text("# Synthetic layout fixture\n")
    monkeypatch.setattr(report.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=1, stdout="typeset failed"))
    with pytest.raises(RuntimeError, match="see .*pandoc.log"):
        report.export_main_pdf(markdown, cache_dir=tmp_path / "cache")
    assert not (tmp_path / "report.pdf").exists()
    assert not (tmp_path / "pdf_render_receipt.json").exists()
    logs = list((tmp_path / "cache").glob("round9_pdf_export_*/pandoc.log"))
    assert len(logs) == 1 and logs[0].read_text() == "typeset failed"


@pytest.mark.parametrize("with_pdf", [False, True])
def test_cli_export_is_optional_and_forwards_cache(tmp_path, monkeypatch, with_pdf):
    source = tmp_path / "readout.json"
    destination = tmp_path / "report"
    cache = tmp_path / "campaign-cache"
    markdown = destination / "ROUND9_REPORT.md"
    calls = []
    monkeypatch.setattr(report, "render", lambda readout, output, *, narrative: markdown)
    monkeypatch.setattr(report, "export_main_pdf", lambda path, *, cache_dir: calls.append((path, cache_dir)) or destination / "report.pdf")
    options = ["--pdf", "--pdf-cache-dir", str(cache)] if with_pdf else []
    monkeypatch.setattr(sys, "argv", ["report", "--readout", str(source), "--output", str(destination), *options])
    report.main()
    assert calls == ([(markdown, cache)] if with_pdf else [])


def test_cli_requires_explicit_pdf_cache_before_render(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(report, "render", lambda *args, **kwargs: pytest.fail("render must not start"))
    monkeypatch.setattr(sys, "argv", ["report", "--readout", str(tmp_path / "readout.json"),
                                      "--output", str(tmp_path / "report"), "--pdf"])
    with pytest.raises(SystemExit) as exc:
        report.main()
    assert exc.value.code == 2
    assert "--pdf and --pdf-cache-dir must be supplied together" in capsys.readouterr().err
