"""Training monitoring keeps progress artifacts current and restart-safe."""

import json

import pytest

from phycoflow_reconstruction.training.monitoring import TrainingMonitor


def test_sparse_coherence_epochs_ignore_missing_gradients_and_count_updates(tmp_path):
    (tmp_path / "metrics").mkdir()
    monitor = TrainingMonitor(
        tmp_path,
        start_step=0,
        final_step=3,
        configured_steps=3,
        steps_per_epoch=3,
        description="test",
        enabled=False,
    )
    for step, value in enumerate((float("nan"), 2.0, None), 1):
        monitor._accumulate_epoch(
            {
                "step": step,
                "coherence_grad_norm": value,
                "coherence_applied": step == 2,
                "update_mode": "weighted_sum" if step == 2 else "data_only",
            }
        )
    row = monitor._flush_epoch(epoch=1, step=3)
    assert row["coherence_grad_norm"] == 2.0
    assert row["finite_counts"]["coherence_grad_norm"] == 1
    assert row["coherence_applied"] is True
    assert row["coherence_applied_fraction"] == pytest.approx(1 / 3)
    assert row["update_mode"] == "mixed"
    assert row["update_mode_counts"] == {"weighted_sum": 1, "data_only": 2}
    assert "NaN" not in (tmp_path / "logs/history.jsonl").read_text()
    monitor.close()


def test_monitor_loads_history_and_updates_loss_figure(tmp_path):
    metrics = tmp_path / "logs"
    metrics.mkdir()
    monitor = TrainingMonitor(
        tmp_path,
        start_step=0,
        final_step=2,
        configured_steps=2,
        steps_per_epoch=2,
        description="test:model",
        enabled=False,
        plot_every_steps=1,
    )
    monitor.record({"step": 1, "total": 3.0}, lr=1.0e-4)
    assert not (metrics / "history.jsonl").exists()
    monitor.record({"step": 2, "total": 1.0, "coherence_loss": 4.0}, lr=1.0e-4)
    assert monitor._epoch_coordinates([1, 2, 3, 4]) == [0.5, 1.0, 1.5, 2.0]
    monitor.record_validation(
        {
            "global_step": 2,
            "training_epoch": 1.0,
            "loss": 2.5,
            "components": {"data_mse": 2.5},
            "validation_plot_label": "VALIDATION100 · mean 5-field MSE · model units squared · Q4096",
        }
    )
    monitor.finish_step(checkpoint_checked=True, best_checkpoint_saved=True)
    monitor.close(checkpoint_checked=True, best_checkpoint_saved=True)

    history = json.loads((metrics / "history.jsonl").read_text())
    assert history == {
        "batches": 2,
        "epoch": 1,
        "epoch_complete": True,
        "step": 2,
        "total": 2.0,
        "coherence_loss": 4.0,
        "finite_counts": {"total": 2, "coherence_loss": 1},
        "update_mode_counts": {},
    }
    assert (tmp_path / "logs/loss_history.png").stat().st_size > 0
    assert monitor.last_epoch_report is not None
    assert monitor.last_epoch_report["total"] == 2.0
    assert monitor.last_epoch_report["coherence_loss"] == 4.0
    assert monitor.last_epoch_report["validation_loss"] == 2.5
    assert monitor.last_epoch_report["best"] == "saved"
    assert monitor.last_epoch_report["train_seconds"] >= 0.0
    assert monitor.last_epoch_report["wall_seconds"] >= monitor.last_epoch_report["train_seconds"]
    validation_history = json.loads((metrics / "validation_history.jsonl").read_text())
    assert validation_history["validation_loss"] == 2.5
    assert (
        validation_history["validation_plot_label"]
        == "VALIDATION100 · mean 5-field MSE · model units squared · Q4096"
    )
    reloaded = TrainingMonitor(
        tmp_path,
        start_step=2,
        final_step=2,
        configured_steps=2,
        steps_per_epoch=2,
        description="test",
        enabled=False,
    )
    assert reloaded._validation_plot_label == validation_history["validation_plot_label"]
    reloaded.close()


def test_loss_figure_uses_independent_panels_without_duplicate_overview(tmp_path):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    (tmp_path / "metrics").mkdir()
    monitor = TrainingMonitor(
        tmp_path,
        start_step=0,
        final_step=2,
        configured_steps=2,
        steps_per_epoch=1,
        description="post_training:fixture",
        enabled=False,
        plot_every_steps=10,
    )
    monitor._capture(
        {
            "step": 1,
            "data_loss": 1.0,
            "coherence_loss": 1.0e-3,
            "validation_loss": 0.1,
        }
    )
    monitor._capture(
        {
            "step": 2,
            "data_loss": 0.8,
            "coherence_loss": 2.0e-4,
            "validation_loss": 0.09,
        }
    )

    figure = monitor._build_loss_figure(plt)
    assert len(figure.axes) == 4
    title_axis, data_axis, _coherence_axis, validation_axis = figure.axes
    assert [text.get_text() for text in title_axis.texts] == [
        "Post-training objectives",
        "Independent y axes · heights are not additive or a measure of gradient/update influence",
    ]
    assert [axis.get_title(loc="left") for axis in figure.axes[1:]] == [
        "Data objective · pre-update weight",
        "Coherence objective · family-weighted",
        "Fixed validation objective",
    ]
    assert all(len(axis.lines) == 1 for axis in figure.axes[1:])
    assert all(axis.get_yscale() == "log" for axis in figure.axes[1:])
    assert validation_axis.lines[0].get_marker() == "o"
    assert [text.get_text() for text in validation_axis.texts] == [
        "Fixed validation · recorded metric"
    ]
    figure.canvas.draw()
    assert validation_axis.get_position().width > 1.5 * data_axis.get_position().width
    plt.close(figure)

    monitor._plot()
    assert [path.name for path in (tmp_path / "logs").glob("*.png")] == ["loss_history.png"]
    monitor.close()


@pytest.mark.parametrize(
    ("values", "scale", "label"),
    [
        ([0.20, 0.19, 0.18], "log", "Loss (log)"),
        ([0.20, 0.0, 0.18], "symlog", "Loss (symmetric log)"),
        ([-0.1, 0.0, 0.2], "symlog", "Loss (symmetric log)"),
        ([-0.1, -0.11, -0.12], "symlog", "Loss (symmetric log)"),
        ([0.0, 0.0, 0.0], "symlog", "Loss (symmetric log)"),
    ],
)
def test_loss_axis_keeps_signed_and_zero_observations(values, scale, label):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from phycoflow_reconstruction.training.history_plotting import style_loss_axis

    figure, axis = plt.subplots()
    (recorded,) = axis.plot([1, 2, 3], values)
    style_loss_axis(axis)
    assert axis.get_yscale() == scale
    assert axis.get_ylabel() == label
    assert list(recorded.get_ydata()) == values
    assert axis.get_ylim()[0] <= min(values) <= max(values) <= axis.get_ylim()[1]
    figure.canvas.draw()
    plt.close(figure)


def test_latent_flow_curves_use_log_scale_for_both_recorded_losses(tmp_path):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    (tmp_path / "resolved_config.yaml").write_text(
        "model: {name: latent_fm, stage: 2}\nruntime: {ordered_base_recording: true}\n"
    )
    (tmp_path / "run_manifest.json").write_text('{"training_split_sample_count": 8}')
    monitor = TrainingMonitor(
        tmp_path, start_step=0, final_step=2, configured_steps=2, steps_per_epoch=1,
        description="base:latent_fm", enabled=False,
    )
    monitor._capture({"step": 1, "total": 0.20, "latent_flow_mse": 0.20, "autoencoder_mse": 0.00003})
    monitor._capture({"step": 2, "total": 0.19, "latent_flow_mse": 0.19, "autoencoder_mse": 0.00004})
    figure = monitor._build_loss_figure(plt)
    assert [axis.get_title(loc="left") for axis in figure.axes[1:]] == [
        "Latent flow velocity MSE", "Frozen codec reconstruction MSE (diagnostic)",
    ]
    assert all(axis.get_yscale() == "log" for axis in figure.axes[1:])
    plt.close(figure)
    monitor.close()


def test_loss_figure_keeps_family_breakdown_in_the_coherence_figure(tmp_path):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    (tmp_path / "metrics").mkdir()
    monitor = TrainingMonitor(
        tmp_path,
        start_step=0,
        final_step=2,
        configured_steps=2,
        steps_per_epoch=1,
        description="test:multi-family",
        enabled=False,
        plot_every_steps=10,
    )
    for step, total, global_distribution, cross_spectrum in (
        (1, 0.7, 0.4, 0.3),
        (2, 0.5, 0.3, 0.2),
    ):
        monitor._capture(
            {
                "step": step,
                "coherence_loss": total,
                "coherence_family/global_distribution/weighted_contribution": global_distribution,
                "coherence_family/cross_spectrum/weighted_contribution": cross_spectrum,
            }
        )

    figure = monitor._build_loss_figure(plt)
    coherence_axis = next(axis for axis in figure.axes if axis.get_title(loc="left") == "Coherence")
    assert len(coherence_axis.lines) == 1
    assert not any(
        line.get_label().startswith("coherence_family/")
        for axis in figure.axes
        for line in axis.lines
    )
    assert coherence_axis.get_yscale() == "log"
    plt.close(figure)
    monitor.close()


def test_optimization_figure_separates_gradient_norms_alignment_and_conflict(tmp_path):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    (tmp_path / "metrics").mkdir()
    monitor = TrainingMonitor(
        tmp_path,
        start_step=0,
        final_step=2,
        configured_steps=2,
        steps_per_epoch=1,
        description="post:fixture",
        enabled=False,
    )
    for step, cosine, conflict in ((1, 0.2, 0.0), (2, -0.4, 0.5)):
        monitor._capture(
            {
                "step": step,
                "data_grad_norm": 4.0 / step,
                "coherence_grad_norm": 2.0 / step,
                "combined_grad_norm": 5.0 / step,
                "gradient_cosine": cosine,
                "gradient_conflict_fraction": conflict,
            }
        )

    figure = monitor._build_optimization_figure(plt)
    assert figure is not None
    assert len(figure.axes) == 3
    norm_axis, cosine_axis, conflict_axis = figure.axes
    assert norm_axis.get_title(loc="left") == "Gradient norms · epoch means"
    assert len(norm_axis.lines) == 3
    assert cosine_axis.get_ylim() == (-1.0, 1.0)
    assert cosine_axis.get_ylabel() == "Mean cosine"
    assert conflict_axis.get_ylim() == (0.0, 1.0)
    assert conflict_axis.get_ylabel() == "Updates with conflict"
    figure.canvas.draw()
    plt.close(figure)
    monitor.close()


def test_monitor_resets_progress_at_each_epoch(tmp_path):
    (tmp_path / "metrics").mkdir()
    monitor = TrainingMonitor(
        tmp_path,
        start_step=0,
        final_step=6,
        configured_steps=6,
        steps_per_epoch=3,
        description="test:model",
        enabled=True,
        plot_every_steps=100,
    )

    monitor.record({"step": 1, "total": 2.0})
    assert monitor.active_epoch == 1
    assert monitor.progress.total == 3
    assert monitor.progress.n == 1

    monitor.record({"step": 2, "total": 1.5})
    monitor.record({"step": 3, "total": 1.0})
    monitor.finish_step(checkpoint_checked=True, best_checkpoint_saved=False)
    assert monitor.last_epoch_report is not None
    assert monitor.last_epoch_report["best"] == "unchanged"
    assert monitor.last_epoch_report["total"] == 1.5
    monitor.record({"step": 4, "total": 0.8})
    assert monitor.active_epoch == 2
    assert monitor.progress.total == 3
    assert monitor.progress.n == 1
    monitor.close()


def test_plot_interval_is_measured_in_epochs(tmp_path):
    (tmp_path / "metrics").mkdir()
    monitor = TrainingMonitor(
        tmp_path,
        start_step=0,
        final_step=12,
        configured_steps=12,
        steps_per_epoch=3,
        description="test:model",
        enabled=False,
        plot_every_steps=3,
    )
    plotted_at: list[int] = []
    monitor._plot = lambda: plotted_at.append(monitor._steps["total"][-1])

    for step in range(1, 13):
        monitor.record({"step": step, "total": float(step)})
        monitor.finish_step()

    assert plotted_at == [3, 9, 12]
    history = [
        json.loads(line) for line in (tmp_path / "logs" / "history.jsonl").read_text().splitlines()
    ]
    assert [row["epoch"] for row in history] == [1, 2, 3, 4]
    assert [row["total"] for row in history] == [2.0, 5.0, 8.0, 11.0]
    monitor.close()


def test_truncated_epoch_writes_one_explicit_partial_history_row(tmp_path):
    (tmp_path / "metrics").mkdir()
    monitor = TrainingMonitor(
        tmp_path,
        start_step=0,
        final_step=2,
        configured_steps=6,
        steps_per_epoch=3,
        description="test:model",
        enabled=False,
        plot_every_steps=10,
    )
    monitor.record({"step": 1, "total": 4.0, "update_mode": "weighted_sum"})
    monitor.record({"step": 2, "total": 2.0, "update_mode": "weighted_sum"})

    history = json.loads((tmp_path / "logs" / "history.jsonl").read_text())
    assert history["epoch"] == 1
    assert history["batches"] == 2
    assert history["epoch_complete"] is False
    assert history["total"] == 3.0
    assert history["update_mode"] == "weighted_sum"


def test_config_singleton_monitor_uses_recorded_diagnostics_and_visible_marks(tmp_path):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    (tmp_path / "metrics").mkdir()
    monitor = TrainingMonitor(
        tmp_path,
        start_step=0,
        final_step=1,
        configured_steps=1,
        steps_per_epoch=1,
        description="post_training:test",
        enabled=False,
    )
    monitor._capture(
        {
            "step": 1,
            "data_loss": 0.02,
            "coherence_loss": 0.5,
            "data_retention_objective": "paired_endpoint_field_budget",
            "total_semantics": "parameter_direction_without_scalar_objective",
        }
    )
    figure = monitor._build_loss_figure(plt)
    assert figure.axes[0].texts[0].get_text() == "Post-training diagnostics"
    assert [axis.get_title(loc="left") for axis in figure.axes[1:]] == [
        "Sampled TRAIN paired-endpoint data diagnostic",
        "Coherence reporting sum",
    ]
    assert all(axis.lines[0].get_marker() == "o" for axis in figure.axes[1:])
    assert [list(axis.lines[0].get_ydata()) for axis in figure.axes[1:]] == [[0.02], [0.5]]
    assert all(axis.get_ylabel() == "Recorded value (log)" for axis in figure.axes[1:])
    plt.close(figure)
    monitor.close()


def test_mixed_coherence_monitor_does_not_label_config_reporting_sum_as_objective(tmp_path):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    (tmp_path / "metrics").mkdir()
    monitor = TrainingMonitor(
        tmp_path,
        start_step=0,
        final_step=2,
        configured_steps=2,
        steps_per_epoch=1,
        description="post_training:test",
        enabled=False,
    )
    monitor._capture({"step": 1, "coherence_loss": 1.0})
    monitor._capture(
        {
            "step": 2,
            "coherence_loss": 0.5,
            "total_semantics": "parameter_direction_without_scalar_objective",
        }
    )
    figure = monitor._build_loss_figure(plt)
    assert figure.axes[1].get_title(loc="left") == "Coherence values · includes reporting sums"
    assert figure.axes[1].get_ylabel() == "Recorded value (log)"
    plt.close(figure)
    monitor.close()


def test_config_semantics_are_restored_from_history_on_resume(tmp_path):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    (tmp_path / "metrics").mkdir()
    (tmp_path / "metrics/history.jsonl").write_text(
        json.dumps(
            {
                "step": 1,
                "coherence_loss": 0.5,
                "data_loss": 0.02,
                "data_retention_objective": "paired_endpoint_field_budget",
                "total_semantics": "parameter_direction_without_scalar_objective",
            }
        )
        + "\n"
    )
    monitor = TrainingMonitor(
        tmp_path,
        start_step=1,
        final_step=2,
        configured_steps=2,
        steps_per_epoch=1,
        description="post_training:test",
        enabled=False,
    )
    assert monitor._coherence_semantics == {"direction"}
    assert monitor._data_semantics == {"paired"}
    figure = monitor._build_loss_figure(plt)
    assert [axis.get_title(loc="left") for axis in figure.axes[1:]] == [
        "Sampled TRAIN paired-endpoint data diagnostic",
        "Coherence reporting sum",
    ]
    plt.close(figure)
    monitor.close()


def test_resume_combines_legacy_and_current_history_and_deduplicates_symlinks(tmp_path):
    from phycoflow_reconstruction.run_logs import history_paths
    from phycoflow_reconstruction.training.run_store import RunStore

    metrics = tmp_path / "metrics"
    metrics.mkdir()
    legacy = metrics / "history.jsonl"
    original = json.dumps({"step": 1, "epoch": 1, "total": 3.0}) + "\n"
    legacy.write_text(original)
    monitor = TrainingMonitor(
        tmp_path,
        start_step=1,
        final_step=2,
        configured_steps=2,
        steps_per_epoch=1,
        description="test",
        enabled=False,
    )
    monitor.record({"step": 2, "total": 2.0})
    monitor.close()
    assert monitor._values["total"] == [3.0, 2.0]
    assert legacy.read_text().startswith(original)
    assert legacy.read_text().count("\n") == 2
    current = tmp_path / "logs/history.jsonl"
    assert current.is_symlink() and current.samefile(legacy)
    assert len(history_paths(tmp_path, "history.jsonl")) == 1
    assert (tmp_path / "logs/loss_history.pdf").read_bytes().startswith(b"%PDF")
    RunStore(tmp_path, {}).recover_metric_histories(1)
    assert current.is_symlink()
    assert legacy.read_text() == original

    # New runs expose the legacy location as an alias in the other direction.
    store = RunStore.create(tmp_path, "new", {})
    store.append_history({"step": 1})
    alias = store.run_dir / "metrics/history.jsonl"
    assert alias.is_symlink() and alias.samefile(store.run_dir / "logs/history.jsonl")
    assert len(history_paths(store.run_dir, "history.jsonl")) == 1
