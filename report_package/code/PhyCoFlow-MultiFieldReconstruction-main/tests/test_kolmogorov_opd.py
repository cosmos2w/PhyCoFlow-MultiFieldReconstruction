"""Behavioral checks for local on-policy teacher distillation."""

from pathlib import Path

import pytest
import torch
from test_kolmogorov_physics import load_case_module


@pytest.fixture(autouse=True)
def case_imports(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "cases/kolmogorov"))


def test_transition_kl_is_gaussian_kl_per_free_coordinate_and_stops_teacher_gradient():
    module = load_case_module("scale_opd")
    state = torch.randn(2, 3, 4, 4)
    student = torch.randn_like(state, requires_grad=True)
    teacher = torch.randn_like(state, requires_grad=True)
    mask = torch.zeros_like(state)
    mask[:, :2, 0, 0] = 1
    a, b, eta = torch.tensor(0.2), torch.tensor(0.6), 0.7
    sm, variance = module.transition_mean(state, student, a, b, eta=eta)
    clean = a.sqrt() * state - (1 - a).sqrt() * student
    epsilon = (1 - a).sqrt() * state + a.sqrt() * student
    expected_variance = eta**2 * (1 - b) / (1 - a) * (1 - a / b)
    torch.testing.assert_close(variance, expected_variance)
    torch.testing.assert_close(sm, b.sqrt() * clean + (1 - b - expected_variance).sqrt() * epsilon)
    tm, _ = module.transition_mean(state, teacher, a, b, eta=eta)
    free = mask == 0
    expected = torch.distributions.kl_divergence(
        torch.distributions.Normal(sm[free], variance.sqrt()),
        torch.distributions.Normal(tm[free], variance.sqrt()),
    ).mean()
    loss = module.transition_kl(student, teacher, a, b, mask, eta=eta)
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert teacher.grad is None
    assert student.grad is not None and student.grad.abs().sum() > 0
    assert torch.count_nonzero(student.grad[mask.bool()]) == 0


def test_rollout_is_detached_target_free_reproducible_and_observation_conditioned():
    from dataclasses import replace

    from test_kolmogorov_physics import laminar_batch

    torch.set_num_threads(2)
    module = load_case_module("scale_opd")
    model = load_case_module("scale_model").PeriodicContextDiffusion(
        3,
        (32, 32),
        base_channels=4,
        channel_multipliers=[1, 2],
        num_res_blocks=1,
        time_embed_dim=8,
        attention_levels=[],
    )
    batch = laminar_batch()
    batch.target_fields = batch.target_fields.float()
    first = module.student_rollout(
        model,
        replace(batch, target_fields=None),
        steps=4,
        eta=0.7,
        generator=torch.Generator().manual_seed(31),
    )
    second = module.student_rollout(
        model, batch, steps=4, eta=0.7, generator=torch.Generator().manual_seed(31)
    )
    assert len(first["states"]) == 3
    for state, other, t in zip(first["states"], second["states"], first["schedule"][:-1]):
        assert not state.requires_grad and state.grad_fn is None
        torch.testing.assert_close(state, other, atol=0, rtol=0)
        alpha = model.alpha_bar[t].to(state)
        imposed = alpha.sqrt() * first["values"] + (1 - alpha).sqrt() * first["initial_noise"]
        torch.testing.assert_close(state * first["mask"], imposed * first["mask"])
    predicted = first["endpoint"].flatten(2).transpose(1, 2)
    torch.testing.assert_close(
        predicted[0, batch.obs_indices[0], batch.obs_field_ids[0]], batch.obs_values[0, :, 0]
    )
    assert all(p.grad is None for p in model.parameters())


def test_local_update_changes_only_student_and_identical_teacher_is_exact_null():
    import copy

    from test_kolmogorov_physics import laminar_batch

    torch.set_num_threads(2)
    module = load_case_module("scale_opd")
    model = load_case_module("scale_model").PeriodicContextDiffusion(
        3,
        (32, 32),
        base_channels=4,
        channel_multipliers=[1, 2],
        num_res_blocks=1,
        time_embed_dim=8,
        attention_levels=[],
    )
    anchor, teacher = copy.deepcopy(model), copy.deepcopy(model)
    batch = laminar_batch()
    batch.target_fields = batch.target_fields.float()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0)
    initial = {k: v.clone() for k, v in model.state_dict().items()}
    null = module.distill_update(
        model, teacher, anchor, batch, optimizer, steps=3, eta=0.7, beta=0.04, seed=1, grad_clip=1
    )
    assert null["loss"] == 0
    assert all(torch.equal(v, initial[k]) for k, v in model.state_dict().items())
    with torch.no_grad():
        for p in teacher.parameters():
            p.add_(0.01 * torch.randn_like(p))
    teacher_state = {k: v.clone() for k, v in teacher.state_dict().items()}
    result = module.distill_update(
        model, teacher, anchor, batch, optimizer, steps=3, eta=0.7, beta=0.04, seed=1, grad_clip=1
    )
    assert result["loss"] > 0 and result["gradient_norm"] > 0
    assert any(not torch.equal(v, initial[k]) for k, v in model.state_dict().items())
    assert all(torch.equal(v, teacher_state[k]) for k, v in teacher.state_dict().items())
    assert all(torch.equal(v, initial[k]) for k, v in anchor.state_dict().items())
    assert all(p.grad is None for p in teacher.parameters())
    assert all(p.grad is None for p in anchor.parameters())


def test_combination_routes_single_teachers_with_balanced_exposure():
    from collections import Counter

    module = load_case_module("scale_opd")
    for arm, teachers in (
        ("AB", {"A", "B"}),
        ("ABC", {"A", "B", "C"}),
        ("ABC_fourier", {"A", "B_fourier", "C"}),
        ("PDE", {"PDE"}),
    ):
        counts = Counter(module.teacher_for_update(arm, step) for step in range(200))
        assert set(counts) == teachers
        assert max(counts.values()) - min(counts.values()) <= 1


def test_opd_experiment_resumes_exactly_and_preserves_frozen_checkpoints(tmp_path, monkeypatch):
    import json
    from pathlib import Path

    import yaml

    torch.set_num_threads(2)
    case = Path(__file__).resolve().parents[1] / "cases/kolmogorov"
    monkeypatch.syspath_prepend(str(case))
    module = load_case_module("scale_opd")
    path = tmp_path / "dns.h5"
    load_case_module("large_dataset").generate_large_dataset(
        path,
        n=16,
        trajectories=12,
        batch_size=4,
        burn_in=0.02,
        duration=0.08,
        save_dt=0.02,
        dt=0.01,
        device="cpu",
    )
    data = load_case_module("scale_data").ScaleData(path, device="cpu", sensors=8, sensor_lattice=8)
    cfg = yaml.safe_load((case / "configs/canonical/scale256.yaml").read_text())
    cfg.update(dataset=str(path), device="cpu", sampling_steps=3, validation_snapshots=1)
    cfg["model"].update(base_channels=4, channel_multipliers=[1, 2], time_embed_dim=8)
    exp = load_case_module("scale_experiment").ScaleExperiment(cfg, data, tmp_path / "run")
    canonical = load_case_module("canonical_benchmark")
    parent = exp.make_model()
    for name in ("Base", "A", "B", "C"):
        dest = exp.output / module.TEACHERS[name]
        dest.parent.mkdir(parents=True, exist_ok=True)
        if name != "Base":
            with torch.no_grad():
                for p in parent.parameters():
                    p.add_(0.001 * torch.randn_like(p))
        canonical.save_checkpoint(dest, parent, step=1, config_hash=exp.config_hash)
        canonical.write_json(dest.parent / "complete.json", {"seconds": 1})
    hashes = {
        name: canonical.file_sha256(exp.output / module.TEACHERS[name])
        for name in ("Base", "A", "B", "C")
    }
    settings = {"steps": 3, "validate_every": 1, "lr": 1e-5, "eta": 0.7, "beta": 0.04}
    resumed = module.OPDExperiment(exp, settings, profile="opd_resume")
    assert resumed.train_child("ABC", max_updates=1)["complete"] is False
    result = resumed.train_child("ABC")
    full = module.OPDExperiment(exp, settings, profile="opd_full")
    full.train_child("ABC")
    a = torch.load(exp.output / "opd_resume/ABC/last.pt", weights_only=True)["model_state"]
    b = torch.load(exp.output / "opd_full/ABC/last.pt", weights_only=True)["model_state"]
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert result["teacher_counts"] == {"A": 1, "B": 1, "C": 1}
    assert all(
        canonical.file_sha256(exp.output / module.TEACHERS[name]) == h for name, h in hashes.items()
    )
    assert json.loads((exp.output / "opd_resume/ABC/complete.json").read_text())["mode"] == "gkd"


def test_followup_selection_excludes_noops_and_mse_guardrail_violations():
    module = load_case_module("scale_opd_report")
    rows = []
    for arm, mse, vort, step in (
        ("post_v1/Data/best.pt", 1, 1, 150),
        ("post_opd_gkd_v1/A/best.pt", 1.01, 0.9, 50),
        ("post_opd_gkd_v1/B/best.pt", 1.00, 0.5, 0),
        ("post_opd_gkd_v1/C/best.pt", 1.06, 0.4, 50),
        ("post_opd_gkd_v1/AB/best.pt", 1.01, 0.8, 100),
        ("post_opd_gkd_v1/ABC/best.pt", 1.01, 0.6, 0),
    ):
        rows.append(
            {
                "arm": arm,
                "seed": 142,
                "trajectory": 0,
                "normalized_mse": mse,
                "vorticity_relative_l2": vort,
                "selected_step": step,
            }
        )
    result = module.select_candidates(rows)
    assert result["single"] == "A"
    assert result["combination"] == "AB"
