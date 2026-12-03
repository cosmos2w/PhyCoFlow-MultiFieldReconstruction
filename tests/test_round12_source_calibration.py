import random
from types import SimpleNamespace

import numpy as np
import torch

from phycoflow_reconstruction.training import round12_source_calibration as module


def test_training_law_calibration_reuses_endpoints_and_preserves_rng(tmp_path, monkeypatch):
    ids = ["train:1", "train:2"]
    query = torch.tensor([[0, 1], [0, 1]])
    truth = torch.tensor([[[1., 2.], [2., 4.]], [[3., 1.], [4., 2.]]])
    pred = truth + 1
    masses = torch.ones(2, 2)
    provenance = {"sample_ids": ids, "source_checkpoint_sha256": "a" * 64}
    panel = {"schema": "car_source_panel_v1", "provenance": provenance, "members_count": 1,
             "sample_ids": ids, "sample_indices": [1, 2], "query_indices": query, "reference": truth}
    panel_path = tmp_path / "source_panel.pt"
    torch.save(panel, panel_path)
    batch = SimpleNamespace(sample_ids=ids, target_fields=truth, query_coords=torch.zeros(2, 2, 2),
        query_valid_mask=torch.ones(2, 2, dtype=torch.bool), metadata={"query_indices": query},
        obs_indices=torch.tensor([[7, 9], [4, 8]]), obs_field_ids=torch.zeros(2, 2, dtype=torch.long),
        obs_valid_mask=torch.ones(2, 2, dtype=torch.bool))
    calls = []

    class Source:
        def __iter__(self):
            return iter([batch])

        def close(self):
            pass

    def build(*_args, **_kwargs):
        random.random(); np.random.random(); torch.rand(1)
        return Source()

    def generate(*_args, **_kwargs):
        calls.append("selected")
        random.random(); np.random.random(); torch.rand(1)
        return pred

    def complement(_model, endpoint, *_args, **_kwargs):
        calls.append("complement")
        assert endpoint["prediction"] is pred
        endpoint["complement_members"] = (pred[:, :1],)
        endpoint["complement_target"] = truth[:, :1]
        return torch.tensor([[1., 3.], [5., 7.]]), torch.tensor([[2], [2]])

    class Observer:
        def __init__(self, *_args, **_kwargs):
            pass

        def begin_step(self, _step):
            pass

        def score_family(self, _name, _family, prediction, *_args, **_kwargs):
            assert prediction is pred
            return SimpleNamespace(scalar_loss=torch.tensor(2.))

    class Dataset:
        field_names = ("first", "second")

        def __len__(self):
            return 20

    class Model:
        capabilities = SimpleNamespace(generative=False, structured_grid_required=False)

        def train(self, _mode):
            return self

    monkeypatch.setattr(module, "build_training_batch_source", build)
    monkeypatch.setattr(module, "subset_query_batch", lambda value, *_a, **_k: value)
    monkeypatch.setattr(module, "_without_target", lambda value: value)
    monkeypatch.setattr(module, "differentiable_reconstruction", generate)
    monkeypatch.setattr(module, "rotating_field_risks", complement)
    monkeypatch.setattr(module, "batch_measure_context", lambda _batch: {"generated_weights": masses})
    monkeypatch.setattr(module, "ScalableRuntime", Observer)
    family = SimpleNamespace(family_weight=1., conditional_draws=2)
    families = {name: family for name in ("global_distribution", "multiscale_spectrum", "topology")}
    runtime = SimpleNamespace(artifacts={"provenance": provenance}, steps_per_epoch=12)
    config = {"optimization": {"model_mode": "eval", "multitask": {"fidelity_budget": {
        "metric": "physical_member_mse_model_units", "reference_law": "training_selected_complement_v1",
        "relative_increase": .03, "rotating_complement": {"points": 1, "seed": 9}}}},
        "coherence": {"compute_budget": {"batch_size": 64, "point_count": 2}},
        "rollout": {"steps": 4, "solver": "euler"},
        "observation_consistency": {"mode": "endpoint_smooth"},
        "observations": {"fields": {"T": {"count_min": 192, "count_max": 384}}}}
    random.seed(1); np.random.seed(2); torch.manual_seed(3)
    saved = (random.getstate(), np.random.get_state(), torch.get_rng_state().clone())
    output = tmp_path / "training_law.pt"
    reference, report = module.calibrate_cached_point_source(Model(), Dataset(), families, config,
        {name: 1. for name in families}, torch.device("cpu"), runtime, panel_path, output)
    assert calls == ["selected", "complement"]
    assert reference.reference_risks == (3., 5.)
    assert reference.c0 == 6.
    assert report["risk_reference_panel"]["sample_ids"] == ids
    assert report["risk_reference_panel"]["source_mean_risk"] is None
    assert torch.equal(torch.load(output, weights_only=True)["records"][0]["selected_prediction"], pred)
    assert random.getstate() == saved[0]
    assert np.array_equal(np.random.get_state()[1], saved[1][1])
    assert torch.equal(torch.get_rng_state(), saved[2])


def test_cached_calibration_replays_generator_for_real_rotating_complement(tmp_path, monkeypatch):
    from helpers.coherence import _post_config, _write_fixture

    from phycoflow_reconstruction.data.factory import open_field_dataset
    from phycoflow_reconstruction.data.physical_measure import attach_batch_measure
    from phycoflow_reconstruction.data.sensor_protocols import build_observation_batch
    from phycoflow_reconstruction.models import build_model
    from phycoflow_reconstruction.training import rollout
    from phycoflow_reconstruction.training.common import sensor_protocol_from_config

    path = tmp_path / "fields.h5"
    _write_fixture(path)
    config = _post_config(path, tmp_path / "unused")
    config["dataset"].update(coordinate_dim=2, physical_measure="native_rectilinear_area")
    config["model"] = {"name": "senseiver", "width": 8, "num_latents": 4, "heads": 2, "depth": 1}
    config["coherence"]["compute_budget"] = {"batch_size": 1, "point_count": 12}
    config["optimization"]["multitask"] = {"fidelity_budget": {
        "metric": "physical_member_mse_model_units", "relative_increase": .03,
        "reference_law": "training_selected_complement_v1",
        "rotating_complement": {"points": 4, "seed": 17}}}
    dataset = open_field_dataset(config["dataset"], split="train")
    try:
        model = build_model(config["model"], dataset.data_spec)
        selected = attach_batch_measure(dataset, build_observation_batch(
            [dataset[0]], sensor_protocol_from_config(config), query_indices=list(range(12))))
        ids = list(selected.sample_ids)
        provenance = {"sample_ids": ids, "source_checkpoint_sha256": "a" * 64}
        panel = {"schema": "car_source_panel_v1", "provenance": provenance, "members_count": 1,
            "sample_ids": ids, "sample_indices": [0], "query_indices": selected.metadata["query_indices"],
            "reference": selected.target_fields}
        panel_path = tmp_path / "real_source_panel.pt"
        torch.save(panel, panel_path)
        class Source:
            def __iter__(self): return iter([selected])
            def close(self): pass
        class Observer:
            def __init__(self, *_args, **_kwargs): pass
            def begin_step(self, _step): pass
            def score_family(self, *_args, **_kwargs): return SimpleNamespace(scalar_loss=torch.tensor(1.))
        initial_states = []
        real_reconstruct = rollout.differentiable_reconstruction
        def selected_forward(*args, generator, **kwargs):
            initial_states.append(generator.get_state().clone())
            torch.rand(1, generator=generator)
            return real_reconstruct(*args, generator=generator, **kwargs)
        def complement_forward(*args, generator, **kwargs):
            assert len(initial_states) == 1
            assert torch.equal(generator.get_state(), initial_states[0])
            return real_reconstruct(*args, generator=generator, **kwargs)
        monkeypatch.setattr(module, "build_training_batch_source", lambda *_args, **_kwargs: Source())
        monkeypatch.setattr(module, "ScalableRuntime", Observer)
        monkeypatch.setattr(module, "differentiable_reconstruction", selected_forward)
        monkeypatch.setattr(rollout, "differentiable_reconstruction", complement_forward)
        family = SimpleNamespace(family_weight=1., conditional_draws=2)
        families = {name: family for name in ("global_distribution", "multiscale_spectrum", "topology")}
        reference, report = module.calibrate_cached_point_source(model, dataset, families, config,
            {name: 1. for name in families}, torch.device("cpu"),
            SimpleNamespace(artifacts={"provenance": provenance}, steps_per_epoch=12),
            panel_path, tmp_path / "real_training_panel.pt")
        assert len(reference.reference_risks) == 2
        assert report["risk_reference_panel"]["sample_ids"] == ids
    finally:
        dataset.close()
