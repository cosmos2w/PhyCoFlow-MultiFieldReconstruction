"""Focused numerical contracts for the Round 9 diagnostic readouts."""
from types import SimpleNamespace

import torch

from phycoflow_reconstruction.contracts import ObservationBatch
from scripts.analysis.car_round9_mechanism_audit import pair_identity, probe_score
from scripts.analysis.car_scale_cached_decomposition import fair_terms
from scripts.posttraining.car_round9_train64_fields import evaluate, fixed_rff_weights
from scripts.qualification.car_round9_adam_replay import summarize


class _Prior:
    n_features = 3

    def _features(self, coordinates):
        return torch.cat((coordinates, 2 * coordinates, torch.ones_like(coordinates)), dim=-1)


class _QueryModel:
    num_fields = 2

    def __init__(self):
        self.prior = _Prior()

    def _sample_prior(self, coordinates, generator):
        weights = torch.randn(coordinates.shape[0], self.num_fields, self.prior.n_features,
                              generator=generator, dtype=coordinates.dtype, device=coordinates.device)
        return torch.einsum("bnf,bcf->bnc", self.prior._features(coordinates), weights)

    def sample_source(self, batch, generator):
        return self._sample_prior(batch.query_coords, generator)

    def reconstruct_with_observation_config(self, batch, steps, solver, generator, observation_config):
        return self.sample_source(batch, generator) + batch.query_coords.expand(-1, -1, 2)


def test_full_native_probe_keeps_rff_draws_weights_and_sensor_rows():
    coordinates = torch.arange(7, dtype=torch.float32)[None, :, None].expand(4, -1, -1)
    obs_indices = torch.tensor([[1, 5], [2, 6], [0, 3], [4, 5]])
    obs_fields = torch.tensor([[0, 1], [1, 0], [1, 1], [0, 0]])
    batch = ObservationBatch(
        obs_coords=torch.gather(coordinates, 1, obs_indices[..., None]),
        obs_values=torch.zeros(4, 2, 1), obs_field_ids=obs_fields,
        obs_valid_mask=torch.ones(4, 2, dtype=torch.bool), query_coords=coordinates,
        query_valid_mask=torch.ones(4, 7, dtype=torch.bool), target_fields=torch.zeros(4, 7, 2),
        sample_ids=("case:0", "case:1", "case:2", "case:3"), obs_indices=obs_indices,
        logical_shapes=((7,),) * 4, metadata={"query_indices": torch.arange(7).repeat(4, 1)},
    )
    dataset = SimpleNamespace(physical_weights=torch.arange(1.0, 8.0),
                              normalizer=SimpleNamespace(scale=torch.tensor([2.0, 3.0])))
    config = {"rollout": {"steps": 4, "solver": "euler"}, "observation_consistency": {}}
    seed = 47
    state = torch.Generator().manual_seed(seed).get_state()
    model = _QueryModel()
    weights = fixed_rff_weights(model, batch, seed, state)
    grouped = evaluate(model, batch, dataset, config, seed, state, weights, condition_batch_size=2)
    whole = evaluate(model, batch, dataset, config, seed, state, weights, condition_batch_size=4)
    for key in ("member_mse_model_units", "mean_output_mse_model_units",
                "unbiased_member_variance_model_units", "sensor_error_sum_model_units"):
        torch.testing.assert_close(torch.tensor(grouped[key]), torch.tensor(whole[key]))
    torch.testing.assert_close(torch.tensor(grouped["member_mse_dataset_units_squared"]),
                               torch.tensor(grouped["member_mse_model_units"]) * torch.tensor([4.0, 9.0]))
    assert grouped["sensor_counts"] == [[1, 1], [1, 1], [0, 2], [2, 0]]


def test_fair_pair_identity_and_directional_probe():
    members = torch.tensor([[[[0.2], [0.7]]], [[[0.4], [0.1]]],
                            [[[0.8], [0.5]]], [[[0.6], [0.9]]]], dtype=torch.float64)
    truth = torch.tensor([[[0.3], [0.5]]], dtype=torch.float64)
    masses = torch.tensor([0.2, 0.8], dtype=torch.float64)

    def parts(values):
        attraction, separation = fair_terms(values.reshape(len(values), 1, -1), truth.reshape(1, -1))
        return attraction.mean(), separation.mean()

    identity = pair_identity(parts, members)
    assert identity["absolute_difference"] < 1e-12
    result = probe_score(parts, members, truth, masses, epsilon=1e-4)
    for part in ("attraction", "separation", "fair_score", "field_risk_mean_model_units"):
        for direction in ("mean_away_from_truth", "centered_spread"):
            predicted = 1e-4 * result[part]["directional_derivative"][direction]
            actual = result[part]["finite_delta"][direction]
            assert abs(predicted-actual) < 1e-7


def test_actual_action_projection_separates_mean_and_spread():
    members = torch.tensor([[[[0.5], [1.0]], [[1.5], [3.0]]]], dtype=torch.float64)
    mean = members.mean(1, keepdim=True)
    truth = torch.zeros(1, 2, 1, dtype=torch.float64)
    changed = 1.2 * mean + 1.1 * (members-mean)
    first = {"members": members, "truth": truth, "masses": torch.tensor([[0.2, 0.8]])}
    last = {**first, "members": changed}
    identity = {"sample_ids": ["case:0"], "observation_sha256": "same", "selected_sha256": "same",
                "complement_sha256": "same", "member_generator_sha256": "same", "query_sha256": "same"}
    before = {**identity, "family_values": {"state": 1.0}, "field_risk": [1.0]}
    after = {**identity, "family_values": {"state": 0.9}, "field_risk": [1.1]}
    result = summarize(before, after, torch.tensor([[2.0, 3.0]]), torch.tensor([[4.0, 5.0]]),
                       torch.tensor([0.1, 0.2]), ("state",), first, last)
    assert abs(result["family_first_order_delta"]["state"]-0.8) < 1e-7
    assert abs(result["field_first_order_delta"][0]-1.4) < 1e-7
    assert abs(result["endpoint_finite_change"]["mean_error_projection_fraction"][0]-0.2) < 1e-7
    assert abs(result["endpoint_finite_change"]["spread_projection_fraction"][0]-0.1) < 1e-7
