"""The bounded action diagnostic preserves its physical risk and coupling meanings."""

from copy import deepcopy

import pytest
import torch

from phycoflow_reconstruction.training.fidelity_quadrature import stratified_field_risks
from scripts.qualification.car_round11_constraint_mechanism import (
    endpoint_risk_summary,
    individual_field_products,
    metric_deltas,
    require_coupling,
)


@pytest.mark.parametrize("members", [1, 2])
def test_member_mse_decomposition_uses_same_nonuniform_sampled_physical_measure(members):
    generator = torch.Generator().manual_seed(72)
    selected = torch.randn(2, members, 3, 5, generator=generator, dtype=torch.float64)
    complement_members = torch.randn(2, members, 2, 5, generator=generator, dtype=torch.float64)
    selected_truth = torch.randn(2, 3, 5, generator=generator, dtype=torch.float64)
    complement_truth = torch.randn(2, 2, 5, generator=generator, dtype=torch.float64)
    sites = torch.tensor([[0, 2, 4], [1, 3, 5]])
    complement = torch.tensor([[1, 5], [0, 6]])
    native = torch.tensor([0.0, 1.0, 2.0, 4.0, 8.0, 3.0, 7.0], dtype=torch.float64)
    risks = stratified_field_risks(selected, selected_truth, complement_members, complement_truth,
                                  sites, complement, native, metric="member_mse")
    endpoint = {"members": tuple(selected.unbind(1)), "complement_members": tuple(complement_members.unbind(1)),
                "target": selected_truth, "complement_target": complement_truth, "query_indices": sites}
    result = endpoint_risk_summary(endpoint, risks, complement, native)
    torch.testing.assert_close(result["member_mse"], result["ensemble_mean_mse"] + result["population_spread"],
                               rtol=1e-13, atol=1e-14)
    assert result["member_count"] == members and len(result["endpoint_sha256"]) == 2
    if members == 1:
        assert torch.count_nonzero(result["population_spread"]) == 0
    else:
        # The spread is the population member variance, so it belongs directly
        # in the member-MSE identity rather than the unbiased signed mean-risk correction.
        assert (result["population_spread"] > 0).all()
    deltas = metric_deltas(result, result)
    assert all(torch.count_nonzero(value) == 0 for value in deltas.values())


def test_individual_field_products_distinguish_direction_and_actual_adam_displacement():
    rows = torch.tensor([[1.0, 0.0], [0.0, 2.0], [1.0, -2.0], [-0.5, 0.3], [0.0, 0.0]], dtype=torch.float64)
    payload = {"composed": torch.tensor([0.4, -0.2]), "clipped": torch.tensor([0.2, -0.1]),
               "displacement": torch.tensor([-0.001, 0.003])}
    products = individual_field_products(rows, payload)
    for field, gradient in enumerate(rows):
        for key, source in (("gradient_dot_composed_direction", "composed"),
                            ("gradient_dot_clipped_direction", "clipped"),
                            ("gradient_dot_actual_displacement", "displacement")):
            torch.testing.assert_close(products[key][field], torch.dot(gradient, payload[source].double()))
    assert products["gradient_dot_composed_direction"][0] > 0
    assert products["gradient_dot_actual_displacement"][0] < 0
    assert products["gradient_dot_actual_displacement"][1] > 0


def test_independent_draws_retain_observations_query_and_condition_order():
    reference = {"sample_ids": ["train:5", "train:11"], "observations": "observed",
                 "selected": "selected", "query": "observer", "member_generator": "action",
                 "complement": "action_complement"}
    require_coupling(deepcopy(reference), reference, independent=False)
    independent = {**reference, "member_generator": "independent", "complement": "independent_complement"}
    require_coupling(independent, reference, independent=True)
    with pytest.raises(ValueError, match="changed observations"):
        require_coupling({**independent, "observations": "different"}, reference, independent=True)
    with pytest.raises(ValueError, match="reused the action generator"):
        require_coupling({**independent, "member_generator": "action"}, reference, independent=True)
    with pytest.raises(ValueError, match="reused the action complement"):
        require_coupling({**independent, "complement": "action_complement"}, reference, independent=True)
