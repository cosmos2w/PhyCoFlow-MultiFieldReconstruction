import torch

from phycoflow_reconstruction.training.member_dispersion import member_dispersion_penalty


def test_member_dispersion_floor_uses_area_and_leaves_fields_above_the_floor_alone():
    first = torch.tensor([[[1.0, 2.0], [2.0, 2.0]]], dtype=torch.float64, requires_grad=True)
    second = -first.detach().clone().requires_grad_(True)
    area = torch.tensor([[1.0, 3.0]], dtype=torch.float64)
    reference = torch.tensor([5.0, 4.0], dtype=torch.float64)
    loss, ratios = member_dispersion_penalty((first, second), area, reference, fraction=0.9, weight=0.1)
    torch.testing.assert_close(ratios, torch.tensor([0.65, 1.0], dtype=first.dtype))
    torch.testing.assert_close(loss, torch.tensor(0.0125, dtype=first.dtype))
    left, right = torch.autograd.grad(loss, (first, second))
    torch.testing.assert_close(left, -right)
    assert (left[..., 0] < 0).all()
    assert torch.count_nonzero(left[..., 1]) == 0
