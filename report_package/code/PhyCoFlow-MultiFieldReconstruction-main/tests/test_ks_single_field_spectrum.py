"""Public behavioral checks for the separately labeled KS B_SF prototype."""

import importlib.util
import json
import math
from pathlib import Path

import pytest
import torch


def components(prediction, reference, **overrides):
    path = Path(__file__).resolve().parents[1] / "cases/ks/single_field_spectrum.py"
    spec = importlib.util.spec_from_file_location("ks_test_single_field_spectrum", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    settings = {
        "times": torch.arange(prediction.shape[1], dtype=torch.float64) * 0.25,
        "domain_length": 2 * math.pi,
        "lag_steps": (1, 3),
        "band_edges": (0.5, 4.5, 16.0),
        "floor": 1e-12,
        "support_fraction": 1e-8,
    }
    settings.update(overrides)
    return module.single_field_components(prediction, reference, **settings)


def test_identity_and_perturbation_backpropagate_only_to_prediction():
    generator = torch.Generator().manual_seed(604)
    reference = torch.randn(2, 16, 32, generator=generator, dtype=torch.float64)
    reference.requires_grad_()
    before = reference.detach().clone()
    exact = components(reference.detach().clone(), reference)
    for key in ("lag", "band", "total"):
        assert exact[key].item() == 0
    prediction = (
        reference.detach() + 0.2 * torch.randn(reference.shape, generator=generator)
    ).requires_grad_()
    prediction_before = prediction.detach().clone()
    result = components(prediction, reference)
    assert result["total"] > 0
    torch.testing.assert_close(result["total"], (result["lag"] + result["band"]) / 2)
    result["total"].backward()
    assert torch.isfinite(prediction.grad).all() and prediction.grad.norm() > 0
    assert reference.grad is None
    assert torch.equal(reference.detach(), before)
    assert torch.equal(prediction.detach(), prediction_before)


def traveling_wave(n=32, speed=0.4):
    times = torch.arange(24, dtype=torch.float64) * 0.25
    x = torch.arange(n, dtype=torch.float64) * (2 * math.pi / n)
    amplitude = (1 + 0.4 * torch.sin(times)).sqrt()
    field = sum(
        amplitude[:, None] * torch.sin(k * x[None, :] - speed * k * times[:, None]) for k in (1, 6)
    )
    return field[None], amplitude, times


def test_lag_detects_changed_evolution_with_equal_power_but_not_spatial_translation():
    reference, amplitude, times = traveling_wave()
    wrong, _, _ = traveling_wave(speed=-0.2)
    torch.testing.assert_close(
        torch.fft.rfft(reference).abs(), torch.fft.rfft(wrong).abs(), atol=1e-12, rtol=1e-12
    )
    result = components(wrong, reference, times=times)
    expected = []
    for lag in (1, 3):
        left, right = amplitude[:-lag], amplitude[lag:]
        correlation = (left * right).mean() / (left.square().mean() * right.square().mean()).sqrt()
        for k in (1, 6):
            phase = torch.tensor(k * lag * 0.25, dtype=torch.float64)
            expected.append(
                (correlation * (torch.exp(-0.2j * phase) - torch.exp(0.4j * phase))).abs().square()
            )
    torch.testing.assert_close(result["lag"], torch.stack(expected).mean())
    assert result["band"] < 1e-20
    assert result["diagnostics"]["lag_active_counts"] == [[2, 2]]
    shifted = components(reference.roll(7, -1), reference)
    assert shifted["total"] < 1e-20


def test_band_detects_reordered_energy_coupling_and_excludes_constant_bands():
    x = torch.arange(32, dtype=torch.float64) * 2 * math.pi / 32
    energy = torch.tensor([1, 2, 3, 4, 1, 2, 3, 4], dtype=torch.float64)
    reordered = energy[torch.tensor([1, 3, 0, 2, 5, 7, 4, 6])]
    first = energy.sqrt()[:, None] * x.sin()
    constant = torch.sin(12 * x).expand(8, -1)
    reference = (first + energy.sqrt()[:, None] * torch.sin(6 * x) + constant)[None]
    wrong = (first + reordered.sqrt()[:, None] * torch.sin(6 * x) + constant)[None]
    torch.testing.assert_close(energy.sort().values, reordered.sort().values)
    correlation = torch.corrcoef(torch.stack((energy, reordered)))[0, 1]
    result = components(wrong, reference, band_edges=(0.5, 4.5, 8.5, 16.0))
    torch.testing.assert_close(result["band"], (correlation.square() - 1).square())
    assert result["band"] > 0.5
    assert result["diagnostics"]["band_active_pair_counts"] == [1]
    assert result["diagnostics"]["band_excluded_pair_counts"] == [2]


def test_endpoint_pairs_are_nonwrapped_and_physical_lags_are_reported():
    x = torch.arange(32, dtype=torch.float64) * 2 * math.pi / 32
    amplitude = torch.tensor([1, 2, 3, 1, 4, 2], dtype=torch.float64)
    phase = torch.tensor([0, 0.2, 0.7, 0.4, 1.1, 2.7], dtype=torch.float64)
    changed = phase.clone()
    changed[-1] = -1.8
    common = amplitude[:, None] * torch.sin(6 * x)
    reference = (amplitude[:, None] * torch.cos(x + phase[:, None]) + common)[None]
    prediction = (amplitude[:, None] * torch.cos(x + changed[:, None]) + common)[None]
    result = components(prediction, reference, times=torch.arange(6, dtype=torch.float64) * 0.7)

    # Independent scalar sums: no FFT and no circular indexing in the oracle.
    coefficients = [
        [complex(a * math.cos(p), a * math.sin(p)) for a, p in zip(amplitude, angles)]
        for angles in (changed, phase)
    ]
    distances = []
    for lag in (1, 3):
        correlations = []
        for z in coefficients:
            left, right = z[:-lag], z[lag:]
            correlations.append(
                sum(a * b.conjugate() for a, b in zip(left, right))
                / math.sqrt(sum(abs(a) ** 2 for a in left) * sum(abs(b) ** 2 for b in right))
            )
        distances.extend([abs(correlations[0] - correlations[1]) ** 2, 0.0])
    assert result["lag"].item() == pytest.approx(sum(distances) / len(distances), abs=1e-12)
    diagnostics = result["diagnostics"]
    assert diagnostics["physical_lags"] == pytest.approx([0.7, 2.1])
    assert diagnostics["valid_time_pairs"] == [5, 3]
    assert diagnostics["periodic_axes"] == ["space"]


@pytest.mark.parametrize(
    "settings",
    [
        {"lag_steps": ()},
        {"lag_steps": (0,)},
        {"lag_steps": (-1,)},
        {"lag_steps": (True,)},
        {"lag_steps": (1.0,)},
        {"lag_steps": (1, 1)},
        {"lag_steps": (15,)},
        {"times": torch.arange(15, dtype=torch.float64)},
        {"times": torch.arange(16, dtype=torch.float64).flip(0)},
        {"times": torch.arange(16, dtype=torch.float64).square()},
        {"times": torch.full((16,), float("nan"))},
        {"times": torch.zeros(16)},
        {"times": torch.arange(16)},
        {"domain_length": 0},
        {"domain_length": float("inf")},
        {"floor": 0},
        {"floor": float("nan")},
        {"floor": 1e-200},
        {"floor": 1e200},
        {"support_fraction": 0},
        {"support_fraction": 1},
        {"band_edges": (0.5, 16)},
        {"band_edges": (0.5, 8, 4)},
        {"band_edges": (0.5, 0.6, 16)},
        {"band_edges": (0.5, 4.5, 16.1)},
        {"band_edges": (-1, 4, 16)},
        {"band_edges": (0.5, float("nan"), 16)},
    ],
)
def test_invalid_sampling_and_support_configuration_fails_visibly(settings):
    reference = torch.randn(
        2, 16, 32, generator=torch.Generator().manual_seed(70), dtype=torch.float64
    )
    with pytest.raises(ValueError):
        components(reference.clone(), reference, **settings)


@pytest.mark.parametrize(
    "kind",
    [
        "nan_prediction",
        "inf_reference",
        "overflow_prediction",
        "different_dtype",
        "different_shape",
        "empty_batch",
        "short_time",
        "short_space",
        "extra_channel",
        "complex",
        "integer",
        "half",
    ],
)
def test_invalid_fields_and_overflow_fail_visibly(kind):
    reference = torch.randn(
        2, 16, 32, generator=torch.Generator().manual_seed(7), dtype=torch.float64
    )
    prediction = reference.clone()
    if kind == "nan_prediction":
        prediction[0, 0, 0] = float("nan")
    elif kind == "inf_reference":
        reference[0, 0, 0] = float("inf")
    elif kind == "overflow_prediction":
        prediction *= 1e100
    elif kind == "different_dtype":
        prediction = prediction.float()
    elif kind == "different_shape":
        reference = reference[:, :-1]
    elif kind == "empty_batch":
        prediction, reference = prediction[:0], reference[:0]
    elif kind == "short_time":
        prediction, reference = prediction[:, :2], reference[:, :2]
    elif kind == "short_space":
        prediction, reference = prediction[..., :3], reference[..., :3]
    elif kind == "extra_channel":
        prediction, reference = prediction[..., None], reference[..., None]
    else:
        dtype = {"complex": torch.complex128, "integer": torch.int64, "half": torch.float16}[kind]
        prediction, reference = prediction.to(dtype), reference.to(dtype)
    with pytest.raises(ValueError):
        components(prediction, reference)


def test_weak_reference_modes_are_reported_and_zero_prediction_is_finite():
    reference, _, _ = traveling_wave()
    x = torch.arange(32, dtype=torch.float64) * 2 * math.pi / 32
    reference = reference + 3.0 + 1e-8 * torch.sin(10 * x)
    prediction = torch.zeros_like(reference, requires_grad=True)
    result = components(prediction, reference)
    assert result["diagnostics"]["lag_active_counts"] == [[2, 2]]
    assert result["diagnostics"]["lag_excluded_counts"] == [[14, 14]]
    assert result["diagnostics"]["support_source"] == "detached_reference_only"
    assert torch.isfinite(result["total"]) and result["total"] > 0
    result["total"].backward()
    assert torch.isfinite(prediction.grad).all()


@pytest.mark.parametrize("inactive", ["lag", "band"])
def test_inactive_reference_trajectory_cannot_be_hidden_by_an_active_batchmate(inactive):
    reference, _, _ = traveling_wave()
    reference = reference.repeat(2, 1, 1)
    if inactive == "lag":
        reference[1] = 0
    else:
        reference[1] = reference[1, :1].clone().expand_as(reference[1])
    with pytest.raises(ValueError, match=rf"{inactive}.*trajectory indices \[1\]"):
        components(reference.clone(), reference)


def test_common_physical_bands_agree_at_256_and_512_points():
    results = []
    for n in (256, 512):
        reference, amplitude, _ = traveling_wave(n=n)
        wrong, _, _ = traveling_wave(n=n, speed=-0.2)
        result = components(
            wrong,
            reference,
            domain_length=60.0,
            band_edges=tuple(edge * 2 * math.pi / 60 for edge in (0.5, 4.5, 16.0)),
        )
        expected = amplitude.square().mean().item() / 2
        assert result["diagnostics"]["reference_mean_band_energy"][0] == pytest.approx(
            [expected, expected]
        )
        assert result["diagnostics"]["band_mode_counts"] == [4, 12]
        assert result["diagnostics"]["domain_length"] == 60.0
        results.append(result)
    for key in ("lag", "band", "total"):
        torch.testing.assert_close(results[0][key], results[1][key], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("n", [8, 9])
def test_real_fft_energy_weights_include_even_nyquist_only_once(n):
    t = torch.arange(12, dtype=torch.float64)
    x = torch.arange(n, dtype=torch.float64) * 2 * math.pi / n
    amplitudes = (1 + 0.1 * t, 1 + 0.2 * torch.sin(t), 1 + 0.15 * torch.cos(t))
    field = sum(a[:, None] * torch.cos(k * x) for a, k in zip(amplitudes, (1, 3, 4)))[None]
    result = components(field.clone(), field, band_edges=(0.5, 2.5, 4.0))
    energy = result["diagnostics"]["reference_mean_band_energy"][0]
    last_weight = 1.0 if n == 8 else 0.5
    expected = [
        0.5 * amplitudes[0].square().mean().item(),
        (0.5 * amplitudes[1].square() + last_weight * amplitudes[2].square()).mean().item(),
    ]
    assert energy == pytest.approx(expected, abs=1e-12)
    assert sum(energy) == pytest.approx(field.square().mean().item(), abs=1e-12)


def test_trajectories_have_equal_weight_regardless_of_active_mode_count():
    wave, _, _ = traveling_wave()
    wrong_wave, _, _ = traveling_wave(speed=-0.2)
    generator = torch.Generator().manual_seed(88)
    noise = torch.randn(wave.shape, generator=generator, dtype=wave.dtype)
    wrong_noise = noise + 0.3 * torch.randn(wave.shape, generator=generator, dtype=wave.dtype)
    prediction, reference = torch.cat((wrong_wave, wrong_noise)), torch.cat((wave, noise))
    result = components(prediction, reference)
    single = [components(prediction[j : j + 1], reference[j : j + 1]) for j in range(2)]
    reversed_batch = components(prediction.flip(0), reference.flip(0))
    assert result["diagnostics"]["lag_active_counts"] == [[2, 2], [16, 16]]
    for key in ("lag", "band", "total"):
        torch.testing.assert_close(result[key], (single[0][key] + single[1][key]) / 2)
        torch.testing.assert_close(result[key], reversed_batch[key])


def test_autograd_matches_finite_differences_for_both_components():
    generator = torch.Generator().manual_seed(39)
    reference = torch.randn(1, 6, 8, generator=generator, dtype=torch.float64)
    prediction = (
        reference + 0.2 * torch.randn(reference.shape, generator=generator)
    ).requires_grad_()

    def losses(fields):
        result = components(fields, reference, band_edges=(0.5, 2.5, 4.0))
        return result["lag"], result["band"]

    assert torch.autograd.gradcheck(losses, (prediction,), eps=1e-6, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_real_optimizer_step_updates_model_weights_and_reduces_fixture_loss(dtype):
    generator = torch.Generator().manual_seed(912)
    reference = torch.randn(2, 16, 32, generator=generator, dtype=dtype).requires_grad_()
    inputs = reference.detach() + 0.2 * torch.randn(
        reference.shape, generator=generator, dtype=dtype
    )
    # A small differentiable endpoint map, not a KS diffusion-training experiment.
    model = torch.nn.Conv2d(1, 1, kernel_size=(3, 1), padding=(1, 0), bias=False).to(dtype)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([0.08, 0.9, 0.02], dtype=dtype).reshape_as(model.weight))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    before_weights = model.weight.detach().clone()
    before = components(model(inputs[:, None])[:, 0], reference)["total"]
    before.backward()
    assert model.weight.grad.norm() > 0 and torch.isfinite(model.weight.grad).all()
    assert reference.grad is None
    optimizer.step()
    after = components(model(inputs[:, None])[:, 0], reference)["total"]
    assert after < before
    assert not torch.equal(model.weight.detach(), before_weights)


@pytest.mark.parametrize("pairs", [None, [["u", "u"]]])
def test_original_cross_field_b_still_rejects_ks_and_self_pairs(pairs):
    from phycoflow_reconstruction.coherence.families.cross_spectrum.family import (
        CrossSpectrumFamily,
    )
    from phycoflow_reconstruction.contracts import DataSpec
    from phycoflow_reconstruction.data.normalization import FieldNormalizer

    config = {"fields": ["u"]}
    if pairs is not None:
        config["pairs"] = pairs
    with pytest.raises(ValueError, match="unique pairs of distinct fields"):
        CrossSpectrumFamily(
            config, DataSpec(("u",), ("1",), 2, (401, 256)), FieldNormalizer.identity(1)
        )


def test_diagnostics_record_complete_numerical_settings_as_json():
    reference, _, _ = traveling_wave()
    result = components(reference.clone(), reference, floor=1e-10, support_fraction=1e-6)
    diagnostics = json.loads(json.dumps(result["diagnostics"], allow_nan=False))
    assert diagnostics["floor"] == 1e-10
    assert diagnostics["support_fraction"] == 1e-6
    assert diagnostics["lag_steps"] == [1, 3]
    assert diagnostics["component_weights"] == {"lag": 0.5, "band": 0.5}
    assert diagnostics["fft_normalization"] == "forward"
    assert diagnostics["wavenumber_units"] == "radians_per_length"
    assert diagnostics["dtype"] == "torch.float64"


def test_normalized_descriptor_blind_spots_do_not_masquerade_as_mse_accuracy():
    reference, amplitude, times = traveling_wave()
    x = torch.arange(32, dtype=torch.float64) * 2 * math.pi / 32
    rotated = sum(
        amplitude[:, None] * torch.sin(k * x - 0.4 * k * times[:, None] + phase)
        for k, phase in ((1, 0.3), (6, 1.7))
    )[None]
    wrong = 3 * rotated + 2
    assert (wrong - reference).square().mean() > 1
    assert components(wrong, reference)["total"] < 1e-20


@pytest.mark.parametrize("n", [256, 512])
def test_full_401_frame_ks_layout_has_finite_float32_gradients(n):
    times = torch.arange(401, dtype=torch.float32) * 0.25
    x = torch.arange(n, dtype=torch.float32) * 2 * math.pi / n
    amplitude = (1 + 0.4 * times.sin()).sqrt()
    reference = sum(
        amplitude[:, None] * torch.sin(k * x - 0.4 * k * times[:, None]) for k in (1, 6)
    )[None]
    noise = torch.randn(reference.shape, generator=torch.Generator().manual_seed(530))
    prediction = (reference + 0.1 * noise).requires_grad_()
    result = components(prediction, reference, times=times)
    result["total"].backward()
    assert torch.isfinite(prediction.grad).all() and prediction.grad.norm() > 0
    assert result["diagnostics"]["logical_shape"] == [401, n]
    assert result["diagnostics"]["valid_time_pairs"] == [400, 398]
