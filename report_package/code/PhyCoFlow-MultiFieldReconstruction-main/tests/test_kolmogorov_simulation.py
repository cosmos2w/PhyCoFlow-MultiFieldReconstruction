"""Numerical solver checks independent of reconstruction-model training."""

import math

import torch
from test_kolmogorov_physics import load_case_module


def test_etdrk4_preserves_forced_laminar_equilibrium_and_pressure_gauge():
    solver = load_case_module("simulation").KolmogorovSolver(32, dt=0.01)
    y = torch.arange(32, dtype=torch.float64) * (2 * math.pi / 32)
    omega = (-10 * torch.cos(4 * y))[:, None].expand(32, 32)[None]
    state = torch.fft.fft2(omega)
    initial = solver.fields(state)
    for _ in range(10):
        state = solver.step(state)
    assert torch.allclose(solver.fields(state), initial, atol=1e-10, rtol=1e-10)
    assert solver.fields(state)[:, 2].mean().abs() < 1e-12


def test_solver_converges_with_timestep_and_resolution():
    cls = load_case_module("simulation").KolmogorovSolver
    solutions = []
    for n, dt in ((32, 0.02), (32, 0.01), (64, 0.01)):
        solver = cls(n, dt=dt)
        state = solver.initial([19])
        for _ in range(round(0.2 / dt)):
            state = solver.step(state)
        fields = solver.fields(state)
        solutions.append(fields[..., :: n // 32, :: n // 32])
    assert torch.max(torch.abs(solutions[0] - solutions[1])) < 1e-6
    assert torch.max(torch.abs(solutions[1] - solutions[2])) < 2e-3
