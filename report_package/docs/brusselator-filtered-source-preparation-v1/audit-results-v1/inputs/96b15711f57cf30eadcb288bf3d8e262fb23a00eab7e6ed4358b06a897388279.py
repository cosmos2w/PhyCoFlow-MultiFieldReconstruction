"""Batched float64 KS ETDRK4, derived from datagen/ks/viz.ipynb.

New initial-condition law uses a fixed continuous Fourier series, so changing
resolution does not change the underlying seeded physical initial field.
"""

import math

import numpy as np
import torch


class KSSolver:
    def __init__(self, n=256, *, dt=0.025, domain_length=60.0, device="cpu"):
        if (
            n < 64
            or n % 2
            or not math.isfinite(dt)
            or dt <= 0
            or not math.isfinite(domain_length)
            or domain_length <= 0
        ):
            raise ValueError("KS needs an even grid >=64 and positive finite dt/domain length")
        self.n, self.dt, self.domain_length = n, dt, domain_length
        self.device = torch.device(device)
        self.x = torch.arange(n, device=device, dtype=torch.float64) * domain_length / n
        modes = torch.fft.fftfreq(n, d=1 / n, device=device, dtype=torch.float64)
        self.wave = modes * (2 * math.pi / domain_length)
        self.dealias = modes.abs() < n / 3
        self.linear = self.wave.square() - self.wave.pow(4)
        roots = torch.exp(
            1j * math.pi * (torch.arange(16, device=device, dtype=torch.float64) + 0.5) / 16
        )
        lr = dt * self.linear[:, None] + roots
        self.E, self.E2 = torch.exp(dt * self.linear), torch.exp(0.5 * dt * self.linear)
        self.Q = dt * ((torch.exp(lr / 2) - 1) / lr).mean(-1).real
        self.f1 = (
            dt * ((-4 - lr + torch.exp(lr) * (4 - 3 * lr + lr.square())) / lr**3).mean(-1).real
        )
        self.f2 = dt * ((2 + lr + torch.exp(lr) * (-2 + lr)) / lr**3).mean(-1).real
        self.f3 = (
            dt * ((-4 - 3 * lr - lr.square() + torch.exp(lr) * (4 - lr)) / lr**3).mean(-1).real
        )

    def initial(self, seeds):
        fields = []
        angle = 2 * math.pi * self.x / self.domain_length
        for seed in seeds:
            rng = np.random.default_rng(seed)
            noise = torch.zeros_like(angle)
            for mode in range(1, 17):
                coefficient, phase = rng.standard_normal(), rng.uniform(0, 2 * math.pi)
                damping = math.exp(-0.02 * (mode * 2 * math.pi / self.domain_length) ** 4)
                noise += coefficient * damping * torch.cos(mode * angle + phase)
            noise = noise / noise.square().mean().sqrt()
            fields.append(torch.cos(angle) * (1 + torch.sin(angle)) + 0.05 * noise)
        return torch.fft.fft(torch.stack(fields)) * self.dealias

    def fields(self, state):
        return torch.fft.ifft(state).real[:, None]

    def nonlinear(self, state):
        u = torch.fft.ifft(state).real
        return -0.5j * self.wave * torch.fft.fft(u.square()) * self.dealias

    def rhs(self, fields):
        state = torch.fft.fft(fields[:, 0])
        return self.fields(self.linear * state + self.nonlinear(state))

    def step(self, state):
        nv = self.nonlinear(state)
        a = self.E2 * state + self.Q * nv
        na = self.nonlinear(a)
        b = self.E2 * state + self.Q * na
        nb = self.nonlinear(b)
        c = self.E2 * a + self.Q * (2 * nb - nv)
        nc = self.nonlinear(c)
        return (
            self.E * state + self.f1 * nv + 2 * self.f2 * (na + nb) + self.f3 * nc
        ) * self.dealias
