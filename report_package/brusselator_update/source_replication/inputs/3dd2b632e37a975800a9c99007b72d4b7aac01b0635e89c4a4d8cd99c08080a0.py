"""Periodic diffusion/RK4 Strang splitting from datagen/brusselator/viz.ipynb.

The versioned continuous Fourier initial perturbations replace grid-dependent
white noise. The pointwise reaction step is not claimed to be dealiased.
"""

import math

import numpy as np
import torch


class BrusselatorSolver:
    def __init__(self, n=256, *, dt=0.01, domain_length=20.0, device="cpu"):
        if (
            n < 32
            or n % 2
            or not math.isfinite(dt)
            or dt <= 0
            or not math.isfinite(domain_length)
            or domain_length <= 0
        ):
            raise ValueError(
                "Brusselator needs an even grid >=32 and positive finite dt/domain length"
            )
        self.n, self.dt, self.domain_length = n, dt, domain_length
        self.device = torch.device(device)
        axis = torch.arange(n, device=device, dtype=torch.float64) * domain_length / n
        self.y, self.x = torch.meshgrid(axis, axis, indexing="ij")
        wave = torch.fft.fftfreq(n, d=domain_length / n, device=device, dtype=torch.float64) * (
            2 * math.pi
        )
        ky, kx = torch.meshgrid(wave, wave, indexing="ij")
        self.k2 = kx.square() + ky.square()
        self.diffusivities = torch.tensor([1.0, 0.1], device=device, dtype=torch.float64)[
            :, None, None
        ]
        self.half_diffusion = torch.exp(-0.5 * dt * self.diffusivities * self.k2)

    def initial(self, seeds):
        fields = []
        modes = [(kx, ky) for kx in range(1, 7) for ky in range(-6, 7)] + [
            (0, ky) for ky in range(1, 7)
        ]
        for seed in seeds:
            rng = np.random.default_rng(seed)
            spectrum = np.zeros((2, self.n, self.n), dtype=np.complex128)
            for channel in range(2):
                for kx, ky in modes:
                    amplitude, phase = rng.standard_normal(), rng.uniform(0, 2 * math.pi)
                    k2 = (kx * kx + ky * ky) * (2 * math.pi / self.domain_length) ** 2
                    coefficient = amplitude * math.exp(-0.12 * k2 * k2) * np.exp(1j * phase)
                    spectrum[channel, ky % self.n, kx % self.n] = coefficient
                    spectrum[channel, -ky % self.n, -kx % self.n] = coefficient.conjugate()
            noise = np.fft.ifft2(spectrum).real
            noise = 0.06 * noise / np.sqrt(np.mean(noise**2, axis=(-2, -1), keepdims=True))
            noise += np.array([1.0, 3.0])[:, None, None]
            fields.append(noise)
        return torch.tensor(np.stack(fields), dtype=torch.float64, device=self.device)

    def fields(self, state):
        return state

    def reaction(self, fields):
        u, v = fields[:, 0], fields[:, 1]
        coupling = u.square() * v
        return torch.stack((1 - 4 * u + coupling, 3 * u - coupling), 1)

    def rhs(self, fields):
        laplacian = torch.fft.ifft2(-self.k2 * torch.fft.fft2(fields)).real
        return self.diffusivities * laplacian + self.reaction(fields)

    def step(self, state):
        state = torch.fft.ifft2(self.half_diffusion * torch.fft.fft2(state)).real
        k1 = self.reaction(state)
        k2 = self.reaction(state + 0.5 * self.dt * k1)
        k3 = self.reaction(state + 0.5 * self.dt * k2)
        k4 = self.reaction(state + self.dt * k3)
        state = state + self.dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        return torch.fft.ifft2(self.half_diffusion * torch.fft.fft2(state)).real
