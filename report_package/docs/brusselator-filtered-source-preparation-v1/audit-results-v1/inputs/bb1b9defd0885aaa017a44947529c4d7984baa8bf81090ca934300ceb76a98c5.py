"""Direct-KL OPD adaptation to the existing VP diffusion reconstruction model.

No PPO/kl_only path: that experiment is explicitly deferred. Stochastic DDIM
defines a shared-variance Gaussian transition on unobserved coordinates only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

import torch
from canonical_benchmark import (
    file_sha256,
    load_checkpoint,
    model_inputs,
    save_checkpoint,
    write_json,
)
from scale_experiment import ScaleExperiment
from scale_streaming import data_from_config

TEACHERS = {
    "Base": "Base/best.pt",
    "Data": "post_v1/Data/best.pt",
    "PDE": "post_v1/PDE_w1/best.pt",
    "A": "post_v1/A_w0.1/best.pt",
    "B": "post_v1/B_w0.1/best.pt",
    "C": "post_v1/C_w0.1/best.pt",
    "B_fourier": "post_fourier_v1/B_fourier_w0.1/best.pt",
}
ROUTES = {name: (name,) for name in TEACHERS}
ROUTES.update(
    AB=("A", "B"),
    AC=("A", "C"),
    BC=("B", "C"),
    ABC=("A", "B", "C"),
    ABC_fourier=("A", "B_fourier", "C"),
)


def teacher_for_update(arm, step):
    if arm not in ROUTES or step < 0:
        raise ValueError("unknown OPD arm or negative update")
    teachers = ROUTES[arm]
    return teachers[step % len(teachers)]


def transition_coefficients(a, b, *, eta):
    if not 0 < eta <= 1 or not bool((0 < a) & (a < b) & (b < 1)):
        raise ValueError("stochastic transition needs 0<a<b<1 and 0<eta<=1")
    variance = eta**2 * (1 - b) / (1 - a) * (1 - a / b)
    residual = (1 - b - variance).clamp_min(0).sqrt()
    state_coefficient = b.sqrt() * a.sqrt() + residual * (1 - a).sqrt()
    v_coefficient = -b.sqrt() * (1 - a).sqrt() + residual * a.sqrt()
    return state_coefficient, v_coefficient, variance


def transition_mean(state, prediction, a, b, *, eta):
    state_coefficient, v_coefficient, variance = transition_coefficients(a, b, eta=eta)
    return state_coefficient * state + v_coefficient * prediction, variance


def transition_kl(student, teacher, a, b, mask, *, eta):
    """Mean KL per free coordinate; analytically cancel the shared state term."""
    _, coefficient, variance = transition_coefficients(a, b, eta=eta)
    free = 1 - mask
    if not bool(free.sum() > 0):
        raise ValueError("KL needs at least one unobserved coordinate")
    return (
        coefficient.square()
        / (2 * variance)
        * ((student - teacher.detach()).square() * free).sum()
        / free.sum()
    )


@torch.no_grad()
def student_rollout(model, batch, *, steps, eta, generator):
    """Return detached on-policy states; dense targets are never consulted."""
    if not 2 <= steps <= model.training_timesteps:
        raise ValueError("OPD needs 2..training_timesteps sampling states")
    model.eval()
    values, mask, context = model.conditioning(batch)
    initial_noise = torch.randn(
        values.shape, device=values.device, dtype=values.dtype, generator=generator
    )
    state = initial_noise
    schedule = (
        torch.linspace(model.training_timesteps - 1, 0, steps, device=values.device).round().long()
    )
    states = []
    for j, timestep in enumerate(schedule):
        a = model.alpha_bar[timestep].to(state)
        state = state * (1 - mask) + (a.sqrt() * values + (1 - a).sqrt() * initial_noise) * mask
        time = torch.full(
            (state.shape[0],), float(timestep) / (model.training_timesteps - 1), device=state.device
        )
        prediction = model.denoiser(state, context, mask, time)
        if j + 1 < steps:
            states.append(state)
            b = model.alpha_bar[schedule[j + 1]].to(state)
            mean, variance = transition_mean(state, prediction, a, b, eta=eta)
            state = mean + variance.sqrt() * torch.randn(
                state.shape, device=state.device, dtype=state.dtype, generator=generator
            )
        else:
            state = (a.sqrt() * state - (1 - a).sqrt() * prediction) * (1 - mask) + values * mask
    return {
        "states": states,
        "schedule": schedule,
        "context": context,
        "mask": mask,
        "values": values,
        "initial_noise": initial_noise,
        "endpoint": state,
    }


def distill_update(model, teacher, anchor, batch, optimizer, *, steps, eta, beta, seed, grad_clip):
    teacher.eval().requires_grad_(False)
    anchor.eval().requires_grad_(False)
    device = next(model.parameters()).device
    trajectory = student_rollout(
        model,
        batch,
        steps=steps,
        eta=eta,
        generator=torch.Generator(device=device).manual_seed(seed),
    )
    model.train()
    optimizer.zero_grad(set_to_none=True)
    totals = {"teacher_kl": 0.0, "anchor_kl": 0.0, "loss": 0.0}
    for j, state in enumerate(trajectory["states"]):
        t, s = trajectory["schedule"][j : j + 2]
        time = torch.full(
            (state.shape[0],), float(t) / (model.training_timesteps - 1), device=device
        )
        context, mask = trajectory["context"], trajectory["mask"]
        prediction = model.denoiser(state, context, mask, time)
        with torch.no_grad():
            target = teacher.denoiser(state, context, mask, time)
            reference = anchor.denoiser(state, context, mask, time)
        a, b = model.alpha_bar[t].to(state), model.alpha_bar[s].to(state)
        teacher_kl = transition_kl(prediction, target, a, b, mask, eta=eta)
        anchor_kl = transition_kl(prediction, reference, a, b, mask, eta=eta)
        loss = (teacher_kl + beta * anchor_kl) / len(trajectory["states"])
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("nonfinite local OPD loss")
        loss.backward()
        totals["teacher_kl"] += float(teacher_kl.detach()) / len(trajectory["states"])
        totals["anchor_kl"] += float(anchor_kl.detach()) / len(trajectory["states"])
        totals["loss"] += float(loss.detach())
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip, error_if_nonfinite=True)
    optimizer.step()
    totals["gradient_norm"] = float(norm)
    return totals


class OPDExperiment:
    """Immutable-parent, resumable local-distillation experiment interface."""

    def __init__(self, experiment, settings, *, profile="post_opd_gkd_v1"):
        self.experiment, self.settings = experiment, dict(settings)
        self.output = experiment.output / profile
        self.source = experiment.output / TEACHERS["Base"]
        if not (self.source.parent / "complete.json").exists():
            raise ValueError("complete the frozen baseline first")
        self.source_hash = file_sha256(self.source)
        self.identity = {
            "settings": self.settings,
            "source_hash": self.source_hash,
            "config_hash": experiment.config_hash,
            "mode": "gkd",
            "source_code_hash": file_sha256(Path(__file__)),
        }
        self.post_hash = hashlib.sha256(
            json.dumps(self.identity, sort_keys=True).encode()
        ).hexdigest()
        protocol = self.output / "protocol.json"
        if protocol.exists() and json.loads(protocol.read_text()) != self.identity:
            raise ValueError("OPD protocol or implementation changed; use a new profile")
        write_json(protocol, self.identity)

    def load_model(self, path, *, frozen=False):
        model = self.experiment.make_model()
        load_checkpoint(path, model, self.experiment.config_hash)
        if frozen:
            model.eval().requires_grad_(False)
        return model

    def train_child(self, arm, *, max_updates=None):
        if arm not in ROUTES or (max_updates is not None and max_updates < 1):
            raise ValueError("unknown arm or nonpositive max_updates")
        exp, settings = self.experiment, self.settings
        directory = self.output / arm
        teacher_records = {}
        for name in ROUTES[arm]:
            path = exp.output / TEACHERS[name]
            info = json.loads((path.parent / "complete.json").read_text())
            teacher_records[name] = {
                "path": TEACHERS[name],
                "sha256": file_sha256(path),
                "selected_step": info.get("selected_step"),
                "training_seconds": info.get("seconds"),
            }
        identity = {"post_hash": self.post_hash, "teachers": teacher_records, "arm": arm}
        complete = directory / "complete.json"
        if complete.exists():
            record = json.loads(complete.read_text())
            if record["identity"] != identity:
                raise ValueError("completed OPD child identity changed")
            return record
        model = self.load_model(self.source)
        anchor = self.load_model(self.source, frozen=True)
        teachers = {
            name: self.load_model(exp.output / TEACHERS[name], frozen=True) for name in ROUTES[arm]
        }
        optimizer = torch.optim.AdamW(model.parameters(), lr=settings["lr"], weight_decay=0)
        resume = directory / "resume.pt"
        if directory.exists():
            if not resume.exists():
                raise FileExistsError("partial OPD child lacks resume state")
            state = load_checkpoint(resume, model, exp.config_hash)
            if state["identity"] != identity:
                raise ValueError("OPD resume identity changed")
            optimizer.load_state_dict(state["optimizer_state"])
            start, best, selected = state["step"], state["best"], state["selected_step"]
            history, elapsed = state["history"], state["elapsed"]
        else:
            directory.mkdir()
            start, selected, history, elapsed = 0, 0, [], 0.0
            best = exp.validation_mse(model)
            save_checkpoint(
                directory / "best.pt",
                model,
                step=0,
                config_hash=exp.config_hash,
                source_hash=self.source_hash,
            )
        started = perf_counter() - elapsed

        def checkpoint(step):
            temporary = resume.with_suffix(".tmp")
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "step": step,
                    "best": best,
                    "selected_step": selected,
                    "history": history,
                    "elapsed": perf_counter() - started,
                    "identity": identity,
                    "config_hash": exp.config_hash,
                },
                temporary,
            )
            temporary.replace(resume)

        if not resume.exists():
            checkpoint(start)
        stop = (
            settings["steps"]
            if max_updates is None
            else min(settings["steps"], start + max_updates)
        )
        for step in range(start, stop):
            seed = exp.cfg["seed"] + 200000 + step
            torch.manual_seed(seed)
            batch = model_inputs(exp.data.training_batch(exp.cfg["batch_size"], seed=seed))
            name = teacher_for_update(arm, step)
            row = distill_update(
                model,
                teachers[name],
                anchor,
                batch,
                optimizer,
                steps=exp.cfg["sampling_steps"],
                eta=settings["eta"],
                beta=settings["beta"],
                seed=1100000 + step,
                grad_clip=exp.cfg["grad_clip"],
            )
            row.update(step=step + 1, teacher=name, seconds=perf_counter() - started)
            if (step + 1) % settings["validate_every"] == 0 or step + 1 == settings["steps"]:
                score = exp.validation_mse(model)
                if not torch.isfinite(torch.tensor(score)):
                    raise FloatingPointError("nonfinite OPD validation MSE")
                if score < best:
                    best, selected = score, step + 1
                    save_checkpoint(
                        directory / "best.pt",
                        model,
                        step=selected,
                        config_hash=exp.config_hash,
                        source_hash=self.source_hash,
                    )
                row.update(validation_mse=score, best_validation_mse=best, selected_step=selected)
                print(arm, row, flush=True)
            history.append(row)
            if (step + 1) % settings["validate_every"] == 0 or step + 1 == stop:
                write_json(directory / "history.json", history)
                checkpoint(step + 1)
        if stop < settings["steps"]:
            return {"complete": False, "step": stop}
        if file_sha256(self.source) != self.source_hash or any(
            file_sha256(exp.output / row["path"]) != row["sha256"]
            for row in teacher_records.values()
        ):
            raise RuntimeError("frozen parent or teacher was mutated")
        save_checkpoint(
            directory / "last.pt",
            model,
            step=stop,
            config_hash=exp.config_hash,
            source_hash=self.source_hash,
        )
        result = {
            "identity": identity,
            "mode": "gkd",
            "steps": stop,
            "selected_step": selected,
            "best_validation_mse": best,
            "seconds": perf_counter() - started,
            "teacher_counts": dict(Counter(r["teacher"] for r in history)),
        }
        write_json(complete, result)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", choices=list(ROUTES), default=list(ROUTES))
    parser.add_argument("--max-updates", type=int)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    cfg = json.loads((args.run / "resolved_config.json").read_text())["config"]
    data = data_from_config({**cfg, "cpu_storage": True})
    experiment = ScaleExperiment(cfg, data, args.run)
    settings = {
        "steps": cfg["post_steps"],
        "validate_every": cfg["post_validate_every"],
        "lr": cfg["post_lr"],
        "eta": 0.7,
        "beta": 0.04,
    }
    trial = OPDExperiment(experiment, settings)
    for arm in args.arms:
        result = trial.train_child(arm, max_updates=args.max_updates)
        print(arm, result, flush=True)
        if result.get("complete") is False:
            break


if __name__ == "__main__":
    main()
