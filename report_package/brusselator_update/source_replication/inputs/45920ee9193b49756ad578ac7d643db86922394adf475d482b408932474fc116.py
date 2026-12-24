"""Matched, resumable post-training from an immutable high-resolution source."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from canonical_benchmark import file_sha256, load_checkpoint, save_checkpoint, write_json
from scale_auxiliary import ScaleAuxiliary, arm_terms
from scale_experiment import ScaleExperiment
from scale_streaming import data_from_config

from phycoflow_reconstruction.training.coherence_calibration import gradient_norm, loss_gradients


class ScalePostExperiment:
    def __init__(self, experiment, settings, *, profile="post_v1"):
        self.experiment, self.settings = experiment, dict(settings)
        self.cfg, self.data = experiment.cfg, experiment.data
        self.output = experiment.output / profile
        self.source = experiment.output / "Base/best.pt"
        if not (experiment.output / "Base/complete.json").exists():
            raise ValueError("finish baseline alignment before freezing the post-training source")
        self.source_hash = file_sha256(self.source)
        identity = {
            "settings": self.settings,
            "source_hash": self.source_hash,
            "config_hash": experiment.config_hash,
        }
        self.post_hash = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        path = self.output / "protocol.json"
        if path.exists() and json.loads(path.read_text()) != identity:
            raise ValueError("post-training protocol or frozen parent changed")
        write_json(path, identity)
        self.auxiliary = None

    def aux(self):
        if self.auxiliary is None:
            cfg = copy.deepcopy(self.cfg)
            cfg["coherence_grid"] = self.settings["coherence_grid"]
            cfg["coherence"]["C"]["geometry"]["grid_shape"] = [cfg["coherence_grid"]] * 2
            cfg["coherence"]["B"]["graph"]["num_modes"] = min(
                cfg["coherence"]["B"]["graph"]["num_modes"], cfg["coherence_grid"] ** 2 - 2
            )
            self.auxiliary = ScaleAuxiliary(
                cfg, self.data, self.output, vorticity_scale=self.settings["vorticity_scale"]
            )
        return self.auxiliary

    def model(self):
        model = self.experiment.make_model()
        load_checkpoint(self.source, model, self.experiment.config_hash)
        return model

    def calibration(self):
        path = self.output / "calibration.json"
        if path.exists():
            stored = json.loads(path.read_text())
            if stored["post_hash"] != self.post_hash:
                raise ValueError("calibration identity changed")
            return stored["scales"]
        model, records = self.model(), []
        parameters = tuple(model.parameters())
        names = ("PDE", "A", "B", "C", "A_self", "B_energy", "C_self", "A_omega")
        if self.settings.get("fourier_extension", False):
            names += ("B_fourier",)
        for i in range(self.settings["calibration_batches"]):
            torch.manual_seed(700000 + i)
            batch = self.data.training_batch(self.cfg["batch_size"], seed=700000 + i)
            prediction = self.experiment.reconstruct(model, batch, seed=800000 + i)
            data_loss = (prediction - batch.target_fields).square().mean()
            retention = data_loss + self.cfg["native_retention"] * model.training_loss(batch).total
            norms = {
                "Data": gradient_norm(loss_gradients(retention, parameters, retain_graph=True))
            }
            for name in names:
                loss = self.aux().terms(prediction, batch, (name,))[name]
                norms[name] = gradient_norm(loss_gradients(loss, parameters, retain_graph=True))
            if any(not math.isfinite(v) or v <= 1e-12 for v in norms.values()):
                raise FloatingPointError(f"invalid calibration gradients {norms}")
            records.append(norms)
            print("calibration", i, norms, flush=True)
        medians = {k: float(np.median([r[k] for r in records])) for k in records[0]}
        scales = {k: min(1e6, max(1e-6, medians["Data"] / medians[k])) for k in names}
        write_json(
            path,
            {
                "post_hash": self.post_hash,
                "records": records,
                "median_norms": medians,
                "scales": scales,
                "policy": "training-only fixed parameter-gradient norm calibration",
            },
        )
        return scales

    def train_child(self, arm, weight, *, max_updates=None):
        names = arm_terms(arm)
        if "B_fourier" in names and not self.settings.get("fourier_extension", False):
            raise ValueError("Fourier extension requires the separate post_fourier_v1 profile")
        name = "Data" if arm == "Data" else f"{arm}_w{weight:g}"
        directory = self.output / name
        complete = directory / "complete.json"
        if complete.exists():
            result = json.loads(complete.read_text())
            if result["post_hash"] != self.post_hash:
                raise ValueError("completed child protocol changed")
            return result
        scales = self.calibration() if names else {}
        model = self.model()
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=self.settings["lr"], weight_decay=self.cfg["weight_decay"]
        )
        resume = directory / "resume.pt"
        if directory.exists():
            if not resume.exists():
                raise FileExistsError("partial child lacks optimizer state")
            state = load_checkpoint(resume, model, self.experiment.config_hash)
            if state["post_hash"] != self.post_hash:
                raise ValueError("resumed child protocol changed")
            optimizer.load_state_dict(state["optimizer_state"])
            start, best, selected = state["step"], state["best"], state["selected_step"]
            history, elapsed = state["history"], state["elapsed"]
        else:
            directory.mkdir()
            start, selected, history, elapsed = 0, 0, [], 0.0
            best = self.experiment.validation_mse(model)
            save_checkpoint(
                directory / "best.pt",
                model,
                step=0,
                config_hash=self.experiment.config_hash,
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
                    "post_hash": self.post_hash,
                    "config_hash": self.experiment.config_hash,
                    "source_hash": self.source_hash,
                },
                temporary,
            )
            temporary.replace(resume)

        if not resume.exists():
            checkpoint(start)
        if max_updates is not None and max_updates < 1:
            raise ValueError("max_updates must be positive")
        steps = self.settings["steps"]
        stop = steps if max_updates is None else min(steps, start + max_updates)
        for step in range(start, stop):
            model.train()
            seed = self.cfg["seed"] + 200000 + step
            torch.manual_seed(seed)
            batch = self.data.training_batch(self.cfg["batch_size"], seed=seed)
            prediction = self.experiment.reconstruct(model, batch, seed=1100000 + step)
            mse = (prediction - batch.target_fields).square().mean()
            native = model.training_loss(batch).total
            raw = self.aux().terms(prediction, batch, names) if names else {}
            extra = sum(scales[k] * v for k, v in raw.items()) / max(1, len(names))
            loss = mse + self.cfg["native_retention"] * native + weight * extra
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), self.cfg["grad_clip"], error_if_nonfinite=True
            )
            optimizer.step()
            if (step + 1) % self.settings["validate_every"] == 0 or step + 1 == steps:
                score = self.experiment.validation_mse(model)
                if not math.isfinite(score):
                    raise FloatingPointError("nonfinite child validation error")
                if score < best:
                    best, selected = score, step + 1
                    save_checkpoint(
                        directory / "best.pt",
                        model,
                        step=selected,
                        config_hash=self.experiment.config_hash,
                        source_hash=self.source_hash,
                    )
                row = {
                    "step": step + 1,
                    "validation_mse": score,
                    "best_validation_mse": best,
                    "mse": float(mse),
                    "native": float(native),
                    "auxiliary": {k: float(v) for k, v in raw.items()},
                    "gradient_norm": float(norm),
                    "seconds": perf_counter() - started,
                }
                history.append(row)
                write_json(directory / "history.json", history)
                print(name, row, flush=True)
            if (step + 1) % self.settings["validate_every"] == 0 or step + 1 == stop:
                checkpoint(step + 1)
        if stop < steps:
            return {"complete": False, "step": stop}
        if file_sha256(self.source) != self.source_hash:
            raise RuntimeError("frozen source was modified")
        save_checkpoint(
            directory / "last.pt",
            model,
            step=steps,
            config_hash=self.experiment.config_hash,
            source_hash=self.source_hash,
        )
        result = {
            "post_hash": self.post_hash,
            "source_hash": self.source_hash,
            "arm": arm,
            "weight": weight,
            "steps": steps,
            "selected_step": selected,
            "best_validation_mse": best,
            "seconds": perf_counter() - started,
        }
        write_json(complete, result)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--arms", nargs="+")
    parser.add_argument("--weights", nargs="+", type=float, default=[0.1, 1.0])
    parser.add_argument("--max-updates", type=int)
    parser.add_argument("--profile", default="post_v1")
    parser.add_argument("--cpu-storage", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    cfg = json.loads((args.run / "resolved_config.json").read_text())["config"]
    data = data_from_config({**cfg, "cpu_storage": True} if args.cpu_storage else cfg)
    audit = json.loads((Path(cfg["dataset"]).parent / "dns_audit.json").read_text())
    settings = {
        "steps": cfg["post_steps"],
        "validate_every": cfg["post_validate_every"],
        "lr": cfg["post_lr"],
        "calibration_batches": cfg["calibration_batches"],
        "coherence_grid": cfg["coherence_grid"],
        "vorticity_scale": audit["vorticity_train_rms"],
    }
    if args.profile == "post_fourier_v1":
        settings["fourier_extension"] = True
    post = ScalePostExperiment(ScaleExperiment(cfg, data, args.run), settings, profile=args.profile)
    arms = args.arms or cfg["arms"] + cfg["component_variants"] + ["A_omega", "ABC_omega"]
    for arm in arms:
        for weight in [0.0] if arm == "Data" else args.weights:
            result = post.train_child(arm, weight, max_updates=args.max_updates)
            if result.get("complete") is False:
                return


if __name__ == "__main__":
    main()
