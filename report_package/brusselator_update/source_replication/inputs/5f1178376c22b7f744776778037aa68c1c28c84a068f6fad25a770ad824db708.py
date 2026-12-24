"""Separate coherence-ensemble sensitivity with fixed optimizer-batch exposure."""

import hashlib
import json
import math
from dataclasses import fields, replace
from numbers import Integral
from pathlib import Path
from time import perf_counter

import torch
from canonical_benchmark import file_sha256, load_checkpoint, save_checkpoint, write_json
from scale_family import FamilyExperiment
from torch.utils.checkpoint import checkpoint


def _slice_batch(batch, start, stop):
    """Slice the known case batch, including nested per-sample context."""
    count = batch.obs_values.shape[0]

    def sliced(value):
        if isinstance(value, torch.Tensor):
            return value[start:stop] if value.ndim and value.shape[0] == count else value
        if isinstance(value, dict):
            return {key: sliced(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)) and len(value) == count:
            return value[start:stop]
        return value

    return replace(
        batch, **{field.name: sliced(getattr(batch, field.name)) for field in fields(batch)}
    )


def grouped_terms(auxiliary, prediction, batch, names, *, ensemble_size):
    """Average unchanged family losses over equal, contiguous statistical groups.

    The optimizer batch and its ordered samples are unchanged by this operation.
    It does not split the optimizer update or independently reconstruct the groups.
    """
    if not names or len(set(names)) != len(names) or set(names) - {"A", "B", "C"}:
        raise ValueError("distinct A/B/C families required")
    if batch.target_fields is None or prediction.shape != batch.target_fields.shape:
        raise ValueError("matched prediction/reference optimizer batches required")
    count = prediction.shape[0]
    if (
        not isinstance(ensemble_size, Integral)
        or isinstance(ensemble_size, bool)
        or ensemble_size < 4
        or count % ensemble_size
        or count < ensemble_size
    ):
        raise ValueError("ensemble size must be at least four and divide the optimizer batch")
    parts = [
        auxiliary.terms(
            prediction[start : start + ensemble_size],
            _slice_batch(batch, start, start + ensemble_size),
            names,
        )
        for start in range(0, count, ensemble_size)
    ]
    return {name: torch.stack([part[name] for part in parts]).mean() for name in names}


def ensemble_forward(
    experiment, model, batch, *, step, microbatch_size=4, checkpoint_microbatches=True
):
    """Reconstruct a fixed optimizer batch in differentiable, RNG-stable chunks.

    Chunk order and seeds never depend on statistical ensemble size. Concatenation
    preserves the graph for subsequent cross-example losses. Checkpointing only
    recomputes activations; it does not detach, update, or average model weights.
    """
    if (
        not isinstance(step, Integral)
        or isinstance(step, bool)
        or step < 0
        or not isinstance(microbatch_size, Integral)
        or isinstance(microbatch_size, bool)
        or microbatch_size < 1
    ):
        raise ValueError("nonnegative step and positive microbatch size required")
    if not isinstance(checkpoint_microbatches, bool):
        raise TypeError("explicit Boolean checkpoint policy required")
    batch.validate()
    if batch.target_fields is None:
        raise ValueError("paired supervised native retention needs targets")
    count = batch.target_fields.shape[0]
    if count == 0 or count % microbatch_size:
        raise ValueError("microbatch size must divide the fixed optimizer batch")
    chunks = count // microbatch_size
    predictions, native_losses = [], []
    for index, start in enumerate(range(0, count, microbatch_size)):
        subbatch = _slice_batch(batch, start, start + microbatch_size)
        stream_index = step * chunks + index
        torch.manual_seed(experiment.cfg["seed"] + 200000 + stream_index)

        # Bind this iteration's context: backward may execute after the loop ends.
        def forward(_device_marker, current=subbatch, noise_seed=1100000 + stream_index):
            prediction = experiment.reconstruct(model, current, seed=noise_seed)
            return prediction, model.training_loss(current).total

        if checkpoint_microbatches:
            prediction, native = checkpoint(
                forward, subbatch.target_fields, use_reentrant=False, preserve_rng_state=True
            )
        else:
            prediction, native = forward(subbatch.target_fields)
        predictions.append(prediction)
        native_losses.append(native)
    return torch.cat(predictions), torch.stack(native_losses).mean()


class EnsembleExperiment(FamilyExperiment):
    """Resumable matched-exposure B/ABC sensitivity; original source/config stay intact."""

    def __init__(
        self, experiment, *, family_profile, ensemble_size, optimizer_batch_size, weights, profile
    ):
        if (
            any(
                not isinstance(value, Integral) or isinstance(value, bool) or value < 4
                for value in (ensemble_size, optimizer_batch_size)
            )
            or optimizer_batch_size % ensemble_size
            or optimizer_batch_size % 4
            or optimizer_batch_size > len(experiment.data.splits["train"])
        ):
            raise ValueError(
                "ensemble must divide a distinct-trajectory optimizer batch of four-example chunks"
            )
        if (
            not weights
            or set(weights) - {"Data", "B", "ABC"}
            or any(
                isinstance(value, bool)
                or not math.isfinite(value)
                or (value != 0 if arm == "Data" else value <= 0)
                for arm, value in weights.items()
            )
        ):
            raise ValueError("fixed positive B/ABC weights and zero Data weight required")
        run = experiment.output.resolve()
        donor, destination = (run / family_profile).resolve(), (run / profile).resolve()
        if (
            not donor.is_relative_to(run)
            or not destination.is_relative_to(run)
            or destination == run
            or destination.is_relative_to(donor)
            or donor.is_relative_to(destination)
        ):
            raise ValueError("non-overlapping donor and ensemble profiles inside the run required")
        paths = [donor / "protocol.json", donor / "calibration.json"]
        self.donor_hashes = {path: file_sha256(path) for path in paths}
        protocol, calibration = [json.loads(path.read_text()) for path in paths]
        source_hash = file_sha256(run / "Base/best.pt")
        post_hash = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
        if (
            protocol["config_hash"] != experiment.config_hash
            or protocol["source_hash"] != source_hash
            or calibration["source_hash"] != source_hash
            or calibration["post_hash"] != post_hash
            or protocol["settings"]["family_regime"] != "coherence"
        ):
            raise ValueError("donor source/config/calibration mismatch")
        implementation = protocol["settings"]["implementation_hashes"]
        required = {
            "scale_family.py",
            "scale_posttrain.py",
            "scale_auxiliary.py",
            "scale_mechanism.py",
            "spectral_mechanism.py",
            "static_physics.py",
            "physics.py",
        }
        if set(implementation) != required or any(
            file_sha256(Path(__file__).with_name(name)) != digest
            for name, digest in implementation.items()
        ):
            raise ValueError("donor family implementation changed")
        if (
            set(calibration["scales"]) != {"A", "B", "C"}
            or any(
                isinstance(value, bool) or not math.isfinite(value) or value <= 0
                for value in calibration["scales"].values()
            )
            or not calibration["training_trajectory_ids"]
            or not set(calibration["training_trajectory_ids"]).issubset(
                experiment.data.splits["train"]
            )
        ):
            raise ValueError("positive finite training-only donor calibration required")
        self.donor_calibration = calibration
        self.ensemble_size, self.optimizer_batch_size = (
            int(ensemble_size),
            int(optimizer_batch_size),
        )
        self.weights = dict(weights)
        settings = {
            **protocol["settings"],
            "ensemble_sensitivity": {
                "ensemble_size": self.ensemble_size,
                "optimizer_batch_size": self.optimizer_batch_size,
                "microbatch_size": 4,
                "weights": self.weights,
                "donor_hashes": {str(path): digest for path, digest in self.donor_hashes.items()},
                "implementation_sha256": file_sha256(Path(__file__)),
                "calibration": "unchanged batch-four donor scales; no ensemble-specific retuning",
                "primary_checkpoint": "last.pt",
                "checkpoint_microbatches": True,
            },
        }
        super().__init__(
            experiment,
            settings,
            regime="coherence",
            factors=settings["spectral_factors"],
            profile=str(destination.relative_to(run)),
        )

    def _verify_donor(self):
        if file_sha256(self.source) != self.source_hash or any(
            file_sha256(path) != digest for path, digest in self.donor_hashes.items()
        ):
            raise ValueError("immutable ensemble source/donor changed")

    def calibration(self):
        self._verify_donor()
        record = {
            **self.donor_calibration,
            "post_hash": self.post_hash,
            "policy": "copied training-only batch-four scales; no ensemble recalibration",
        }
        path = self.output / "calibration.json"
        if path.exists() and json.loads(path.read_text()) != record:
            raise ValueError("copied ensemble calibration changed")
        if not path.exists():
            write_json(path, record)
        return dict(record["scales"])

    def train_child(self, arm, *, max_updates=None):
        if arm not in self.weights:
            raise ValueError("arm is absent from fixed ensemble weights")
        if max_updates is not None and (
            not isinstance(max_updates, Integral)
            or isinstance(max_updates, bool)
            or max_updates < 1
        ):
            raise ValueError("positive integer maximum updates required")
        scales = self.calibration()
        weight = self.weights[arm]
        names = () if arm == "Data" else tuple(arm)
        name = "Data" if arm == "Data" else f"{arm}_w{weight:g}"
        directory = self.output / name
        complete = directory / "complete.json"
        if complete.exists():
            result = json.loads(complete.read_text())
            if result["post_hash"] != self.post_hash:
                raise ValueError("completed ensemble protocol changed")
            return result
        model = self.model()
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=self.settings["lr"], weight_decay=self.cfg["weight_decay"]
        )
        resume = directory / "resume.pt"
        if directory.exists():
            if not resume.exists():
                raise FileExistsError("partial ensemble child lacks optimizer state")
            state = load_checkpoint(resume, model, self.experiment.config_hash)
            if state["post_hash"] != self.post_hash or state["source_hash"] != self.source_hash:
                raise ValueError("resumed ensemble protocol/source changed")
            optimizer.load_state_dict(state["optimizer_state"])
            start, best, selected = state["step"], state["best"], state["selected_step"]
            history, elapsed = state["history"], state["elapsed"]
        else:
            directory.mkdir()
            start, selected, history, elapsed = 0, 0, [], 0.0
            best = self.experiment.validation_mse(model)
            if not math.isfinite(best):
                raise FloatingPointError("nonfinite initial validation error")
            save_checkpoint(
                directory / "best.pt",
                model,
                step=0,
                config_hash=self.experiment.config_hash,
                source_hash=self.source_hash,
            )
        started = perf_counter() - elapsed

        def save_resume(step):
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
                    "examples_seen": step * self.optimizer_batch_size,
                },
                temporary,
            )
            temporary.replace(resume)

        if not resume.exists():
            save_resume(start)
        steps = self.settings["steps"]
        stop = steps if max_updates is None else min(steps, start + max_updates)
        for step in range(start, stop):
            model.train()
            batch = self.data.training_batch(
                self.optimizer_batch_size, seed=self.cfg["seed"] + 200000 + step
            )
            prediction, native = ensemble_forward(self.experiment, model, batch, step=step)
            mse = (prediction - batch.target_fields).square().mean()
            raw = (
                grouped_terms(
                    self.aux(), prediction, batch, names, ensemble_size=self.ensemble_size
                )
                if names
                else {}
            )
            extra = sum(scales[key] * value for key, value in raw.items()) / max(1, len(names))
            loss = mse + self.cfg["native_retention"] * native + weight * extra
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), self.cfg["grad_clip"], error_if_nonfinite=True
            )
            optimizer.step()
            validate = (step + 1) % self.settings["validate_every"] == 0 or step + 1 == steps
            score = None
            if validate:
                score = self.experiment.validation_mse(model)
                if not math.isfinite(score):
                    raise FloatingPointError("nonfinite ensemble validation error")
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
                "examples_seen": (step + 1) * self.optimizer_batch_size,
                "sample_ids": list(batch.sample_ids),
                "validation_mse": score,
                "best_validation_mse": best,
                "mse": float(mse),
                "native": float(native),
                "auxiliary": {key: float(value) for key, value in raw.items()},
                "gradient_norm": float(norm),
                "seconds": perf_counter() - started,
            }
            history.append(row)
            if validate or step + 1 == stop:
                write_json(directory / "history.json", history)
                save_resume(step + 1)
                print(name, row, flush=True)
        if stop < steps:
            return {
                "complete": False,
                "step": stop,
                "examples_seen": stop * self.optimizer_batch_size,
            }
        self._verify_donor()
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
            "ensemble_size": self.ensemble_size,
            "optimizer_batch_size": self.optimizer_batch_size,
            "examples_seen": steps * self.optimizer_batch_size,
        }
        write_json(complete, result)
        return result
