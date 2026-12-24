"""Matched full-DDIM endpoint post-training, preserving every selected no-op."""

import copy
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import torch

from cases.canonical_extension.auxiliary import CanonicalAuxiliary
from cases.canonical_extension.data import file_sha256
from cases.canonical_extension.training import save_state, write_json
from phycoflow_reconstruction.training.coherence_calibration import gradient_norm, loss_gradients


def arm_terms(case, arm):
    if arm == "Data":
        return ()
    if arm == "PDE":
        return (arm,)
    names = tuple(arm.split("+"))
    allowed = {"A", "B_SF", "B_SF_lag", "B_SF_band", "C"} if case == "ks" else {"A", "B", "C"}
    if (
        len(set(names)) != len(names)
        or not set(names) <= allowed
        or (len(names) > 1 and set(names) & {"B_SF_lag", "B_SF_band"})
    ):
        raise ValueError("undeclared or inapplicable canonical arm")
    return names


class CanonicalPost:
    def __init__(self, experiment, settings, *, profile="post_v1"):
        self.experiment, self.settings = experiment, copy.deepcopy(settings)
        self.data, self.cfg = experiment.data, experiment.cfg
        self.source = experiment.output / "Base/best.pt"
        complete = experiment.output / "Base/complete.json"
        if not complete.exists() or json.loads(complete.read_text())["best_sha256"] != file_sha256(
            self.source
        ):
            raise ValueError("post-training requires a completed immutable Base")
        self.source_hash = file_sha256(self.source)
        self.output = experiment.output / profile
        project = Path(__file__).resolve().parents[2]
        paths = [
            Path(__file__),
            Path(__file__).with_name("auxiliary.py"),
            project / "cases/ks/physics.py",
            project / "cases/ks/single_field_spectrum.py",
            project / "cases/brusselator/physics.py",
        ]
        paths += [
            project / "cases/kolmogorov" / name
            for name in (
                "fast_topology.py",
                "topology_pairs.cpp",
                "scale_metrics.py",
                "spectral_mechanism.py",
            )
        ]
        archive = {str(p.relative_to(project)): p.read_text() for p in paths}
        self.source_code_hash = hashlib.sha256(
            json.dumps(archive, sort_keys=True).encode()
        ).hexdigest()
        identity = {
            "settings": settings,
            "config_hash": experiment.config_hash,
            "source_sha256": self.source_hash,
            "source_code_hash": self.source_code_hash,
        }
        self.post_hash = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        path = self.output / "protocol.json"
        if path.exists() and json.loads(path.read_text()) != identity:
            raise ValueError("post-training identity changed")
        if not path.exists():
            write_json(path, identity)
            write_json(self.output / "sources.json", archive)
        elif (
            hashlib.sha256(
                json.dumps(
                    json.loads((self.output / "sources.json").read_text()), sort_keys=True
                ).encode()
            ).hexdigest()
            != self.source_code_hash
        ):
            raise ValueError("post-training source archive identity changed")
        self._aux = None

    def model(self):
        if file_sha256(self.source) != self.source_hash:
            raise ValueError("frozen Base checksum changed")
        return self.experiment.load_model(self.source)

    def aux(self):
        if self._aux is None:
            self._aux = CanonicalAuxiliary(self.data, self.settings["auxiliary"])
        return self._aux

    def calibration(self):
        path = self.output / "calibration.json"
        if path.exists():
            record = json.loads(path.read_text())
            checksum = self.output / "calibration.sha256.json"
            if (
                record["post_hash"] != self.post_hash
                or not checksum.exists()
                or json.loads(checksum.read_text())["sha256"] != file_sha256(path)
            ):
                raise ValueError("calibration identity or checksum changed")
            return record
        names = (
            ("PDE", "A", "B_SF", "B_SF_lag", "B_SF_band", "C")
            if self.data.case == "ks"
            else ("PDE", "A", "B", "C")
        )
        model = self.model().train()
        parameters = tuple(model.parameters())
        records = []
        for i in range(self.settings["calibration_batches"]):
            torch.manual_seed(700000 + i)
            batch = self.data.training_batch(self.cfg["batch_size"], seed=700000 + i)
            prediction = self.experiment.reconstruct(model, batch, seed=800000 + i)
            retention = (prediction - batch.target_fields).square().mean() + self.cfg[
                "native_retention"
            ] * model.training_loss(batch).total
            parts = self.aux().terms(prediction, batch, names, split="train")
            norms = {
                "Data": gradient_norm(loss_gradients(retention, parameters, retain_graph=True))
            }
            for j, name in enumerate(names):
                norms[name] = gradient_norm(
                    loss_gradients(parts[name], parameters, retain_graph=j + 1 < len(names))
                )
            if any(not math.isfinite(v) or v < 0 for v in norms.values()) or norms["Data"] <= 1e-12:
                raise FloatingPointError(
                    "nonfinite calibration gradients or inactive Data objective"
                )
            records.append(
                {
                    "sample_ids": list(batch.sample_ids),
                    "norms": norms,
                    "raw_losses": {n: float(parts[n]) for n in names},
                    "diagnostics": self.aux().last_diagnostics,
                }
            )
            print(f"{self.data.case} calibration {i} {norms}", flush=True)
        if not records:
            raise ValueError("positive calibration batch count required")
        # RMS retains sparse-but-real topology gradients; all-zero families stay unavailable.
        aggregated = {
            n: math.sqrt(sum(r["norms"][n] ** 2 for r in records) / len(records))
            for n in ("Data", *names)
        }
        inactive = [n for n in names if aggregated[n] <= 1e-12]
        raw_scales = {n: aggregated["Data"] / aggregated[n] for n in names if n not in inactive}
        scales = {n: min(1e12, max(1e-12, v)) for n, v in raw_scales.items()}
        record = {
            "post_hash": self.post_hash,
            "source_sha256": self.source_hash,
            "split": "train",
            "policy": "fixed RMS parameter-gradient norm over predeclared training batches; all-zero families unavailable; outer combination equal mean of calibrated families",
            "records": records,
            "rms_norms": aggregated,
            "raw_scales": raw_scales,
            "scales": scales,
            "inactive_families": inactive,
            "scale_bounds": [1e-12, 1e12],
        }
        write_json(path, record)
        write_json(self.output / "calibration.sha256.json", {"sha256": file_sha256(path)})
        return record

    def train_child(self, arm, weight, *, max_updates=None):
        names = arm_terms(self.data.case, arm)
        if not math.isfinite(weight) or (not names and weight != 0) or (names and weight <= 0):
            raise ValueError("Data weight is zero; active auxiliary weights must be positive")
        if max_updates is not None and max_updates < 1:
            raise ValueError("positive update limit required")
        label = "Data" if not names else f"{arm}_w{weight:g}"
        directory = self.output / label
        complete, resume = directory / "complete.json", directory / "resume.pt"
        if complete.exists():
            record = json.loads(complete.read_text())
            if (
                record["post_hash"] != self.post_hash
                or file_sha256(directory / "best.pt") != record["best_sha256"]
            ):
                raise ValueError("completed child identity changed")
            return record
        scales = self.calibration()["scales"] if names else {}
        if any(name not in scales for name in names):
            raise ValueError("requested child contains an inactive, uncalibratable family")
        model = self.model()
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=self.settings["lr"], weight_decay=self.cfg["weight_decay"]
        )
        if directory.exists():
            if not resume.exists():
                raise FileExistsError("partial child has no optimizer state")
            state = torch.load(resume, map_location=self.data.device, weights_only=False)
            if (
                state["post_hash"] != self.post_hash
                or state["arm"] != arm
                or state["weight"] != weight
            ):
                raise ValueError("resumed child identity changed")
            model.load_state_dict(state["model_state"])
            optimizer.load_state_dict(state["optimizer_state"])
            start, best, selected, history, elapsed = (
                state[k] for k in ("step", "best", "selected_step", "history", "seconds")
            )
        else:
            directory.mkdir()
            best = self.experiment.validation_mse(model)
            start, selected, elapsed = 0, 0, 0.0
            history = [{"step": 0, "validation_mse": best, "best_validation_mse": best}]
            save_state(
                directory / "best.pt",
                {
                    "model_state": model.state_dict(),
                    "config_hash": self.experiment.config_hash,
                    "post_hash": self.post_hash,
                    "source_sha256": self.source_hash,
                    "step": 0,
                },
            )
        started = perf_counter() - elapsed

        def checkpoint(step):
            save_state(
                resume,
                {
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "post_hash": self.post_hash,
                    "arm": arm,
                    "weight": weight,
                    "step": step,
                    "best": best,
                    "selected_step": selected,
                    "history": history,
                    "seconds": perf_counter() - started,
                },
            )
            write_json(directory / "history.json", history)

        if not resume.exists():
            checkpoint(start)
        steps = self.settings["steps"]
        stop = steps if max_updates is None else min(steps, start + max_updates)
        for step in range(start, stop):
            model.train()
            # The same examples, sensor masks, diffusion noise and retention times in every arm.
            seed = self.cfg["seed"] + 200000 + step
            torch.manual_seed(seed)
            batch = self.data.training_batch(self.cfg["batch_size"], seed=seed)
            prediction = self.experiment.reconstruct(model, batch, seed=1000000 + step)
            mse = (prediction - batch.target_fields).square().mean()
            native = model.training_loss(batch).total
            losses = self.aux().terms(prediction, batch, names, split="train") if names else {}
            auxiliary = (
                sum(scales[n] * losses[n] for n in names) / len(names)
                if names
                else prediction.sum() * 0
            )
            loss = mse + self.cfg["native_retention"] * native + weight * auxiliary
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite post-training objective")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), self.cfg["grad_clip"], error_if_nonfinite=True
            )
            optimizer.step()
            if (step + 1) % self.settings["validate_every"] == 0 or step + 1 == steps:
                score = self.experiment.validation_mse(model)
                if score < best:
                    best, selected = score, step + 1
                    save_state(
                        directory / "best.pt",
                        {
                            "model_state": model.state_dict(),
                            "config_hash": self.experiment.config_hash,
                            "post_hash": self.post_hash,
                            "source_sha256": self.source_hash,
                            "step": selected,
                        },
                    )
                row = {
                    "step": step + 1,
                    "training_mse": float(mse),
                    "training_loss": float(loss),
                    "native_retention_loss": float(native),
                    "raw_auxiliary": {k: float(v) for k, v in losses.items()},
                    "validation_mse": score,
                    "best_validation_mse": best,
                    "gradient_norm": float(norm),
                    "seconds": perf_counter() - started,
                }
                history.append(row)
                write_json(directory / "history.json", history)
                print(f"{self.data.case} source {self.cfg['seed']} {label} {row}", flush=True)
            if (step + 1) % self.settings["checkpoint_every"] == 0 or step + 1 == stop:
                checkpoint(step + 1)
        if stop < steps:
            return {"complete": False, "step": stop}
        if file_sha256(self.source) != self.source_hash:
            raise RuntimeError("post-training mutated its frozen Base")
        record = {
            "complete": True,
            "post_hash": self.post_hash,
            "source_sha256": self.source_hash,
            "arm": arm,
            "terms": names,
            "weight": weight,
            "steps": steps,
            "selected_step": selected,
            "noop": selected == 0,
            "best_validation_mse": best,
            "best_sha256": file_sha256(directory / "best.pt"),
            "seconds": perf_counter() - started,
        }
        write_json(complete, record)
        return record
