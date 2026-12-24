"""Audited, resumable native diffusion and endpoint-aligned source training."""

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import torch

from cases.canonical_extension.data import file_sha256
from cases.canonical_extension.model import CanonicalDiffusion, model_inputs
from cases.canonical_extension.training_data import CanonicalData


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def save_state(path, value):
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


class CanonicalExperiment:
    def __init__(self, cfg, data, output):
        self.cfg, self.data, self.output = copy.deepcopy(cfg), data, Path(output)
        project = Path(__file__).resolve().parents[2]
        sources = [
            Path(__file__),
            Path(__file__).with_name("model.py"),
            Path(__file__).with_name("training_data.py"),
            project / "cases/kolmogorov/scale_model.py",
            project / "cases/kolmogorov/durable_job.py",
        ]
        sources += sorted((project / "src/phycoflow_reconstruction").rglob("*.py"))
        archive = {str(p.relative_to(project)): p.read_text() for p in sources}
        self.source_code_hash = hashlib.sha256(
            json.dumps(archive, sort_keys=True).encode()
        ).hexdigest()
        identity = {
            "config": cfg,
            "case": data.case,
            "dataset_sha256": data.dataset_sha256,
            "audit_sha256": data.audit_sha256,
            "normalizer": data.normalizer.digest(),
            "normalization_source_sha256": data.normalization_source_sha256,
            "splits": data.splits,
            "sensor_protocol": data.protocol.to_dict(),
            "engineering_only": data.engineering_only,
            "source_code_hash": self.source_code_hash,
        }
        self.config_hash = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        path = self.output / "resolved_config.json"
        if path.exists() and json.loads(path.read_text()) != identity:
            raise ValueError("run identity changed: configuration, data, normalization or code")
        self.output.mkdir(parents=True, exist_ok=True)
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
            raise ValueError("run identity source archive was altered")

    def make_model(self):
        torch.manual_seed(self.cfg["seed"])
        return CanonicalDiffusion(self.data.case, self.data.logical_shape, **self.cfg["model"]).to(
            self.data.device
        )

    def reconstruct(self, model, batch, *, seed=2027):
        return model.differentiable_reconstruct(
            model_inputs(batch),
            steps=self.cfg["sampling_steps"],
            generator=torch.Generator(device=self.data.device).manual_seed(seed),
        )

    @torch.no_grad()
    def validation_mse(self, model, *, interpolation=False):
        model.eval()
        total, count = 0.0, 0
        for i, batch in enumerate(
            self.data.evaluation_batches(
                "validation", batch_size=self.cfg["batch_size"], limit=self.cfg["validation_limit"]
            )
        ):
            if interpolation:
                values, mask, context = model.conditioning(model_inputs(batch))
                pred = (context * (1 - mask) + values * mask).flatten(2).transpose(1, 2)
            else:
                pred = self.reconstruct(model, batch, seed=2027 + i)
            total += float((pred - batch.target_fields).square().sum())
            count += pred.numel()
        if count == 0 or not math.isfinite(total):
            raise ValueError("finite nonempty validation data required")
        return total / count

    def load_model(self, path):
        model = self.make_model()
        state = torch.load(path, map_location=self.data.device, weights_only=False)
        if state["config_hash"] != self.config_hash:
            raise ValueError("checkpoint identity changed")
        model.load_state_dict(state["model_state"])
        return model

    def train_phase(self, phase, *, max_updates=None):
        if phase not in {"Native", "Base"}:
            raise ValueError("source phase must be Native or Base")
        cfg = self.cfg
        prefix = "native" if phase == "Native" else "alignment"
        steps, lr = cfg[f"{prefix}_steps"], cfg[f"{prefix}_lr"]
        if steps < 1 or (max_updates is not None and max_updates < 1):
            raise ValueError("positive training update budgets required")
        directory = self.output / phase
        parent = None if phase == "Native" else self.output / "Native/best.pt"
        if parent is not None and not (parent.parent / "complete.json").exists():
            raise ValueError("finish native training before endpoint alignment")
        parent_hash = None if parent is None else file_sha256(parent)
        complete, resume = directory / "complete.json", directory / "resume.pt"
        if complete.exists():
            record = json.loads(complete.read_text())
            if (
                record["config_hash"] != self.config_hash
                or record["parent_sha256"] != parent_hash
                or file_sha256(directory / "best.pt") != record["best_sha256"]
            ):
                raise ValueError("completed phase identity changed")
            return record
        model = self.make_model() if parent is None else self.load_model(parent)
        ema = copy.deepcopy(model).eval().requires_grad_(False)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=cfg["weight_decay"])
        if directory.exists():
            if not resume.exists():
                raise FileExistsError("partial phase has no optimizer checkpoint")
            state = torch.load(resume, map_location=self.data.device, weights_only=False)
            if state["config_hash"] != self.config_hash or state["parent_sha256"] != parent_hash:
                raise ValueError("resumed phase identity changed")
            model.load_state_dict(state["model_state"])
            ema.load_state_dict(state["ema_state"])
            optimizer.load_state_dict(state["optimizer_state"])
            start, best, selected, history, elapsed = (
                state[k] for k in ("step", "best", "selected_step", "history", "seconds")
            )
        else:
            directory.mkdir()
            best = self.validation_mse(model)
            interpolation = self.validation_mse(model, interpolation=True)
            start, selected, elapsed = 0, 0, 0.0
            history = [
                {
                    "step": 0,
                    "validation_mse": best,
                    "interpolation_mse": interpolation,
                    "best_validation_mse": best,
                }
            ]
            save_state(
                directory / "best.pt",
                {
                    "model_state": model.state_dict(),
                    "config_hash": self.config_hash,
                    "parent_sha256": parent_hash,
                    "step": 0,
                },
            )
        started = perf_counter() - elapsed

        def checkpoint(step):
            save_state(
                resume,
                {
                    "model_state": model.state_dict(),
                    "ema_state": ema.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "config_hash": self.config_hash,
                    "parent_sha256": parent_hash,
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
        stop = steps if max_updates is None else min(steps, start + max_updates)
        for step in range(start, stop):
            model.train()
            seed = cfg["seed"] + step + (0 if phase == "Native" else 100000)
            torch.manual_seed(seed)
            batch = self.data.training_batch(cfg["batch_size"], seed=seed)
            rate = lr
            if phase == "Native":
                loss = model.training_loss(batch).total
                mse = None
                rate *= min(1.0, (step + 1) / max(1, cfg["warmup_steps"])) * (
                    0.1 + 0.45 * (1 + math.cos(math.pi * step / steps))
                )
            else:
                prediction = self.reconstruct(model, batch, seed=900000 + step)
                mse = (prediction - batch.target_fields).square().mean()
                loss = mse + cfg["native_retention"] * model.training_loss(batch).total
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite training objective")
            for group in optimizer.param_groups:
                group["lr"] = rate
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), cfg["grad_clip"], error_if_nonfinite=True
            )
            optimizer.step()
            with torch.no_grad():
                for ep, p in zip(ema.parameters(), model.parameters()):
                    ep.lerp_(p, 1 - cfg["ema_decay"])
            if (step + 1) % cfg["validate_every"] == 0 or step + 1 == steps:
                raw_score, ema_score = self.validation_mse(model), self.validation_mse(ema)
                score = min(raw_score, ema_score)
                if score < best:
                    best, selected = score, step + 1
                    chosen = ema if ema_score < raw_score else model
                    save_state(
                        directory / "best.pt",
                        {
                            "model_state": chosen.state_dict(),
                            "config_hash": self.config_hash,
                            "parent_sha256": parent_hash,
                            "step": selected,
                        },
                    )
                row = {
                    "step": step + 1,
                    "training_loss": float(loss),
                    "training_mse": None if mse is None else float(mse),
                    "validation_mse": raw_score,
                    "ema_validation_mse": ema_score,
                    "best_validation_mse": best,
                    "gradient_norm": float(norm),
                    "lr": rate,
                    "seconds": perf_counter() - started,
                }
                history.append(row)
                write_json(directory / "history.json", history)
                print(f"{self.data.case} source {cfg['seed']} {phase} {row}", flush=True)
            if (step + 1) % cfg["checkpoint_every"] == 0 or step + 1 == stop:
                checkpoint(step + 1)
        if stop < steps:
            return {"complete": False, "step": stop}
        if parent is not None and file_sha256(parent) != parent_hash:
            raise RuntimeError("frozen native parent changed")
        record = {
            "complete": True,
            "config_hash": self.config_hash,
            "source_code_hash": self.source_code_hash,
            "parent_sha256": parent_hash,
            "steps": steps,
            "selected_step": selected,
            "noop": selected == 0,
            "best_validation_mse": best,
            "best_sha256": file_sha256(directory / "best.pt"),
            "seconds": perf_counter() - started,
        }
        write_json(complete, record)
        return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase", choices=("Native", "Base", "both"), default="both")
    parser.add_argument("--max-updates", type=int)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    data = CanonicalData(**cfg["data"])
    experiment = CanonicalExperiment(cfg["training"], data, args.output)
    try:
        for phase in ("Native", "Base") if args.phase == "both" else (args.phase,):
            if not experiment.train_phase(phase, max_updates=args.max_updates)["complete"]:
                break
    finally:
        data.close()


if __name__ == "__main__":
    main()
