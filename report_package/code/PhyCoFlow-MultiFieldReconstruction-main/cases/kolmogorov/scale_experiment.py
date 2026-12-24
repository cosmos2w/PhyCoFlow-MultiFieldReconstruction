"""Resumable stronger-source training for the high-resolution study."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import torch
import yaml
from canonical_benchmark import (
    file_sha256,
    load_checkpoint,
    model_inputs,
    save_checkpoint,
    write_json,
)
from scale_model import PeriodicContextDiffusion
from scale_streaming import data_from_config


class ScaleExperiment:
    def __init__(self, cfg, data, output):
        self.cfg, self.data, self.output = cfg, data, Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.config_hash = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
        stat = data.path.stat()
        identity = {
            "config_hash": self.config_hash,
            "config": cfg,
            "dataset_size": stat.st_size,
            "dataset_mtime_ns": stat.st_mtime_ns,
            "normalization": data.normalizer.digest(),
            "splits": data.splits,
        }
        resolved = self.output / "resolved_config.json"
        if resolved.exists() and json.loads(resolved.read_text()) != identity:
            raise ValueError("run configuration or dataset identity changed")
        if not resolved.exists():
            write_json(resolved, identity)
        sources = {p.name: p.read_text() for p in Path(__file__).parent.glob("*.py")}
        source_hash = hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()
        write_json(self.output / "sources" / f"{source_hash}.json", sources)
        self.source_code_hash = source_hash

    def make_model(self):
        torch.manual_seed(self.cfg["seed"])
        return PeriodicContextDiffusion(3, (self.data.n, self.data.n), **self.cfg["model"]).to(
            self.data.device
        )

    def reconstruct(self, model, batch, *, seed=2027, steps=None):
        return model.differentiable_reconstruct(
            model_inputs(batch),
            steps=self.cfg["sampling_steps"] if steps is None else steps,
            generator=torch.Generator(device=self.data.device).manual_seed(seed),
        )

    @torch.no_grad()
    def validation_mse(self, model):
        model.eval()
        total, count = 0.0, 0
        for i, batch in enumerate(
            self.data.evaluation_batches(
                "validation",
                snapshots=self.cfg["validation_snapshots"],
                batch_size=self.cfg["batch_size"],
            )
        ):
            pred = self.reconstruct(model, batch, seed=2027 + i)
            total += float((pred - batch.target_fields).square().sum())
            count += pred.numel()
        return total / count

    def train_phase(self, phase, *, max_updates=None):
        if phase not in ("Native", "Base"):
            raise ValueError("source phases are Native and Base")
        cfg = self.cfg
        prefix = "native" if phase == "Native" else "alignment"
        steps, lr = cfg[f"{prefix}_steps"], cfg[f"{prefix}_lr"]
        interval = cfg[f"{prefix}_validate_every"]
        directory = self.output / phase
        source = None if phase == "Native" else self.output / "Native/best.pt"
        source_hash = None if source is None else file_sha256(source)
        complete = directory / "complete.json"
        if complete.exists():
            record = json.loads(complete.read_text())
            if record["config_hash"] != self.config_hash or record["source_hash"] != source_hash:
                raise ValueError("completed source phase identity changed")
            return record
        model = self.make_model()
        if source is not None:
            load_checkpoint(source, model, self.config_hash)
        ema = copy.deepcopy(model).eval().requires_grad_(False)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=cfg["weight_decay"])
        resume = directory / "training.pt"
        if directory.exists():
            if not resume.exists():
                raise FileExistsError("incomplete source phase lacks its optimizer state")
            state = load_checkpoint(resume, model, self.config_hash)
            if state["source_hash"] != source_hash:
                raise ValueError("source parent changed during resumption")
            ema.load_state_dict(state["ema_state"])
            optimizer.load_state_dict(state["optimizer_state"])
            start_step, best, selected_step = state["step"], state["best"], state["selected_step"]
            history, elapsed = state["history"], state["elapsed"]
            print(f"resuming {phase} at {start_step}", flush=True)
        else:
            directory.mkdir()
            best = self.validation_mse(model)
            start_step, selected_step, history, elapsed = 0, 0, [], 0.0
            save_checkpoint(
                directory / "best.pt",
                model,
                step=0,
                config_hash=self.config_hash,
                source_hash=source_hash,
            )
        started = perf_counter() - elapsed

        def checkpoint(step):
            temporary = resume.with_suffix(".tmp")
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "ema_state": ema.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "step": step,
                    "best": best,
                    "selected_step": selected_step,
                    "history": history,
                    "elapsed": perf_counter() - started,
                    "config_hash": self.config_hash,
                    "source_hash": source_hash,
                    "source_code_hash": self.source_code_hash,
                },
                temporary,
            )
            temporary.replace(resume)

        if not resume.exists():
            checkpoint(start_step)
        if max_updates is not None and max_updates < 1:
            raise ValueError("max_updates must be positive")
        stop = steps if max_updates is None else min(steps, start_step + max_updates)
        for step in range(start_step, stop):
            model.train()
            seed = cfg["seed"] + (0 if phase == "Native" else 100000) + step
            torch.manual_seed(seed)
            batch = self.data.training_batch(cfg["batch_size"], seed=seed)
            if phase == "Native":
                loss = model.training_loss(batch).total
                mse = None
                warm = min(1.0, (step + 1) / max(cfg["warmup_steps"], 1))
                rate = (
                    lr * warm * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / max(steps, 1))))
                )
            else:
                pred = self.reconstruct(model, batch, seed=900000 + step)
                mse = (pred - batch.target_fields).square().mean()
                native = model.training_loss(batch).total
                loss = mse + cfg["native_retention"] * native
                rate = lr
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
            if (step + 1) % interval == 0 or step + 1 == steps:
                raw_score, ema_score = self.validation_mse(model), self.validation_mse(ema)
                if not math.isfinite(raw_score) or not math.isfinite(ema_score):
                    raise FloatingPointError("nonfinite validation MSE")
                score = min(raw_score, ema_score)
                chosen = ema if ema_score < raw_score else model
                if score < best:
                    best, selected_step = score, step + 1
                    save_checkpoint(
                        directory / "best.pt",
                        chosen,
                        step=step + 1,
                        config_hash=self.config_hash,
                        source_hash=source_hash,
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
                if phase == "Native" and step + 1 in (4000, 8000, 16000, 24000):
                    save_checkpoint(
                        directory / f"update_{step + 1}.pt",
                        chosen,
                        step=step + 1,
                        config_hash=self.config_hash,
                        source_hash=source_hash,
                    )
                print(f"{phase} {row}", flush=True)
            if (step + 1) % min(interval, 250) == 0 or step + 1 == stop:
                checkpoint(step + 1)
        if stop < steps:
            return {"complete": False, "step": stop}
        save_checkpoint(
            directory / "last.pt",
            model,
            step=steps,
            config_hash=self.config_hash,
            source_hash=source_hash,
        )
        if source is not None and file_sha256(source) != source_hash:
            raise RuntimeError("native source checkpoint was mutated")
        record = {
            "config_hash": self.config_hash,
            "source_hash": source_hash,
            "steps": steps,
            "best_validation_mse": best,
            "selected_step": selected_step,
            "seconds": perf_counter() - started,
            "source_code_hash": self.source_code_hash,
        }
        write_json(complete, record)
        return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", choices=("Native", "Base", "both"), default="both")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--cpu-storage", action="store_true")
    parser.add_argument("--max-updates", type=int)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.train_limit is not None:
        cfg["train_limit"] = args.train_limit
    if args.cpu_storage:
        cfg["cpu_storage"] = True
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    data = data_from_config(cfg)
    experiment = ScaleExperiment(cfg, data, args.output)
    for phase in ("Native", "Base") if args.stage == "both" else (args.stage,):
        result = experiment.train_phase(phase, max_updates=args.max_updates)
        if result.get("complete") is False:
            break


if __name__ == "__main__":
    main()
