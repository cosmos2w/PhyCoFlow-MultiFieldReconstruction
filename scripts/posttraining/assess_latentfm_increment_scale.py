#!/usr/bin/env python3
"""Generate and score one LatentFM checkpoint on the saved CPU VALIDATION100 panel."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib
import json
import os
import platform
import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timezone
from multiprocessing import get_context
from pathlib import Path
from time import monotonic, process_time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for backend in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[backend] = "1"

import numpy as np
import pandas as pd
import torch
import yaml

from phycoflow_reconstruction.data.factory import open_field_dataset
from phycoflow_reconstruction.data.sensor_protocols import SensorProtocol, build_observation_batch
from phycoflow_reconstruction.training.model_lifecycle import load_training_aux_state
from phycoflow_reconstruction.training.rollout import differentiable_reconstruction
from phycoflow_reconstruction.training.run_store import (
    config_digest,
    load_model_state_strict,
    load_project_checkpoint,
)
from phycoflow_reconstruction.training.source import load_source_model, source_checkpoint_path
from scripts.posttraining.assess_car_round7 import checked, load, ref
from scripts.posttraining.assess_car_round12 import initialize_generation_runtime
from scripts.posttraining.latentfm_increment_assessment_metrics import (
    COHERENCE,
    LAGS,
    MODEL_FIELDS,
    NATIVE,
    PHYSICAL,
    QUERY_NAMES,
    READOUTS,
    SPECTRAL,
    MatchedObservers,
)

RUNS = ROOT / "cases/turbulent_combustion/runs"
CAMPAIGNS = RUNS / "02_Posttrained/_Campaigns"
DIAGNOSIS = CAMPAIGNS / "LatentFM_Scale_Diagnosis/reports/evidence"
PREMISE = CAMPAIGNS / "Premise_Seven_Model_Epoch2000"
TRAIN10 = (
    CAMPAIGNS
    / "LatentFM_FreshGuarded_Stage1_Train10pct/assessment"
    / "Scale_Diagnosis_Epoch2000_20261224T121615Z_l8t5iA"
)
SOURCE_BANK = RUNS / "coupled_consequences_three_backbones/assessment/Latent_FM"
VALIDATION_FRAMES = tuple(range(8000, 8100))
SAMPLE_IDS = tuple(f"trajectory_000000:{frame}" for frame in VALIDATION_FRAMES)
MEMBERS = 4
VALIDATION_POPULATION = 1000
SEED_RULE = "47000001 + 100 * panel ordinal + member (zero-based)"
ARCHIVED_SEED_RULE = "47000001 + 100 * ordinal + member"
ENDPOINTS = ("source", "spectral_train10pct_epoch_2000", "increment_scale_candidate")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def save_arrays(path, writer, *args, **kwargs):
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as handle:
        writer(handle, *args, **kwargs)
    os.replace(temporary, path)


@contextmanager
def directory_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


class HistoricalPanel:
    def __init__(self):
        sources = pd.read_csv(DIAGNOSIS / "sources.csv").set_index("role")
        inventory = pd.read_csv(TRAIN10 / "artifact_inventory.csv").set_index("file")
        self.source = load(checked(sources.loc["Latent_FM_receipt"]))
        require(
            Path(sources.loc["Latent_FM_receipt", "path"]).parent.samefile(SOURCE_BANK),
            "the saved matched SOURCE bank changed",
        )
        self.donor_path = checked(
            {"path": self.source["donor_receipt"], "sha256": self.source["donor_sha256"]}
        )
        self.donor = load(self.donor_path)
        require(
            tuple(self.donor["sample_ids"]) == SAMPLE_IDS and self.donor["split"] == "validation",
            "the saved panel must be the original 100 VALIDATION frame IDs",
        )
        require(
            self.source["frames"] == len(SAMPLE_IDS)
            and self.source["members"] == MEMBERS
            and self.source["source_view"] == "live"
            and self.source["device"] == "cpu"
            and self.source["seed_rule"] == ARCHIVED_SEED_RULE,
            "the saved SOURCE run must use the matched live CPU member law",
        )

        baseline_receipt = checked(
            {
                "path": TRAIN10 / "prediction_receipt.json",
                "sha256": inventory.loc["prediction_receipt.json", "sha256"],
            }
        )
        self.train10 = load(baseline_receipt)
        require(
            self.train10["completed_epoch"] == 2000
            and self.train10["members"] == MEMBERS
            and self.train10["device"] == "cpu"
            and self.train10["threads"] == 1
            and self.train10["child_view"] == "live"
            and self.train10["test_accessed"] is False
            and self.train10["frames"]["VALIDATION"]
            == [VALIDATION_FRAMES[0], VALIDATION_FRAMES[-1]]
            and self.train10["seeds"]["VALIDATION"] == self.source["seed_rule"],
            "the saved Train10pct spectral baseline uses a different panel or member law",
        )
        require(
            {self.source["source_sha256"], self.source["donor_sha256"]}.issubset(
                set(self.train10["inputs_sha256"].values())
            ),
            "Train10pct provenance differs from SOURCE",
        )
        frame_scores = checked(
            {
                "path": TRAIN10 / "frame_scores.csv",
                "sha256": inventory.loc["frame_scores.csv", "sha256"],
            }
        )
        self.archived_scores = (
            pd.read_csv(frame_scores)
            .query("split == 'VALIDATION'")
            .set_index(["section", "metric", "frame"])
        )

        calibration = checked(
            {
                "path": DIAGNOSIS / "train_rms.csv",
                "sha256": "195358af385ca7f7625360c269011ddeae34b834431e2f02f2f8648c76609132",
            }
        )
        fem_path = checked(sources.loc["Latent_FM_basis"])
        checked(sources.loc["reference"])
        for role in ("coherence", "banks", "common"):
            checked(sources.loc[role])
        observer_dir = PREMISE / "operations"
        sys.path.append(str(observer_dir))
        historical = importlib.import_module("coherence")
        require(
            Path(historical.__file__).samefile(observer_dir / "coherence.py"),
            "archive observer import differs",
        )
        self.observers = MatchedObservers(historical, calibration, fem_path)
        self.reference = historical.standard * historical.scale + historical.offset
        require(
            self.reference.shape == (len(SAMPLE_IDS), len(historical.w), len(MODEL_FIELDS)),
            "wrong reference array shape",
        )
        self.artifacts = {
            **{
                key: dict(sources.loc[key])
                for key in (
                    "Latent_FM_receipt",
                    "reference",
                    "Latent_FM_basis",
                    "coherence",
                    "banks",
                    "common",
                )
            },
            "donor": ref(self.donor_path),
            "Train10pct_receipt": ref(baseline_receipt),
            "Train10pct_saved_scores": ref(frame_scores),
            "increment_calibration": ref(calibration),
        }

    def read_donor(self, ordinal):
        donor_file = checked(
            {
                "path": self.donor_path.parent / f"{ordinal:04d}.pt",
                "sha256": self.donor["files_sha256"][ordinal],
            }
        )
        row = torch.load(donor_file, map_location="cpu", weights_only=True)
        require(row["sample_id"] == SAMPLE_IDS[ordinal], "a saved donor row has the wrong frame ID")
        return row

    def read_members(self, frame, train10=False):
        name = f"VALIDATION_{frame}.npy" if train10 else f"pretrained_{frame}.npy"
        path = TRAIN10 / "cache" / name if train10 else SOURCE_BANK / name
        hashes = self.train10["cache_sha256"] if train10 else self.source["predictions_sha256"]
        return read_predictions(checked({"path": path, "sha256": hashes[name]}), self.observers)


def read_predictions(path, observers):
    fields = np.load(path, allow_pickle=False)
    require(
        fields.shape == (MEMBERS, len(observers.masses), len(MODEL_FIELDS))
        and fields.dtype == np.float32
        and np.isfinite(fields).all(),
        f"invalid saved members in {path}",
    )
    return fields


def checkpoint_inputs(checkpoint, epoch, panel):
    config_path = checkpoint.parents[1] / "resolved_config.yaml"
    config = yaml.safe_load(config_path.read_text())
    manifest = load(checkpoint.parents[1] / "run_manifest.json")
    declaration = ref(checkpoint)
    require(
        checkpoint.stem in {"last", f"epoch_{epoch:03d}"}
        and manifest["checkpoint_hashes"].get(checkpoint.stem) == declaration["sha256"],
        "checkpoint is not the matching durable epoch snapshot in the run manifest",
    )
    payload = load_project_checkpoint(checkpoint)
    require(
        payload["global_step"] == epoch * int(config["optimization"]["steps_per_epoch"]),
        "checkpoint update cursor does not match the requested reporting epoch",
    )
    require(
        config_digest(config) == manifest["config_sha256"] == payload["config_sha256"],
        "checkpoint and resolved run configuration differ",
    )
    source = ref(source_checkpoint_path(config))
    require(
        source["sha256"] == payload["source_hashes"]["checkpoint"] == panel.source["source_sha256"],
        "candidate and saved baselines do not share the same frozen SOURCE",
    )
    codec = ref(Path(config["model"]["stage1_checkpoint"]))
    require(
        codec["sha256"] == config["model"]["stage1_checkpoint_sha256"]
        and codec["sha256"] in panel.train10["inputs_sha256"].values(),
        "candidate codec differs from Train10pct",
    )
    require(
        config["observation_consistency"] == panel.source["observation"]
        and config["rollout"] == panel.source["rollout"]
        and config.get("source", {}).get("weight_view", "live") == "live"
        and tuple(config["dataset"]["field_names"]) == MODEL_FIELDS,
        "candidate does not use the historical field order, reconstruction law and live weights",
    )
    binding = {
        "checkpoint": declaration,
        "epoch": epoch,
        "global_step": payload["global_step"],
        "config": ref(config_path),
        "source": source,
        "codec": codec,
        "donor": panel.artifacts["donor"],
        "member_seeds": SEED_RULE,
        "rollout_code": ref(ROOT / "src/phycoflow_reconstruction/training/rollout.py"),
    }
    return config, payload, binding


def generate_predictions(output, config, payload, binding, panel, frames):
    started, cpu = monotonic(), process_time()
    cache = output / "predictions"
    cache.mkdir(exist_ok=True)
    binding_file = output / "prediction_inputs.json"
    binding = {
        **binding,
        "frames": list(frames),
        "device": "cpu",
        "members": MEMBERS,
        "cpu_threads": 1,
    }
    if binding_file.exists():
        require(
            load(binding_file) == binding,
            "prediction directory belongs to a different checkpoint or panel",
        )
    else:
        require(not any(cache.iterdir()), "prediction directory contains unbound arrays")
        write_json(binding_file, binding)
    receipt_file = output / "prediction_receipt.json"
    recorded = load(receipt_file) if receipt_file.exists() else None
    hashes = {}
    for frame in frames:
        path = cache / f"{frame}.npy"
        if path.exists():
            read_predictions(path, panel.observers)
            hashes[path.name] = ref(path)["sha256"]
    if recorded:
        require(hashes == recorded["predictions_sha256"], "a completed prediction bank changed")
        return recorded, {
            "cache_hit": True,
            "seconds": monotonic() - started,
            "cpu_seconds": process_time() - cpu,
        }

    runtime = initialize_generation_runtime(config)
    train = validation = None
    try:
        if len(hashes) < len(frames):
            model, train, source_identity = load_source_model(config, torch.device("cpu"))
            require(
                source_identity["weight_view"] == "live", "CPU assessment needs live source weights"
            )
            validation = open_field_dataset(
                config["dataset"], split="validation", normalizer=train.normalizer
            )
            require(
                len(validation) == VALIDATION_POPULATION, "unexpected VALIDATION population size"
            )
            load_model_state_strict(model, payload["model"])
            load_training_aux_state(model, payload)
            model.eval()
            require(
                not (
                    getattr(model, "_ema_eval", False) and getattr(model, "_ema", None) is not None
                ),
                "CPU assessment needs live child weights",
            )
            protocol = SensorProtocol(field_counts={"T": 256}, seed=2047)
            with torch.inference_mode():
                for frame in frames:
                    path = cache / f"{frame}.npy"
                    if path.name in hashes:
                        continue
                    ordinal = frame - VALIDATION_FRAMES[0]
                    sampler = validation[ordinal]
                    sample_id = f"{sampler.trajectory_id}:{sampler.time_index}"
                    require(
                        sample_id == SAMPLE_IDS[ordinal],
                        "dataset VALIDATION order differs from the panel",
                    )
                    donor = panel.read_donor(ordinal)
                    sites = donor["obs_indices"][0].tolist()
                    batch = build_observation_batch(
                        [sampler],
                        protocol,
                        manifest_indices={sample_id: [(site, 2) for site in sites]},
                    )
                    checks = (
                        (sampler.coordinates_raw, donor["coordinates_raw"]),
                        (validation.physical_weights, donor["native_masses"]),
                        (batch.obs_indices, donor["obs_indices"]),
                        (batch.obs_field_ids, donor["obs_fields"]),
                        (batch.obs_values, donor["obs_values"]),
                        (batch.target_fields, donor["truth_model"]),
                        (train.normalizer.scale, donor["normalizer_scale"]),
                        (train.normalizer.offset, donor["normalizer_offset"]),
                    )
                    require(
                        all(torch.equal(left, right) for left, right in checks),
                        f"donor mismatch for {sample_id}",
                    )
                    batch = replace(batch, target_fields=None)
                    seed = 47_000_001 + 100 * ordinal
                    predictions = []
                    for member in range(MEMBERS):
                        prediction = differentiable_reconstruction(
                            model,
                            batch,
                            **config["rollout"],
                            generator=torch.Generator(device="cpu").manual_seed(seed + member),
                            observation_config=config["observation_consistency"],
                        )[0]
                        physical = (
                            prediction * donor["normalizer_scale"] + donor["normalizer_offset"]
                        )
                        predictions.append(physical.numpy())
                    fields = np.stack(predictions)
                    require(
                        fields.shape == (MEMBERS, len(panel.observers.masses), len(MODEL_FIELDS))
                        and fields.dtype == np.float32
                        and np.isfinite(fields).all(),
                        f"invalid members for {sample_id}",
                    )
                    save_arrays(path, np.save, fields, allow_pickle=False)
                    hashes[path.name] = ref(path)["sha256"]
    finally:
        if validation is not None:
            validation.close()
        if train is not None:
            train.close()
    duration = {
        "cache_hit": False,
        "seconds": monotonic() - started,
        "cpu_seconds": process_time() - cpu,
    }
    recorded = {
        **binding,
        "runtime": runtime,
        "platform": platform.platform(),
        "test_accessed": False,
        "predictions_sha256": hashes,
        "generation": duration,
    }
    write_json(receipt_file, recorded)
    print(f"Saved {len(frames)} CPU prediction arrays in {duration['seconds']:.1f} s", flush=True)
    return recorded, duration


def check_archived_scores(panel, frame, endpoint, scores):
    def historical_names(section, metric, component):
        if section == PHYSICAL:
            return "physical field RMSE", metric
        if section == NATIVE and component == "score":
            return (
                "increments TRAIN RMS calibrated",
                "pair average" if metric == "mutual average" else metric,
            )
        if section == SPECTRAL:
            names = {
                "signed": "signed",
                "rho": f"rho {component}" if component != "score" else "rho fair",
                "joint": "joint x0.25",
                "log_power_self": "log power",
                "weighted_total": "total",
            }
            return "historical fitted FEM spectral", names[metric]
        if section == "transverse 5%":
            return "native transverse 5%", component.split()[0]
        return None

    for key, value in scores.items():
        historical = historical_names(*key)
        if historical is not None:
            expected = panel.archived_scores.loc[(*historical, frame), endpoint]
            np.testing.assert_allclose(
                value, expected, rtol=1e-7, atol=1e-8, err_msg=str((frame, key))
            )


def build_reference_frame(frame):
    started = process_time()
    truth = PANEL.reference[frame - VALIDATION_FRAMES[0]]
    source = PANEL.read_members(frame)
    train10 = PANEL.read_members(frame, train10=True)
    observers = PANEL.observers
    transformed = observers.transform(np.concatenate((truth[None], source, train10)))
    reference = {key: values[:1] for key, values in transformed.items()}
    arrays = observers.reference_state_shape(truth)
    arrays.update({f"target_{key}": value for key, value in reference.items()})
    for label, old_column, members, slc in (
        ("source", "source", source, slice(1, 5)),
        ("train10", "train10pct_child", train10, slice(5, 9)),
    ):
        features = {key: values[slc] for key, values in transformed.items()}
        state_shape = [
            PANEL.archived_scores.loc[(COHERENCE, key, frame), old_column]
            for key in ("State", "Shape")
        ]
        scores = observers.score_frame(truth, members, reference, features, state_shape)
        check_archived_scores(PANEL, frame, old_column, scores)
        for key in ("increments", "signed", "magnitude_5pct"):
            arrays[f"{label}_{key}"] = features[key]
        arrays[f"{label}_scores"] = np.array(list(scores.values()))
    path = SHARED / f"{frame}.npz"
    save_arrays(path, np.savez, **arrays)
    return path.name, ref(path)["sha256"], process_time() - started


def evaluate_frame(frame):
    started = process_time()
    truth = PANEL.reference[frame - VALIDATION_FRAMES[0]]
    observers = PANEL.observers
    candidate = read_predictions(PREDICTIONS / f"{frame}.npy", observers)
    with np.load(SHARED / f"{frame}.npz", allow_pickle=False) as archive:
        reference = {
            key.removeprefix("target_"): archive[key]
            for key in archive.files
            if key.startswith("target_")
        }
        state_shape = observers.state_shape(archive, candidate)
        features = observers.transform(candidate)
        scores = observers.score_frame(truth, candidate, reference, features, state_shape)
        values = np.column_stack(
            (archive["source_scores"], archive["train10_scores"], list(scores.values()))
        )
        native = {
            key: (
                reference[key],
                archive[f"source_{key}"],
                archive[f"train10_{key}"],
                features[key],
            )
            for key in ("increments", "signed", "magnitude_5pct")
        }
    require(np.isfinite(values).all(), f"nonfinite scores for VALIDATION frame {frame}")
    return frame, list(scores), values, native, process_time() - started


def paired_intervals(before, after, draws, root=False):
    def estimate(values):
        return np.sqrt(values) if root else values

    baseline, candidate = estimate(before.mean()), estimate(after.mean())
    result = {
        "baseline_value": float(baseline),
        "candidate_value": float(candidate),
        "change": float(candidate - baseline),
        "reduction_percent": None,
        "change_ci95_low": None,
        "change_ci95_high": None,
        "reduction_ci95_low": None,
        "reduction_ci95_high": None,
        "n_lower": int(sum(after < before)),
    }
    if baseline > 0:
        result["reduction_percent"] = float(100 * (1 - candidate / baseline))
    if draws is not None:
        aa = estimate(before.reshape(10, 10).mean(axis=1)[draws].mean(axis=1))
        bb = estimate(after.reshape(10, 10).mean(axis=1)[draws].mean(axis=1))
        result["change_ci95_low"], result["change_ci95_high"] = map(
            float, np.quantile(bb - aa, (0.025, 0.975))
        )
        if (aa > 0).all():
            result["reduction_ci95_low"], result["reduction_ci95_high"] = map(
                float,
                np.quantile(100 * (1 - bb / aa), (0.025, 0.975)),
            )
    return result


def write_results(output, rows, frames):
    draws = (
        np.random.default_rng(20261210).integers(10, size=(10000, 10))
        if frames == VALIDATION_FRAMES
        else None
    )
    keys = rows[0][1]
    require(all(row[1] == keys for row in rows), "inconsistent score columns across frames")
    values = np.stack([row[2] for row in rows])
    sample_ids = SAMPLE_IDS[: len(frames)]
    frame_rows = [
        {
            "frame": frame,
            "sample_id": sample_id,
            "section": section,
            "metric": metric,
            "component": component,
            **dict(zip(ENDPOINTS, scores, strict=True)),
        }
        for frame, sample_id, table in zip(frames, sample_ids, values, strict=True)
        for (section, metric, component), scores in zip(keys, table, strict=True)
    ]
    pd.DataFrame(frame_rows).to_csv(output / "frame_scores.csv", index=False)
    compared = ((0, 1), (0, 2), (1, 2))
    summary = [
        {
            "section": section,
            "metric": metric,
            "component": "rmse" if section == PHYSICAL else component,
            "baseline": ENDPOINTS[before],
            "endpoint": ENDPOINTS[after],
            **paired_intervals(
                scores[:, before], scores[:, after], draws, root=section == PHYSICAL
            ),
        }
        for (section, metric, component), scores in zip(
            keys, values.transpose(1, 0, 2), strict=True
        )
        for before, after in compared
    ]
    pd.DataFrame(summary).to_csv(output / "metric_summary.csv", index=False)
    native = {
        f"{feature}_{label}": np.stack([row[3][feature][index] for row in rows])
        for feature in ("increments", "signed", "magnitude_5pct")
        for index, label in enumerate(("reference", *ENDPOINTS))
    }
    for key in native:
        if key.startswith("increments_"):
            native[key] *= np.sqrt(len(LAGS))
    save_arrays(
        output / "native_member_features.npz",
        np.savez,
        **native,
        frames=np.array(frames),
        queries=np.array(QUERY_NAMES),
        lags=np.array(LAGS),
        readouts=np.array(READOUTS),
    )

    reference = native["signed_reference"][:, 0]
    readout_rows, readout_summary = [], []
    for endpoint in ("reference", *ENDPOINTS):
        predictions = native[f"signed_{endpoint}"].mean(axis=1)
        for column, (task, region) in enumerate(READOUTS):
            target, signed = reference[:, column], predictions[:, column]
            errors = abs(signed - target)
            mean_interval = abs_interval = None
            if draws is not None:
                means = signed.reshape(10, 10).mean(axis=1)[draws].mean(axis=1)
                absolute = errors.reshape(10, 10).mean(axis=1)[draws].mean(axis=1)
                mean_interval = np.quantile(means, (0.025, 0.975)).tolist()
                abs_interval = np.quantile(absolute, (0.025, 0.975)).tolist()
            readout_summary.append(
                {
                    "diagnostic": task,
                    "region": region,
                    "endpoint": endpoint,
                    "signed_mean": float(signed.mean()),
                    "signed_mean_ci95": mean_interval,
                    "signed_mae": float(errors.mean()),
                    "signed_mae_ci95": abs_interval,
                    "positive_frames": int((signed > 0).sum()),
                    "sign_agreement_frames": int(sum(np.sign(signed) == np.sign(target))),
                }
            )
            readout_rows.extend(
                {
                    "frame": frame,
                    "sample_id": sid,
                    "diagnostic": task,
                    "region": region,
                    "endpoint": endpoint,
                    "signed": signed[index],
                    "reference": target[index],
                    "absolute_error": errors[index],
                }
                for index, (frame, sid) in enumerate(zip(frames, sample_ids, strict=True))
            )
    pd.DataFrame(readout_rows).to_csv(output / "signed_readouts.csv", index=False)
    return readout_summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--epoch", required=True, type=int)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=4, help="maximum CPU scoring processes")
    parser.add_argument(
        "--smoke-frames",
        type=int,
        choices=range(1, 11),
        help="bounded execution check with no intervals",
    )
    args = parser.parse_args()
    if args.threads < 1 or args.epoch < 1:
        parser.error("epoch and threads must be positive")
    checkpoint = args.checkpoint.resolve(strict=True)
    output = args.output_dir.resolve()
    frames = VALIDATION_FRAMES[: args.smoke_frames]
    os.chdir(ROOT)
    torch.set_num_threads(1)
    job_start = monotonic()
    started_at = datetime.now(timezone.utc).isoformat()
    main_cpu_start = process_time()

    global PANEL, SHARED, PREDICTIONS
    with directory_lock(output):
        PANEL = HistoricalPanel()
        config, payload, binding = checkpoint_inputs(checkpoint, args.epoch, PANEL)
        target = output / ("smoke_assessment.json" if args.smoke_frames else "assessment.json")
        if target.is_file():
            completed = load(target)
            require(
                completed["checkpoint"] == binding["checkpoint"]
                and completed["sample_ids"] == list(SAMPLE_IDS[: len(frames)]),
                "completed assessment belongs to a different checkpoint or panel",
            )
            for artifact in completed["artifacts"].values():
                checked(artifact)
            print(f"Reused completed assessment {target}", flush=True)
            return
        _, generation = generate_predictions(output, config, payload, binding, PANEL, frames)
        del payload
        PREDICTIONS = output / "predictions"
        scoring_bindings = {
            "archive": PANEL.artifacts,
            "assessment": ref(Path(__file__)),
            "observers": ref(Path(__file__).with_name("latentfm_increment_assessment_metrics.py")),
            "spectral_code": ref(ROOT / "src/phycoflow_reconstruction/coherence/scale_compute.py"),
            "increment_code": ref(
                ROOT / "src/phycoflow_reconstruction/coherence/increment_scale.py"
            ),
            "frames": list(frames),
        }
        shared_key = hashlib.sha256(
            json.dumps(scoring_bindings, sort_keys=True).encode()
        ).hexdigest()[:16]
        SHARED = output.parent / "matched_baseline_cache" / shared_key
        with ProcessPoolExecutor(
            max_workers=args.threads, mp_context=get_context("fork")
        ) as workers:
            shared_start = monotonic()
            shared_cpu = 0.0
            with directory_lock(SHARED):
                receipt_path = SHARED / "receipt.json"
                reused_reference = receipt_path.is_file()
                if reused_reference:
                    receipt = load(receipt_path)
                    require(
                        receipt["inputs"] == scoring_bindings,
                        "shared reference cache identity differs",
                    )
                    for name, digest in receipt["files_sha256"].items():
                        checked({"path": SHARED / name, "sha256": digest})
                else:
                    results = list(workers.map(build_reference_frame, frames, chunksize=2))
                    shared_cpu = sum(cpu for _, _, cpu in results)
                    write_json(
                        receipt_path,
                        {
                            "inputs": scoring_bindings,
                            "seconds": monotonic() - shared_start,
                            "worker_cpu_seconds": shared_cpu,
                            "files_sha256": {name: digest for name, digest, _ in results},
                        },
                    )
            shared_seconds = monotonic() - shared_start
            score_start = monotonic()
            rows = list(workers.map(evaluate_frame, frames, chunksize=2))
            score_seconds = monotonic() - score_start

        readouts = write_results(output, rows, frames)
        artifacts = {
            name: ref(output / name)
            for name in (
                "prediction_receipt.json",
                "frame_scores.csv",
                "metric_summary.csv",
                "native_member_features.npz",
                "signed_readouts.csv",
            )
        }
        receipt = {
            "status": "smoke" if args.smoke_frames else "completed",
            "scientific_scope": "Previously inspected VALIDATION panel. TEST stayed locked.",
            "checkpoint": binding["checkpoint"],
            "epoch": args.epoch,
            "split": "VALIDATION",
            "sample_ids": list(SAMPLE_IDS[: len(frames)]),
            "frames": len(frames),
            "population": VALIDATION_POPULATION,
            "coverage_fraction": len(frames) / VALIDATION_POPULATION,
            "members": MEMBERS,
            "seeds": SEED_RULE,
            "device": "cpu",
            "test_accessed": False,
            "physical_units": dict(
                zip(MODEL_FIELDS, config["dataset"]["field_units"], strict=True)
            ),
            "geometry": PANEL.observers.supports,
            "signed_readout_definition": (
                "Native area-weighted axial velocity–pressure increment products. At 12%, "
                "left origins have raw x below the midpoint, and right origins include the midpoint. "
                "Weights are normalized within each region."
            ),
            "increment_curve_definition": (
                "Member features retain calibrated signed products per query and lag. "
                "Distance weights are equal over the six lags, and the score gives half "
                "of its mass to each of the self and mutual groups."
            ),
            "interval_definition": (
                "95% paired percentile intervals, 10000 draws of ten contiguous ten-frame blocks; seed 20261210"
                if not args.smoke_frames
                else None
            ),
            "spectral_weighting": {"signed": 1, "rho": 1, "joint": 0.25, "log_power_self": 1},
            "signed_readouts": readouts,
            "shared_baseline": ref(receipt_path),
            "artifacts": artifacts,
            "timing": {
                "started_at_utc": started_at,
                "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                "generation": generation,
                "baseline_cache_hit": reused_reference,
                "baseline_cache_seconds": shared_seconds,
                "baseline_worker_cpu_seconds": shared_cpu,
                "scoring_seconds": score_seconds,
                "scoring_worker_cpu_seconds": sum(row[4] for row in rows),
                "main_process_cpu_seconds": process_time() - main_cpu_start,
                "scoring_workers": args.threads,
                "total_seconds": monotonic() - job_start,
                "gpu_seconds": 0,
            },
        }
        write_json(target, receipt)
        print(f"{target} ({receipt['timing']['total_seconds']:.1f} s)", flush=True)


if __name__ == "__main__":
    main()
