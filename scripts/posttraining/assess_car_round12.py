#!/usr/bin/env python3
"""Round 12 matched SOURCE/child assessment; TRAIN/VALIDATION only.

Prepare binds a run and its own SOURCE to the unchanged FFM-derived observer.
Generate writes real J4 or J1 endpoint banks. Baseline caches SOURCE scores and
compiled reference transforms once; score compares a child against that cache.
No TEST dispatch, synthetic ensemble, model selection or extra inference occurs.
"""

from __future__ import annotations

import argparse
import math
import os
import shutil
import sys
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from scripts.posttraining.assess_car_round7 import checked, digest, load, ref, write

SOURCE_SHA = {
    "ffm": "2d1da713538f6e9613560f3a7eb4a9df2a95d1ad1f56dd11a1a8a4f9ef65050c",
    "senseiver": "d587a1a8d087fa0f45a09e0f6392520ffae8b5b12dacb19f7c2c3d747a3307da",
}
NORMALIZER_SHA = "50c5e65e563fee03f4c15df336e064753981f8555a06e7465a4722553b3746f1"
MEMBERS = {"ffm": 4, "senseiver": 1}


def common_spec(campaign, split):
    if split not in ("train", "validation"):
        raise ValueError("TRAIN/VALIDATION only; TEST is locked")
    folder = (
        "Progressive100_MemberMSE03_BaseShape_Epoch1500_Selected03_Last1000_Through1500_v1_"
        + ("TRAIN800" if split == "train" else "VALIDATION100")
    )
    return campaign.parent / "round_11" / "assessment" / folder / (split + "_spec.json")


def endpoint_law(config):
    observation = config["observation_consistency"]
    if (
        observation.get("mode") != "endpoint_smooth"
        or float(observation.get("strength", -1)) != 1.0
        or float(observation.get("sigma", -1)) != 0.05
        or observation.get("final_clamp") is not True
    ):
        raise ValueError("the inherited endpoint_smooth and final-clamp operator is required")
    return {
        "observation_consistency": observation,
        "rollout": config["rollout"],
        "model": config["model"],
        "weight_view": config.get("source", {}).get("weight_view", "live"),
    }


def validate_training_reference(config, source_sha, normalizer_sha):
    """The FFM observer donor never substitutes for this model's own calibration."""
    declaration = config["optimization"]["multitask"]["fidelity_budget"]["reference_artifact"]
    reference = load(checked(declaration))
    binding = reference["binding"]
    if (
        binding.get("source_checkpoint_sha256") != source_sha
        or binding.get("normalizer_sha256") != normalizer_sha
    ):
        raise ValueError("training calibration SOURCE or normalizer differs from this model")
    if (
        binding.get("observation_consistency") != config["observation_consistency"]
        or binding.get("rollout") != config["rollout"]
    ):
        raise ValueError("training calibration endpoint operator differs")
    return declaration


def prepare(args):
    campaign = args.campaign.resolve(strict=True)
    data_root = Path("/data2/wanglz/PhyCoFlow-MultiFieldReconstruction").resolve(strict=True)
    if not campaign.is_relative_to(data_root) or campaign.name != "round_12":
        raise ValueError("Round 12 campaign must be in DATA2")
    permitted = (2000,)
    if args.model == "senseiver":
        permitted = (100, 500, 1000, 2000) if args.split == "validation" else (500, 1000, 2000)
    prepare_endpoint(
        args,
        assessment_root=campaign / "assessment",
        donor_path=common_spec(campaign, args.split),
        permitted_epochs=permitted,
    )


def prepare_endpoint(args, *, assessment_root, donor_path, permitted_epochs, bind_config=False):
    """Bind a checkpoint to the inherited SOURCE, observer and generation law."""
    import yaml

    from phycoflow_reconstruction.training.run_store import config_digest, load_project_checkpoint
    from phycoflow_reconstruction.training.source import source_checkpoint_path
    from scripts.posttraining.assess_car_round7 import validate_spec

    output = args.output.resolve()
    if assessment_root not in output.parents:
        raise ValueError("output must be within the owning campaign's assessment directory")
    run = args.run.resolve(strict=True)
    config_path = run / "resolved_config.yaml" if run.is_dir() else run
    config = yaml.safe_load(config_path.read_text())
    expected_name = "gl_rbf_cq" if args.model == "ffm" else "senseiver"
    if config["model"]["name"] != expected_name:
        raise ValueError("model family differs from saved run")
    own_source = ref(source_checkpoint_path(config))
    if own_source["sha256"] != SOURCE_SHA[args.model]:
        raise ValueError("unexpected own SOURCE checkpoint")
    law = endpoint_law(config)
    donor = load(donor_path)
    panel, donor_source = validate_spec(donor)
    expected_count = 800 if args.split == "train" else 100
    if (
        len(panel["sample_ids"]) != expected_count
        or panel["normalizer_sha256"] != NORMALIZER_SHA
        or donor_source["normalizer_sha256"] != NORMALIZER_SHA
    ):
        raise ValueError("matched TRAIN800/VALIDATION100 and shared normalizer required")
    calibration = validate_training_reference(config, own_source["sha256"], NORMALIZER_SHA)
    checkpoint = None
    epoch = 0
    if args.checkpoint:
        original_checkpoint = ref(args.checkpoint)
        state = load_project_checkpoint(Path(original_checkpoint["path"]))
        step = state.get("global_step")
        if (
            state.get("source_hashes", {}).get("checkpoint") != own_source["sha256"]
            or not isinstance(step, int)
            or step < 12
            or step % 12
        ):
            raise ValueError("child checkpoint SOURCE or reporting epoch differs")
        if bind_config and state.get("config_sha256") != config_digest(config):
            raise ValueError("child checkpoint does not bind the saved run configuration")
        epoch = step // 12
        if epoch not in permitted_epochs:
            raise ValueError(f"reporting epoch {epoch} is outside the admitted assessment ages")
        del state
    if epoch and not args.source_baseline:
        raise ValueError("child requires its processed own-SOURCE baseline")
    source_baseline = ref(args.source_baseline) if args.source_baseline else None
    if source_baseline:
        base = load(checked(source_baseline))
        if (
            base.get("schema") != "car_round12_source_baseline_v1"
            or base.get("status") != "completed"
            or base.get("model") != args.model
            or base.get("split") != args.split
            or base.get("source_checkpoint") != own_source
            or base.get("panel") != donor["panel"]
            or base.get("endpoint_law") != law
            or base.get("donor_spec") != ref(donor_path)
        ):
            raise ValueError("baseline does not match own SOURCE, panel and endpoint law")
    output.mkdir(parents=True, exist_ok=False)
    if args.checkpoint:
        destination = output / "endpoint_checkpoint.pt"
        shutil.copyfile(original_checkpoint["path"], destination)
        checkpoint = ref(destination)
        if checkpoint["sha256"] != original_checkpoint["sha256"]:
            raise ValueError("checkpoint changed during preservation")
    plan = {
        "schema": "car_round12_assessment_plan_v1",
        "model": args.model,
        "split": args.split,
        "members": MEMBERS[args.model],
        "sample_ids": panel["sample_ids"],
        "panel": donor["panel"],
        "source_checkpoint": own_source,
        "checkpoint": checkpoint,
        "epoch": epoch,
        "saved_config": ref(config_path),
        "training_reference": calibration,
        "normalizer_sha256": NORMALIZER_SHA,
        "endpoint_law": law,
        "donor_spec": ref(donor_path),
        "donor_source_checkpoint": donor["source_checkpoint"],
        "observation_manifest": donor["source_native_receipt"],
        "source_baseline": source_baseline,
        "test_locked": True,
        "selection_use": "development" if args.split == "validation" else "terminal diagnostic",
    }
    write(output / "plan.json", plan)
    print(output / "plan.json", flush=True)
    return plan


def context(attempt):
    from scripts.posttraining.assess_car_round7 import validate_spec

    attempt = Path(attempt).resolve(strict=True)
    plan = load(attempt / "plan.json")
    if (
        plan.get("schema") != "car_round12_assessment_plan_v1"
        or not plan.get("test_locked")
        or plan.get("model") not in MEMBERS
        or plan.get("split") not in ("train", "validation")
        or plan.get("members") != MEMBERS[plan["model"]]
    ):
        raise ValueError("invalid R12 plan; TEST is locked")
    for key in (
        "panel",
        "source_checkpoint",
        "saved_config",
        "training_reference",
        "donor_spec",
        "donor_source_checkpoint",
        "observation_manifest",
    ):
        checked(plan[key])
    if plan["checkpoint"]:
        checked(plan["checkpoint"])
    donor = load(checked(plan["donor_spec"]))
    panel, donor_source = validate_spec(donor)
    if (
        plan["panel"] != donor["panel"]
        or plan["sample_ids"] != panel["sample_ids"]
        or plan["donor_source_checkpoint"] != donor["source_checkpoint"]
        or plan["observation_manifest"] != donor["source_native_receipt"]
    ):
        raise ValueError("common donor or matched panel changed")
    return plan, donor, panel, donor_source


def read_row(path, receipt, ordinal):
    import torch

    rowpath = Path(path).parent / f"{ordinal:04d}.pt"
    if digest(rowpath) != receipt["files_sha256"][ordinal]:
        raise ValueError(f"prediction row changed: {rowpath}")
    row = torch.load(rowpath, map_location="cpu", weights_only=True)
    if (
        row["sample_id"] != receipt["sample_ids"][ordinal]
        or len(row["member_seeds"]) != receipt["members"]
    ):
        raise ValueError("row sample/member identity differs")
    return row


def verify_bank(path, plan, support):
    bank = load(path)
    if (
        bank.get("schema") != "car_round12_prediction_bank_v1"
        or bank.get("status") != "completed"
        or bank.get("model") != plan["model"]
        or bank.get("split") != plan["split"]
        or bank.get("members") != plan["members"]
        or bank.get("support") != support
        or bank.get("sample_ids") != plan["sample_ids"]
        or bank.get("panel") != plan["panel"]
        or bank.get("source_checkpoint") != plan["source_checkpoint"]
        or bank.get("endpoint_law") != plan["endpoint_law"]
        or bank.get("normalizer_sha256") != plan["normalizer_sha256"]
        or len(bank.get("files_sha256", [])) != len(plan["sample_ids"])
    ):
        raise ValueError(f"incompatible {support} prediction bank")
    return bank


def compare_observations(reference, row, *, selected_indices=None):
    import torch

    for key in (
        "sample_id",
        "sample_index",
        "obs_indices",
        "obs_values",
        "obs_fields",
        "normalizer_offset",
        "normalizer_scale",
    ):
        left, right = reference[key], row[key]
        if not (torch.equal(left, right) if torch.is_tensor(left) else left == right):
            raise ValueError(f"matched observation or normalization differs: {key}")
    indices = selected_indices
    for key in ("truth_model", "coordinates_model"):
        expected = reference[key] if indices is None else reference[key][:, indices]
        if not torch.equal(expected, row[key]):
            raise ValueError(f"matched physical reference differs: {key}")
    for key in ("coordinates_raw", "native_masses"):
        expected = reference[key] if indices is None else reference[key][indices]
        if not torch.equal(expected, row[key]):
            raise ValueError(f"matched geometry differs: {key}")


def initialize_generation_runtime(config):
    """Apply the saved numerical mode before any CUDA initialization."""
    import torch

    from phycoflow_reconstruction.training.post_training import prepare_post_training_cuda_workspace
    from phycoflow_reconstruction.utils.reproducibility import seed_everything

    strict = prepare_post_training_cuda_workspace(config)
    if strict and torch.cuda.is_initialized():
        raise ValueError("strict prediction generation requires a fresh CUDA process")
    runtime = config.get("runtime", {})
    seed_everything(
        int(runtime.get("seed", 42)),
        bool(runtime.get("deterministic", True)),
        strict_algorithms=strict,
    )
    return {
        "strict_algorithms": strict,
        "cublas_workspace": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "torch_version": str(torch.__version__),
        "cuda_runtime": torch.version.cuda,
    }


def generate(args, *, lease_token_env="CAR_ROUND12_LEASE_TOKEN"):
    # CUDA reads this during initialization, including from imported backends.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    import yaml

    from phycoflow_reconstruction.data.factory import open_field_dataset
    from phycoflow_reconstruction.data.sensor_protocols import (
        SensorProtocol,
        build_observation_batch,
    )
    from phycoflow_reconstruction.training.model_lifecycle import load_training_aux_state
    from phycoflow_reconstruction.training.rollout import differentiable_reconstruction
    from phycoflow_reconstruction.training.run_store import (
        load_model_state_strict,
        load_project_checkpoint,
    )
    from phycoflow_reconstruction.training.source import load_source_model
    from scripts.posttraining.assess_car_round7 import read_row as read_donor

    attempt = args.attempt.resolve(strict=True)
    plan, _donor, panel, donor_source = context(attempt)
    token = os.environ.get(lease_token_env)
    if not token:
        raise ValueError(f"generation requires an enclosing GPU lease ({lease_token_env})")
    device = torch.device(args.device)
    if device.type != "cuda":
        raise ValueError("generation requires an explicitly selected CUDA device")
    result_path = attempt / "generation_result.json"
    if result_path.exists():
        raise FileExistsError(result_path)
    cfg = yaml.safe_load(checked(plan["saved_config"]).read_text())
    validate_training_reference(cfg, plan["source_checkpoint"]["sha256"], plan["normalizer_sha256"])
    if endpoint_law(cfg) != plan["endpoint_law"]:
        raise ValueError("endpoint law changed")
    reproducibility = initialize_generation_runtime(cfg)
    start, cpu = time.time(), time.process_time()
    result = {
        "schema": "car_round12_generation_v1",
        "status": "failed",
        "plan": ref(attempt / "plan.json"),
        "banks": {},
        "lease_token": token,
        "device": str(device),
        "reproducibility": reproducibility,
        "test_locked": True,
        "start_unix": start,
    }
    train = dataset = None
    try:
        model, train, _ = load_source_model(cfg, device)
        if (
            train.normalizer.digest() != plan["normalizer_sha256"]
            or list(train.field_names) != panel["field_order"]
        ):
            raise ValueError(
                "model dataset normalization or field order differs from common observer"
            )
        dataset = (
            train
            if plan["split"] == "train"
            else open_field_dataset(cfg["dataset"], split="validation", normalizer=train.normalizer)
        )
        if plan["checkpoint"]:
            state = load_project_checkpoint(checked(plan["checkpoint"]))
            if (
                state.get("source_hashes", {}).get("checkpoint")
                != plan["source_checkpoint"]["sha256"]
            ):
                raise ValueError("child checkpoint SOURCE changed")
            load_model_state_strict(model, state["model"])
            load_training_aux_state(model, state)
        model.eval()
        result["device_name"] = torch.cuda.get_device_name(device)
        manifest = checked(plan["observation_manifest"])
        protocol = SensorProtocol(field_counts={"T": 256}, seed=2047)
        with torch.no_grad():
            for support in ("native", "selected"):
                bank_dir = attempt / (support + "_bank")
                bank_dir.mkdir(exist_ok=False)
                files = []
                for ordinal, sid in enumerate(panel["sample_ids"]):
                    base = read_donor(manifest, donor_source, ordinal)
                    index = int(base["sample_index"])
                    sample = dataset[index]
                    actual = f"{dataset.trajectory_ids[dataset._items[index][0]]}:{dataset._items[index][1]}"
                    if sid != actual or len(base["obs_indices"][0]) != 256:
                        raise ValueError("dataset or observation identity mismatch")
                    obs = {
                        sid: list(
                            zip(
                                base["obs_indices"][0].tolist(),
                                base["obs_fields"][0].tolist(),
                                strict=True,
                            )
                        )
                    }
                    query = panel["query_indices"] if support == "selected" else None
                    batch = build_observation_batch(
                        [sample], protocol, query_indices=query, manifest_indices=obs
                    ).to(device)
                    seeds = base["member_seeds"][: plan["members"]]
                    predictions = [
                        differentiable_reconstruction(
                            model,
                            replace(batch, target_fields=None),
                            steps=int(cfg["rollout"]["steps"]),
                            solver=cfg["rollout"]["solver"],
                            generator=torch.Generator(device=device).manual_seed(seed),
                            observation_config=cfg["observation_consistency"],
                        )
                        .detach()
                        .cpu()
                        for seed in seeds
                    ]
                    indices = torch.as_tensor(
                        query if query is not None else list(range(len(sample.values))),
                        dtype=torch.long,
                    )
                    row = {
                        "sample_id": sid,
                        "sample_index": index,
                        "members_model": torch.stack(predictions),
                        "truth_model": batch.target_fields.detach().cpu(),
                        "coordinates_model": batch.query_coords.detach().cpu(),
                        "coordinates_raw": sample.coordinates_raw[indices].cpu(),
                        "native_masses": dataset.physical_weights[indices].cpu(),
                        "obs_indices": batch.obs_indices.detach().cpu(),
                        "obs_values": batch.obs_values.detach().cpu(),
                        "obs_fields": batch.obs_field_ids.detach().cpu(),
                        "member_seeds": seeds,
                        "normalizer_offset": dataset.normalizer.offset.cpu(),
                        "normalizer_scale": dataset.normalizer.scale.cpu(),
                    }
                    compare_observations(
                        base, row, selected_indices=indices if query is not None else None
                    )
                    path = bank_dir / f"{ordinal:04d}.pt"
                    torch.save(row, path)
                    files.append(digest(path))
                receipt = {
                    "schema": "car_round12_prediction_bank_v1",
                    "status": "completed",
                    "model": plan["model"],
                    "split": plan["split"],
                    "members": plan["members"],
                    "support": support,
                    "sample_ids": plan["sample_ids"],
                    "panel": plan["panel"],
                    "source_checkpoint": plan["source_checkpoint"],
                    "checkpoint": plan["checkpoint"] or plan["source_checkpoint"],
                    "endpoint_law": plan["endpoint_law"],
                    "normalizer_sha256": plan["normalizer_sha256"],
                    "files_sha256": files,
                    "test_locked": True,
                }
                write(bank_dir / "receipt.json", receipt)
                result["banks"][support] = ref(bank_dir / "receipt.json")
        result["status"] = "completed"
    except BaseException as error:
        result.update(error_type=type(error).__name__, error=str(error))
        raise
    finally:
        if dataset is not None and dataset is not train:
            dataset.close()
        if train is not None:
            train.close()
        result.update(
            end_unix=time.time(),
            wall_seconds=time.time() - start,
            cpu_seconds=time.process_time() - cpu,
        )
        write(result_path, result)


def physical_fields(row, family):
    from phycoflow_reconstruction.evaluation.round2_assessment import native_risks
    from scripts.posttraining.assess_car_round2_checkpoints import sensor_mse

    scale, offset = row["normalizer_scale"], row["normalizer_offset"]
    risks = native_risks(
        row["members_model"] * scale + offset,
        row["truth_model"] * scale + offset,
        row["native_masses"].double(),
        model_family=family,
    )
    sensor, counts = sensor_mse(row["members_model"], row, len(scale))
    return {
        **{
            k: (risks[k].tolist() if risks[k] is not None else None)
            for k in (
                "member_mse",
                "ensemble_mean_mse",
                "signed_mean_risk",
                "unbiased_member_variance",
            )
        },
        "sensor_mse": (sensor * scale.double().square()).tolist(),
        "sensor_counts": counts.tolist(),
    }


def pack_scale_leaves(raw, fields, rho_weight, prefit):
    """Attach exact complete-query weights to the scorer's unary/pair leaves."""
    from phycoflow_reconstruction.coherence.query_sampling import index_pair, pair_count

    n = len(fields)
    pairs = pair_count(n)
    result = {}
    for group in ("self", "pair_signed", "pair_rho"):
        entries = []
        for index in sorted(raw[group]):
            ids = (index,) if group == "self" else index_pair(n, index)
            weight = 1.0 / n**2 if group == "self" else (1.0 - 1.0 / n) / pairs
            if group == "pair_rho":
                weight = rho_weight / pairs
            score = float(raw[group][index])
            prefit_key = "scale.rho" if group == "pair_rho" else "scale.signed"
            entries.append(
                {
                    "fields": [fields[i] for i in ids],
                    "score": score,
                    "core_contribution": weight * score,
                    "expanded_contribution": weight * score * prefit[prefit_key],
                }
            )
        result[group] = entries
    return result


def legacy_scale_leaves(decomposition, family, fields, prefit):
    """Recover leaf scores from already-saved R7 SOURCE band localization."""
    import torch

    localization = decomposition["localization"]
    bw = family._band_weights(family.compute_dtype, torch.device("cpu")).double()
    raw = {}
    for group, key in (
        ("self", "signed_self_band_field"),
        ("pair_signed", "signed_pair_band"),
        ("pair_rho", "rho_pair_band"),
    ):
        values = torch.as_tensor(localization[key]["score"], dtype=torch.double)
        scores = values.mean(0) if group == "pair_rho" else (values * bw[:, None]).sum(0)
        raw[group] = {i: float(v) for i, v in enumerate(scores)}
    return pack_scale_leaves(raw, fields, family.relation_extension["rho_weight"], prefit)


def components(observer, members, bank, prefit, filtered):
    """Common observer's complete State/Scale/PH with paired/fair components."""
    import torch

    from phycoflow_reconstruction.coherence.adaptive_fitting import spectral_filter
    from phycoflow_reconstruction.coherence.query_runtime import _scale_statistics
    from phycoflow_reconstruction.coherence.query_sampling import full_target_query_batch
    from phycoflow_reconstruction.coherence.scale_compute import sampled_scale, third_order_scores
    from phycoflow_reconstruction.coherence.state_compute import score_family
    from scripts.posttraining.assess_car_round7 import score_selected

    with torch.no_grad():
        scores, _ = score_selected(observer, members, observer.receipt["sample_ids"][0], "endpoint")
        family = observer.families["global_distribution"]
        converted = torch.stack(
            [family._in_declared_units(x, observer.reference)[0] for x in members]
        )
        target = family._in_declared_units(members[0], observer.reference)[1]
        left, right = family._endpoint_measures(
            members[0], observer.reference, observer.context, required=True
        )
        state, _ = score_family(
            converted,
            target,
            left,
            right,
            observer.artifacts["state_bank"],
            channel_weights=family.components_by_key["self_marginal_w2"].channel_weights,
            marginal_weight=family.component_weights["self_marginal_w2"],
            mixed_weight=family.component_weights.get("cross_joint_topk_swd", 0.0),
            marginal_coefficient=observer.coefficients["state.marginal"],
            mixed_coefficient=observer.coefficients["state.mixed"],
            mode="paired" if len(members) == 1 else "conditional",
            compiled_reference=observer.state_reference,
            capture_score_components=True,
        )
        state_part = {
            k: float(v) for k, v in state.diagnostics["score_breakdown"]["state.total"].items()
        }
        if not math.isclose(state_part["score"], scores["state"], rel_tol=1e-6, abs_tol=1e-8):
            raise ValueError("State components differ from common observer")
        family = observer.families["multiscale_spectrum"]
        ds = [_scale_statistics(family, x) for x in members]
        coef, means, desc = (torch.stack([x[i] for x in ds]) for i in range(3))
        tc, tm, td = observer.scale_reference
        pw = family.piece_measures.sum(dim=1).to(coef)
        scale = sampled_scale(
            coef,
            tc,
            full_target_query_batch(coef.shape[-1]),
            filters=family.filters,
            scales=family.band_scale,
            mass=family.mass,
            power_floor=family.power_floor,
            band_weights=family._band_weights(family.compute_dtype, coef.device),
            self_descriptors=desc,
            target_self_descriptor=td,
            mean_kwargs={
                "draw_piece_means": means,
                "target_piece_means": tm,
                "piece_weights": pw,
                "mean_scales": family.piece_mean_scale,
                "mean_weight": family.settings.mean_weight,
            },
            mode="paired" if len(members) == 1 else "conditional",
            capture_score_components=True,
        )
        pieces = {
            k: {term: float(v.mean()) for term, v in vals.items()}
            for k, vals in scale["score_breakdown"].items()
        }
        leaves = pack_scale_leaves(
            {
                group: {i: float(v.mean()) for i, v in values.items()}
                for group, values in scale["leaves"].items()
            },
            observer.fields,
            family.relation_extension["rho_weight"],
            prefit,
        )
        if not math.isclose(
            sum(v["core_contribution"] for group in ("self", "pair_signed") for v in leaves[group]),
            pieces["signed"]["score"],
            rel_tol=1e-7,
            abs_tol=1e-9,
        ):
            raise ValueError("signed Scale leaves do not reconstruct their block")
        if not math.isclose(
            sum(v["core_contribution"] for v in leaves["pair_rho"]),
            family.relation_extension["rho_weight"] * pieces["rho"]["score"],
            rel_tol=1e-7,
            abs_tol=1e-9,
        ):
            raise ValueError("rho Scale leaves do not reconstruct their weighted block")
        _, third = third_order_scores(
            spectral_filter(family, members),
            filtered,
            bank["triples"],
            bank["region_masses"],
            bank["triple_scales"],
            capture_score_components=True,
        )
        weights = torch.as_tensor(
            bank["target_weights"]["scale.third_order"], dtype=third["score"].dtype
        )
        pieces["third_order"] = {k: float((v * weights).sum(-1).mean()) for k, v in third.items()}
        core_weights = {
            "signed": 1.0,
            "joint": family.settings.joint_energy_score_weight,
            "log_power_self": family.relation_extension["self_weight"],
            "rho": family.relation_extension["rho_weight"],
        }
        core = sum(core_weights[k] * pieces[k]["score"] for k in core_weights)
        if not math.isclose(core, scores["scale"], rel_tol=1e-5, abs_tol=1e-7):
            raise ValueError("complete Scale blocks do not reconstruct common observer")
        expanded_weights = {**core_weights, "third_order": 1.0}
        expanded = {
            term: sum(
                expanded_weights[k] * prefit["scale." + k] * pieces[k][term]
                for k in expanded_weights
            )
            for term in ("attraction", "separation", "score")
        }
        return scores, state_part, pieces, expanded, leaves


def reuse_ffm_source(args):
    """Bind previously saved FFM SOURCE banks and reference transforms without inference."""
    from scripts.posttraining.assess_car_round7 import verify_bank

    attempt = args.attempt.resolve(strict=True)
    plan, donor, panel, source = context(attempt)
    if plan["model"] != "ffm" or plan["checkpoint"] is not None:
        raise ValueError("legacy SOURCE reuse applies only to the original FFM SOURCE")
    old_baseline = (
        Path(donor["campaign_root"]).parent
        / "round_7"
        / "assessment"
        / (
            "SOURCE_Baseline_TRAIN800_v1"
            if plan["split"] == "train"
            else "SOURCE_Baseline_VALIDATION100_v1"
        )
        / "baseline.json"
    )
    baseline = load(old_baseline)
    if (
        baseline.get("status") != "completed"
        or baseline["sample_ids"] != plan["sample_ids"]
        or baseline["source_native"] != donor["source_native_receipt"]
    ):
        raise ValueError("legacy FFM SOURCE cache differs from matched panel")
    verify_bank(checked(baseline["source_selected"]), donor, panel, source, "selected")
    write(
        attempt / "generation_result.json",
        {
            "schema": "car_round12_generation_v1",
            "status": "completed",
            "plan": ref(attempt / "plan.json"),
            "banks": {"native": baseline["source_native"], "selected": baseline["source_selected"]},
            "legacy_ffm_source": True,
            "legacy_baseline": ref(old_baseline),
            "additional_inference": False,
            "test_locked": True,
        },
    )


def access_banks(attempt, plan, donor, panel, donor_source):
    from scripts.posttraining.assess_car_round7 import verify_bank as verify_old_bank

    result = load(Path(attempt) / "generation_result.json")
    if result.get("status") != "completed" or result.get("plan") != ref(
        Path(attempt) / "plan.json"
    ):
        raise ValueError("completed prediction banks required")
    paths = {k: checked(result["banks"][k]) for k in ("native", "selected")}
    if result.get("legacy_ffm_source"):
        if plan["model"] != "ffm" or plan["checkpoint"] is not None:
            raise ValueError("legacy SOURCE reuse is confined to original FFM")
        receipts = {
            "native": donor_source,
            "selected": verify_old_bank(paths["selected"], donor, panel, donor_source, "selected")[
                1
            ],
        }
    else:
        receipts = {k: verify_bank(p, plan, k) for k, p in paths.items()}
        if any(
            r["checkpoint"] != (plan["checkpoint"] or plan["source_checkpoint"])
            for r in receipts.values()
        ):
            raise ValueError("prediction checkpoint differs")
    return paths, receipts, result


def evaluate_tasks(row, event, regional, field_order, model):
    import torch

    from phycoflow_reconstruction.evaluation.round2_assessment import scalar_task_score
    from phycoflow_reconstruction.evaluation.round2_task import regional_covariance
    from scripts.posttraining.assess_car_round2_checkpoints import score_event

    scale, offset = row["normalizer_scale"], row["normalizer_offset"]
    physical = row["members_model"] * scale + offset
    truth = row["truth_model"] * scale + offset
    mass = row["native_masses"].double()
    event_value, area, target = score_event(event, physical, truth, mass)
    regional_members = torch.stack(
        [regional_covariance(member, mass, regional, tuple(field_order)) for member in physical]
    )
    regional_truth = regional_covariance(truth, mass, regional, tuple(field_order))
    return {
        "event_score": float(event_value.mean()),
        "event_member_area": area.reshape(-1).tolist(),
        "event_target_area": float(target.mean()),
        "regional_score": float(
            scalar_task_score(regional_members, regional_truth, model_family=model).mean()
        ),
        "regional_members": regional_members.reshape(-1).tolist(),
        "regional_truth": float(regional_truth.mean()),
    }


def _observer(core, families, contract, row, sid, model, compiled_target=None):
    from phycoflow_reconstruction.evaluation.frozen_coherence import FrozenCoherenceObserver

    return FrozenCoherenceObserver(
        core,
        families,
        expected_provenance=core["provenance"],
        reference=row["truth_model"],
        coordinates=row["coordinates_model"],
        sample_ids=[sid],
        member_weights=row["native_masses"].unsqueeze(0),
        reference_weights=row["native_masses"].unsqueeze(0),
        mode="deterministic" if model == "senseiver" else "conditional",
        query_seed=int(contract["shape_query_seed"]),
        complete_scale=True,
        compiled_target=compiled_target,
    )


def _source_figure_ids(ids, fields):
    """Predeclare representative IDs using only this SOURCE's native field errors."""
    import numpy as np

    risks = np.asarray([x["member_mse"] for x in fields], dtype=float)
    means = risks.mean(axis=0)
    if not np.isfinite(risks).all() or (means <= 0).any():
        raise ValueError("positive finite source field risk required for figure selection")
    composite = (risks / means).mean(axis=1)
    median = float(np.median(composite))
    typical = int(np.argmin(np.abs(composite - median)))
    hard = int(np.argmax(composite))
    return {
        "method": "SOURCE-only mean of fieldwise risk divided by SOURCE panel means; closest to median and maximum, ties in panel order",
        "typical": {
            "sample_id": ids[typical],
            "ordinal": typical,
            "value": float(composite[typical]),
        },
        "hard": {"sample_id": ids[hard], "ordinal": hard, "value": float(composite[hard])},
    }


def freeze_figure_selection(attempt, plan, banks, fields):
    campaign = next(p for p in attempt.parents if p.name == "round_12")
    selection_dir = campaign / "assessment" / "source_only_figure_selection"
    selection_dir.mkdir(parents=True, exist_ok=True)
    selection_path = selection_dir / f"{plan['model']}_{plan['split']}.json"
    selection = {
        "schema": "car_round12_source_figure_selection_v1",
        "model": plan["model"],
        "split": plan["split"],
        "panel": plan["panel"],
        "source_checkpoint": plan["source_checkpoint"],
        "source_banks": banks,
        "selection": _source_figure_ids(plan["sample_ids"], fields),
        "test_locked": True,
    }
    if selection_path.exists():
        if load(selection_path) != selection:
            raise ValueError("SOURCE-only figure selection was already frozen differently")
    else:
        write(selection_path, selection)
    return selection_path


def select_cached_ffm_figures(args):
    """Predeclare FFM figures from existing SOURCE metrics without inference."""
    import torch

    attempt = args.attempt.resolve(strict=True)
    plan, donor, panel, source = context(attempt)
    _, _, generation = access_banks(attempt, plan, donor, panel, source)
    if plan["model"] != "ffm" or not generation.get("legacy_baseline"):
        raise ValueError("existing matched FFM SOURCE cache required")
    baseline_path = checked(generation["legacy_baseline"])
    old = load(baseline_path)
    fields = []
    for i, sid in enumerate(panel["sample_ids"]):
        path = baseline_path.parent / f"{i:04d}.pt"
        if digest(path) != old["files_sha256"][i]:
            raise ValueError("legacy SOURCE cache row changed")
        row = torch.load(path, map_location="cpu", weights_only=True)
        if row["sample_id"] != sid:
            raise ValueError("legacy SOURCE condition differs")
        fields.append(row["native_fields"])
    print(freeze_figure_selection(attempt, plan, generation["banks"], fields), flush=True)


def baseline(args):
    import torch

    from scripts.posttraining.assess_car_round7 import build_observer, verify_selected_reference
    from scripts.posttraining.assess_car_round7 import verify_bank as verify_old_bank
    from scripts.posttraining.freeze_car_event import FrozenRedesignedEvent

    attempt = args.attempt.resolve(strict=True)
    plan, donor, panel, donor_source = context(attempt)
    if plan["checkpoint"] is not None:
        raise ValueError("SOURCE cache requires a SOURCE plan")
    paths, receipts, generation = access_banks(attempt, plan, donor, panel, donor_source)
    output = attempt / "baseline"
    output.mkdir(exist_ok=False)
    started, cpu = time.time(), time.process_time()
    status = {"schema": "car_round12_baseline_job_v1", "status": "failed", "test_locked": True}
    dataset = None
    try:
        torch.set_num_threads(args.threads)
        dataset, families, core, bank, prefit = build_observer(donor, donor_source)
        contract = load(checked(donor["assessment_contract"]))
        event = FrozenRedesignedEvent(load(checked(donor["event"])))
        regional = load(checked(donor["regional_task"]))
        query = torch.as_tensor(panel["query_indices"], dtype=torch.long)
        old_path = (
            checked(generation["legacy_baseline"])
            if generation.get("legacy_baseline")
            else Path(donor["campaign_root"]).parent
            / "round_7"
            / "assessment"
            / (
                "SOURCE_Baseline_TRAIN800_v1"
                if plan["split"] == "train"
                else "SOURCE_Baseline_VALIDATION100_v1"
            )
            / "baseline.json"
        )
        old_cache = load(old_path)
        if (
            old_cache.get("status") != "completed"
            or old_cache.get("sample_ids") != panel["sample_ids"]
            or old_cache.get("source_native") != donor["source_native_receipt"]
        ):
            raise ValueError("common frozen SOURCE reference cache differs")
        old_selected_path = checked(old_cache["source_selected"])
        _, old_selected_receipt = verify_old_bank(
            old_selected_path, donor, panel, donor_source, "selected"
        )
        fields, files = [], []
        for i, sid in enumerate(panel["sample_ids"]):
            native = read_row(paths["native"], receipts["native"], i)
            selected = read_row(paths["selected"], receipts["selected"], i)
            verify_selected_reference(native, selected, query)
            cache_path = old_path.parent / f"{i:04d}.pt"
            if digest(cache_path) != old_cache["files_sha256"][i]:
                raise ValueError("common reference cache changed")
            old = torch.load(cache_path, map_location="cpu", weights_only=True)
            if old["sample_id"] != sid:
                raise ValueError("common reference condition differs")
            old_selected = read_row(old_selected_path, old_selected_receipt, i)
            compare_observations(old_selected, selected)
            # The target filter depends only on the common reference and frozen
            # family. Compiled observer targets also bind mode/member policy, so
            # J1 must compile its own deterministic target once.
            compiled = old["compiled_target"] if plan["model"] == "ffm" else None
            filtered = old["target_filtered"]
            observer = _observer(core, families, contract, selected, sid, plan["model"], compiled)
            score, state, scale, expanded, leaves = components(
                observer, selected["members_model"], bank, prefit, filtered
            )
            if plan["model"] == "ffm":
                historic = legacy_scale_leaves(
                    old["decomposition"],
                    families["multiscale_spectrum"],
                    panel["field_order"],
                    prefit,
                )
                for group in leaves:
                    for actual, expected in zip(leaves[group], historic[group], strict=True):
                        if actual["fields"] != expected["fields"] or not math.isclose(
                            actual["score"], expected["score"], rel_tol=1e-6, abs_tol=1e-8
                        ):
                            raise ValueError(
                                "saved SOURCE Scale leaves differ from historical localization"
                            )
            field = physical_fields(native, plan["model"])
            fields.append(field)
            task = evaluate_tasks(native, event, regional, panel["field_order"], plan["model"])
            row = {
                "sample_id": sid,
                "fields": field,
                "scores": score,
                "state_components": state,
                "scale_blocks": scale,
                "scale_leaves": leaves,
                "expanded_scale": expanded,
                "tasks": task,
                "compiled_target": observer.export_compiled_target(),
                "target_filtered": filtered,
            }
            path = output / f"{i:04d}.pt"
            torch.save(row, path)
            files.append(digest(path))
        doc = {
            "schema": "car_round12_source_baseline_v1",
            "status": "completed",
            "model": plan["model"],
            "members": plan["members"],
            "split": plan["split"],
            "source_checkpoint": plan["source_checkpoint"],
            "normalizer_sha256": plan["normalizer_sha256"],
            "endpoint_law": plan["endpoint_law"],
            "donor_spec": plan["donor_spec"],
            "donor_source_checkpoint": plan["donor_source_checkpoint"],
            "panel": plan["panel"],
            "sample_ids": plan["sample_ids"],
            "banks": generation["banks"],
            "generation": ref(attempt / "generation_result.json"),
            "plan": ref(attempt / "plan.json"),
            "files_sha256": files,
            "figure_selection": _source_figure_ids(plan["sample_ids"], fields),
            "observer_provenance": "FFM SOURCE-conditioned frozen TRAIN observer, shared across architectures",
            "reference_cache": ref(old_path),
            "reference_filter_reused": True,
            "compiled_target_reuse": (
                "FFM conditional cache reused"
                if plan["model"] == "ffm"
                else "J1 compiled once: observer cache SHA binds deterministic versus conditional mode"
            ),
            "test_locked": True,
        }
        write(output / "baseline.json", doc)
        freeze_figure_selection(attempt, plan, generation["banks"], fields)
        status.update(status="completed", conditions=len(files), threads=args.threads)
    except BaseException as error:
        status.update(error_type=type(error).__name__, error=str(error))
        raise
    finally:
        if dataset is not None:
            dataset.close()
        status.update(wall_seconds=time.time() - started, cpu_seconds=time.process_time() - cpu)
        write(output / "receipt.json", status)
    print(output / "baseline.json", flush=True)


def aggregate(source, child, panel, model, normalizers):
    import numpy as np

    from scripts.analysis.car_round7_paired_summary import paired_summary

    n = len(source)
    if n != len(child) or n != len(panel["sample_ids"]) or not n:
        raise ValueError("matched nonempty condition records required")
    temporal = panel["sample_ids"] == [f"trajectory_000000:{i}" for i in range(8000, 8100)]
    if temporal:
        from phycoflow_reconstruction.evaluation.temporal_resampling import (
            validation100_bootstrap_indices,
        )

        indices, block_indices = validation100_bootstrap_indices()
    else:
        indices = np.random.default_rng(6042026).integers(0, n, size=(2000, n))
        block_indices = None

    def intervals(a, b, unit=1.0):
        result = paired_summary(a, b, indices, unit)
        result["ten_block_interval_95"] = (
            paired_summary(a, b, block_indices, unit)["interval_95"]
            if block_indices is not None
            else None
        )
        return result

    def rows(section, key):
        return [x[section][key] for x in source], [x[section][key] for x in child]

    fs, fc = rows("fields", "member_mse")
    fs = np.asarray(fs)
    fc = np.asarray(fc)
    if (fs.mean(0) <= 0).any():
        raise ValueError("positive own SOURCE pooled member risks required")
    mse_ratio = fc.mean(0) / fs.mean(0)
    bootstrap_ratio = fc[indices].mean(1) / fs[indices].mean(1)
    fields = {}
    for key in ("member_mse", "ensemble_mean_mse", "sensor_mse"):
        a, b = rows("fields", key)
        fields[key] = {
            "source": np.asarray(a).mean(0).tolist(),
            "child": np.asarray(b).mean(0).tolist(),
            "paired_delta": intervals(a, b),
        }
    source_counts = np.asarray([row["fields"]["sensor_counts"] for row in source])
    child_counts = np.asarray([row["fields"]["sensor_counts"] for row in child])
    if not np.array_equal(source_counts, child_counts):
        raise ValueError("matched SOURCE and child sensor counts differ")
    sensor = fields["sensor_mse"]
    sensor["sensor_counts_per_condition"] = source_counts.tolist()
    sensor["availability"] = [
        "measured" if present else "unavailable" for present in np.all(source_counts > 0, axis=0)
    ]
    for index, present in enumerate(np.all(source_counts > 0, axis=0)):
        if not present:
            sensor["source"][index] = sensor["child"][index] = None
            paired = sensor["paired_delta"]
            paired["mean"][index] = None
            for key in ("interval_95", "ten_block_interval_95"):
                if paired[key] is not None:
                    for bound in paired[key]:
                        bound[index] = None
    for key in ("signed_mean_risk", "unbiased_member_variance"):
        if model == "senseiver":
            fields[key] = None
        else:
            a, b = rows("fields", key)
            fields[key] = {
                "source": np.asarray(a).mean(0).tolist(),
                "child": np.asarray(b).mean(0).tolist(),
                "paired_delta": intervals(a, b),
            }
    fields["member_mse_ratio"] = {
        "point": mse_ratio.tolist(),
        "interval_95": np.quantile(bootstrap_ratio, [0.025, 0.975], axis=0).tolist(),
    }
    fields["pooled_member_rmse"] = {
        "source": np.sqrt(fs.mean(0)).tolist(),
        "child": np.sqrt(fc.mean(0)).tolist(),
    }
    fields["pooled_member_rmse_ratio"] = {
        "point": np.sqrt(mse_ratio).tolist(),
        "interval_95": np.quantile(np.sqrt(bootstrap_ratio), [0.025, 0.975], axis=0).tolist(),
        "ten_block_interval_95": (
            np.quantile(
                np.sqrt(fc[block_indices].mean(1) / fs[block_indices].mean(1)),
                [0.025, 0.975],
                axis=0,
            ).tolist()
            if block_indices is not None
            else None
        ),
        "allowance_ratio": 1.05,
        "field_pass": (np.sqrt(mse_ratio) <= 1.05).tolist(),
        "all_fields_pass": bool(np.all(np.sqrt(mse_ratio) <= 1.05)),
    }
    scores = {}
    for key in ("state", "scale", "shape"):
        a, b = rows("scores", key)
        unit = normalizers[key]
        name = "scale_core_diagnostic" if key == "scale" else key
        scores[name] = {
            "source": float(np.mean(a)),
            "child": float(np.mean(b)),
            "paired_delta_frozen_unit": intervals(a, b, unit),
        }
    a = [x["expanded_scale"]["score"] for x in source]
    b = [x["expanded_scale"]["score"] for x in child]
    scores["scale_complete_expanded"] = {
        "source": float(np.mean(a)),
        "child": float(np.mean(b)),
        "paired_delta_frozen_unit": intervals(a, b, normalizers["scale"]),
    }

    def sections(name, keys, unit):
        return {
            k: {
                term: intervals(
                    [x[name][k][term] for x in source], [x[name][k][term] for x in child], unit
                )
                for term in ("attraction", "separation", "score")
            }
            for k in keys
        }

    state = {
        term: intervals(
            [x["state_components"][term] for x in source],
            [x["state_components"][term] for x in child],
            normalizers["state"],
        )
        for term in ("attraction", "separation", "score")
    }
    scale = sections(
        "scale_blocks",
        ("signed", "joint", "log_power_self", "rho", "third_order"),
        normalizers["scale"],
    )
    leaf_summary = None
    if "scale_leaves" in source[0] and "scale_leaves" in child[0]:
        leaf_summary = {}
        for group in ("self", "pair_signed", "pair_rho"):
            leaf_summary[group] = []
            for index, entry in enumerate(source[0]["scale_leaves"][group]):
                names = entry["fields"]
                if any(
                    row["scale_leaves"][group][index]["fields"] != names
                    for row in (*source, *child)
                ):
                    raise ValueError("Scale leaf field order differs across matched endpoints")
                leaf_summary[group].append(
                    {
                        "fields": names,
                        **{
                            key: intervals(
                                [row["scale_leaves"][group][index][key] for row in source],
                                [row["scale_leaves"][group][index][key] for row in child],
                                normalizers["scale"],
                            )
                            for key in ("score", "core_contribution", "expanded_contribution")
                        },
                    }
                )
    expanded = {
        term: intervals(
            [x["expanded_scale"][term] for x in source],
            [x["expanded_scale"][term] for x in child],
            normalizers["scale"],
        )
        for term in ("attraction", "separation", "score")
    }
    shape = {
        k: intervals(
            [x["scores"][k] for x in source], [x["scores"][k] for x in child], normalizers["shape"]
        )
        for k in source[0]["scores"]
        if k.startswith("shape.")
    }
    tasks = {}
    for key in ("event", "regional"):
        a, b = rows("tasks", key + "_score")
        tasks[key] = {
            "source": float(np.mean(a)),
            "child": float(np.mean(b)),
            "paired_delta_frozen_unit": intervals(a, b, normalizers[key]),
        }
    # Sort by trajectory and frame before splitting; TRAIN panel order is randomized.
    chronological = sorted(
        range(n),
        key=lambda i: (
            panel["sample_ids"][i].rsplit(":", 1)[0],
            int(panel["sample_ids"][i].rsplit(":", 1)[1]),
        ),
    )
    blocks = []
    for ix in np.array_split(np.asarray(chronological), 10):
        blocks.append(
            {
                "sample_ids": [panel["sample_ids"][i] for i in ix],
                "member_mse_ratio": (fc[ix].mean(0) / fs[ix].mean(0)).tolist(),
                "coherence_delta": {
                    **{
                        k: float(
                            np.mean([child[i]["scores"][k] - source[i]["scores"][k] for i in ix])
                        )
                        for k in ("state", "shape")
                    },
                    "scale_complete_expanded": float(
                        np.mean(
                            [
                                child[i]["expanded_scale"]["score"]
                                - source[i]["expanded_scale"]["score"]
                                for i in ix
                            ]
                        )
                    ),
                },
            }
        )
    return {
        "fields": fields,
        "coherence": scores,
        "state_components": state,
        "scale_blocks": scale,
        "scale_leaves": leaf_summary,
        "scale_leaf_interpretation": "Signed and rho complete-query contributions; joint, log-power and third-order blocks retain their own definitions and are not apportioned to these leaves.",
        "complete_expanded_scale": expanded,
        "shape_components": shape,
        "tasks": tasks,
        "ten_blocks": blocks,
        "block_order": "trajectory then numerical frame index",
        "bootstrap": {
            "seed": 6042026,
            "replicates": 2000,
            "unit": "paired condition; descriptive for one trajectory",
            "ten_block": "ten fixed contiguous blocks of ten VALIDATION frames"
            if temporal
            else None,
        },
        "signed_risk_and_unbiased_variance": "unavailable for genuine J1"
        if model == "senseiver"
        else "finite J4 estimates",
        "assessment_allowance": "5% pooled-member RMSE; separate from 3% training member-MSE allowance",
    }


def score(args, *, output=None):
    import torch

    from scripts.posttraining.assess_car_round2_checkpoints import matched_rows
    from scripts.posttraining.assess_car_round7 import build_observer, verify_selected_reference
    from scripts.posttraining.freeze_car_event import FrozenRedesignedEvent

    attempt = args.attempt.resolve(strict=True)
    plan, donor, panel, donor_source = context(attempt)
    if not plan["checkpoint"] or not plan["source_baseline"]:
        raise ValueError("child assessment requires its own SOURCE baseline")
    base_path = checked(plan["source_baseline"])
    base = load(base_path)
    if (
        base.get("status") != "completed"
        or base["model"] != plan["model"]
        or base["panel"] != plan["panel"]
        or base["source_checkpoint"] != plan["source_checkpoint"]
        or base["endpoint_law"] != plan["endpoint_law"]
        or base["donor_spec"] != plan["donor_spec"]
        or base["sample_ids"] != plan["sample_ids"]
    ):
        raise ValueError("own SOURCE baseline contract differs")
    source_attempt = checked(base["plan"]).parent
    campaign = next(p for p in source_attempt.parents if p.name == "round_12")
    selection = load(
        campaign
        / "assessment"
        / "source_only_figure_selection"
        / f"{plan['model']}_{plan['split']}.json"
    )
    if (
        selection.get("source_checkpoint") != plan["source_checkpoint"]
        or selection.get("source_banks") != base["banks"]
        or selection.get("panel") != plan["panel"]
    ):
        raise ValueError("predeclared SOURCE-only figure selection differs")
    source_plan, source_donor, source_panel, source_donor_source = context(source_attempt)
    spaths, sreceipts, _ = access_banks(
        source_attempt, source_plan, source_donor, source_panel, source_donor_source
    )
    cpaths, creceipts, _ = access_banks(attempt, plan, donor, panel, donor_source)
    output = output if output is not None else attempt / "score"
    output.mkdir(exist_ok=False)
    started, cpu = time.time(), time.process_time()
    status = {"schema": "car_round12_score_job_v1", "status": "failed", "test_locked": True}
    dataset = None
    try:
        torch.set_num_threads(args.threads)
        dataset, families, core, bank, prefit = build_observer(donor, donor_source)
        contract = load(checked(donor["assessment_contract"]))
        event = FrozenRedesignedEvent(load(checked(donor["event"])))
        regional = load(checked(donor["regional_task"]))
        query = torch.as_tensor(panel["query_indices"], dtype=torch.long)
        source, child = [], []
        for i, sid in enumerate(panel["sample_ids"]):
            s_native = read_row(spaths["native"], sreceipts["native"], i)
            c_native = read_row(cpaths["native"], creceipts["native"], i)
            s_selected = read_row(spaths["selected"], sreceipts["selected"], i)
            c_selected = read_row(cpaths["selected"], creceipts["selected"], i)
            matched_rows(s_native, c_native)
            matched_rows(s_selected, c_selected)
            verify_selected_reference(s_native, s_selected, query)
            verify_selected_reference(c_native, c_selected, query)
            cache_path = base_path.parent / f"{i:04d}.pt"
            if digest(cache_path) != base["files_sha256"][i]:
                raise ValueError("SOURCE cache row changed")
            cached = torch.load(cache_path, map_location="cpu", weights_only=True)
            if cached["sample_id"] != sid:
                raise ValueError("SOURCE cache condition differs")
            observer = _observer(
                core, families, contract, c_selected, sid, plan["model"], cached["compiled_target"]
            )
            values, state, scale, expanded, leaves = components(
                observer, c_selected["members_model"], bank, prefit, cached["target_filtered"]
            )
            if "scale_leaves" not in cached:
                if plan["model"] != "ffm":
                    raise ValueError("deterministic SOURCE cache lacks Scale leaves")
                old_root = Path(donor["campaign_root"]).parent / "round_7" / "assessment"
                old_baseline = (
                    old_root
                    / (
                        "SOURCE_Baseline_TRAIN800_v1"
                        if plan["split"] == "train"
                        else "SOURCE_Baseline_VALIDATION100_v1"
                    )
                    / "baseline.json"
                )
                old_doc = load(old_baseline)
                old_row = old_baseline.parent / f"{i:04d}.pt"
                if digest(old_row) != old_doc["files_sha256"][i]:
                    raise ValueError("historical SOURCE localization changed")
                old = torch.load(old_row, map_location="cpu", weights_only=True)
                if old["sample_id"] != sid:
                    raise ValueError("historical SOURCE localization condition differs")
                cached["scale_leaves"] = legacy_scale_leaves(
                    old["decomposition"],
                    families["multiscale_spectrum"],
                    panel["field_order"],
                    prefit,
                )
            row = {
                "sample_id": sid,
                "fields": physical_fields(c_native, plan["model"]),
                "scores": values,
                "state_components": state,
                "scale_blocks": scale,
                "scale_leaves": leaves,
                "expanded_scale": expanded,
                "tasks": evaluate_tasks(
                    c_native, event, regional, panel["field_order"], plan["model"]
                ),
            }
            source.append(
                {k: v for k, v in cached.items() if k not in ("compiled_target", "target_filtered")}
            )
            child.append(row)
        normalizers = {**contract["normalizers"], "regional": contract["reserved_task_normalizer"]}
        summary = aggregate(source, child, panel, plan["model"], normalizers)
        doc = {
            "schema": "car_round12_matched_assessment_v1",
            "status": "completed",
            "model": plan["model"],
            "members": plan["members"],
            "split": plan["split"],
            "epoch": plan["epoch"],
            "sample_ids": panel["sample_ids"],
            "field_order": panel["field_order"],
            "field_units": donor["field_units"],
            "physical_mask": donor["physical_mask"],
            "source_checkpoint": plan["source_checkpoint"],
            "child_checkpoint": plan["checkpoint"],
            "donor_source_checkpoint": plan["donor_source_checkpoint"],
            "selection_use": plan["selection_use"],
            "source_baseline": plan["source_baseline"],
            "source_banks": base["banks"],
            "child_banks": load(attempt / "generation_result.json")["banks"],
            "summary": summary,
            "per_condition": {"SOURCE": source, "child": child},
            "interpretation": "Common FFM-derived observer; each child is compared only with its own SOURCE.",
            "additional_inference": False,
            "test_locked": True,
        }
        write(output / "assessment.json", doc)
        status.update(status="completed", conditions=len(source), threads=args.threads)
    except BaseException as error:
        status.update(error_type=type(error).__name__, error=str(error))
        raise
    finally:
        if dataset is not None:
            dataset.close()
        status.update(wall_seconds=time.time() - started, cpu_seconds=time.process_time() - cpu)
        write(output / "receipt.json", status)
    print(output / "assessment.json", flush=True)


def position(args):
    """Score the existing frozen position observer on the same saved banks."""
    import numpy as np
    import torch

    from phycoflow_reconstruction.coherence.families.topology.geometry import (
        build_physical_cell_overlap_map,
        rasterize_fields,
    )
    from phycoflow_reconstruction.coherence.query_sampling import SharedQuerySampler
    from phycoflow_reconstruction.coherence.shape_compute import LazyPooledShape
    from scripts.analysis.car_round7_paired_summary import paired_summary
    from scripts.analysis.car_round8_position_readout import feature_triplet, historical_ph
    from scripts.posttraining.assess_car_round7 import verify_selected_reference

    attempt = args.attempt.resolve(strict=True)
    plan, donor, panel, donor_source = context(attempt)
    source_only = plan["checkpoint"] is None
    assessment_path = attempt / "score" / "assessment.json"
    assessment = None if source_only else load(assessment_path)
    if assessment is not None and (
        assessment.get("status") != "completed"
        or assessment.get("child_checkpoint") != plan["checkpoint"]
        or assessment.get("source_baseline") != plan["source_baseline"]
    ):
        raise ValueError("completed matched assessment required")
    base_path = (
        (attempt / "baseline" / "baseline.json")
        if source_only
        else checked(plan["source_baseline"])
    )
    base = load(base_path)
    base_ref = ref(base_path)
    spath = checked(base["plan"]).parent
    source_plan, source_donor, source_panel, source_donor_source = context(spath)
    spaths, sreceipts, _ = access_banks(
        spath, source_plan, source_donor, source_panel, source_donor_source
    )
    if not source_only:
        cpaths, creceipts, _ = access_banks(attempt, plan, donor, panel, donor_source)
    donor_plan = load(checked(plan["donor_spec"]).parent / "plan.json")
    fit_ref = donor_plan["position_fit"]
    fit = load(checked(fit_ref))
    core = torch.load(checked(fit["artifact"]), map_location="cpu", weights_only=True)
    shape = LazyPooledShape.from_state_dict(core["shape_artifact"])
    if shape.position is None:
        raise ValueError("common TRAIN-fitted location observer required")
    contract = load(checked(donor["assessment_contract"]))
    sampler = SharedQuerySampler(
        panel["field_order"], seed=int(contract["shape_query_seed"]), epsilon=1.0
    )
    batches = []
    for _ in range(8):
        batches.append(sampler.draw())
        sampler.finish()
    queries = shape.compile_queries(tuple(batches))
    topology = torch.load(
        checked(fit["inputs"]["topology_artifact"]), map_location="cpu", weights_only=True
    )
    if (
        topology["units"] != "model_units"
        or float(topology["config"]["filtration"]["smoothing_sigma"]) != 0.0
    ):
        raise ValueError("frozen location raster definition differs")
    raster_state = topology["state_dict"]
    if not torch.allclose(
        raster_state["grid_coordinates"].double(), shape.position.state["coordinates"].double()
    ):
        raise ValueError("frozen location raster coordinates differ")
    weights = {k: float(topology["config"]["components"][k]["weight"]) for k in ("self", "mutual")}
    torch.set_num_threads(args.threads)
    query = torch.as_tensor(panel["query_indices"], dtype=torch.long)
    cache_path = base_path.parent / "position_source.json"
    cached = load(cache_path) if cache_path.exists() else None
    if cached and (
        cached.get("baseline") != base_ref
        or cached.get("fit") != fit_ref
        or cached.get("sample_ids") != panel["sample_ids"]
    ):
        raise ValueError("cached SOURCE position observer differs")
    started, cpu = time.time(), time.process_time()
    source_records = []
    records = []
    native_map = None
    with torch.no_grad():
        for i, sid in enumerate(panel["sample_ids"]):
            sn = read_row(spaths["native"], sreceipts["native"], i)
            ss = read_row(spaths["selected"], sreceipts["selected"], i)
            verify_selected_reference(sn, ss, query)
            if not source_only:
                cn = read_row(cpaths["native"], creceipts["native"], i)
                cs = read_row(cpaths["selected"], creceipts["selected"], i)
                verify_selected_reference(cn, cs, query)
            if native_map is None:
                native_map = build_physical_cell_overlap_map(
                    sn["coordinates_raw"],
                    torch.arange(len(sn["coordinates_raw"])),
                    grid_shape=shape.position.grid_shape,
                )
                if not torch.allclose(
                    native_map.grid_coordinates.double(),
                    shape.position.state["coordinates"].double(),
                ):
                    raise ValueError("native location raster differs")

            def raster(mapping, fields):
                return rasterize_fields(
                    fields,
                    mapping.neighbor_indices,
                    mapping.neighbor_weights.to(fields),
                    mapping.grid_shape,
                )

            def sparse(fields):
                return rasterize_fields(
                    fields,
                    raster_state["neighbor_indices"],
                    raster_state["neighbor_weights"].to(fields),
                    shape.position.grid_shape,
                )

            target_s = sparse(ss["truth_model"])
            target_n = raster(native_map, sn["truth_model"])
            features_s = shape.position.features(shape._filtration_bank(target_s, queries), queries)
            features_n = shape.position.features(shape._filtration_bank(target_n, queries), queries)

            def evaluate(
                native,
                selected,
                ph_score,
                *,
                target_s=target_s,
                target_n=target_n,
                native_map=native_map,
                features_s=features_s,
                features_n=features_n,
            ):
                ph = historical_ph(ph_score)
                sval = feature_triplet(
                    shape,
                    [sparse(x) for x in selected["members_model"]],
                    target_s,
                    queries,
                    weights,
                    target_features=features_s,
                )
                nval = feature_triplet(
                    shape,
                    [raster(native_map, x) for x in native["members_model"]],
                    target_n,
                    queries,
                    weights,
                    target_features=features_n,
                )
                return {
                    kind: {
                        "ph_ARS": ph[kind].tolist(),
                        "location_ARS": sval[kind].tolist(),
                        "location_unit_matched_ARS": (sval[kind] / shape.position.unit).tolist(),
                        "combined_ARS": (
                            0.5 * (ph[kind] + sval[kind] / shape.position.unit)
                        ).tolist(),
                        "native_location_unit_matched_ARS": (
                            nval[kind] / shape.position.unit
                        ).tolist(),
                    }
                    for kind in ("self", "mutual")
                }

            if cached:
                source = cached["records"][i]["values"]
            else:
                source_row = base_path.parent / f"{i:04d}.pt"
                if digest(source_row) != base["files_sha256"][i]:
                    raise ValueError("SOURCE cache row changed")
                source_values = torch.load(source_row, map_location="cpu", weights_only=True)
                source = evaluate(sn, ss, source_values["scores"])
            if cached and cached["records"][i]["sample_id"] != sid:
                raise ValueError("SOURCE location condition differs")
            source_records.append({"sample_id": sid, "values": source})
            if not source_only:
                current = evaluate(cn, cs, assessment["per_condition"]["child"][i]["scores"])
                records.append({"sample_id": sid, "SOURCE": source, "child": current})
    if not cached:
        write(
            cache_path,
            {
                "schema": "car_round12_source_position_v1",
                "baseline": base_ref,
                "fit": fit_ref,
                "sample_ids": panel["sample_ids"],
                "records": source_records,
                "test_locked": True,
            },
        )
    if source_only:
        timing_path = base_path.parent / "position_source_timing.json"
        if not timing_path.exists():
            write(
                timing_path,
                {
                    "schema": "car_round12_source_position_timing_v1",
                    "status": "completed",
                    "source_position": ref(cache_path),
                    "source_cache_reused": bool(cached),
                    "start_unix": started,
                    "end_unix": time.time(),
                    "wall_seconds": time.time() - started,
                    "cpu_seconds": time.process_time() - cpu,
                    "cpu_inside_gpu_lease": bool(os.environ.get("CAR_ROUND12_LEASE_TOKEN")),
                    "test_locked": True,
                },
            )
        print(cache_path, flush=True)
        return
    idx = np.random.default_rng(6042026).integers(0, len(records), size=(2000, len(records)))
    block_idx = None
    if panel["sample_ids"] == [f"trajectory_000000:{i}" for i in range(8000, 8100)]:
        from phycoflow_reconstruction.evaluation.temporal_resampling import (
            validation100_bootstrap_indices,
        )

        idx, block_idx = validation100_bootstrap_indices()

    def interval(kind, key):
        a = [r["SOURCE"][kind][key] for r in records]
        b = [r["child"][kind][key] for r in records]
        result = paired_summary(a, b, idx)
        result["ten_block_interval_95"] = (
            paired_summary(a, b, block_idx)["interval_95"] if block_idx is not None else None
        )
        return result

    paired = {
        kind: {
            k: interval(kind, k)
            for k in (
                "ph_ARS",
                "location_unit_matched_ARS",
                "combined_ARS",
                "native_location_unit_matched_ARS",
            )
        }
        for kind in ("self", "mutual")
    }
    output = attempt / "score" / "position.json"
    write(
        output,
        {
            "schema": "car_round12_position_v1",
            "status": "completed",
            "model": plan["model"],
            "members": plan["members"],
            "split": plan["split"],
            "sample_ids": panel["sample_ids"],
            "location_unit": shape.position.unit,
            "fit": fit_ref,
            "source_cache": ref(cache_path),
            "assessment": ref(assessment_path),
            "records": records,
            "paired": paired,
            "additional_inference": False,
            "wall_seconds": time.time() - started,
            "cpu_seconds": time.process_time() - cpu,
            "test_locked": True,
        },
    )
    print(output, flush=True)


def compare_accepted(args):
    """Pair FFM 2000 with retained FFM 1500 using the existing scored banks."""
    import numpy as np

    from scripts.analysis.car_round7_paired_summary import paired_summary

    attempt = args.attempt.resolve(strict=True)
    plan, donor, panel, _ = context(attempt)
    if plan["model"] != "ffm" or plan["epoch"] != 2000 or plan["split"] != "validation":
        raise ValueError("accepted direct comparison requires FFM epoch 2000 and VALIDATION100")
    old_root = checked(plan["donor_spec"]).parent
    old_assessment_path = old_root / "score" / "assessment.json"
    old_decomposition_path = old_root / "score" / "decomposition.json"
    old_tasks_path = old_root / "tasks" / "tasks.json"
    old_position_path = old_root / "score" / "position_readout.json"
    old = load(old_assessment_path)
    decomposition = load(old_decomposition_path)
    old_tasks = load(old_tasks_path)
    old_position = load(old_position_path)
    current_path = attempt / "score" / "assessment.json"
    current = load(current_path)
    current_position_path = attempt / "score" / "position.json"
    new_position = load(current_position_path)
    base = load(checked(plan["source_baseline"]))
    if (
        any(
            x.get("status") != "completed" or x.get("sample_ids") != panel["sample_ids"]
            for x in (old, decomposition, old_tasks, old_position, current, new_position)
        )
        or old["source_native"] != base["banks"]["native"]
        or old["source_selected"] != base["banks"]["selected"]
        or current["source_baseline"] != plan["source_baseline"]
        or old["child_native"] != old_tasks["child_native"]
    ):
        raise ValueError("accepted/current matched IDs, SOURCE, or endpoint banks differ")
    if (
        digest(old_root / "endpoint_checkpoint.pt")
        != "f62502d67ab28c2c8ffea12cf8530956dbe82dcff26bec2e59c82e4d5dc125f8"
    ):
        raise ValueError("accepted epoch 1500 checkpoint differs")
    from phycoflow_reconstruction.evaluation.temporal_resampling import (
        validation100_bootstrap_indices,
    )

    idx, block = validation100_bootstrap_indices()

    def interval(a, b, unit=1.0):
        result = paired_summary(a, b, idx, unit)
        result["ten_block_interval_95"] = paired_summary(a, b, block, unit)["interval_95"]
        return result

    older = old["per_condition_fields"]["candidate"]
    newer = current["per_condition"]["child"]
    source = old["per_condition_fields"]["SOURCE"]
    a = np.asarray([r["member_mse"] for r in older])
    b = np.asarray([r["fields"]["member_mse"] for r in newer])
    s = np.asarray([r["member_mse"] for r in source])
    if (a.mean(0) <= 0).any() or (s.mean(0) <= 0).any():
        raise ValueError("positive pooled field references required")
    ratio = np.sqrt(b.mean(0) / a.mean(0))

    def boot_ratio(sample):
        return np.quantile(
            np.sqrt(b[sample].mean(1) / a[sample].mean(1)), [0.025, 0.975], axis=0
        ).tolist()

    def boot_delta(sample):
        return np.quantile(
            np.sqrt(b[sample].mean(1)) - np.sqrt(a[sample].mean(1)), [0.025, 0.975], axis=0
        ).tolist()

    fields = {
        "pooled_member_rmse_ratio_2000_over_1500": ratio.tolist(),
        "ratio_interval_95": boot_ratio(idx),
        "ratio_ten_block_interval_95": boot_ratio(block),
        "pooled_member_rmse_delta_2000_minus_1500": (
            np.sqrt(b.mean(0)) - np.sqrt(a.mean(0))
        ).tolist(),
        "delta_interval_95": boot_delta(idx),
        "delta_ten_block_interval_95": boot_delta(block),
        "rmse_ratio_1500_over_source": np.sqrt(a.mean(0) / s.mean(0)).tolist(),
        "rmse_ratio_2000_over_source": np.sqrt(b.mean(0) / s.mean(0)).tolist(),
    }
    normalizers = load(checked(donor["assessment_contract"]))
    family = {}
    for key in ("state", "shape"):
        av = [r[key] for r in old["per_condition_scores"]["candidate"]]
        bv = [r["scores"][key] for r in newer]
        family[key] = {
            "epoch1500_mean": float(np.mean(av)),
            "epoch2000_mean": float(np.mean(bv)),
            "delta_over_frozen_unit": interval(av, bv, normalizers["normalizers"][key]),
        }
    av = [
        r["models"]["candidate"]["definitions"]["Complete_Expanded_Prefit"]
        for r in decomposition["records"]
    ]
    bv = [r["expanded_scale"]["score"] for r in newer]
    family["scale_complete_expanded"] = {
        "epoch1500_mean": float(np.mean(av)),
        "epoch2000_mean": float(np.mean(bv)),
        "delta_over_frozen_unit": interval(av, bv, normalizers["normalizers"]["scale"]),
    }
    tasks = {}
    for k in ("event", "regional"):
        av = [r[k + "_score"] for r in old_tasks["rows"]["candidate"]]
        bv = [r["tasks"][k + "_score"] for r in newer]
        unit = (
            normalizers["normalizers"]["event"]
            if k == "event"
            else normalizers["reserved_task_normalizer"]
        )
        tasks[k] = {
            "epoch1500_mean": float(np.mean(av)),
            "epoch2000_mean": float(np.mean(bv)),
            "delta_over_frozen_unit": interval(av, bv, unit),
        }
    location = {
        kind: {
            key: interval(
                [r["models"]["candidate"][kind][key] for r in old_position["records"]],
                [r["child"][kind][key] for r in new_position["records"]],
            )
            for key in (
                "ph_ARS",
                "location_unit_matched_ARS",
                "combined_ARS",
                "native_location_unit_matched_ARS",
            )
        }
        for kind in ("self", "mutual")
    }
    output = attempt / "score" / "comparison_to_accepted1500.json"
    write(
        output,
        {
            "schema": "car_round12_accepted_comparison_v1",
            "status": "completed",
            "split": "validation",
            "sample_ids": panel["sample_ids"],
            "field_order": panel["field_order"],
            "fields": fields,
            "coherence": family,
            "tasks": tasks,
            "location": location,
            "accepted_assessment": ref(old_assessment_path),
            "accepted_decomposition": ref(old_decomposition_path),
            "accepted_tasks": ref(old_tasks_path),
            "accepted_position": ref(old_position_path),
            "current_assessment": ref(current_path),
            "current_position": ref(current_position_path),
            "bootstrap": "paired frames and ten contiguous blocks, 2000 resamples, seed 6042026",
            "interpretation": "Epoch 2000 minus accepted epoch 1500; VALIDATION used for selection.",
            "additional_inference": False,
            "test_locked": True,
        },
    )
    print(output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("prepare")
    p.add_argument("--run", type=Path, required=True, help="run directory or saved resolved YAML")
    p.add_argument("--checkpoint", type=Path, help="child checkpoint; omit for SOURCE")
    p.add_argument("--model", choices=tuple(MEMBERS), required=True)
    p.add_argument("--split", choices=("train", "validation"), required=True)
    p.add_argument("--campaign", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--source-baseline",
        type=Path,
        help="matching own-SOURCE baseline.json, required for a child",
    )
    p = commands.add_parser("reuse-ffm-source")
    p.add_argument("--attempt", type=Path, required=True)
    p = commands.add_parser("select-cached-ffm-figures")
    p.add_argument("--attempt", type=Path, required=True)
    p = commands.add_parser("generate")
    p.add_argument("--attempt", type=Path, required=True)
    p.add_argument("--device", required=True)
    for name in ("baseline", "score", "position"):
        p = commands.add_parser(name)
        p.add_argument("--attempt", type=Path, required=True)
        p.add_argument("--threads", type=int, default=2)
    p = commands.add_parser("compare-accepted")
    p.add_argument("--attempt", type=Path, required=True)
    args = parser.parse_args()
    {
        "prepare": prepare,
        "reuse-ffm-source": reuse_ffm_source,
        "select-cached-ffm-figures": select_cached_ffm_figures,
        "generate": generate,
        "baseline": baseline,
        "score": score,
        "position": position,
        "compare-accepted": compare_accepted,
    }[args.command](args)


if __name__ == "__main__":
    main()
