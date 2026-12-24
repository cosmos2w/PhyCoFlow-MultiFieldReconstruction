#!/usr/bin/env python3
"""Prepare the source-specific deterministic Round 12 recipe and calibration."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

CODE = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("CAR_REPO_ROOT", CODE)).resolve()
sys.path[:0] = [str(CODE / "src"), str(CODE)]
import yaml

from phycoflow_reconstruction.config.validate import validate_config
from phycoflow_reconstruction.evaluation.adaptive_campaign import atomic_json
from phycoflow_reconstruction.training.run_store import file_sha256
from scripts.posttraining.prepare_car_round10 import ref

NAME = "Senseiver_Progressive100_MemberMSE03_BaseShape_R12"
EXPECTED_SOURCE = "d587a1a8d087fa0f45a09e0f6392520ffae8b5b12dacb19f7c2c3d747a3307da"
EXPECTED_NORMALIZER = "50c5e65e563fee03f4c15df336e064753981f8555a06e7465a4722553b3746f1"
SOURCE = Path("/data2/wanglz/PhyCoFlow-MultiFieldReconstruction/cases/turbulent_combustion/runs/tc_senseiver_5000ep/20260828T190145Z_fea0fc25")
FAILED_RUN = "20261202T082605Z_67567ba7"
FAILED_TOKEN = "8057aa6fe5cc4134ab08736c69efa87c"
RECOVERY_ANCHOR = "Senseiver_SourceFit_RecoveryAnchor_v1"
RECOVERY_HASHES = {
    "scalable_coherence.pt": "e6638b092a433e8a3a468afcd04a55837b7404073b32b6f9fedbe143df16c158",
    "source_panel.pt": "3560fb6fd14e3607dd74619aeaf329c4fe39a0c16f52c1dab66dc268364f2dec",
    "global_distribution_family.pt": "576d5da9c4a98ea1450d3d65fad91aa63a595d0a0356d8124b7e040fba2d6ad3",
    "multiscale_spectrum_family.pt": "5dff6c6c69c611ade980a056858d5d9a3c2f3ef1e4b7403db9119f63e4b0b13a",
    "topology_family.pt": "ff472a384337bc0760ebb5a3fe1a65487a065b537be3943d5957e347551140e2",
}


def check_campaign(path):
    path = path.resolve(strict=True)
    storage = Path("/data2/wanglz/PhyCoFlow-MultiFieldReconstruction").resolve(strict=True)
    if not path.is_relative_to(storage) or path.name != "round_12" or not os.path.ismount("/data2"):
        raise ValueError("the existing DATA2 Round 12 campaign is required")
    return path


def write_new(path, content):
    with path.open("x", encoding="utf-8") as stream:
        stream.write(content)


def configure(campaign):
    old = campaign.parent / "round_11/configs/Progressive100_MemberMSE03_BaseShape.yaml"
    cfg = yaml.safe_load(old.read_text())
    native = yaml.safe_load((SOURCE / "resolved_config.yaml").read_text())
    if file_sha256(SOURCE / "checkpoints/best.pt") != EXPECTED_SOURCE or native["model"]["name"] != "senseiver":
        raise ValueError("literal pretrained Senseiver SOURCE identity differs")
    cfg["source_run"] = str(SOURCE)
    cfg["source_checkpoint"] = "best.pt"
    cfg["source"] = {"kind": "native_run", "weight_view": "live", "allow_integration_source": False}
    cfg["model"] = native["model"]
    opt = cfg["optimization"]
    opt.update(epochs=500, batch_size=64, steps_per_epoch=12, train_fraction=1., sampling="full_pass")
    opt.pop("rollout_execution", None)
    opt["multitask"]["fidelity_budget"].pop("reference_artifact", None)
    opt["multitask"]["fidelity_budget"].pop("reference_member_mse_from_panel", None)
    opt["multitask"]["fidelity_budget"].pop("reference_member_count_reuse", None)
    cfg["runtime"].update(plot_every_steps=10, strict_algorithms=True)
    cfg["evaluation"].update(members=1, external_assessment=True)
    cfg["checkpointing"].update(every_epochs=25, save_epoch_one=True, save_epoch_zero=True,
                                 epochs=[1, 2, 100, 500], panel_milestones_only=True)
    scalable = cfg["coherence"]["scalable_anchored_coherence"]
    for key in ("common_core", "common_prefit", "allocation", "position_artifact"):
        scalable.pop(key, None)
    scalable.update(source_members=1, source_sensor_field="T", source_sensor_count=256,
                    save_source_panel=True, adaptive={"enabled": False}, condition_query_groups=1)
    cfg["output"]["experiment_name"] = f"coherence_adaptive_repair/round_12/runs/preparation/{NAME}_SourceFit"
    validate_config(cfg)
    path = campaign / "configs" / f"{NAME}_SourceFit.yaml"
    write_new(path, yaml.safe_dump(cfg, sort_keys=False))
    atomic_json(campaign / "sources/Senseiver_Source_Identity.json", {
        "schema": "car_round12_senseiver_source_identity_v1", "checkpoint": ref(SOURCE / "checkpoints/best.pt"),
        "native_config": ref(SOURCE / "resolved_config.yaml"), "initial_config": ref(path),
        "reference_recipe": ref(old), "test_locked": True})
    print(path, flush=True)


def stage_recovery(campaign):
    """Copy immutable completed artifacts from the failed attempt into a new anchor."""
    import torch

    from phycoflow_reconstruction.training.scalable_fitting import (
        _adaptive_input_binding,
        _identity,
        validate_scalable_artifacts,
    )
    failed = campaign / "runs/preparation" / f"{NAME}_SourceFit" / FAILED_RUN
    completion = campaign / "operations/completions" / f"{FAILED_TOKEN}.json"
    end = json.loads(completion.read_text())
    if end.get("token") != FAILED_TOKEN or end.get("exit_code") != 1 or end.get("status") != "failed_or_paused":
        raise ValueError("the original failed SOURCE fit receipt differs")
    config = yaml.safe_load((failed / "resolved_config.yaml").read_text())
    if file_sha256(SOURCE / "checkpoints/best.pt") != EXPECTED_SOURCE:
        raise ValueError("literal SOURCE changed")
    for name, digest in RECOVERY_HASHES.items():
        if file_sha256(failed / "artifacts" / name) != digest:
            raise ValueError(f"failed-attempt artifact changed: {name}")
    core = torch.load(failed / "artifacts/scalable_coherence.pt", map_location="cpu", weights_only=True)
    panel = torch.load(failed / "artifacts/source_panel.pt", map_location="cpu", weights_only=True)
    validate_scalable_artifacts(core, core["provenance"])
    if (panel.get("schema") != "car_source_panel_v1" or panel["provenance"] != core["provenance"]
            or panel["provenance"]["source_checkpoint_sha256"] != EXPECTED_SOURCE
            or panel["provenance"]["normalizer_sha256"] != EXPECTED_NORMALIZER
            or panel["members_count"] != 1 or panel["sensor_count"] != 256
            or len(panel["sample_ids"]) != 800):
        raise ValueError("failed attempt does not contain the exact own-SOURCE TRAIN800 J1 panel")
    binding = _adaptive_input_binding(source=panel["members"], reference=panel["reference"],
        coordinates=panel["coordinates"], source_weights=panel["masses"],
        reference_weights=panel["masses"], identity=_identity(panel["provenance"]), core=core)
    anchor = campaign / "sources" / RECOVERY_ANCHOR
    anchor.mkdir()
    (anchor / "artifacts").mkdir()
    shutil.copy2(failed / "resolved_config.yaml", anchor / "resolved_config.yaml")
    for name, digest in RECOVERY_HASHES.items():
        dst = anchor / "artifacts" / name
        shutil.copy2(failed / "artifacts" / name, dst)
        if file_sha256(dst) != digest:
            raise ValueError(f"recovery copy changed: {name}")
    family_hashes = {name.removesuffix("_family.pt"): digest for name, digest in RECOVERY_HASHES.items()
                     if name.endswith("_family.pt")}
    atomic_json(anchor / "run_manifest.json", {
        "schema": "car_round12_senseiver_recovery_anchor_v1", "status": "recovered_artifacts_only",
        "source_failed_run": str(failed), "coherence_family_state_sha256s": family_hashes,
        "coherence_families": list(family_hashes), "test_locked": True,
    })
    config["coherence"]["frozen_family_artifacts"] = {
        name: ref(anchor / "artifacts" / f"{name}_family.pt") for name in family_hashes}
    config["coherence"]["scalable_anchored_coherence"]["common_core"] = {
        "path": str(anchor / "artifacts/scalable_coherence.pt"),
        "sha256": RECOVERY_HASHES["scalable_coherence.pt"],
        "source_panel_path": str(anchor / "artifacts/source_panel.pt"),
        "source_panel_sha256": RECOVERY_HASHES["source_panel.pt"],
    }
    config["output"]["experiment_name"] = (
        f"coherence_adaptive_repair/round_12/runs/preparation/{NAME}_CalibrationRecovery_v1")
    validate_config(config)
    path = campaign / "configs" / f"{NAME}_CalibrationRecovery_v1.yaml"
    write_new(path, yaml.safe_dump(config, sort_keys=False))
    atomic_json(anchor / "recovery_receipt.json", {
        "schema": "car_round12_senseiver_recovery_anchor_receipt_v1",
        "status": "recovered_artifacts_only", "failed_run": str(failed),
        "failed_manifest": ref(failed / "run_manifest.json"), "failed_lease": ref(completion),
        "failed_elapsed_gpu_seconds": end["seconds"], "source_checkpoint": ref(SOURCE / "checkpoints/best.pt"),
        "normalizer_sha256": EXPECTED_NORMALIZER, "adaptive_input_binding_sha256": binding,
        "artifacts": {name: ref(anchor / "artifacts" / name) for name in RECOVERY_HASHES},
        "resolved_config": ref(anchor / "resolved_config.yaml"), "recovery_config": ref(path),
        "geometry_reuse": "previously validated frozen TRAIN family geometry; SOURCE-conditioned family bindings remain checked on recovery",
        "source_panel_reuse": "exact own-SOURCE TRAIN800 T256 J1 panel/core; training-law risks and C0 recalibrated",
        "test_locked": True,
    })
    print(f"anchor={anchor}\nconfig={path}\nadaptive_input_binding_sha256={binding}", flush=True)


def prepare(campaign, device, *, recover=False):
    if not os.environ.get("CAR_ROUND12_LEASE_TOKEN"):
        raise ValueError("source fitting requires the shared Round 12 lease")
    import torch

    from phycoflow_reconstruction.training.post_training import (
        prepare_post_training_cuda_workspace,
        run_post_training,
    )
    from phycoflow_reconstruction.training.source import source_hashes
    config = campaign / "configs" / (f"{NAME}_CalibrationRecovery_v1.yaml" if recover else f"{NAME}_SourceFit.yaml")
    receipt = campaign / "operations/Senseiver_Source_Fit.json"
    if receipt.exists():
        raise FileExistsError(receipt)
    cfg = yaml.safe_load(config.read_text())
    cfg["runtime"]["device"] = device
    if source_hashes(cfg)["checkpoint"] != EXPECTED_SOURCE:
        raise ValueError("literal SOURCE changed")
    prepare_post_training_cuda_workspace(cfg)
    torch.set_num_threads(4)
    started = time.time()
    run = run_post_training(cfg, case_dir=ROOT / "cases/turbulent_combustion", prepare_only=True,
                            source_panel_calibration=True)
    panel = torch.load(run / "artifacts/source_panel.pt", map_location="cpu", weights_only=True)
    if (panel["provenance"]["source_checkpoint_sha256"] != EXPECTED_SOURCE
            or panel["provenance"]["normalizer_sha256"] != EXPECTED_NORMALIZER
            or panel["members_count"] != 1 or panel["sensor_count"] != 256
            or len(panel["sample_ids"]) != 800 or source_hashes(cfg)["checkpoint"] != EXPECTED_SOURCE):
        raise ValueError("prepared J1 panel, SOURCE or normalizer differs")
    recovery = {}
    if recover:
        from phycoflow_reconstruction.training.scalable_fitting import (
            _adaptive_input_binding,
            _identity,
        )
        anchor_receipt = campaign / "sources" / RECOVERY_ANCHOR / "recovery_receipt.json"
        anchor = json.loads(anchor_receipt.read_text())
        core = torch.load(run / "artifacts/scalable_coherence.pt", map_location="cpu", weights_only=True)
        binding = _adaptive_input_binding(source=panel["members"], reference=panel["reference"],
            coordinates=panel["coordinates"], source_weights=panel["masses"],
            reference_weights=panel["masses"], identity=_identity(panel["provenance"]), core=core)
        cost = json.loads((run / "artifacts/scalable_fit_cost.json").read_text())
        if cost["source_forward_count"] != 0 or binding != anchor["adaptive_input_binding_sha256"]:
            raise ValueError("recovered core/panel did not preserve the adaptive bank input")
        recovery = {"failed_attempt": anchor["failed_run"], "failed_lease": anchor["failed_lease"],
                    "recovery_anchor": ref(anchor_receipt), "adaptive_input_binding_sha256": binding,
                    "cached_panel_source_forward_count": cost["source_forward_count"]}
    atomic_json(receipt, {"schema": "car_round12_senseiver_source_fit_v1", "status": "completed",
        "run": str(run), "config": ref(config), "run_manifest": ref(run / "run_manifest.json"),
        "source_panel": ref(run / "artifacts/source_panel.pt"),
        "training_law_panel": ref(run / "artifacts/source_panel_complement.pt"),
        "core": ref(run / "artifacts/scalable_coherence.pt"),
        "reference": ref(run / "artifacts/fidelity_budget_reference.json"),
        "source_unchanged": True, "matched_conditions": 800, "members": 1,
        "normalizer_sha256": EXPECTED_NORMALIZER, "start_unix": started, "end_unix": time.time(),
        "lease_token": os.environ["CAR_ROUND12_LEASE_TOKEN"], "test_locked": True, **recovery})
    print(receipt, flush=True)


def _prefit_bank_binding(panel, core):
    """Match the fitter's reference-dtype measure for adaptive-bank identity."""
    import torch

    from phycoflow_reconstruction.training.scalable_fitting import (
        _adaptive_input_binding,
        _identity,
    )
    reference = panel["reference"]
    masses = torch.as_tensor(panel["masses"], device=reference.device, dtype=reference.dtype)
    return _adaptive_input_binding(source=panel["members"], reference=reference,
        coordinates=panel["coordinates"], source_weights=masses, reference_weights=masses,
        identity=_identity(panel["provenance"]), core=core)


def fit_prefit(campaign, device):
    process_started = time.time()
    if not os.environ.get("CAR_ROUND12_LEASE_TOKEN"):
        raise ValueError("SOURCE gradient prefit requires the shared Round 12 lease")
    import torch

    from phycoflow_reconstruction.coherence import build_enabled_families
    from phycoflow_reconstruction.training.post_training import prepare_post_training_cuda_workspace
    from phycoflow_reconstruction.training.round2_prefit import fit_round2_common_prefit
    from phycoflow_reconstruction.training.scalable_fitting import _digest
    from phycoflow_reconstruction.training.scalable_runtime import ScalableRuntime
    from phycoflow_reconstruction.training.source import load_source_model, source_hashes
    from phycoflow_reconstruction.utils.reproducibility import seed_everything
    output = campaign / "artifacts/Senseiver_Common_Prefit.json"
    if output.exists():
        raise FileExistsError(output)
    prepared = json.loads((campaign / "operations/Senseiver_Source_Fit.json").read_text())
    run = Path(prepared["run"])
    cfg = yaml.safe_load((run / "resolved_config.yaml").read_text())
    cfg["runtime"]["device"] = device
    prepare_post_training_cuda_workspace(cfg)
    torch.set_num_threads(4)
    seed_everything(cfg["runtime"]["seed"], True, strict_algorithms=True)
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("SOURCE gradient prefit requires the leased CUDA device")
    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats(device)
    model, dataset, identity = load_source_model(cfg, device)
    try:
        manifest = json.loads((run / "run_manifest.json").read_text())
        families = build_enabled_families(cfg["coherence"], dataset.data_spec, dataset.normalizer)
        for name, family in families.items():
            path = run / "artifacts" / f"{name}_family.pt"
            if file_sha256(path) != manifest["coherence_family_state_sha256s"][name]:
                raise ValueError("prepared family artifact changed")
            family.to(device).load_state_artifact(torch.load(path, map_location=device, weights_only=True))
        core_path, panel_path = (run / "artifacts" / f"{name}.pt" for name in ("scalable_coherence", "source_panel"))
        core = torch.load(core_path, map_location="cpu", weights_only=True)
        panel = torch.load(panel_path, map_location="cpu", weights_only=True)
        bank_path = campaign / "artifacts/Senseiver_Adaptive_Bank/provisional_bank.json"
        bank = json.loads(bank_path.read_text())
        binding = _prefit_bank_binding(panel, core)
        if (source_hashes(cfg)["checkpoint"] != EXPECTED_SOURCE or
                panel["parameter_buffer_sha256"] != _digest(model.state_dict()) or
                bank["source_fit_binding_sha256"] != binding):
            raise ValueError("prefit model, bank or SOURCE panel identity differs")
        core["adaptive_bank"] = bank
        core["sha256"] = _digest({k: v for k, v in core.items() if k != "sha256"})
        runtime = ScalableRuntime(core, families, steps_per_epoch=12,
                                  expected_provenance=core["provenance"], scoring_mode="deterministic")
        started = time.time()
        result = fit_round2_common_prefit(runtime, model, dataset, cfg, panel, device=device,
            deadline_unix=float(os.environ["CAR_ROUND12_LEASE_STOP_AT"]))
        torch.cuda.synchronize(device)
        finished = time.time()
        result["inputs"] = {"source_identity": identity, "source_panel": ref(panel_path),
                            "core": ref(core_path), "bank": ref(bank_path)}
        result["timer"] = {"start_unix": started, "end_unix": finished,
            "fit_wall_seconds": finished - started, "process_start_unix": process_started,
            "process_seconds_through_fit": finished - process_started, "device": str(device),
            "hardware": torch.cuda.get_device_name(device),
            "lease_token": os.environ["CAR_ROUND12_LEASE_TOKEN"],
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
            "peak_scope": "after CUDA initialization, including model and artifact setup and full prefit",
            "occupied_gpu_seconds": "see enclosing lease completion receipt"}
        if source_hashes(cfg)["checkpoint"] != EXPECTED_SOURCE:
            raise ValueError("SOURCE changed during coefficient prefit")
        atomic_json(output, result)
        print(output, flush=True)
    finally:
        dataset.close()


def finalize(campaign):
    prepared = json.loads((campaign / "operations/Senseiver_Source_Fit.json").read_text())
    run = Path(prepared["run"])
    cfg = yaml.safe_load((run / "resolved_config.yaml").read_text())
    bank = campaign / "artifacts/Senseiver_Adaptive_Bank/provisional_bank.json"
    prefit = campaign / "artifacts/Senseiver_Common_Prefit.json"
    manifest = json.loads((run / "run_manifest.json").read_text())
    settings = cfg["coherence"]["scalable_anchored_coherence"]
    settings["common_core"] = {"path": prepared["core"]["path"], "sha256": prepared["core"]["sha256"],
        "source_panel_path": prepared["source_panel"]["path"], "source_panel_sha256": prepared["source_panel"]["sha256"]}
    settings["common_prefit"] = ref(prefit)
    settings["adaptive"] = {"enabled": True, "bank_artifact": ref(bank)}
    settings["allocation"] = {"mode": "uniform", "uniform_epochs": 10}
    settings["condition_query_groups"] = 8
    cfg["coherence"]["frozen_family_artifacts"] = {name: ref(run / "artifacts" / f"{name}_family.pt")
        for name in manifest["coherence_families"]}
    cfg["optimization"]["multitask"]["fidelity_budget"]["reference_artifact"] = prepared["reference"]
    cfg["output"]["experiment_name"] = f"coherence_adaptive_repair/round_12/runs/formal/{NAME}"
    validate_config(cfg)
    path = campaign / "configs" / f"{NAME}.yaml"
    write_new(path, yaml.safe_dump(cfg, sort_keys=False))
    atomic_json(campaign / "configs" / f"{NAME}.json", {"schema": "car_round12_senseiver_recipe_v1",
        "config": ref(path), "source": ref(SOURCE / "checkpoints/best.pt"), "prepared_source": prepared,
        "bank": ref(bank), "prefit": ref(prefit), "members": 1, "initial_endpoint_epoch": 500,
        "review_epoch": 100, "batch_size": 64, "actions_per_epoch": 12,
        "condition_visits_per_epoch": 768, "train_pass_equivalents_per_epoch": .096,
        "bank_selection": "own SOURCE provisional discovery; differs from historical R2 task-conditioned finalization",
        "pi_gain": "transferred fixed gamma 11.621005062848388, tau 1 epoch, horizon 10 epochs; fresh PI state and own SOURCE risks/C0",
        "pi_feedback_review": "check actual stabilization at the epoch-100 learning review",
        "test_locked": True})
    print(path, flush=True)


def factored_variant(campaign):
    """Preserve the finalized recipe while selecting its incumbent executor."""
    import copy

    original = campaign / "configs" / f"{NAME}.yaml"
    source = yaml.safe_load(original.read_text())
    validate_config(source)
    action_path = campaign / "operations/Senseiver_Isolated_Active_Action_Qualification_v1/receipt.json"
    action = json.loads(action_path.read_text())
    attempts = action.get("actions", [])
    aggregation = source["optimization"]["multitask"]["coherence_aggregation"]
    if (aggregation != {"method": "torchjd_config", "family_vjp": "joint_selected_family_field", "vjp_chunk_size": 2}
            or action.get("status") != "failed" or len(attempts) != 3
            or attempts[1].get("label") != "Factored_Repeat2" or attempts[1].get("passed") is not True
            or attempts[2].get("label") != "Joint_Selected_Family_Field_VJP" or attempts[2].get("passed") is not False):
        raise ValueError("the retained factored comparison and rejected joint action are required")
    variant = copy.deepcopy(source)
    variant["optimization"]["multitask"]["coherence_aggregation"]["family_vjp"] = "factored"
    validate_config(variant)
    path = campaign / "configs" / f"{NAME}_Factored_Executor_v1.yaml"
    write_new(path, yaml.safe_dump(variant, sort_keys=False))
    atomic_json(campaign / "configs" / f"{NAME}_Factored_Executor_v1.json", {
        "schema": "car_round12_senseiver_factored_executor_variant_v1", "config": ref(path),
        "original_config": ref(original), "failed_joint_action": ref(action_path),
        "change": {"path": "optimization.multitask.coherence_aggregation.family_vjp",
                   "from": "joint_selected_family_field", "to": "factored"},
        "vjp_chunk_size": 2, "arm_name": NAME,
        "qualification": "new genuine J1 two-epoch fresh-process recovery and active factored action required",
        "prior_evidence": "factored repeated exactly; joint did not meet the declared action tolerance",
        "test_locked": True,
    })
    print(path, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("command", choices=("configure", "prepare", "stage-recovery", "recover", "prefit", "finalize", "factored-variant"))
    args = parser.parse_args()
    campaign = check_campaign(args.campaign)
    if args.command == "configure": configure(campaign)
    elif args.command == "prepare": prepare(campaign, args.device)
    elif args.command == "stage-recovery": stage_recovery(campaign)
    elif args.command == "recover": prepare(campaign, args.device, recover=True)
    elif args.command == "prefit": fit_prefit(campaign, args.device)
    elif args.command == "finalize": finalize(campaign)
    else: factored_variant(campaign)


if __name__ == "__main__":
    main()
