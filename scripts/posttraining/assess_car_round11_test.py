#!/usr/bin/env python3
"""One explicitly authorized TEST100 comparison: SOURCE versus fixed R11 last1500.

The frozen TRAIN/VALIDATION wrappers remain unchanged. This separate adapter
opens TEST only after amendment admission, reuses their numerical primitives,
and never trains, fits an observer, or selects a checkpoint using TEST.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import time
import uuid
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

ARM = "Progressive100_MemberMSE03_BaseShape"
SCOPE = {"split": "test", "count": 100, "selection": "first_in_dataset_order", "members": 4,
             "sensor_count": 256, "supports": ["native", "selected"],
             "use_for_checkpoint_selection": False, "learning_authorized": False}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def ref(path):
    path = Path(path).resolve(strict=True)
    return {"path": str(path), "sha256": digest(path)}


def checked(value):
    path = Path(value["path"]).resolve(strict=True)
    if ref(path) != value:
        raise ValueError("immutable TEST input changed: " + str(path))
    return path


def load(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def admit(campaign, authorization):
    """No scientific imports, device probe or ledger change before admission."""
    campaign, authorization = Path(campaign).resolve(strict=True), Path(authorization).resolve(strict=True)
    value = load(authorization)
    if (not authorization.is_relative_to(campaign / "operations/CoherencePriority_TEST100_v1")
            or value.get("schema") != "car_round11_test100_authorization_v1"
            or value.get("status") != "authorized" or value.get("campaign_root") != str(campaign)
            or value.get("scope") != SCOPE or value.get("member_rmse_ratio_limit") != 1.05):
        raise ValueError("explicit fixed-last1500 TEST100 amendment and pooled-member RMSE guard required")
    if ref(__file__) != value["adapter"]:
        raise ValueError("use the separately authorized TEST adapter")
    amendment = ref(authorization)
    extension_path = checked(value["extension_authorization"])
    original = load(extension_path)
    helper_path = checked(original["operational_code"]["car_round11_extension.py"])
    spec = importlib.util.spec_from_file_location("qualified_extension_admission", helper_path)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    contract = helper.validate_extension(campaign, extension_path)
    if value["code_receipt"] != contract["code_receipt"]:
        raise ValueError("unchanged qualified capsule required")
    training = load(checked(value["training_result"]))
    helper.validate_endpoint(contract, training, 1500)
    checkpoint = checked(value["checkpoint"])
    template = load(checked(value["template_spec"]))
    if (value["checkpoint"]["sha256"] != training["checkpoint"]["sha256"]
            or template.get("split") != "validation" or template.get("reporting_epoch") != 1500
            or template.get("checkpoint", {}).get("sha256") != value["checkpoint"]["sha256"]
            or template.get("run_config") != training["saved_config"]):
        raise ValueError("TEST can assess only the literal completed last1500 checkpoint/configuration")
    checked(template["source_checkpoint"])
    for name in ("core", "core_config", "core_manifest", "expanded_bank", "prefit",
                 "assessment_contract", "run_config", "event", "regional_task", "training_law_reference"):
        checked(template[name])
    checked(value["position_fit"])
    helper.bootstrap(contract)
    from scripts.posttraining import assess_car_round7 as engine
    if Path(engine.__file__).resolve() != Path(contract["code_root"]) / "scripts/posttraining/assess_car_round7.py":
        raise ValueError("numerical assessment engine did not load from the qualified capsule")
    return {"value": value, "authorization": amendment, "campaign": campaign, "contract": contract,
                "training": training, "checkpoint": checkpoint, "template": template, "engine": engine}


def panel_contract(panel):
    if (panel.get("split") != "test" or panel.get("population") != 1000
            or panel.get("sample_indices") != list(range(100))
            or len(panel.get("sample_ids", [])) != 100 or len(set(panel["sample_ids"])) != 100
            or panel.get("sensor_count") != 256 or panel.get("members") != {"ffm": 4, "senseiver": 1}
            or panel.get("native_points") != 40300 or panel.get("observer_points") != 4096
            or len(panel.get("query_indices", [])) != 4096
            or len(set(panel["query_indices"])) != 4096
            or min(panel["query_indices"]) < 0 or max(panel["query_indices"]) >= 40300):
        raise ValueError("one first-in-order TEST100/J4/T256/Q4096 panel required")
    return panel


def context(args):
    attempt = args.attempt.resolve(strict=True)
    plan = load(attempt / "plan.json")
    campaign = Path(plan["campaign_root"])
    admitted = admit(campaign, args.authorization)
    if (attempt != campaign / "assessment/Last1500_TEST100_v1"
            or plan.get("schema") != "car_round11_fixed_test_plan_v1"
            or plan.get("authorization") != admitted["authorization"]
            or plan.get("fixed_checkpoint") != admitted["value"]["checkpoint"]
            or plan.get("test_locked") is not False or plan.get("checkpoint_selection") is not False):
        raise ValueError("one separately authorized, fixed TEST attempt required")
    panel = panel_contract(load(checked(plan["panel"])))
    return admitted, plan, panel


def prepare(args):
    admitted = admit(args.campaign, args.authorization)
    import yaml

    from phycoflow_reconstruction.data.factory import open_field_dataset
    from phycoflow_reconstruction.data.manifest import dataset_fingerprint
    from phycoflow_reconstruction.training.run_store import load_project_checkpoint
    template = admitted["template"]
    old_panel = load(checked(template["panel"]))
    source = load(checked(template["source_native_receipt"]))
    cfg = yaml.safe_load(checked(template["run_config"]).read_text())
    checkpoint = load_project_checkpoint(admitted["checkpoint"])
    if checkpoint.get("global_step") != 18000 or checkpoint.get("source_hashes", {}).get("checkpoint") != template["source_checkpoint"]["sha256"]:
        raise ValueError("fixed last1500 checkpoint clock or SOURCE differs")
    del checkpoint
    train = open_field_dataset(cfg["dataset"], split="train")
    test = None
    began, cpu = time.time(), time.process_time()
    try:
        test = open_field_dataset(cfg["dataset"], split="test", normalizer=train.normalizer)
        if (test.normalizer.digest() != source["normalizer_sha256"]
                or dataset_fingerprint(test.path) != old_panel["dataset_fingerprint"]
                or list(test.field_names) != source["field_order"]):
            raise ValueError("TEST must reuse the literal TRAIN normalizer and dataset identity")
        panel = deepcopy(old_panel)
        panel.update(split="test", population=len(test), sample_indices=list(range(100)),
            sample_ids=[f"{test.trajectory_ids[test._items[i][0]]}:{test._items[i][1]}" for i in range(100)],
            authorization=admitted["authorization"], test_locked=False,
            normalization_scope="Unchanged TRAIN-fitted normalization; no TEST fitting.",
            preparation_timer={"start_unix": began,"end_unix": time.time(),"cpu_seconds": time.process_time()-cpu})
        panel_contract(panel)
        attempt = args.attempt.resolve()
        if attempt != admitted["campaign"] / "assessment/Last1500_TEST100_v1":
            raise ValueError("use the one declared last1500 TEST assessment attempt")
        attempt.mkdir(parents=True, exist_ok=False)
        write(attempt / "panel.json", panel)
        write(attempt / "plan.json", {"schema": "car_round11_fixed_test_plan_v1",
            "campaign_root": str(admitted["campaign"]), "authorization": admitted["authorization"],
            "template_spec": admitted["value"]["template_spec"], "panel": ref(attempt / "panel.json"),
            "fixed_checkpoint": admitted["value"]["checkpoint"], "training_result": admitted["value"]["training_result"],
            "arm": ARM, "epoch": 1500, "members": 4, "split": "test", "supports": ["native", "selected"],
            "checkpoint_selection": False, "learning_authorized": False, "test_locked": False})
        write(attempt / "prepare_receipt.json", {"status": "completed", "cpu_inside_gpu_lease": False,
            "authorization": admitted["authorization"], "test_locked": False, "gpu_work": False,
            "wall_seconds": time.time()-began, "cpu_seconds": time.process_time()-cpu})
    finally:
        if test is not None: test.close()
        train.close()


def _test_spec(admitted, plan, source_native, *, child):
    spec = deepcopy(admitted["template"])
    spec.update(split="test", panel=plan["panel"], source_native_receipt=source_native,
                checkpoint=plan["fixed_checkpoint"] if child else None,
                reporting_epoch=1500 if child else 0, test_locked=False,
                test_authorization=admitted["authorization"])
    return spec


def generate(args):
    admitted, plan, panel = context(args)
    token = os.environ.get("CAR_ROUND11_LEASE_TOKEN")
    if not token: raise ValueError("one guarded inclusive Round11 GPU lease required")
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
    from phycoflow_reconstruction.training.scalable_fitting import _digest
    from phycoflow_reconstruction.training.source import load_source_model
    from scripts.posttraining.assess_car_round2_checkpoints import matched_rows, member_seed
    engine = admitted["engine"]
    role = args.role
    result_path = args.attempt / f"{role}_generation.json"
    if result_path.exists(): raise FileExistsError("preserve/reuse the existing generation attempt")
    cfg = yaml.safe_load(checked(admitted["template"]["run_config"]).read_text())
    source_meta = load(checked(admitted["template"]["source_native_receipt"]))
    device = torch.device(args.device)
    if device.type != "cuda": raise ValueError("an explicitly isolated CUDA device is required")
    began, cpu = time.time(), time.process_time()
    receipt = {"schema": "car_round11_test_generation_v1", "status": "failed", "role": role,
        "authorization": admitted["authorization"], "plan": ref(args.attempt / "plan.json"),
        "lease_token": token, "banks": {}, "test_locked": False, "split": "test", "start_unix": began}
    train = dataset = None
    try:
        model, train, _ = load_source_model(cfg, device)
        if (train.normalizer.digest() != source_meta["normalizer_sha256"]
                or _digest(model.state_dict()) != source_meta["source_parameter_buffer_sha256"]):
            raise ValueError("SOURCE parameters or TRAIN normalizer differ")
        dataset = open_field_dataset(cfg["dataset"], split="test", normalizer=train.normalizer)
        if role == "last1500":
            saved = load_project_checkpoint(admitted["checkpoint"])
            load_model_state_strict(model, saved["model"]); load_training_aux_state(model, saved)
            del saved
        model.eval()
        native_path = args.attempt / "SOURCE_native/receipt.json"
        if role == "last1500":
            source_generation = load(args.attempt / "SOURCE_generation.json")
            if source_generation.get("status") != "completed": raise ValueError("complete SOURCE TEST banks first")
            checked(source_generation["banks"]["native"]); checked(source_generation["banks"]["selected"])
        protocol = SensorProtocol(field_counts={"T": 256}, seed=2047)
        for support in ("native", "selected"):
            output = args.attempt / f"{role}_{support}"
            output.mkdir(exist_ok=False)
            files = []
            with torch.no_grad():
                for ordinal, (index, sid) in enumerate(zip(panel["sample_indices"], panel["sample_ids"], strict=True)):
                    sample = dataset[index]
                    actual = f"{dataset.trajectory_ids[dataset._items[index][0]]}:{dataset._items[index][1]}"
                    if actual != sid or sample.values.shape[0] != 40300: raise ValueError("TEST sample/support differs")
                    base = None
                    if role != "SOURCE" or support != "native":
                        native_receipt = load(native_path)
                        base = engine.read_row(native_path, native_receipt, ordinal)
                        points = base["obs_indices"][0].tolist()
                        observations = {sid:list(zip(points, base["obs_fields"][0].tolist(), strict=True))}
                        seeds = base["member_seeds"]
                    else:
                        points = torch.randperm(40300, generator=torch.Generator().manual_seed(2047+index))[:256].tolist()
                        observations = {sid:[(point, sample.field_names.index("T")) for point in points]}
                        seeds = [member_seed(index, j) for j in range(4)]
                    query = panel["query_indices"] if support == "selected" else None
                    batch = build_observation_batch([sample], protocol, query_indices=query, manifest_indices=observations).to(device)
                    members = [differentiable_reconstruction(model, replace(batch, target_fields=None),
                        steps=int(cfg["rollout"]["steps"]), solver=cfg["rollout"]["solver"],
                        generator=torch.Generator(device=device).manual_seed(seed),
                        observation_config=cfg["observation_consistency"]).detach().cpu() for seed in seeds]
                    indices = torch.as_tensor(query if query is not None else list(range(40300)), dtype=torch.long)
                    row = {"sample_id": sid, "sample_index": index, "member_seeds": seeds, "members_model": torch.stack(members),
                        "truth_model": batch.target_fields.detach().cpu(), "coordinates_model": batch.query_coords.detach().cpu(),
                        "coordinates_raw": sample.coordinates_raw[indices].cpu(), "native_masses": dataset.physical_weights[indices].cpu(),
                        "obs_indices": batch.obs_indices.detach().cpu(), "obs_values": batch.obs_values.detach().cpu(),
                        "obs_fields": batch.obs_field_ids.detach().cpu(), "normalizer_offset": dataset.normalizer.offset.cpu(),
                        "normalizer_scale": dataset.normalizer.scale.cpu()}
                    if base is not None:
                        if support == "native": matched_rows(base, row)
                        else: engine.verify_selected_reference(base, row, indices)
                    if role == "last1500" and support == "selected":
                        p=args.attempt / "SOURCE_selected/receipt.json"
                        matched_rows(engine.read_row(p, load(p), ordinal), row)
                    path = output / f"{ordinal:04d}.pt"; torch.save(row, path); files.append(digest(path))
            source_ref = ref(native_path) if native_path.exists() else None
            bank = {"schema": "car_round11_test_prediction_bank_v1", "status": "completed", "split": "test", "support": support,
                "authorization": admitted["authorization"], "sample_ids": panel["sample_ids"], "sample_indices": panel["sample_indices"],
                "panel_sha256": plan["panel"]["sha256"], "members": 4, "native_points": 40300, "population": 1000,
                "source_sha256": admitted["template"]["source_checkpoint"]["sha256"],
                "source_parameter_buffer_sha256": source_meta["source_parameter_buffer_sha256"],
                "source_weight_view": source_meta.get("source_weight_view"), "field_order": source_meta["field_order"],
                "normalizer_sha256": dataset.normalizer.digest(), "files_sha256": files,
                "source_bank_sha256": source_ref["sha256"] if source_ref else None,
                "run_config_sha256": admitted["template"]["run_config"]["sha256"],
                "checkpoint_sha256": plan["fixed_checkpoint"]["sha256"] if role=="last1500" else admitted["template"]["source_checkpoint"]["sha256"],
                "test_locked": False, "lease_token": token, "device": str(device), "device_name": torch.cuda.get_device_name(device)}
            write(output / "receipt.json", bank)
            receipt["banks"][support] = ref(output / "receipt.json")
        if role == "SOURCE":
            for name, child in (("source_spec",False),("candidate_spec",True)):
                write(args.attempt / f"{name}.json", _test_spec(admitted,plan,ref(native_path),child=child))
        receipt["status"]="completed"
    except BaseException as error:
        receipt.update(error_type=type(error).__name__, error=str(error)); raise
    finally:
        if dataset is not None: dataset.close()
        if train is not None: train.close()
        receipt.update(end_unix=time.time(),wall_seconds=time.time()-began,cpu_seconds=time.process_time()-cpu)
        write(result_path, receipt)


def truthful_outputs(folder, authorization):
    """Annotate only fresh TEST outputs from unchanged arithmetic helpers."""
    for path in Path(folder).rglob("*.json"):
        try:value=load(path)
        except json.JSONDecodeError:continue  # Preserve an incomplete helper output without masking its failure receipt.
        if value.get("split") not in (None,"test"): raise ValueError("numerical helper mislabeled the TEST split")
        value.update(test_locked=False,test_authorization=authorization)
        if "selection_use" in value: value["selection_use"]="Fixed terminal TEST confirmation; no checkpoint selection."
        if "interpretation" in value and "development panel" in value["interpretation"]:
            value["interpretation"]="Frozen TRAIN-defined tasks on fixed terminal TEST100; no selection or fitting."
        path.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")



def field_metrics(assessment,paired,blocks):
    """Pooled physical RMSE uses the square root after pooling member MSE."""
    import numpy as np
    spec=assessment
    source={"field_order": assessment["field_order"]}
    field=[]
    for i,name in enumerate(source["field_order"]):
        row={"field": name,"unit": spec["field_units"][i]}
        arrays={side:{key:np.asarray([x[key][i] for x in assessment["per_condition_fields"][side]],dtype=np.float64) for key in ("member_mse","ensemble_mean_mse","unbiased_member_variance")} for side in ("SOURCE","candidate")}
        if any(not np.isfinite(a).all() or (a<0).any() for values in arrays.values() for a in values.values()):
            raise ValueError("finite nonnegative native field moments required")
        if any(arrays["SOURCE"][key].mean()<=0 for key in ("member_mse","ensemble_mean_mse")):
            raise ValueError("positive pooled SOURCE field risks required")
        for side,values in arrays.items():
            row[side]={key:float(a.mean()) for key,a in values.items()}
            row[side].update(member_rmse=float(np.sqrt(row[side]["member_mse"])),ensemble_mean_rmse=float(np.sqrt(row[side]["ensemble_mean_mse"])),population_spread=.75*row[side]["unbiased_member_variance"],population_spread_rms=float(np.sqrt(.75*row[side]["unbiased_member_variance"])))
            if not np.allclose(values["member_mse"],values["ensemble_mean_mse"]+.75*values["unbiased_member_variance"],rtol=2e-5,atol=1e-9):raise ValueError("TEST native member/mean/spread identity differs")
        for key,label in (("member_mse","member"),("ensemble_mean_mse","ensemble_mean")):
            a,b=arrays["SOURCE"][key],arrays["candidate"][key]
            ratio=float(b.mean()/a.mean());row[label+"_mse_ratio"]=ratio;row[label+"_rmse_ratio"]=float(np.sqrt(ratio))
            for kind,indices in (("paired",paired),("ten_block",blocks)):
                boot=np.concatenate([b[chunk].mean(1)/a[chunk].mean(1) for chunk in np.array_split(indices,32)])
                row[label+"_rmse_ratio_"+kind+"_interval_95"]=np.sqrt(np.quantile(boot,[.025,.975])).tolist()
        row.update(member_rmse_point_limit=1.05,member_rmse_point_pass=row["member_mse_ratio"]<=1.05**2)
        field.append(row)
    return field


def score(args):
    if os.environ.get("CAR_ROUND11_LEASE_TOKEN") or args.threads != 2:
        raise ValueError("one two-thread CPU scorer outside all GPU leases required")
    os.environ.update(CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2")
    admitted,plan,panel=context(args)
    import numpy as np
    import torch

    from scripts.analysis import car_round10_transfer_position as position
    from scripts.analysis.car_round8_cached_summary import paired_interval
    from scripts.analysis.car_round8_learning_summary import component_arrays, family_arrays
    from scripts.analysis.car_round8_support_readout import build_state_scale, state_triplet
    from scripts.analysis.car_round9_learning_readout import _triplet_summary
    engine=admitted["engine"];torch.set_num_threads(2)
    result_path=args.attempt/"readout.json"
    if result_path.exists(): raise FileExistsError("reuse the immutable completed TEST readout")
    existing=args.attempt/"score_receipt.json"
    if existing.exists() and not args.recovery_reason:
        raise ValueError("preserve the failed CPU receipt; diagnosed recovery requires --recovery-reason")
    timer_path=(args.attempt/f"score_recovery_{uuid.uuid4().hex}.json") if existing.exists() else existing
    cpu_root=args.attempt/args.cpu_attempt
    if cpu_root.parent!=args.attempt or args.cpu_attempt in (".",".."):
        raise ValueError("use one named CPU attempt inside the fixed TEST bank attempt")
    cpu_root.mkdir(exist_ok=True)
    before={path.resolve() for path in cpu_root.rglob("receipt.json")}
    began,cpu=time.time(),time.process_time()
    timer={"schema": "car_round11_test_cpu_scoring_v1","status": "failed","start_unix": began,
        "authorization": admitted["authorization"],"cpu_inside_gpu_lease": False,"test_locked": False,"covers": [],
        "recovery_reason": args.recovery_reason,"cpu_attempt": str(cpu_root)}
    try:
        generated={role:load(args.attempt/f"{role}_generation.json") for role in ("SOURCE","last1500")}
        if any(v.get("status")!="completed" or v.get("authorization")!=admitted["authorization"] for v in generated.values()):
            raise ValueError("both once-generated matched TEST endpoints required")
        spec=load(args.attempt/"candidate_spec.json");source=load(checked(spec["source_native_receipt"]))
        source_selected=checked(generated["SOURCE"]["banks"]["selected"])
        for role,gen in generated.items():
            for support,item in gen["banks"].items():
                if role=="SOURCE" and support=="native":continue
                engine.verify_bank(checked(item),spec,panel,source,support)
        baseline=cpu_root/"source_baseline"
        if not (baseline/"baseline.json").exists():
            engine.baseline(argparse.Namespace(source_selected=source_selected,output=baseline,threads=2),
                            load(args.attempt/"source_spec.json"),panel,source)
            truthful_outputs(baseline,admitted["authorization"])
        scored=cpu_root/"score"
        if not (scored/"assessment.json").exists():
            engine.score(argparse.Namespace(spec=args.attempt/"candidate_spec.json",child_native=checked(generated["last1500"]["banks"]["native"]),
                source_selected=source_selected,child_selected=checked(generated["last1500"]["banks"]["selected"]),
                baseline=baseline/"baseline.json",threads=2,output=scored),spec,panel,source)
            truthful_outputs(scored,admitted["authorization"])
        assessment=load(scored/"assessment.json");decomposition=load(scored/"decomposition.json")
        # Load the positional observer through its original TRAIN panel and fit.
        fit_ref=admitted["value"]["position_fit"];fit=load(checked(fit_ref))
        train_spec=dict(spec,panel=fit["inputs"]["panel"],source_native_receipt=fit["inputs"]["source_native_receipt"])
        train_panel=load(checked(train_spec["panel"]));train_source=load(checked(train_spec["source_native_receipt"]))
        fit_plan={"position_fit": fit_ref,"source_selected": fit["inputs"]["source_selected_receipt"]}
        _,shape,raster,batches,queries,weights=position.load_frozen_observer(fit_plan,train_spec,train_panel,train_source)
        companions=cpu_root/"state_position.json"
        if not companions.exists():
            dataset=None
            try:
                dataset,families,core=build_state_scale(spec,source)
                records=[];mapping=None
                with torch.no_grad():
                    for i,sid in enumerate(panel["sample_ids"]):
                        rows={side:{support:engine.read_row(checked(gen["banks"][support]),load(checked(gen["banks"][support])),i)
                              for support in ("native","selected")} for side,gen in (("SOURCE",generated["SOURCE"]),("candidate",generated["last1500"]))}
                        if mapping is None:mapping=position.native_mapping(rows["SOURCE"]["native"],shape)
                        selected_target=position.feature(shape,position.sparse_raster(rows["SOURCE"]["selected"]["truth_model"],raster,shape),queries)
                        native_target=position.feature(shape,position.native_raster(rows["SOURCE"]["native"]["truth_model"],mapping),queries)
                        models={}
                        for side in ("SOURCE","candidate"):
                            selected,native=rows[side]["selected"],rows[side]["native"]
                            engine.verify_selected_reference(native,selected,torch.tensor(panel["query_indices"]))
                            state,groups=state_triplet(families["global_distribution"],core["state_bank"],selected["members_model"],selected["truth_model"],selected["native_masses"],return_groups=True)
                            if not np.isclose(state[2],assessment["per_condition_scores"][side][i]["state"],rtol=2e-5,atol=1e-7):
                                raise ValueError("direct TEST State does not reproduce frozen score")
                            sparse=[position.sparse_raster(x,raster,shape) for x in selected["members_model"]]
                            dense=[position.native_raster(x,mapping) for x in native["members_model"]]
                            sv=position.feature_triplet(shape,sparse,None,queries,weights,target_features=selected_target)
                            nv=position.feature_triplet(shape,dense,None,queries,weights,target_features=native_target)
                            ph=position.historical_ph(assessment["per_condition_scores"][side][i])
                            models[side]=dict(state=state,state_groups=groups,**position.pack_components(ph,sv,nv,shape.position.unit))
                        records.append({"sample_id": sid,"models": models})
                write(companions,{"status": "completed","split": "test","members": 4,"sample_ids": panel["sample_ids"],"records": records,
                    "position_fit": fit_ref,"location_unit": shape.position.unit,"query_batches": [str(x) for x in batches],
                    "authorization": admitted["authorization"],"test_locked": False})
            finally:
                if dataset is not None:dataset.close()
        companion=load(companions)
        task_dir=cpu_root/"tasks"
        if not (task_dir/"tasks.json").exists():
            release=args.attempt/"task_release.json"
            if not release.exists():write(release,{"schema": "car_round7_task_release_v1","status": "sealed","split": "test",
                "child_checkpoint_sha256": plan["fixed_checkpoint"]["sha256"],"child_native_receipt_sha256": generated["last1500"]["banks"]["native"]["sha256"],
                "reason": "Explicit fixed-terminal TEST100 authorization; no checkpoint selection.","authorization": admitted["authorization"],"test_locked": False})
            engine.tasks(argparse.Namespace(spec=args.attempt/"candidate_spec.json",child_native=checked(generated["last1500"]["banks"]["native"]),
                decision=release,threads=2,output=task_dir),spec,panel,source)
            truthful_outputs(task_dir,admitted["authorization"])
        truthful_outputs(cpu_root,admitted["authorization"])
        tasks=load(task_dir/"tasks.json")
        endpoint={"assessment": assessment,"decomposition": decomposition,"relation": companion,"position": companion}
        families,factors=family_arrays(endpoint);components=component_arrays(endpoint)
        rng=np.random.default_rng(6042026);paired=rng.integers(0,100,size=(2000,100))
        draw=np.random.default_rng(6042026).integers(0,10,size=(2000,10))
        blocks=np.arange(100).reshape(10,10)[draw].reshape(2000,100)
        def metrics(indices):
            summary={"families": {name:_triplet_summary(a,families["candidate"][name],indices) for name,a in families["SOURCE"].items()},"components": {}}
            for group,items in components["SOURCE"].items():
                summary["components"][group]={name:_triplet_summary(a,components["candidate"][group][name],indices) for name,a in items.items()}
            summary["components"]["State groups"]={name:_triplet_summary(np.asarray([row["models"]["SOURCE"]["state_groups"][name] for row in companion["records"]]),np.asarray([row["models"]["candidate"]["state_groups"][name] for row in companion["records"]]),indices) for name in ("marginal","mixed")}
            return summary
        summary=metrics(paired);temporal=metrics(blocks)
        field=field_metrics(assessment,paired,blocks)
        summary["field"]=field
        task_summary={}
        for name in ("event","regional"):
            a=np.asarray([x[name+"_score"] for x in tasks["rows"]["SOURCE"]]);b=np.asarray([x[name+"_score"] for x in tasks["rows"]["candidate"]]);unit=spec["task_normalizers"][name]
            task_summary[name]={"source_mean_raw": float(a.mean()),"candidate_mean_raw": float(b.mean()),"normalizer": unit,
                "candidate_minus_source_normalized": {"paired_conditions": paired_interval((b-a)/unit,paired),"ten_block": paired_interval((b-a)/unit,blocks)}}
        write(result_path,{"schema": "car_round11_fixed_test_readout_v1","status": "completed","authorization": admitted["authorization"],"test_locked": False,
            "checkpoint_selection": False,"learning_authorized": False,"fixed_endpoint": {"arm": ARM,"epoch": 1500,"checkpoint": plan["fixed_checkpoint"]},
            "split": "test","members": 4,"panel": plan["panel"],"sample_ids": panel["sample_ids"],"field_order": source["field_order"],"field_units": spec["field_units"],"physical_mask": spec["physical_mask"],
            "banks": {"SOURCE":generated["SOURCE"]["banks"],"candidate":generated["last1500"]["banks"]},"metrics": summary,"block_sensitivity": temporal,"tasks": task_summary,
            "all_field_member_rmse_guard_pass": all(row["member_rmse_point_pass"] for row in field),"member_rmse_point_limit": 1.05,"equivalent_member_mse_limit": 1.05**2,
            "scale_aggregation_factors": factors,"inputs": {"spec": ref(args.attempt/"candidate_spec.json"),"assessment": ref(scored/"assessment.json"),"decomposition": ref(scored/"decomposition.json"),"companions": ref(companions),"tasks": ref(task_dir/"tasks.json"),"position_fit": fit_ref},
            "interpretation": "One fixed-terminal TEST100 comparison; coherence primary, pooled-member RMSE guard only. TRAIN-fitted definitions reused; no fitting, checkpoint selection or additional inference in CPU scoring."})
        timer.update(status="completed",readout=ref(result_path))
    except BaseException as error:
        timer.update(error_type=type(error).__name__,error=str(error));raise
    finally:
        timer.update(end_unix=time.time(),wall_seconds=time.time()-began,cpu_seconds=time.process_time()-cpu)
        truthful_outputs(cpu_root,admitted["authorization"])
        timer["covers"]=[ref(p) for p in cpu_root.rglob("receipt.json") if p.resolve() not in before]
        write(timer_path,timer)
        print(timer_path,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest="command",required=True)
    for name in ("prepare","generate","score"):
        p=sub.add_parser(name);p.add_argument("--authorization",type=Path,required=True);p.add_argument("--attempt",type=Path,required=True)
        if name=="prepare":p.add_argument("--campaign",type=Path,required=True)
        elif name=="generate":p.add_argument("--role",choices=("SOURCE","last1500"),required=True);p.add_argument("--device",required=True)
        else:
            p.add_argument("--threads",type=int,default=2)
            p.add_argument("--cpu-attempt",default="CPU_Score_v1")
            p.add_argument("--recovery-reason",help="Explicit diagnosis for CPU-only recovery; use a new --cpu-attempt after partial scoring")
    args=parser.parse_args()
    if args.command=="score":
        import fcntl
        with (args.attempt/"cpu_score.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            score(args)
    else:{"prepare":prepare,"generate":generate}[args.command](args)


if __name__=="__main__":main()
