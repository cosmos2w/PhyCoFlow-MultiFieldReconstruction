#!/usr/bin/env python3
"""Calibrate the PH/location mixture on 13 matched SOURCE TRAIN batches.

One shared J2 endpoint per batch and exactly two full-parameter VJPs. This is
calibration only: no optimizer, VALIDATION, TEST or production state is touched.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(CODE / 'src'), str(CODE)]
import torch
import yaml

from phycoflow_reconstruction.data.physical_measure import batch_measure_context
from phycoflow_reconstruction.data.training_batches import build_training_batch_source
from phycoflow_reconstruction.evaluation.adaptive_campaign import atomic_json, digest
from phycoflow_reconstruction.training.post_training import _conditional_draw_seed, _without_target
from phycoflow_reconstruction.training.rollout import (
    differentiable_reconstruction,
    subset_query_batch,
)
from phycoflow_reconstruction.training.scalable_fitting import _digest
from phycoflow_reconstruction.training.scalable_prefit import attach_position_artifact
from phycoflow_reconstruction.training.scalable_runtime import ScalableRuntime
from scripts.qualification.car_round7_executor import configure_backend
from scripts.qualification.car_round7_training_reference import load_context


def ref(path):
    path = Path(path).resolve(strict=True)
    return {'path': str(path), 'sha256': digest(path)}


def flat_gradient(value, parameters, *, retain_graph):
    gradients = torch.autograd.grad(value, parameters, retain_graph=retain_graph, allow_unused=True)
    missing = sum(g is None for g in gradients)
    flat = torch.cat([(torch.zeros_like(p) if g is None else g).detach().reshape(-1).cpu()
                      for p, g in zip(parameters, gradients, strict=True)]).double()
    nonfinite = int((~torch.isfinite(flat)).sum())
    return flat, missing, nonfinite


def run(args):
    if not os.environ.get('CAR_ROUND10_LEASE_TOKEN') or args.device.type != 'cuda':
        raise ValueError('Round 10 preparation lease and runtime CUDA device are required')
    cfg0 = yaml.safe_load(args.config.read_text())
    backend = configure_backend(cfg0)
    torch.manual_seed(47)
    if (cfg0['coherence']['family_balance']['mode'] != 'none'
            or float(cfg0['coherence']['families']['topology']['weight']) != 1.0
            or float(cfg0['objectives']['coherence']['weight']) != 1.0):
        raise ValueError('calibration requires the declared unrescaled Shape family')
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.time()
    result = {'schema': 'car_round10_alpha_calibration_v1', 'status': 'failed',
        'config': ref(args.config), 'test_locked': True, 'start_unix': start,
        'lease_token': os.environ['CAR_ROUND10_LEASE_TOKEN'], 'device': str(args.device),
        'device_name': torch.cuda.get_device_name(args.device), 'backend': backend,
        'definition': 'condition-weighted mean batch parameter-gradient norm; no optimizer actions',
        'rng_scope': 'dedicated calibration process; production workers seed their own independent RNG streams',
        'sample_count': 0, 'batch_sizes': [], 'parameter_vjp_count': 0, 'zero_gradient_batches': {},
        'nonfinite_gradient_batches': {}, 'batch_records': []}
    source = dataset = None
    try:
        torch.set_num_threads(4)
        cfg, model, dataset, metadata, identity, panel, initial = load_context(args.config, args.output, args.device)
        initial_hash = _digest(model.state_dict())
        settings = cfg['coherence']['scalable_anchored_coherence']
        artifacts = attach_position_artifact(initial.artifacts, settings['position_artifact'])
        runtime = ScalableRuntime(artifacts, initial.families, steps_per_epoch=12,
            expected_provenance=artifacts['provenance'], seed=int(cfg['runtime']['seed'])+800048,
            scoring_mode='conditional', allocation_mode='uniform',
            uniform_epochs=int(settings.get('allocation', {}).get('uniform_epochs', 0)),
            condition_query_groups=int(settings.get('condition_query_groups', 1)),
            scale_objective=settings.get('scale_objective', 'composite'),
            scale_joint_kappa=settings.get('scale_joint_kappa', 1.0),
            shape_mixture=settings['shape_mixture'])
        runtime.calibration.load_prefit(json.loads(Path(settings['common_prefit']['path']).read_text()))
        refpath = Path(cfg['optimization']['multitask']['fidelity_budget']['reference_artifact']['path'])
        if digest(refpath) != cfg['optimization']['multitask']['fidelity_budget']['reference_artifact']['sha256']:
            raise ValueError('training reference changed')
        reference = json.loads(refpath.read_text())['risk_reference_panel']
        draw_ref = reference['draw_manifest']
        if digest(Path(draw_ref['path'])) != draw_ref['sha256']:
            raise ValueError('training reference draw manifest changed')
        draws = [json.loads(line) for line in Path(draw_ref['path']).read_text().splitlines() if line.strip()]
        if (len(draws) != 13 or reference['sample_count'] != 800 or reference['members'] != 2
                or panel['sample_ids'] != reference['sample_ids']
                or panel['sample_indices'] != reference['sample_indices']):
            raise ValueError('the original ordered TRAIN800/J2 panel and manifest are required')
        indices = panel['sample_indices']
        source = build_training_batch_source(dataset, [indices[i:i+64] for i in range(0, 800, 64)],
                                            cfg, query_points=4096, device=args.device, start_step=0)
        params = [p for p in model.parameters() if p.requires_grad]
        if not params:
            raise ValueError('no trainable parameters selected')
        totals = {'ph': 0., 'position': 0.}
        zero = {'ph': 0, 'position': 0}
        invalid = {'ph': 0, 'position': 0}
        cursor = 0
        with (args.output / 'batches.jsonl').open('x') as stream:
            for index, batch in enumerate(source):
                if time.time() >= float(os.environ['CAR_ROUND10_LEASE_STOP_AT']):
                    raise TimeoutError('calibration paused before lease cleanup')
                count = len(batch.sample_ids)
                expected = draws[index]
                if (list(batch.sample_ids) != panel['sample_ids'][cursor:cursor+count]
                        or expected['sample_ids'] != list(batch.sample_ids) or expected['count'] != count):
                    raise ValueError('TRAIN800 order or original draw manifest differs')
                runtime.begin_step(index)
                seed = int(cfg['runtime']['seed']) + 1_000_003 + index
                if seed != expected['rollout_seed'] or expected['query_step'] != index:
                    raise ValueError('original per-batch draw seed differs')
                generator = torch.Generator(device=args.device).manual_seed(seed)
                selected = subset_query_batch(batch, 4096, generator=generator)
                selected_hash = _digest(selected.metadata['query_indices'])
                state_hash = hashlib.sha256(generator.get_state().cpu().numpy().tobytes()).hexdigest()
                if selected_hash != expected['selected_sha256'] or state_hash != expected['first_member_generator_state_sha256']:
                    raise ValueError('selected support or first member RNG differs from the training reference')
                model_batch = _without_target(selected)
                members = []
                for member in range(2):
                    member_generator = generator if member == 0 else torch.Generator(device=args.device).manual_seed(
                        _conditional_draw_seed(seed, member))
                    members.append(differentiable_reconstruction(model, model_batch,
                        steps=int(cfg['rollout']['steps']), solver=cfg['rollout']['solver'],
                        generator=member_generator, observation_config=dict(cfg['observation_consistency'])))
                context = {'sample_ids': selected.sample_ids, 'reference_ids': selected.sample_ids,
                    **batch_measure_context(selected), 'conditional_draws': (members[1],),
                    '_shape_capture_unweighted_components': True}
                score, _, _ = runtime._score('topology', runtime.families['topology'], members[0],
                    selected.target_fields, selected.query_coords, context, runtime.batch)
                components = score.diagnostics['shape_unweighted_component_tensors']
                family_weight = float(getattr(runtime.families['topology'], 'family_weight', 1.0))
                ph, ph_missing, ph_invalid = flat_gradient(components['ph']*family_weight, params, retain_graph=True)
                result['parameter_vjp_count'] += 1
                location, loc_missing, loc_invalid = flat_gradient(components['position']*family_weight, params, retain_graph=False)
                result['parameter_vjp_count'] += 1
                norms = {'ph': float(ph.norm()), 'position': float(location.norm())}
                for key, bad in (('ph', ph_invalid), ('position', loc_invalid)):
                    zero[key] += norms[key] == 0
                    invalid[key] += bad > 0 or not math.isfinite(norms[key])
                cosine = float(torch.dot(ph, location)/(norms['ph']*norms['position'])) if all(
                    math.isfinite(v) and v > 0 for v in norms.values()) else None
                row = {'batch': index, 'count': count, 'sample_ids': list(batch.sample_ids), 'rollout_seed': seed,
                    'query_step': index, 'selected_sha256': selected_hash, 'first_member_generator_state_sha256': state_hash,
                    'ph_value': float(components['ph'].detach()), 'normalized_position_value': float(components['position'].detach()),
                    'ph_parameter_gradient_norm': norms['ph'], 'position_parameter_gradient_norm': norms['position'],
                    'gradient_cosine': cosine, 'unused_parameter_tensors': {'ph': ph_missing, 'position': loc_missing},
                    'nonfinite_gradient_elements': {'ph': ph_invalid, 'position': loc_invalid}}
                result['zero_gradient_batches'] = dict(zero)
                result['nonfinite_gradient_batches'] = dict(invalid)
                if ph_invalid or loc_invalid or not all(math.isfinite(v) for v in norms.values()):
                    raise ValueError('nonfinite parameter gradient; preserve calibration attempt for diagnosis')
                stream.write(json.dumps(row, allow_nan=False)+'\n')
                stream.flush()
                result['batch_records'].append(row)
                for key in totals:
                    totals[key] += count*norms[key]
                result['batch_sizes'].append(count)
                cursor += count
                result['sample_count'] = cursor
                # The fixed uniform sampler's cursor follows successful-action
                # query draws; no optimizer action or Scale score is required.
                runtime.difficulties = {name: {'self': {}, 'pair': {}}
                                        for name in ('topology', 'multiscale_spectrum')}
                runtime.finish_step(True)
                del members, selected, score, components, ph, location
        if cursor != 800 or result['batch_sizes'] != [64]*12+[32] or result['parameter_vjp_count'] != 26:
            raise ValueError('complete 13-batch TRAIN800 and 26 parameter VJPs are required')
        means = {key: value/800 for key, value in totals.items()}
        if any(not math.isfinite(v) or v <= 0 for v in means.values()):
            raise ValueError('zero or nonfinite mean norm; diagnose and decide a named alternative')
        if _digest(model.state_dict()) != initial_hash:
            raise ValueError('calibration changed SOURCE parameters or buffers')
        alpha = min(1., .25*means['ph']/means['position'])
        torch.cuda.synchronize(args.device)
        result.update(status='completed', alpha=alpha, mean_ph_parameter_gradient_norm=means['ph'],
            mean_position_parameter_gradient_norm=means['position'], zero_gradient_batches=zero,
            nonfinite_gradient_batches=invalid, source_identity=identity,
            source_materialized_sha256=metadata['materialized_view_sha256'], source_parameter_buffer_sha256=initial_hash,
            reference=ref(refpath), draw_manifest=draw_ref, source_panel=ref(settings['common_core']['source_panel_path']),
            position_observer=settings['position_artifact'], batch_file=ref(args.output/'batches.jsonl'),
            peak_allocated_bytes=torch.cuda.max_memory_allocated(args.device),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(args.device))
    except BaseException as exc:
        result.update(error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        if source is not None:
            source.close()
        if dataset is not None:
            dataset.close()
        result.update(end_unix=time.time(), wall_seconds=time.time()-start)
        atomic_json(args.output/'receipt.json', result)
    print(args.output/'receipt.json', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', type=torch.device, required=True)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
