"""Bound Coverage FFM activation memory while sharing each replay across gradient rows."""

from dataclasses import dataclass

import torch

from phycoflow_reconstruction.coherence.observation import guide_endpoint_velocity, smooth_maps
from phycoflow_reconstruction.contracts import ObservationBatch
from phycoflow_reconstruction.evaluation.fixed_groups import slice_observation_batch

from ..core.portable_core import batched_gather_2d
from .coverage_velocity import integrate_points


@dataclass(frozen=True)
class BlockInputs:
    batch: ObservationBatch
    conditions: slice
    geometry: tuple
    initial: tuple
    maps: tuple
    observed: tuple


def _clamp_lookup(batch, fields):
    """Resolve the original last observation at each native point/field pair."""
    b, n = batch.query_coords.shape[:2]
    points = batch.obs_indices
    valid = batch.obs_valid_mask & (points >= 0) & (points < n)
    locations = (points * fields + batch.obs_field_ids).masked_fill(~valid, 0)
    order = torch.arange(1, points.shape[1] + 1, device=points.device).expand_as(points)
    latest = points.new_zeros(b, n * fields).scatter_reduce_(
        1, locations, order.masked_fill(~valid, 0), reduce="amax"
    )
    values = batch.obs_values[..., 0].gather(1, (latest - 1).clamp_min(0))
    return latest.reshape(b, n, fields) > 0, values.reshape(b, n, fields)


def _local_cq(backbone, geometry, condition, dense):
    if not dense:
        return backbone._aggregate_topk_from_geometry(*geometry, condition)
    d2, index, valid = geometry
    sigma = backbone.log_rbf_sigma.exp().clamp_min(1e-6)
    logits = -d2 / (2 * sigma**2 + 1e-12)
    importance = batched_gather_2d(condition["sensor_importance_bias"], index)
    logits = logits + backbone.sensor_importance_scale * importance
    weights = logits.masked_fill(~valid, -1e9).softmax(dim=-1)
    sensors = condition["refined_sensor_feat"]
    # Each KeOps K-min row contains distinct source indices. The matrix
    # product applies the same weights without a [B, Q, K, channels] gather.
    matrix = weights.new_zeros(*weights.shape[:2], sensors.shape[1]).scatter(2, index, weights)
    return torch.bmm(matrix, sensors)


def _raw_coverage(backbone, geometry, condition):
    """Retain the analytic sigma derivative of the fixed sensor interpolation."""
    d2, index, valid = geometry
    parameter = backbone.log_rbf_sigma
    with torch.no_grad():
        raw = backbone._cq_measurement_support_from_geometry(*geometry, condition)
        values = batched_gather_2d(condition["raw_obs_values"][..., 0], index).masked_fill(
            ~valid, 0
        )
        fields = (
            batched_gather_2d(condition["raw_obs_field_ids"], index).masked_fill(~valid, 0).long()
        )
        distances = d2.masked_fill(~valid, 0)
        sigma = parameter.exp().clamp_min(1e-6)
        kernel_width = 2 * sigma.square() + 1e-12
        logits = (-distances / kernel_width).masked_fill(~valid, -torch.inf)
        mean = raw[..., : backbone.n_fields]
        maxima = mean.new_full(mean.shape, -torch.inf).scatter_reduce(
            2, fields, logits, reduce="amax"
        )
        weights = (logits - maxima.masked_fill(~torch.isfinite(maxima), 0).gather(2, fields)).exp()
        denom = mean.new_zeros(mean.shape).scatter_add(2, fields, weights).clamp_min(1.0)
        residuals = weights * (values - mean.gather(2, fields)) * distances
        numerator_derivative = mean.new_zeros(mean.shape).scatter_add(2, fields, residuals)
        gain = 4 * sigma.square() / kernel_width.square() * (parameter.exp() >= 1e-6)
        derivative = numerator_derivative / denom * gain
    measurement = mean + (parameter - parameter.detach()) * derivative
    return torch.cat((measurement, raw[..., backbone.n_fields :]), dim=-1)


def prepare_coverage(model, batch, config, *, draws, generator, member_seed, boundary):
    """Use complete ordered query sets only. Other profiles retain native autograd."""
    core = model.model
    obs = config["observation_consistency"]
    coords = batch.query_coords
    ids = batch.metadata.get("query_indices")
    budget = config.get("optimization", {}).get("multitask", {}).get("fidelity_budget", {})
    if not (
        boundary is not None
        and draws == 2
        and not model.training
        and coords.is_cuda
        and coords.dtype == torch.float32
        and not torch.is_autocast_enabled()
        and model.supports_condition_chunking
        and batch.obs_coords.shape[1] > 0
        and not budget.get("rotating_complement")
        and config.get("trainable", {}).get("scope", "full_model") == "full_model"
        and core._use_keops()
        and core.gather_mode == "topk_rbf_glres"
        and core.learnable_rbf_sigma
        and core.cq_geometric_coverage_enabled
        and not core.cq_measurement_support_normalize
        and core.cq_readout_mode == "lowrank"
        and core.cq_time_conditioning == "sinusoidal_film"
        and core.cq_fusion_mode == "additive"
        and config["rollout"]["solver"] == "euler"
        and config["rollout"]["steps"] in (4, 8)
        and obs.get("mode") == "endpoint_smooth"
        and obs.get("final_clamp", True)
        and batch.obs_indices is not None
        and isinstance(ids, torch.Tensor)
        and torch.equal(
            ids, torch.arange(coords.shape[1], device=coords.device).expand(coords.shape[:2])
        )
        and not any(v.requires_grad for v in (coords, batch.obs_coords, batch.obs_values))
    ):
        return None
    model._validate_batch(batch, require_target=False)
    weights = tuple(
        model.sample_rff_weights(
            coords,
            generator=generator
            if i == 0
            else torch.Generator(device=coords.device).manual_seed(
                member_seed(generator.initial_seed(), i)
            ),
        )
        for i in range(draws)
    )
    replay = CoverageReplay(model, batch, weights, config)
    boundary.parameter_rows = replay.parameter_rows
    return replay.predictions


class CoverageReplay:
    """One action owns the original full-batch noise and geometry for both model views."""

    def __init__(self, model, batch, weights, config):
        self.model = model
        self.weights = weights
        self.observation = config["observation_consistency"]
        self.sites = model.reconstruction_query_chunk_size
        self.prepared = []
        backbone = model.model
        chunk_size = getattr(model, "rollout_condition_chunk_size", None) or 4
        with torch.no_grad():
            for start in range(0, len(batch.sample_ids), chunk_size):
                conditions = slice(start, min(start + chunk_size, len(batch.sample_ids)))
                group = slice_observation_batch(batch, conditions.start, conditions.stop)
                coords = group.query_coords
                features = model.prior._features(coords)
                initial = tuple(
                    torch.einsum("bnf,bcf->bnc", features, draw[conditions]) for draw in weights
                )
                maps = smooth_maps(
                    group,
                    model.num_fields,
                    sigma=float(self.observation.get("sigma", 0.05)),
                    chunk_size=int(self.observation.get("chunk_size", 4096)),
                )
                count = min(backbone.gather_topk, group.obs_coords.shape[1])
                d2, indices, _, _, valid = backbone._get_topk_neighbors(
                    coords,
                    group.obs_coords,
                    None,
                    group.obs_valid_mask,
                    count,
                    return_features=False,
                )
                self.prepared.append(
                    BlockInputs(
                        group,
                        conditions,
                        (d2, indices, valid),
                        initial,
                        maps,
                        _clamp_lookup(group, model.num_fields),
                    )
                )
        self.times = torch.linspace(
            0,
            1,
            config["rollout"]["steps"] + 1,
            device=batch.query_coords.device,
            dtype=batch.query_coords.dtype,
        )

    def queries(self, group):
        for start in range(0, group.batch.query_coords.shape[1], self.sites):
            yield slice(start, start + self.sites)

    @staticmethod
    def condition(model, group):
        batch = group.batch
        return model.model.prepare_condition_context(
            batch.obs_coords,
            batch.obs_values,
            batch.obs_valid_mask,
            batch.obs_field_ids,
        )

    def integrate(self, model, group, condition, sites, *, canonical=False):
        backbone = model.model
        coords = group.batch.query_coords[:, sites]
        geometry = tuple(x[:, sites] for x in group.geometry)
        coord_feat = backbone.pos_enc(coords) if backbone.pos_enc is not None else coords
        query = {
            "coord_feat": coord_feat,
            "raw_measurement_support": (
                _raw_coverage(backbone, geometry, condition)
                if not canonical
                else backbone._cq_measurement_support_from_geometry(*geometry, condition)
            ),
            "local_cond": _local_cq(backbone, geometry, condition, not canonical),
            # Preserve the native readout reduction order for small Shape gradients.
            "query_global": backbone._cq_readout_chunked(coord_feat, condition),
        }
        values, mask = (x[:, sites] for x in group.maps)
        observed, target = (x[:, sites] for x in group.observed)
        if not canonical:
            return integrate_points(
                model,
                coords,
                query,
                condition,
                self.times,
                tuple(state[:, sites] for state in group.initial),
                values,
                mask,
                observed,
                target,
                float(self.observation.get("strength", 1.0)),
                float(self.observation.get("schedule_power", 2.0)),
            )
        members = []
        for state in group.initial:
            state = state[:, sites]
            for step in range(len(self.times) - 1):
                time = self.times[step].expand(state.shape[0])
                learned = backbone.forward_query_chunk(time, state, coords, condition, query)
                velocity = guide_endpoint_velocity(
                    state,
                    model._limit_rollout_velocity(learned),
                    time,
                    values,
                    mask,
                    strength=float(self.observation.get("strength", 1.0)),
                    schedule_power=float(self.observation.get("schedule_power", 2.0)),
                )
                state = state + (self.times[step + 1] - self.times[step]) * velocity
            members.append(torch.where(observed, target, state))
        return tuple(members)

    @torch.no_grad()
    def predictions(self, model):
        outputs = [[] for _ in self.weights]

        live = self.model is model
        if not live and not all(
            torch.equal(a, b)
            for a, b in zip(
                model.prior.state_dict().values(),
                self.model.prior.state_dict().values(),
                strict=True,
            )
        ):
            raise ValueError("paired Coverage models require identical RFF transforms")
        for group in self.prepared:
            # Match the reference attention dispatch for the live condition encoder.
            with torch.set_grad_enabled(live):
                condition = self.condition(model, group)
            condition = {key: value.detach() for key, value in condition.items()}
            members = self.integrate(model, group, condition, slice(None), canonical=True)
            for target, member in zip(outputs, members, strict=True):
                target.append(member)
        return tuple(torch.cat(parts).requires_grad_(live) for parts in outputs)

    def parameter_rows(self, cotangents, parameters):
        """Propagate each block into condition leaves, then reverse the encoder once per row."""
        count = len(cotangents)
        accum = [p.new_zeros((count, *p.shape)) for p in parameters]
        for group in self.prepared:
            condition = self.condition(self.model, group)
            keys = [key for key, value in condition.items() if value.requires_grad]
            live = [condition[key] for key in keys]
            leaves = [x.detach().requires_grad_() for x in live]
            detached = {**condition, **dict(zip(keys, leaves, strict=True))}
            condition_accum = [x.new_zeros((count, *x.shape)) for x in leaves]
            for sites in self.queries(group):
                outputs = self.integrate(self.model, group, detached, sites)
                for index, row in enumerate(cotangents):
                    seeds = [
                        torch.zeros_like(value) if seed is None else seed[group.conditions, sites]
                        for seed, value in zip(row, outputs, strict=True)
                    ]
                    gradients = torch.autograd.grad(
                        outputs,
                        [*parameters, *leaves],
                        grad_outputs=seeds,
                        allow_unused=True,
                        retain_graph=index + 1 < count,
                    )
                    for total, gradient in zip([*accum, *condition_accum], gradients, strict=True):
                        if gradient is not None:
                            total[index].add_(gradient)
            if live:
                for index in range(count):
                    gradients = torch.autograd.grad(
                        live,
                        parameters,
                        grad_outputs=[a[index] for a in condition_accum],
                        allow_unused=True,
                        retain_graph=index + 1 < count,
                    )
                    for total, gradient in zip(accum, gradients, strict=True):
                        if gradient is not None:
                            total[index].add_(gradient)
        return torch.cat([row.reshape(count, -1) for row in accum], dim=1)
