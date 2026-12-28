"""Factor the native Coverage CQ velocity around its static spatial inputs."""

import torch
from torch.nn import functional as F


class StaticVelocity:
    """Named pieces of the original CQ velocity, shared across times and draws."""

    def __init__(self, backbone, coords, query, condition, times):
        self.backbone = backbone
        encoder = backbone.cq_point_encoder
        first = encoder[0]
        pos = query["coord_feat"]
        self.input_constant = F.linear(pos, first.weight[:, : pos.shape[-1]], first.bias)
        self.input_dynamic = first.weight[:, pos.shape[-1] :]
        self.num_sites = coords.shape[1]
        self.global_query = condition["global_q"]
        self.global_term = (backbone.cq_global_scale * self.global_query).unsqueeze(1)
        self.local_term = backbone.cq_local_scale * backbone.cq_local_proj(query["local_cond"])
        self.readout_term = backbone.cq_readout_scale * query["query_global"]
        coarse_scale, coarse_shift = backbone.cq_coarse_film(self.global_query).chunk(2, dim=-1)
        self.coarse_scale = (1.0 + coarse_scale.tanh()).unsqueeze(1)
        self.coarse_shift = coarse_shift.unsqueeze(1)
        films = backbone.cq_timestep_film(
            backbone.cq_timestep_mlp(backbone._cq_timestep_embedding(times[:-1]))
        ).chunk(2, dim=-1)
        self.time_gain, self.time_shift = 1.0 + films[0], films[1]

        first_head = backbone.cq_head[0]
        features = query["raw_measurement_support"]
        query_dim = backbone.cq_query_dim
        self.head_constant = F.linear(features, first_head.weight[:, query_dim:], first_head.bias)
        self.head_dynamic = first_head.weight[:, :query_dim]

    def __call__(self, index, time, state):
        backbone = self.backbone
        time_feature = time[None, :, None, None].expand(state.shape[0], -1, self.num_sites, 1)
        dynamic = F.linear(torch.cat((state, time_feature), dim=-1), self.input_dynamic)
        point = dynamic + self.input_constant
        point = backbone.cq_point_encoder[1:](point)
        point = point * self.time_gain[index] + self.time_shift[index]
        head = backbone.cq_fusion_norm(
            point + self.global_term + self.local_term + self.readout_term
        )
        residual = F.linear(head, self.head_dynamic) + self.head_constant
        residual = backbone.cq_head[1:](residual)
        coarse = backbone.cq_coarse_head(point * self.coarse_scale + self.coarse_shift)
        return backbone.cq_coarse_scale * coarse + residual


def integrate_points(
    model,
    coords,
    query,
    condition,
    times,
    initial,
    values,
    mask,
    observed,
    target,
    strength,
    schedule_power,
):
    """Euler point dynamics for one differentiable query tape."""
    from phycoflow_reconstruction.coherence.observation import guide_endpoint_velocity

    velocity = StaticVelocity(model.model, coords, query, condition, times)
    state = torch.stack(initial)
    for index in range(len(times) - 1):
        time = times[index].expand(state.shape[1])
        learned = model._limit_rollout_velocity(velocity(index, time, state))
        drift = guide_endpoint_velocity(
            state,
            learned,
            time,
            values,
            mask,
            strength=strength,
            schedule_power=schedule_power,
        )
        state = state + (times[index + 1] - times[index]) * drift
    return tuple(torch.where(observed, target, state).unbind(0))
