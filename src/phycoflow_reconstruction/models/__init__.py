"""Model registry and config-driven construction for all Phase-4 adapters."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import fields
from typing import Any

from ..contracts import DataSpec
from ..registry import MODEL_REGISTRY
from .deterministic import (
    CoordinateMLP,
    MLPRBFRegressor,
    PINNRegressor,
    SenseiverRegressor,
    SparseDeepONet,
    VoronoiCNNRegressor,
)
from .flows import GLRbfCQ, PointCloudFFM
from .generative import DiffusionPDEModel, DiffusionReconstruct, LatentFlowModel
from .generative.diffusion_reconstruct import DiffusionReconstructSettings
from .operators import GeoFNORegressor, MIMONetOperator


def _register_defaults() -> None:
    if MODEL_REGISTRY.names():
        return
    MODEL_REGISTRY.register(
        "coordinate_mlp",
        CoordinateMLP,
        metadata={
            "family": "deterministic_point",
            "license": "project-local",
            "stages": ("base_training",),
        },
    )
    MODEL_REGISTRY.register(
        "mlp_rbf",
        MLPRBFRegressor,
        metadata={
            "family": "deterministic_point",
            "license": "project-local",
            "stages": ("base_training",),
        },
    )
    MODEL_REGISTRY.register(
        "pinn",
        PINNRegressor,
        metadata={
            "family": "physics_informed",
            "requires_physics": True,
            "license": "project-local",
            "upstream_reference": "https://github.com/lululxvi/deepxde",
            "stages": ("direct_physics",),
        },
    )
    MODEL_REGISTRY.register(
        "deeponet",
        SparseDeepONet,
        metadata={
            "family": "deterministic_point",
            "license": "project-local",
            "upstream_reference": "https://github.com/lululxvi/deepxde",
            "stages": ("base_training",),
        },
    )
    MODEL_REGISTRY.register(
        "senseiver",
        SenseiverRegressor,
        metadata={
            "family": "deterministic_point",
            "license": "project-local clean-room",
            "upstream_reference": "https://github.com/OrchardLANL/Senseiver",
            "stages": ("base_training",),
        },
    )
    MODEL_REGISTRY.register(
        "voronoi_cnn",
        VoronoiCNNRegressor,
        metadata={
            "family": "deterministic_grid",
            "license": "project-local",
            "upstream_reference": "https://doi.org/10.1038/s42256-021-00402-2",
            "upstream_code": "https://github.com/kfukami/Voronoi-CNN",
            "stages": ("base_training", "post_training"),
        },
    )
    MODEL_REGISTRY.register(
        "geofno",
        GeoFNORegressor,
        metadata={
            "family": "deterministic_operator",
            "optional_dependency": "neuraloperator==2.0.0",
            "dependency_license": "MIT",
            "stages": ("base_training",),
        },
    )
    MODEL_REGISTRY.register(
        "mimonet",
        MIMONetOperator,
        metadata={
            "family": "deterministic_operator",
            "license": "MIT",
            "upstream_reference": "https://zenodo.org/records/21986357",
            "upstream_code": "https://github.com/kkazuma19/MIMONet",
            "stages": ("base_training", "post_training"),
        },
    )
    MODEL_REGISTRY.register(
        "diffusion_pde",
        DiffusionPDEModel,
        metadata={
            "family": "grid_generative",
            "license": "project-local clean-room",
            "upstream_reference": "https://github.com/generativepde/DiffusionPDE",
            "stages": ("base_training",),
        },
    )
    MODEL_REGISTRY.register(
        "diffusion_reconstruct",
        DiffusionReconstruct,
        metadata={
            "family": "grid_generative",
            "license": "Apache-2.0",
            "upstream_reference": "https://doi.org/10.1016/j.cma.2024.117623",
            "upstream_code": "https://github.com/tonyzyl/DiffusionReconstruct/tree/36ae40fe2f72507ac2a9d0625d3ac5752e6cde01",
            "optional_dependency": "phycoflow-reconstruction[diffusion-reconstruct]",
            "stages": ("base_training",),
        },
    )
    MODEL_REGISTRY.register(
        "latent_fm",
        LatentFlowModel,
        metadata={
            "family": "latent_generative",
            "license": "project-local",
            "stages": ("base_training",),
        },
    )
    MODEL_REGISTRY.register(
        "pointcloud_ffm",
        PointCloudFFM,
        metadata={
            "family": "point_rectified_flow",
            "license": "project-local",
            "optional_dependency": "neuraloperator==2.0.0 for backbone=fno",
            "stages": ("base_training",),
        },
    )
    MODEL_REGISTRY.register(
        "gl_rbf_cq",
        GLRbfCQ,
        metadata={
            "family": "point_rectified_flow",
            "license": "project-local portable-core adapter",
            "stages": ("base_training", "post_training"),
            "public_model_name": "GL_rbf_CQ",
            "historical_backbone_name": "GL_rbf_ENH_CQ",
        },
    )


def build_model(config: Mapping[str, Any], data_spec: DataSpec, physics_provider: Any = None):
    _register_defaults()
    name = str(config["name"]).lower()
    common = {"num_fields": data_spec.num_fields}
    if name in {
        "coordinate_mlp",
        "mlp_rbf",
        "deeponet",
        "senseiver",
        "pinn",
        "pointcloud_ffm",
        "gl_rbf_cq",
        "mimonet",
        "latent_fm",
        "voronoi_cnn",
    }:
        common["coordinate_dim"] = data_spec.coordinate_dim
    if name == "mimonet":
        common["field_names"] = data_spec.field_names
    if name in {
        "voronoi_cnn",
        "geofno",
        "diffusion_pde",
        "diffusion_reconstruct",
        "latent_fm",
        "pointcloud_ffm",
        "gl_rbf_cq",
    }:
        common["logical_shape"] = data_spec.logical_shape

    allowed_by_model = {
        "coordinate_mlp": {"hidden_dim", "fourier_bands"},
        "mlp_rbf": {"hidden_dim", "rbf_sigma", "fourier_bands"},
        "pinn": {"hidden_dim", "fourier_bands", "physics_weight"},
        "deeponet": {"width", "basis_dim"},
        "senseiver": {"width", "num_latents", "heads", "depth"},
        "voronoi_cnn": {
            "hidden_channels", "layers", "embedding", "embedding_sensor_capacity",
            "embedding_hidden_dim",
        },
        "geofno": {"hidden_channels", "modes", "layers"},
        "mimonet": {
            "conditioning_fields",
            "sensor_capacities",
            "basis_dim",
            "branch_hidden_dim",
            "trunk_hidden_dim",
            "merge_type",
            "sensor_order",
        },
        "diffusion_pde": {
            "formulation",
            "backbone",
            "hidden_channels",
            "base_channels",
            "channel_multipliers",
            "num_res_blocks",
            "time_embed_dim",
            "attention_levels",
            "attention_heads",
            "dropout",
            "training_timesteps",
            "sigma_data", "sigma_min", "sigma_max", "rho", "p_mean", "p_std",
            "high_noise_fraction", "train_microbatch_size", "precision",
            "model_ema_enabled", "model_ema_decay", "model_ema_eval",
        },
        "diffusion_reconstruct": {item.name for item in fields(DiffusionReconstructSettings)},
        "latent_fm": {
            "latent_channels", "stage", "stage1_checkpoint", "stage1_checkpoint_sha256",
            "conditioning_mode", "condition_attention_width", "condition_attention_heads",
            "condition_query_stride", "native_velocity_limit",
        },
        "pointcloud_ffm": {
            "backbone",
            "prior",
            "hidden_dim",
            "latent_dim",
            "num_latents",
            "heads",
            "latent_blocks",
            "gather_topk",
            "rbf_sigma",
            "fno_hidden_channels",
            "query_chunk_size",
            "field_embedding_dim",
            "fourier_bands",
            "fourier_max_frequency",
            "rff_features",
            "rff_lengthscale",
        },
        "gl_rbf_cq": {
            "physical_field_transform",
            "data_query_points",
            "rollout_checkpointing",
            "rollout_context_cache",
            "rollout_velocity_limit",
            "backbone",
            "prior",
            "sigma_min",
            "rff_features",
            "rff_lengthscale",
            "hidden_dim",
            "cond_dim",
            "field_embed_dim",
            "field_embedding_dim",
            "rbf_sigma",
            "USE_FOURIER_PE",
            "fourier_pe_num_bands",
            "fourier_pe_max_freq",
            "fourier_bands",
            "fourier_max_frequency",
            "latent_dim",
            "num_latents",
            "num_heads",
            "heads",
            "num_latent_blocks",
            "latent_blocks",
            "ff_mult",
            "attn_dropout",
            "mlp_dropout",
            "summary_type",
            "sensor_coord_encoding",
            "latent_sensor_reinject",
            "latent_reinject_every",
            "condition_attention_execution",
            "sensor_attention_padding_mode",
            "sensor_attention_buckets",
            "gather_mode",
            "gather_topk",
            "gather_topk_rbf_glres",
            "gather_query_chunk_size",
            "learnable_rbf_sigma",
            "neighbor_backend",
            "sensor_local_topk",
            "sensor_local_dropout",
            "query_latent_readout",
            "query_readout_type",
            "query_readout_scale_init",
            "enhanced_head_norm",
            "glres_scale_init",
            "cq_query_dim",
            "cq_readout_mode",
            "cq_readout_rank",
            "cq_readout_heads",
            "cq_fusion_mode",
            "cq_global_scale_init",
            "cq_local_scale_init",
            "cq_readout_scale_init",
            "cq_time_conditioning",
            "cq_time_embed_dim",
            "cq_time_max_period",
            "cq_time_film_zero_init",
            "cq_measurement_support_mode",
            "cq_measurement_support_normalize",
            "cq_support_bandwidth",
            "model_ema_enabled",
            "model_ema_decay",
            "model_ema_eval",
            "train_query_microbatch_size",
            "query_microbatch_size",
            "reuse_condition_context_across_query_microbatches",
            "reuse_condition_context",
            "reconstruction_execution_mode",
            "reconstruction_query_chunk_size",
            "reconstruction_cache_level",
            "ode_solver",
            "obs_consistency_mode",
            "obs_consistency_strength",
            "obs_consistency_sigma",
            "obs_consistency_schedule_power",
            "obs_consistency_final_clamp",
            "obs_consistency_chunk_size",
        },
    }
    if name not in allowed_by_model:
        MODEL_REGISTRY.get(name)  # raise the registry's actionable available-name error
    control_keys = {"name", "query_points", "gather_mode"}
    unknown = sorted(set(config) - allowed_by_model[name] - control_keys)
    if unknown:
        raise ValueError(f"unsupported {name} model keys: {unknown}")
    kwargs = {key: value for key, value in config.items() if key in allowed_by_model[name]}
    if "modes" in kwargs:
        kwargs["modes"] = tuple(int(v) for v in kwargs["modes"])
    for key in ("channel_multipliers", "attention_levels"):
        if key in kwargs:
            kwargs[key] = tuple(int(v) for v in kwargs[key])
    if name == "pinn":
        kwargs["physics_provider"] = physics_provider
    if name == "diffusion_pde":
        formulation = kwargs.pop("formulation", "ddpm")
        if formulation == "edm":
            from .generative.edm import EDMDiffusionPDEModel

            return EDMDiffusionPDEModel(**common, **kwargs)
        if formulation != "ddpm":
            raise ValueError("diffusion_pde formulation must be ddpm or edm")
    if name == "gl_rbf_cq" and "physical_field_transform" in kwargs:
        from .compatibility.physical_gl_rbf_cq import PhysicalGLRbfCQ

        return PhysicalGLRbfCQ(**common, **kwargs)
    if name != "gl_rbf_cq":
        kwargs.pop("rollout_checkpointing", None)
        if kwargs.pop("rollout_context_cache", "none") != "none":
            raise ValueError("rollout_context_cache requires a CQ model")
    if "data_query_points" in kwargs:
        raise ValueError("data_query_points requires physical_field_transform")
    return MODEL_REGISTRY.build(name, **common, **kwargs)


_register_defaults()

__all__ = ["GLRbfCQ", "build_model"]
