"""Case adapters reusing the validated observation-conditioned diffusion model."""

from dataclasses import replace

import torch
from torch import nn
from torch.nn import functional as F

from cases.kolmogorov.scale_model import PeriodicContextDiffusion
from phycoflow_reconstruction.data.observations import rasterize_observations


def model_inputs(batch):
    """Keep only query indexing; remove targets, physics and dense context."""
    return replace(batch, target_fields=None, metadata={"query_indices":batch.metadata["query_indices"]})


class SpatialPeriodicConv2d(nn.Conv2d):
    """Periodic x, endpoint-replicated t padding; not a PDE time boundary condition."""

    def forward(self, inputs):
        py, px = self.padding
        if px:
            inputs = F.pad(inputs,(px,px,0,0),mode="circular")
        if py:
            inputs = F.pad(inputs,(0,0,py,py),mode="replicate")
        return F.conv2d(inputs,self.weight,self.bias,self.stride,0,self.dilation,self.groups)


class CanonicalDiffusion(PeriodicContextDiffusion):
    def __init__(self, case, logical_shape, **settings):
        if case not in {"ks", "brusselator"}:
            raise ValueError("unknown canonical extension case")
        super().__init__(1 if case == "ks" else 2, logical_shape, **settings)
        self.case = case
        if case == "ks":
            for parent in list(self.modules()):
                for name, child in list(parent.named_children()):
                    if isinstance(child,nn.Conv2d):
                        replacement = SpatialPeriodicConv2d(child.in_channels,child.out_channels,child.kernel_size,stride=child.stride,padding=child.padding,dilation=child.dilation,groups=child.groups,bias=child.bias is not None,device=child.weight.device,dtype=child.weight.dtype)
                        replacement.load_state_dict(child.state_dict())
                        setattr(parent,name,replacement)

    def conditioning(self, batch):
        if self.case == "brusselator":
            return super().conditioning(batch)
        values, mask = rasterize_observations(batch, self.num_fields)
        contexts = []
        for index in range(values.shape[0]):
            present = mask[index,0].bool()
            ti = present.any(-1).nonzero().flatten()
            xi = present.any(-2).nonzero().flatten()
            if ti.numel()<2 or xi.numel()<2 or int(ti[0])!=0 or int(ti[-1])!=values.shape[-2]-1 or int(xi[0])!=0 or not bool((ti.diff()==ti.diff()[0]).all()) or not bool((xi.diff()==xi.diff()[0]).all()) or int(xi[-1]+xi.diff()[0])!=values.shape[-1]:
                raise ValueError("KS conditioning requires a regular grid with observed time endpoints")
            expected = torch.zeros_like(present)
            expected[ti[:,None],xi[None,:]] = True
            if not torch.equal(present,expected):
                raise ValueError("KS conditioning requires a complete regular sensor subgrid")
            sampled = values[index,0][ti[:,None],xi[None,:]][None,None]
            # Append only the spatial periodic endpoint; time is interpolated
            # between observed endpoints, never periodically wrapped.
            sampled = torch.cat((sampled,sampled[...,:1]),-1)
            contexts.append(F.interpolate(sampled,size=(values.shape[-2],values.shape[-1]+1),mode="bilinear",align_corners=True)[...,:-1])
        return values, mask, torch.cat(contexts,0)
