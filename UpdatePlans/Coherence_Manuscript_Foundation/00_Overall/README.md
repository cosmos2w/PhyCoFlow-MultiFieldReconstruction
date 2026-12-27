# Physical coherence in sparse multiphysics reconstruction

**Current candidate.** Scale coherence measures the regional organization of multiscale increment statistics and their cross-field coupling. Exact spatial correspondence remains a complementary reconstruction criterion. Freeze $\alpha=1$ for every field and field pair. The global increment is a projection of the same vector. One conditional score supplies one Scale gradient to ConFIG. Keep filtered Spatial Scale independent and defer signed projections.

For new runs the [regional profile](../../../configs/defaults/regional_increment_sss.yaml) uses the native grid for TRAIN prefit, online observation, field feedback and matched assessment. Draw about $10\%$ of TRAIN for the fixed prefit panel and redraw $10\%$ independently per epoch. State uses the full mass distribution for direction selection. Scale freezes its existing native reference RMS. Shape uses the same physical overlap or periodic block projection for fitting and scoring. A fixed raster still limits topological resolution. Earlier fitted units retain their original support.

How much salt crosses a section when equal volumes of water move in opposite directions? The answer can be determined entirely by the association of velocity with salinity. A reconstruction must preserve more than the size of the errors in those fields. This collection develops an approach to learning physical structure from the paired states already available for training, with a separate accuracy allowance for every field. The central experimental question is whether explicitly measuring relationships adds value beyond improving each field separately.

## Which method is being compared?

| Document | Purpose |
| --- | --- |
| [Current four-page method](method_increment.pdf) | Numerical mixing example, Local–Pair–Collective dependence, full-domain State, increment Scale and Shape, and the test for a cross-field contribution. See the [editable guide](MANUSCRIPT_GUIDE.md). |
| [Earlier four-page method](method_main.pdf) | The spectral formulation gives the context for historical comparisons. Its Scale operator differs from the revised spatial increment objective. |
| [Collaborators’ original method draft (3 pages)](method.pdf) | The original account from an earlier code version introduces the central idea of measuring a physical relationship on complete states and supervising that measurement on the reconstructed endpoint. The [conceptual comparison across versions](MANUSCRIPT_EVIDENCE.md#method-pdf-against-main) relates this draft to the current method. |

## Chapters and evidence

| Chapter | Main question | Evidence |
| --- | --- | --- |
| [Manuscript guide](MANUSCRIPT_GUIDE.md) | What is shared across systems, and what does same-backbone transfer mean? | [Conceptual correspondence, branch history and cross-dataset study design](MANUSCRIPT_EVIDENCE.md) |
| [Mathematical model](../01_Theory/LPC_THEORY.md) | Why can fieldwise accuracy leave a relationship unresolved, and which law can a finite measurement identify? | [Proof scope, analytical witnesses and local observations](../01_Theory/LPC_EVIDENCE.md) |
| [Physical observers](../02_Computation/SSS_COMPUTATION.md) | How do State, Scale and Shape use co-located values, physical mass and connectivity on a new system? | [Code paths, geometry support and observer evidence](../02_Computation/SSS_EVIDENCE.md) |
| [Post-training strategy](../03_Posttraining/POSTTRAINING_STRATEGY.md) | How do relation scores and per-field feedback update the existing backbone? | [Matched outcomes and the unresolved DiffusionPDE improvement question](../03_Posttraining/POSTTRAINING_EVIDENCE.md#3-why-native-diffusionpde-still-needs-improvement) |

**For a new comparison**, use the [full-domain profile](../../../configs/defaults/regional_increment_sss.yaml), [spatial support guide](../../../docs/SSS_Spatial_Support.md) and [increment definition](../../../docs/Increment_Scale.md). Pair a dataset's pretrained and refined models on identical observations. Show individual field errors, separate Self and Mutual measurements, at least one reserved physical task and measured training cost. A matched single-field training comparison tests attribution. A shared architecture on independent systems tests transfer. [Comparison design](MANUSCRIPT_EVIDENCE.md#how-collaborators-can-establish-cross-system-validity)

## Combustion evidence

The linked studies preserve earlier trained checkpoints, operator definitions and physical support. Their signed challenges motivated the increment revision. Their results do not measure training with that revision.

[Manuscript background](../Premise_Visualization_Study/Manuscript_Background/report.md) · [Seven-model post-training results](../Premise_Visualization_Study/Posttraining_Results/report.md)
