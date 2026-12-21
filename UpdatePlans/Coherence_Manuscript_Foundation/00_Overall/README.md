# Physical consistency repair for multi-field reconstruction

This collection develops a general post-training method for systems with a variable number of coupled physical fields. It asks whether reconstructions from a given backbone can better preserve relationships among its output fields under explicit fieldwise error allowances. Collaborators can test that question by applying the same backbone architecture and repair procedure on different physical systems. Each system supplies its sensors, field meanings, geometry, training references and scientific validation task.

The [expanded application study](../Premise_Visualization_Study/Manuscript_Background/README.md) compares six fixed pretrained models on identical combustion conditions. For each physical readout it asks whether lower MSE in every constituent field also gives lower readout error. A second comparison measures repair of each tested backbone. The [collaborator protocol](../Premise_Visualization_Study/Manuscript_Background/COLLABORATOR_PROTOCOL.md) specifies the measurements needed to repeat the analysis on another system.

## Method editions

| Document | Purpose |
| --- | --- |
| [V6 application-first method (4 pages)](method_v6.pdf) | Start with a scientific readout, the finite-data and sparse-sensing risk decomposition, then test how matched post-training changes that readout. The [editable guide](MANUSCRIPT_GUIDE.md) and [measured combustion example](MANUSCRIPT_EVIDENCE.md#v6-application-first-validation) give the argument and its limits. |
| [Previous main edition (4 pages)](method_main.pdf) | The earlier English manuscript connects finite-error ambiguity to the observer and training architecture. It is the edition published in main revision `2d1a489`. |
| [Collaborators’ original method draft (3 pages)](method.pdf) | The original account from an earlier code version introduces the central idea of measuring a physical relationship on complete states and supervising that measurement on the reconstructed endpoint. The [conceptual comparison with main](MANUSCRIPT_EVIDENCE.md#method-pdf-against-main) relates this draft to the current method. |

## Chapters and evidence

| Chapter | Main question | Evidence |
| --- | --- | --- |
| [Manuscript guide](MANUSCRIPT_GUIDE.md) | What is shared across systems, and what does same-backbone transfer mean? | [Conceptual correspondence, branch history and cross-dataset study design](MANUSCRIPT_EVIDENCE.md) |
| [Mathematical model](../01_Theory/LPC_THEORY.md) | Why can fieldwise accuracy leave a relationship unresolved, and which law can a finite measurement identify? | [Proof scope, analytical witnesses and local observations](../01_Theory/LPC_EVIDENCE.md) |
| [Physical observers](../02_Computation/SSS_COMPUTATION.md) | How do State, Scale and Shape use co-located values, physical mass and connectivity on a new system? | [Code paths, geometry support and observer evidence](../02_Computation/SSS_EVIDENCE.md) |
| [Post-training strategy](../03_Posttraining/POSTTRAINING_STRATEGY.md) | How do relation scores and per-field feedback update the existing backbone? | [Matched outcomes and the unresolved DiffusionPDE improvement question](../03_Posttraining/POSTTRAINING_EVIDENCE.md#3-why-native-diffusionpde-still-needs-improvement) |

**For a new physical system**, start from the shared field-constrained profile and the new-case guide. Compare the dataset's own pretrained model with its post-trained descendant on matched observations. Report the native field errors, complete relation scores, an unoptimized physical task and training cost per system. The five-field combustion series is the local development example. It exposes both measurable gains and a stochastic failure worth testing elsewhere. [Shared field-constrained profile](../../../configs/defaults/field_constrained_sss.yaml) · [Case integration](../../../docs/Scalable_Anchored_Coherence.md) · [Multi-system comparison design](MANUSCRIPT_EVIDENCE.md#how-collaborators-can-establish-cross-system-validity)

## Combustion evidence

[Manuscript background](../Premise_Visualization_Study/Manuscript_Background/report.md) · [Latest post-training results](../Premise_Visualization_Study/Posttraining_Results/report.md)
