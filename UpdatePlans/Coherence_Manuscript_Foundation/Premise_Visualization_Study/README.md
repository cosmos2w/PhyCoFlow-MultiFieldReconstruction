# Physical relationships in sparse multi-field reconstruction

Read the [illustrated report](report.md) or its [print edition](report.pdf). The study follows two questions from sparse temperature measurements to physical decisions on a combustion plane. How much CO occupies hot gas? How much of the plane contains hot gas flowing upstream, and where is it?

| Part | Main evidence |
| --- | --- |
| [Field accuracy and physical decisions](report.md#1-lower-field-error-can-still-miss-a-coupled-flow-event) | Six fixed pretrained models on shared conditions, a training-only spatial baseline and eight equal-error perturbations. Two lower constituent MSEs can still give larger hot-backflow area error. |
| [What relationship training changes](report.md#2-training-on-field-relationships-within-a-fidelity-budget) | Matched State, Scale and Shape observations, five individual field budgets and training cost. Held-out cross-field Shape improves for both Senseiver and Coverage FFM. |
| [Independent physical outcomes](report.md#3-senseiver-detects-more-high-co-and-hot-backflow-frames) | Two continuous decision traces, absolute errors across the sampled splits, co-occurring gains on individual frames, and a spatial account of missed and false area. |

The [quantitative supplement](evidence/README.md) includes the six-model constituent errors, generative-backbone traces, downstream transport, covariance and stoichiometric checks. The [collaborator protocol](COLLABORATOR_PROTOCOL.md) specifies how to repeat the comparison with different fields, geometries and physical calculations.
