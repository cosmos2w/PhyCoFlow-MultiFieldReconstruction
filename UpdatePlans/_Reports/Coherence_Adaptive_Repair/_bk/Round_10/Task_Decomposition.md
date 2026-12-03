# Round 10: final event and regional task decomposition

The completed 1,000-epoch BaseShape endpoint improves the frozen event fair score against the R9 static BaseShape epoch-300 PH-focused incumbent, but the already available static BaseShape epoch-500 checkpoint has a practically similar event score. Neither new recipe is nominated for long training; SOURCE/C8 remains the operational reference, the static epoch-300 checkpoint remains the PH-focused research incumbent, and static epoch 500 is an available event-oriented alternative with its own field and coherence tradeoffs.

The event is the frozen conjunction CH4 below TRAIN q40, CO above TRAIN q90 and T above TRAIN q75. Each scalar uses the same 100 VALIDATION conditions, native physical-area mask and four independently generated members. The regional covariance task uses its separately frozen definition. Candidate-minus-reference changes are divided by the frozen event unit 0.008917502125732425 or regional unit 0.3540723452344537; these normalized differences are not percentages. No threshold, observer or unit was refit for this comparison. Dataset physical-unit labels remain unknown.

The [numerical decomposition](evidence/task_decomposition.json) reconstructs each saved fair scalar score as member-reference attraction `A` minus positive member separation `R`, with the six unordered J4 member-pair distances divided by 12. The largest saved per-condition reconstruction difference across the compared rows is 4.47e-8. SOURCE, task definitions, normalizers, targets and ordered condition IDs are bound by the same evidence; the matched [population and uncertainty evidence](evidence/population_comparisons.json) and the full readout referenced by the [raw-evidence manifest](evidence/raw_evidence_manifest.json) preserve the separate comparisons.

## Event: literal model ages

| Model | Attraction A | Positive separation R | Fair score S | Mean member area | Mean reference area | Mean-area RMSE, percentage points |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SOURCE, epoch 0 | 0.021189 | 0.002321 | 0.018868 | 0.023504 | 0.041589 | 2.605 |
| StaticBudget_BaseShape, epoch 300 | 0.026347 | 0.003383 | 0.022964 | 0.015801 | 0.041589 | 3.145 |
| StaticBudget_BaseShape, epoch 500 | 0.021796 | 0.003566 | 0.018231 | 0.021723 | 0.041589 | 2.635 |
| Progressive100_BaseShape, epoch 500 | 0.021148 | 0.003396 | 0.017751 | 0.022244 | 0.041589 | 2.556 |
| Progressive100_BaseShape, epoch 1000 | 0.021228 | 0.003054 | 0.018174 | 0.021917 | 0.041589 | 2.621 |
| Progressive100_PH_Preserving_SpatialShape, epoch 500 | 0.026454 | 0.002922 | 0.023533 | 0.015569 | 0.041589 | 3.167 |
| Progressive100_PH_Preserving_SpatialShape, epoch 1000 | 0.024494 | 0.003052 | 0.021442 | 0.017883 | 0.041589 | 2.960 |

Event A, R, S and mean areas are physical-area fractions; the last column is the per-condition RMSE of the scalar member-mean event area, not a field reconstruction RMSE. Every endpoint underpredicts the average event area on this panel. Against the static epoch-300 incumbent, Base 1000 reduces attraction from 0.026347 to 0.021228 while separation falls from 0.003383 to 0.003054; the lower attraction dominates the fair-score change. Base 1000 minus incumbent 300 is −0.53712 frozen event units, with paired-condition 95% interval [−0.65219, −0.41282] and ten-block interval [−0.75947, −0.34170].

Base 1000 minus existing static Base 500 is −0.00634 event units, paired [−0.10189, 0.08604] and ten-block [−0.16257, 0.14170]; against SOURCE it is −0.07778, paired [−0.20256, 0.04540] and ten-block [−0.22248, 0.10279]. Spatial 1000 minus Base 1000 is +0.36645, paired [0.28451, 0.45018] and ten-block [0.26033, 0.48858], favoring Base. The static trajectory inherited its age-100 training state; comparisons across literal ages describe available packages, not a randomized same-age treatment or equal fresh-SOURCE training cost.

## Regional covariance

| Model | Attraction A | Positive separation R | Fair score S |
| --- | ---: | ---: | ---: |
| SOURCE, epoch 0 | 0.111795 | 0.035322 | 0.076473 |
| StaticBudget_BaseShape, epoch 300 | 0.102173 | 0.022966 | 0.079207 |
| StaticBudget_BaseShape, epoch 500 | 0.108157 | 0.023903 | 0.084253 |
| Progressive100_BaseShape, epoch 500 | 0.108875 | 0.023756 | 0.085119 |
| Progressive100_BaseShape, epoch 1000 | 0.106549 | 0.023502 | 0.083047 |
| Progressive100_PH_Preserving_SpatialShape, epoch 500 | 0.108650 | 0.023574 | 0.085076 |
| Progressive100_PH_Preserving_SpatialShape, epoch 1000 | 0.103953 | 0.023468 | 0.080485 |

Both 1,000-epoch endpoints lower regional attraction relative to SOURCE, but their positive separation falls more, leaving worse regional fair-score points. Base 1000 minus incumbent 300 is +0.01084 frozen regional units, paired [−0.00952, 0.02989] and ten-block [−0.01194, 0.03325], so this comparison does not establish a regional benefit. These task results do not establish improved complete State/Scale/Shape or independent physical validity.

The intervals resample the paired conditions and, separately, ten contiguous temporal blocks from the same correlated VALIDATION development trajectory. They characterize sensitivity within this reused selection panel, not training-seed variability or an independent physical regime. TEST remained locked. The standalone decomposition consumed 0.4623 process-CPU seconds outside a GPU lease; this timer is accounted for once beyond the core cost supplement, with no new inference.
