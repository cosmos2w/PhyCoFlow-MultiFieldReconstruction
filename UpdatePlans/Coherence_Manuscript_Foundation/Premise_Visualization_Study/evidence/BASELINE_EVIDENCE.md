# V6 native pretraining, spatial prior and repair comparisons

One chronological VALIDATION panel contains conditions 8000–8099 of the combustion trajectory, the first 10% of the stated split. The records preserve native area on 40,300 sites, identical target and 256 temperature sensor entries, field order CH4/CO/T/U1/p, and the published TRAIN normalization. All scored stochastic models use their recorded independent member law. No new model training or TEST read was needed.

## 1. Field accuracy from native pretraining and against a spatial prior

For comparative MSE, standardize each decoded field using its frozen TRAIN normalization, integrate squared errors on native area, then average the five dimensionless components equally. This avoids giving pressure a larger influence simply because of its units. Pooled field MSE ratios are the same in physical or normalized units for a fixed field. Results here are deterministic J1. The 100 matched errors were also computed with equal-node weights to reflect uniform query sampling in native pretraining.

| Validation comparator → mature Senseiver, native epoch 4930 | Comparator equal-field MSE | Mature MSE | Change | Conditions with lower MSE | Paired delta, chronological ten-block 95% |
| --- | ---: | ---: | ---: | ---: | --- |
| Native Senseiver epoch 100, earliest saved milestone of the same run | 0.41347 | 0.46035 | +11.34% | 27/100 | +0.04688 [0.01937, 0.07477] |
| Per-site TRAIN temporal mean with observed T clamped, primary spatial prior | 0.62346 | 0.46035 | −26.16% | 89/100 | −0.16311 [−0.23954, −0.08917] |
| Global mean per field with observed T clamped, secondary local reference | 1.09813 | 0.46035 | −58.08% | 100/100 | −0.63778 [−0.71738, −0.56126] |

| Native-area MSE change at the mature checkpoint | CH4 | CO | Temperature | U1 | Pressure |
| --- | ---: | ---: | ---: | ---: | ---: |
| Relative to the native epoch-100 checkpoint | −0.11% | +19.75% | −6.79% | +0.67% | +29.14% |
| Relative to the clamped TRAIN spatial prior | −42.56% | −7.59% | −57.73% | −11.54% | −35.72% |

**Interpretation.** Native training logs record 0.34771→0.08659 for the epoch-100 and epoch-4930 checkpoints. Checkpoint selection used one fixed preview condition (frame 8000, seed 2027, 4,096 query sites) per the original run manifest and preview/checkpoint code; the broader configuration's max_samples=20 does not describe that selector. On the V6 panel the matched equal-node MSE also rises, 0.42898→0.47811 (+11.45%). Native pretraining has a clear aggregate fidelity gain relative to geometry-preserving climatology. It has a different, adverse sign when the comparator is the earlier trained checkpoint. Report both. Sensor histories, query support, weighting and selection matter, and this comparison alone cannot attribute the difference to any one of them.

The spatial prior is the per-site float64 temporal mean of five decoded TRAIN fields, using only frame IDs 0, 10, …, 7990. Raw stored points were mapped one-to-one onto the saved model's coordinate rows, and decoded validation reference at 8000 was checked against raw HDF5 values. A spatially constant time-mean field is never substituted for this prior in the primary analysis. The 256 observed temperatures are overwritten identically in all three comparisons. Source metadata and early output replay are in `native_mse_summary.json` and the native-bank receipt. The first mature checkpoint prediction was replayed on CPU with the R12 public endpoint law; its maximum absolute difference from the saved GPU output was 3.35e−5 normalized, mean absolute difference 8.85e−7. Early inference and bank generation used four CPU threads for 32.15 s including the mature numerical check. The early normalized bank and the spatial prior are retained in this V6 campaign cache.

**Application interpretation on these exact conditions.** The TRAIN800 sitewise prior never triggered the hot-zone burden alert on any of the 47 above-threshold reference conditions. Mature Senseiver's lower MSE came with a lower burden MAE (0.003063 → 0.001872), yet the alert still triggered in only 1 of 47 true high-burden cases with zero false positives. Its SSS-trained descendant at epoch 2000 reached 23/47, with one false positive. The learned native checkpoint also reduced reverse-flow CO carriage MAE versus the spatial prior (0.09499 → 0.02482); further repair raised that MAE to 0.02616. Outcomes depend on the user's physical readout. Over pure native MSE pretraining from epoch 100 to the mature checkpoint the matched aggregate MSE rose, while reverse carriage MAE fell 56.00% and hot-zone burden MAE fell 11.72%. These separate prediction, decision and training chronology statements are available from the V6 campaign's `assessment/native_application_endpoints.csv` and `native_application_pairs.csv`.

## 2. Trained repair endpoints compared to their own source

All 100 conditions use paired stored source and child scores in a common frozen observer, with complete expanded Scale. Each cell gives raw source → child, percent change, and number of conditions with lower score. Paired ten-block intervals in the companion CSV are on the raw score differences (10,000 replacement resamples of ten consecutive ten-condition block means; RNG 3406). The trajectory blocks characterize this segment.

| Endpoint versus its own SOURCE | State | Complete Scale | Shape |
| --- | --- | --- | --- |
| FFM epoch 2000, J4 | 0.36045 → 0.35869 (−0.49%, 44) | 2.20235 → 2.36918 (+7.58%, 10) | 2.75709 → 2.42709 (−11.97%, 92) |
| Senseiver epoch 2000, J1 | 0.45626 → 0.45353 (−0.60%, 55) | 3.05970 → 2.72001 (−11.10%, 98) | 4.21507 → 3.96019 (−6.05%, 88) |
| Native DiffusionPDE epoch 100, J2 | 0.30180 → 0.28914 (−4.19%, 66) | 1.40790 → 1.43210 (+1.72%, 38) | 2.31031 → 2.37592 (+2.84%, 21) |

| Source → child pooled member-RMSE change | CH4 | CO | Temperature | U1 | Pressure |
| --- | ---: | ---: | ---: | ---: | ---: |
| FFM | +2.65% | +3.76% | +4.71% | +0.78% | −1.68% |
| Senseiver | +0.69% | +3.78% | +4.81% | +3.43% | +4.40% |
| Native DiffusionPDE | +0.39% | −0.31% | +0.06% | +0.10% | −4.63% |

All field point estimates are within the historic 5% member-RMSE guard. R12 trained the exact FFM 1500 parent for another 500 epochs (13.3294 successful learning GPU-hours, median 81.378 seconds/epoch) and Senseiver from its pretrained SOURCE for 2000 epochs (20.5709 successful learning GPU-hours, 33.375 median seconds/epoch). These used different physical devices and horizons. R12 total measured occupied time was 34.8976 GPU-hours across both applications and includes failures and assessment, exclusive of FFM learning to epoch 1500. R13 charged 12.4373 known occupied GPU-hours including 11.2496 learning GPU-hours (median 404.84 seconds/epoch, 100 epochs; two failed-import job times unknown). Hardware/time comparisons across these protocols cannot determine a universal training cost.

The strict prespecified joint gain in each complete family does not recur across all three backbones. Senseiver's State point gain has a ten-block difference interval spanning zero. FFM worsens complete Scale [raw change +0.16684, ten-block 95% +0.12337 to +0.20125]. Diffusion worsens Shape [+0.06562, +0.04879 to +0.08549], with State and Scale changes sensitive to block grouping. This is a single physical system. Compare independent CO transport/burden and chemical-demand readouts from the same bank in the V6 application tables.

The [public frame-level table](../../00_Overall/assets/v6_senseiver_monitor.csv) contains the field baselines and the hot-zone monitor inputs for all 100 validation conditions.
