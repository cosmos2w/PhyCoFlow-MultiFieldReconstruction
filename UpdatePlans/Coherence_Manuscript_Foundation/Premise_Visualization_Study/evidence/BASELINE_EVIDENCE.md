# Field and application accuracy of the pretrained Senseiver and its repair

One chronological VALIDATION panel contains conditions 8000–8099 of the combustion trajectory, the first 10% of the split. Each row uses the same 256 measured temperatures, five output fields and native area weights on 40,300 sites. This panel asks how much application error remains in a trained predictor that already improves field accuracy over an explicit prior. To rank pretrained models against one another, the [six-endpoint TEST comparison](pretrained_model_results.csv) measures each model on the same separate TEST panel.

## 1. Field and application accuracy against the spatial prior

The primary reference is the temporal mean at each physical site of 800 TRAIN frames (0, 10, …, 7990). For each validation condition it receives the same measured temperatures as the mature deterministic Senseiver, clamped at the 256 sensor sites. The corresponding R12 pretrained endpoint is the selected native checkpoint at epoch 4930. Its checkpoint identity distinguishes it from the archived epoch-5000 Senseiver used in the six-model comparison.

For the aggregate MSE, standardize each decoded field using its frozen TRAIN scale, integrate squared error using the native measure and weight the five field errors equally. A single field's MSE ratio is the same in normalized or physical units. Relative to the spatial prior, Senseiver reduces the pooled MSE of CH4 by 42.56%, CO by 7.59%, temperature by 57.73%, velocity by 11.54% and pressure by 35.72%. Aggregate standardized MSE falls from 0.62346 to 0.46035 (−26.16%). It improves on 89 of 100 frames. The interval for the paired absolute change from resampling ten chronological blocks is [−0.23954, −0.08917]. The secondary, spatially uniform TRAIN mean with sensor clamp gives aggregate MSE 1.09813.

| Same 100 validation frames | Spatial prior | Pretrained Senseiver | Post-trained Senseiver |
| --- | ---: | ---: | ---: |
| Hot-zone CO burden MAE | 0.003063 | 0.001872 | 0.000885 |
| Correctly flagged high frames, out of 47 | 0 | 1 | 23 |
| Falsely flagged other frames, out of 53 | 0 | 0 | 1 |
| Negative-component CO carriage MAE | 0.09499 | 0.02482 | 0.02616 |

All 47 high frames form one excursion. The improvement in field accuracy over the prior leaves 46 of those frames below the pretrained forecast's alert cut. The post-trained descendant covers 22 additional high frames at that same cut and incurs one false alarm. The adverse change in carriage MAE gives a second consequence of the same repair. [Per-frame monitoring values](../../00_Overall/assets/v6_senseiver_monitor.csv) · [Episode timing and rankings](alert_episode_summary.csv)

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
