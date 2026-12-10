# Why measure relationships in sparse multi-field reconstruction?

Six pretrained models reconstruct the same five fields from the same 256 temperature readings. If one model estimates both CO and velocity with lower mean squared error, does it also estimate the amount of CO carried by negative velocity more accurately? The study evaluates this question at each model’s fixed endpoint. It then asks whether repairing a particular endpoint improves a physical monitor within its field-error budget. All study figures, definitions and quantitative tables referenced here ship with this branch.

**Read the [illustrated study](report.md) or its [print edition](report.pdf).** The [collaborator protocol](COLLABORATOR_PROTOCOL.md) includes a fill-in contract, two worked examples outside combustion and the minimum comparison needed to contribute a dataset. The [evidence index](evidence/README.md) identifies the data for each comparison.

### Three results to read together

1. **Choosing a pretrained model.** DeepONet has lower pooled CO and velocity MSEs than GeoFNO on the 100 matched TEST frames, yet its CO carriage MAE is 0.05223 versus 0.02438. Across all six endpoints, 3 of 13 pairs strictly ordered on both pooled MSEs reverse on carriage. Asking the same question within each frame yields 393 reversals out of 975 eligible pair–frame comparisons. Hot CO burden gives 0/11 at the pooled level and 306/1,163 within frames. Both the physical query and the level of comparison matter. [Endpoint field errors and physical readouts](report.md#9-do-the-constituent-field-mses-rank-the-physical-readout-correctly)
2. **Fitting the relationships.** In the TRAIN sample, both FFM and Senseiver reduced all three complete observer scores. Senseiver improved both signed amplitude and normalized within-band alignment for every one of the ten field pairs. FFM improved 16 of the 20 pair measurements. [TRAIN checkpoint and pair figures](report.md#11-which-relationships-did-post-training-fit)
3. **Testing an untrained physical readout.** Senseiver reduced its three-field hot CO carriage error by 54.95%, 37.95% and 37.07% on TRAIN, VALIDATION and TEST. Its effective velocity readout had little change on TEST. The physical magnitude, its constituent relationship and the final decision can have distinct outcomes. [Cross-split physical readouts](report.md#10-does-the-physical-benefit-recur-across-the-sampled-splits)

| Sampled population | Observations and endpoints | Scientific question |
| --- | --- | --- |
| TRAIN · 800 of 8,000 | Archived random frame IDs and 256 temperature entries per frame. FFM and Senseiver use their matched source and repair member laws. | What did repair fit in the native fields, independent physical readouts and fixed State, complete Scale and Shape observers? |
| VALIDATION · 100 of 1,000 | The same 100 consecutive development conditions as the original V6 (8000–8099). | How do the physical magnitudes and alert timing change on a contiguous interval? |
| TEST · 100 of 1,000 | The previously studied V5.1 points span frames 9000–9999. All new TEST comparisons use these IDs and the archived temperature masks. | Among fixed pretrained endpoints, does lower MSE in each constituent field also order the physical readout error? For the matched Senseiver repair, do the physical magnitudes improve on this sample? |

TRAIN threshold calibration uses a systematic reference-only sample of 800 TRAIN frames. It shares 81 frame IDs with the random TRAIN assessment roster. Each row above describes a subset of a single simulation. Historical TEST exposure and discontinuous TEST sampling limit claims about independent generalization and episode timing.

The native six-model study includes coverage FFM, DeepONet, GeoFNO, MIMONet, Senseiver and DiffusionPDE. Its generative outputs are single archived draws. Repair comparisons use the exact pretrained checkpoint, inference law and members of each repair experiment. For example, the native Senseiver at epoch 5000 and the repair parent selected at native epoch 4930 are distinct. [Editable general method](../00_Overall/MANUSCRIPT_GUIDE.md) · [Mathematical foundation](../01_Theory/LPC_THEORY.md)
