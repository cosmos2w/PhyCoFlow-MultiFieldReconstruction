# Round 11 command and evidence index

Commands run from the repository root in `phycoflow_env`. Scientific prediction banks and required scores were generated once and reused. The campaign completed at epoch 1000; the final recommendation queues no additional learning. Current GPU work requires the physical-GPU1 runtime guard. The commands below are cached CPU analysis and publication commands.

## Cached comparison inputs

The final combined readout is `cases/turbulent_combustion/runs/coherence_adaptive_repair/round_11/reports/Final_Terminal1000_v1/combined_readout.json`. It retains the completed eleven-endpoint readout and adds the already-computed direct epoch 1000 minus 300 contrast. Both original reader commands and saved source hashes are retained in the completion pipeline receipts. The paired bootstrap uses 2000 resamples, seed 6042026, 100 matched frames and the original ten contiguous temporal blocks. No new observer or model evaluation is performed by the combination.

The exact 6 R11 endpoint receipts, 5 historical references, SOURCE, task receipts, native/selected banks and actual checkpoint hashes remain in `evidence/numerical_summary.json`. The candidate ages are literal; a different age is not a matched-age treatment contrast.

## Report reproduction

Use a fresh report version for a repeated render, leaving the selected report intact:

```bash
conda activate phycoflow_env
round11_campaign=cases/turbulent_combustion/runs/coherence_adaptive_repair/round_11
round11_report=$round11_campaign/reports/Final_Terminal1000_v1
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
python scripts/analysis/report_car_round11.py render \
  --campaign "$round11_campaign" \
  --readout "$round11_report/combined_readout.json" \
  --inputs "$round11_report/REPORT_INPUTS_FINAL_v2.json" \
  --output "$round11_report/Report_Reproduction_v1" \
  --scratch-dir "$round11_campaign/cache/Final_Terminal1000_RenderScratch_Reproduction_v1" \
  --pdf-cache-dir "$round11_campaign/cache/Final_Terminal1000_PDFCache_Reproduction_v1"
```

The renderer reads saved checkpoints and prediction rows for provenance, representative physical examples and cached scores. It performs no model inference. Reconstruction panels show ensemble-mean physical-mask RMSE; pooled J4 member-MSE risk is a different quantity.

## Verification and raw evidence

The affected chart-data regression is `tests/test_round11_report.py`. Its saved command, output and JUnit receipt are DATA2-owned under `reports/Final_Terminal1000_v1/tests/`. Complete 1300-epoch chart aggregation and final cached metric arithmetic are checked in `history_chart_qualification.json` and `mathematical_review.json`. Original executor/SSS/action/recovery/mechanism failures and successful repairs remain under campaign `operations/tests/` and `operations/qualifications/`; unaffected historical qualifications were reused.

```bash
python tools/docs/check_markdown_links.py UpdatePlans/_Reports/Coherence_Adaptive_Repair --portable
python tools/docs/check_workspace_layout.py
```

The ordinary publication contains the selected Markdown/PDF, relative PNG previews, PDF masters, compact evidence and this index. DATA2 retains raw histories, prediction banks, source/capsule manifests, immutable attempts, timing, terminal tail, failed attempts and render scratch. Known CPU/GPU clocks are not reconstructed for missing records. An untimed pre-lease coordinator import failure is preserved with unknown CPU cost and no GPU lease.
