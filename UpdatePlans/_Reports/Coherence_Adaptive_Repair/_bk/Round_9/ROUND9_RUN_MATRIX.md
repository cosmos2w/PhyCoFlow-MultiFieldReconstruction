# Round 9 executed matrix

| Trajectory | Seed | Initial age | Final age | New learning epochs |
|---|---:|---:|---:|---:|
| ProgressiveBudget_BaseShape | 47 | 0 | 500 | 500 |
| ProgressiveBudget_SpatialShape | 47 | 0 | 500 | 500 |
| SecondSeed_ProgressiveBudget_BaseShape | 1729 | 0 | 300 | 300 |
| SecondSeed_StaticBudget_BaseShape | 1729 | 0 | 300 | 300 |
| StaticBudget_BaseShape | 47 | 100 | 500 | 400 |
| StaticBudget_SpatialShape | 47 | 100 | 500 | 400 |

All six planned learning arms completed. Static controls preserve original R8 model/Adam/PI/RNG prefixes in R9 copies; R8 sources were not changed. Progressive arms and both seed 1729 arms start from original SOURCE. Main learning totals 1,800 new epochs and the second seed 600. Shape nomination used all-four matched 300 evidence; already-known Base 500 results were excluded from that nomination, which was not blinded.

The SOURCE checkpoint SHA-256 is`2d1da713538f6e9613560f3a7eb4a9df2a95d1ad1f56dd11a1a8a4f9ef65050c`. The primary execution snapshot is`740cdcf3f016e8b5bb68f45e86e7697a7b35b82277fbe81cdc0ae84400f5e34b`. The corrected seed/reference executor is`c26d84f64f17b233592b1571049da40e02ee0eb69d9545115c585458fe369e64`; its assessment-only recovery is`12cff8fea7dab084513af1858b0c3019d72bb1375e541ab194fe6473fd146146`. Final static qualification uses the separately frozen dual-mode helper`0e8f868e36b878087cc2282681b3a2f30292e364ca9503f0a82a78f1b67e1d25`, with training code unchanged.

Physical GPUs 0/1 were selected through runtime files in phycoflow_env. Main Base static/progressive used 0/1; Spatial progressive/static used 0/1; second-seed progressive/static used 0/1. Device identity is operational and recorded per attempt. Only the final short qualification usedGPU0 after learning ended. Unrelated GPU2 jobs were not touched.

Preserved failures include the missing control rolling snapshot, two pre-update second-seed reference-selection starts, the seed 100 assessment matrix-binding interruption, two fractional Spatial lease stops and the parser-only final qualification start. Repairs preserve exact training state and immutable earlier attempts. Reference seed 47 is separate from independent training seed 1729; no scientific observer or reference target was refitted.

The final charge is 63.0986 GPU-hours and 2,423 conservatively charged additional epoch exposures. All limits remain 72 hours/2,630 exposures/max 500 actual trajectory age. Full histories, failed stores, checkpoints, probes and prediction banks remain DATA2-owned through the safe round_9 alias. TEST stayed locked and no 5,000-epoch run was launched or queued.
