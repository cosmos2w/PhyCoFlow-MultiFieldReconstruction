# Round 9: sustained PH refinement and protected startup fidelity

## Scientific summary

**Retain StaticBudget BaseShape at 300 epochs as the PH-focused research recipe. Keep progressive fidelity control optional and disabled by default.** Four primary trajectories reached 500 epochs and the independent training-seed pair reached 300. All planned learning is complete. The round charged 63.099 GPU-hours and 2,423 additional epoch exposures against hard limits of 72 hours and 2,630 exposures. No executed trajectory exceeded 500 epochs; TEST stayed locked. No full-scale 5,000-epoch run was launched or queued.

| Outcome | Measured finding | Decision |
|---|---|---|
| Engineering | Retained the factored/checkpointed executor, genuine J1/JN, fresh parameter-space ConFIG plus Lagrangian, physical-mass-weighted member MSE and fair LPC–SSS. Detached PH/location and individual A/R/S records add no regular PH or parameter backward passes. | Adopt the verified implementation and stable recovery path; no new pure-speedup claim. |
| Startup fidelity | Both training seeds reduce all five changing-draw early drift areas. The second seed also reduces fixed TRAIN64 positive-drift area in every field at observed ages 0/25/50/75/100. | Retain progressive as an explicit startup-protection option; endpoint superiority is unresolved. |
| Field retention | Both BaseShape primary endpoints pass all five 1.10 point limits at 500; both SpatialShape endpoints exceed CO and T. Both second-seed endpoints pass at 300. | Prefer BaseShape; close all learning at the authorized endpoints. |
| PH and mutual Shape | Direct and fair PH gains persist to 500. Total, self-total and mutual-total fair gains survive fixed temporal blocks; static BaseShape 300 gains about 13% in both seeds. | Retain useful bounded-fidelity morphological refinement as a positive result. |
| Position and distribution | The SpatialShape package does not establish a consistent positional advantage. Complete Scale fair scores remain adverse despite lower attraction; State and task effects vary. | No broad conditional-distribution or general SOURCE-replacement claim. |

The 300-epoch nomination is a practical PH-focused choice, not a universal best horizon. At 200, static has lower U1 error in both seeds; reaching 300 improves second-seed PH and both CO point estimates. The first-seed 500 extension supplies no demonstrated additional PH benefit and worsens field margins. Further training is not authorized by this report.

## Matched design and implementation

Static controls continued immutable copies of the R8 age-100 model, Adam, PI, sampler and RNG states for 400 new epochs each; progressive candidates started from the original SOURCE for 500 each. The primary matrix therefore used 1,800 new epochs. After the matched four-arm 300 review, BaseShape was selected under the workplan rule and both recipes started from SOURCE with training seed 1729 for 300 each. The frozen scientific reference remained seed 47. This replicates the startup contrast to 300, not the 500 endpoint or a new physical regime.

Each reporting epoch contains 12 accepted B64/J2 actions (768 objective-bearing condition visits, 0.096 TRAIN8000 pass equivalents). LR warms from 5e-6 to 5e-5 over 50 epochs. Progressive releases the original 10% allowance with smoothstep 3 u^2-2 u^3 over that same warmup. Its proportional filter tracks measured normalized SOURCE-risk drift; its integral uses temporary-control violation. Current multipliers enter the primal action and feedback commits only after an accepted update. PI gains, final tolerance, optimizer, family coefficients, fair-score coefficient, support and member laws stay fixed. Static remains the default.

Fixed Q4096 SSS and fresh without-replacement C512 fidelity complement were already implemented and retained. SOURCE/child query-value and weighted-VJP checks support the declared finite-precision equivalence; no union-query/context optimization was adopted. C512 design SD was 1.76–3.89% of pooled native field risk versus 1.24–2.73% for C1024, without evidence justifying a sampling change. The prelaunch fixed-law and actual-Adam audit found real field drift and stochastic transfer limits, not broken PI arithmetic or widespread reversed actions. [Startup diagnosis](ROUND9_DIAGNOSIS.md) retains the bounded mechanism evidence.

VALIDATION100 uses 100 matched development conditions (approximately 10% of the split), J4 and the frozen T256 law. Native risks cover 40,300 positive-physical-mass sites for each admitted condition; selected-support coherence is separately generated. Prediction banks are reused for all declared metrics. TRAIN64/J2 is the predeclared smaller diagnostic and uses original random padded T192–384 observations. These panels and their member counts are not interchangeable. Learning uses J2/B64; retained genuine J1 and J3/B32 qualifications do not establish J3/B64 capacity or performance.

All confidence intervals are descriptive on reused, correlated development data. Ordinary intervals use 2,000 paired-condition replicates; the fixed sensitivity resamples ten nonoverlapping blocks of ten actual contiguous VALIDATION frames (8000–8099). Ten blocks are not independent simulations. Field acceptance remains the five pooled point ratios <=1.10, without an extra upper-confidence-bound gate. Sparse TRAIN64 has no adjacent sampled frame pairs; its condition-bootstrap startup intervals are not an independent temporal confirmation.

## Startup fidelity and endpoint fields

Through the first 100 epochs, progressive reduces online positive-drift area by roughly 10–30% across fields and seeds, and final-10%-excess area also falls in every field. On second-seed fixed TRAIN64, progressive-minus-static positive-drift areas are CH4 -3.622 [-6.036,-0.766], CO -3.873 [-5.666,-1.964], T -3.489 [-5.737,-1.278], U1 -0.934 [-1.825,-0.009] and p -2.982 [-4.254,-1.943] ratio-epochs. U1 is narrow; all five individual age 100 treatment intervals include zero. First-seed static 25/50/75 checkpoints do not exist, so its fixed comparison uses only common 0/100 ages and does not establish transient-peak replication.

The final endpoint ratios below use the same field order and SOURCE. Complete matched 100/200/300/400/500 series and paired intervals are in Figure 1 and the compact evidence.

| Shape | Budget | Seed | Age | CH4 | CO | T | U1 | p |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| BaseShape | Progressive | 47 | 500 | 1.0418 | 1.0794 | 1.0832 | 1.0175 | 1.0328 |
| SpatialShape | Progressive | 47 | 500 | 1.0734 | 1.1024 | 1.1082 | 1.0422 | 0.9975 |
| BaseShape | Progressive | 1729 | 300 | 1.0125 | 1.0512 | 1.0496 | 1.0225 | 1.0347 |
| BaseShape | Static | 1729 | 300 | 1.0080 | 1.0594 | 1.0467 | 1.0378 | 1.0354 |
| BaseShape | Static | 47 | 500 | 1.0394 | 1.0835 | 1.0773 | 1.0205 | 0.9962 |
| SpatialShape | Static | 47 | 500 | 1.0745 | 1.1041 | 1.1079 | 1.0374 | 0.9949 |

At age 300, U1 favors progressive by point estimate in both seeds (-0.01443 and -0.01534), with negative condition intervals; the second-seed block interval [-0.03402,+0.00272] includes zero. The second-seed PH frame contrast +0.02479 favors static, while Scale -0.01559 favors progressive; their block intervals [-0.00402,+0.05857] and [-0.03797,+0.00548] include zero. The progressive pressure point ratio is 1.0347, with block interval [0.9767,1.1035]; the unchanged point rule still passes. These results do not establish a uniform treatment winner. At first-seed 500, the pressure and State treatment differences also lose sign support under blocks.

Native ensemble-mean error and member variance are separate. For J4, member MSE = ensemble-mean MSE +0.75 times unbiased member variance. The selected static 300 values below are percentage changes from the corresponding SOURCE quantities; finite-member pixel spread does not establish calibration or collapse.

| Field | Seed47 mean-error change | Seed47 variance change | Seed1729 mean-error change | Seed1729 variance change |
|---|---:|---:|---:|---:|
| CH4 | +3.4% | -48.0% | +2.8% | -47.5% |
| CO | +10.0% | -45.8% | +9.0% | -43.3% |
| T | +6.2% | -32.1% | +5.9% | -32.0% |
| U_1 | +4.5% | -52.3% | +4.9% | -51.0% |
| p | -0.9% | -15.0% | +3.6% | -15.4% |

## PH, position and distribution costs

For each fixed represented distance, A is attraction, R is positive member separation and S=A-R is fair score. J2 uses one-half of its unordered pair distance; both members remain differentiable. J1 is genuine paired distance. Observer units differ and their magnitudes are not directly comparable. BaseShape uses PH; SpatialShape is the inherited half-sum of PH and location/TRAIN-unit, which also halves the PH coefficient. This comparison does not isolate a pure location effect.

| Shape | Budget | Seed | Age | PH A / R / S | PH fair gain vs SOURCE | Location fair S | State fair S | Scale A / R / S |
|---|---|---:|---:|---|---:|---:|---:|---|
| BaseShape | Progressive | 47 | 500 | 3.3747 / 0.9568 / 2.4179 | 12.30% | 11.5554 | 0.3748 | 2.6547 / 0.3083 / 2.3464 |
| SpatialShape | Progressive | 47 | 500 | 3.3761 / 0.9414 / 2.4347 | 11.69% | 11.3805 | 0.3674 | 2.6319 / 0.3030 / 2.3289 |
| BaseShape | Progressive | 1729 | 300 | 3.3626 / 0.9492 / 2.4135 | 12.46% | 11.4697 | 0.3736 | 2.6296 / 0.3064 / 2.3232 |
| BaseShape | Static | 1729 | 300 | 3.3377 / 0.9490 / 2.3887 | 13.36% | 11.4116 | 0.3718 | 2.6502 / 0.3114 / 2.3388 |
| BaseShape | Static | 47 | 500 | 3.3800 / 0.9573 / 2.4227 | 12.13% | 11.4048 | 0.3655 | 2.6514 / 0.3096 / 2.3419 |
| SpatialShape | Static | 47 | 500 | 3.3741 / 0.9422 / 2.4319 | 11.79% | 11.3711 | 0.3674 | 2.6277 / 0.3042 / 2.3234 |

SOURCE PH A/R/S is 3.6315 / 0.8744 / 2.7571; location fair S is 11.1061 and State fair S 0.3604. SOURCE complete Scale A/R/S is 2.6972 / 0.4948 / 2.2023. Every terminal model improves direct PH and PH fair score. The total/self/mutual gains survive the fixed temporal sensitivity, while narrow finite/essential treatment effects often do not. Figure 2 separates those leaves and the unoptimized field-pair correlations. Its frozen basis bands are not physical wavelengths, and no aggregate relationship improvement is inferred from the heatmap.

Total location is distinct from Half(PH+location/TRAIN-unit). SpatialShape supplies no consistent positional advantage over BaseShape. The second-seed progressive position advantage at 200 (-0.2022 under frame resampling) disappears at 300 (+0.0581, unresolved); both seed 300 location fair scores are worse than SOURCE under blocks. At 500, both Base location fair scores are adverse under blocks, whereas both Spatial SOURCE-relative intervals include zero.

Complete Scale attraction falls, but positive separation falls much more, from 0.4948 to roughly 0.30–0.31. Fair Scale consequently worsens in every terminal arm. State marginal/mixed views are nonadditive weighted-root-distance subspaces. Scale signed, joint, log-power, rho and third-order raw A/R/S remain separate, with fixed aggregate factors 2, 0.3208756, 0.5, 0.8190801, 0.5. Figure 3 shows these costs without reweighting the scientific observable. Pixel variance falls in most fields while PH separation rises, so a single spread-collapse narrative is unsupported.

Terminal event and regional readouts reuse the saved native banks. At seed 300, both event scores worsen versus SOURCE under fixed blocks: static +0.3447 [0.1216,0.5955], progressive +0.9603 [0.6479,1.2950]; progressive-minus-static is +0.6156 [0.4936,0.7375] in frozen TRAIN task units. Regional treatment is unresolved. At primary 500, candidate-minus-SOURCE paired-condition regional intervals are adverse for all four arms, while event effects vary. These limitations apply even to the PH-focused nomination and rule out a general task or physical-validation claim.

## Useful checkpoint and observed time to quality

| Selected static BaseShape | Field point ratios CH4 / CO / T / U1 / p | PH fair S | PH fair gain |
|---|---|---:|---:|
| Seed 47, age 300 | 1.0134 / 1.0672 / 1.0493 / 1.0332 / 0.9903 | 2.4000 | 12.95% |
| Seed 1729, age 300 | 1.0080 / 1.0594 / 1.0467 / 1.0378 / 1.0354 | 2.3887 | 13.36% |

Relative to 200, static 300 raises U1 risk in both seeds under blocks and raises both pressure point estimates. CO point error falls in both seeds, and second-seed PH improves by 0.05566 with block interval [-0.08718,-0.02613]; first-seed PH change is unresolved. At 500 versus 300, static PH supplies no demonstrated improvement and CH4/CO/T point risks rise; only CO retains sign support under blocks. The selected 300 endpoint therefore serves a stated morphological priority, while 200 is the lower-cost alternative when U1/pressure retention has priority. There is no evidence-based reason to run 5,000 epochs.

The preregistered morphology benchmark combines all five 1.10 point limits, at least 5% PH fair improvement and nonworsening direct PH. All six arms first meet it at the observed 100 checkpoint. It remains observed through 500 for Base primary arms and 300 for seed arms; Spatial meets it through 400 but fails at 500. The broader benchmark additionally requires nonworsening State and complete Scale; all arms are right-censored at their terminal ages. No crossing is interpolated between checkpoints.

Observed primary time-to-morphology 100 is about 2.46–3.32 attributable GPU-hours including available shared-preparation bounds; shared preparation is repeated in each arm and cannot be summed. Exact per-arm bounds and persistence ages are in the evidence. SOURCE pretraining and older costs are unknown, so these are not complete lifetime totals.

## Engineering performance and total cost

The retained R8 matched separate/factored executor measured 137.210 versus 83.499 seconds per epoch (39.15% reduction), with allocated memory 17.834 versus 36.995 GiB. This historical matched executor result is retained; it is not a new R9 or mature-state speedup. R9 production qualification measured roughly 82–84 seconds per epoch; the Spatial phase later reached roughly 110 seconds and the second-seed phase roughly 92. These recorded costs differ in state and host contention; no pure Shape-package or scheduler speedup is inferred. No deployment-latency, throughput or memory benchmark was added. Online location components are recorded on the existing enabled SpatialShape path; BaseShape records its PH leaves. Common checkpoint evaluation supplies position for every model, without inventing an absent online location history.

Round 9 conservative GPU charge is **63.0986 hours**, with occupied time bounded **62.3286–63.0986 hours**. Two early launcher closures lack exact end times and retain their full grants; their known lower bounds are preserved. Charged additional exposure is **2,423 epochs**: 2,400 learning exposures plus conservatively charged preparation. One parser-only qualification start contributes zero actual updates but retains a five-exposure reservation in the ledger. No cap was relaxed.

Combined recorded R8+R9 occupation is bounded at 67.5860–68.3561 hours. This includes inherited prefixes and overlaps the R9 total; do not add the scopes. SOURCE pretraining and older costs remain unknown. Known CPU scoring process time is 0.8573 hours across 30/30 receipts. CPU waits and scoring wall inside a GPU lease are already included in GPU occupation and are not added again. Failed-status lease charges include useful retained Spatial/seed learning resumed from checkpoints; they are not wasted-training totals. Original failed starts, partial recoveries and all timers remain recorded.

The two inherited R8 age 100 prefixes are historical cost, not new R9 exposure. Complete 500/300 scientific histories and ordered component definitions are retained. Fractional Spatial pauses omit one complete-epoch timing record each (epochs 473/484); their loss accumulation is checkpointed and their scientific histories remain complete. Complete-epoch timing sums are consequently lower bounds, not fabricated reconstructions. Figure 4 separates raw sampled losses, causal 50-epoch means, PI/LR histories, components and cost.

## Tested recovery and prepared follow-ups

The selected static 300 recipe passed a real four-process test: uninterrupted two epochs, save at one, fresh-process saved-configuration reload/resume to two, and a capture-disabled one-epoch sibling. Model/Adam/PI/random state, loss accumulation, complete histories and typed component append semantics match. The progressive production path has the earlier corresponding real qualification. These short checks establish execution and recovery, not long-horizon efficacy.

[Execution commands](EXECUTION_COMMANDS.md) distinguish executed qualification/cached-assessment commands from future launch examples. The [selected 300-epoch config](configs/StaticBudget_BaseShape_Epoch300.yaml) and [optional progressive 300-epoch config](configs/ProgressiveBudget_BaseShape_Epoch300_Optional.yaml) change only horizon and output identity relative to their qualified primary recipes. An [unexecuted 5,000-epoch config](configs/StaticBudget_BaseShape_Epoch5000_UNEXECUTED.yaml) is CPU-validated preparation only, requires separate authorization and budget, and is not recommended by these learning results. No full-scale follow-up has been launched or queued.

## Figure index

Figures are published exclusively as PDF masters under the explicit user override. Every page is included in the linked master; internal render previews remain on DATA2 and are not publication assets.

1. [Field fidelity: PDF master](figures/fidelity.pdf). Matched VALIDATION100 field ratios, all scheduled ages and condition intervals; the unchanged 1.10 point allowance is marked.

2. [PH, mutual Shape and position: PDF master](figures/morphology.pdf). Three pages: self/mutual PH and location A/R/S, unoptimized field-pair correlation-error changes at 500, and finite/essential PH leaves.

3. [State and Scale costs: PDF master](figures/state_scale.pdf). Three pages: family A/R/S, nonadditive State marginal/mixed views, and all five raw normalized Scale blocks with frozen factors.

4. [Complete training histories and cost: PDF master](figures/training_cost.pdf). For each of the six named arms, one risk/loss page with raw and causal 50-epoch traces plus raw epoch-mean PI-filter/LR panels and one component A/R/S page, followed by the cost page. The inherited primary static controls have component histories beginning at 101; no absent historical prefix is invented.

5. [Physical reconstruction examples: PDF master](figures/physical_examples.pdf). Two SOURCE-chosen frames, 8086 and 8049, compare native J4 ensemble means at 500 with shared reference/SOURCE scales. Every reconstruction panel displays physically weighted field RMSE on the positive native mask. Values are dataset units because inherited SI-unit metadata are unknown; coordinates are stretched for readability. These mean-map errors are distinct from the primary member-MSE budget.

[Main report PDF](report.pdf) · [Run matrix](ROUND9_RUN_MATRIX.md) · [Evidence index](evidence/INDEX.md).
