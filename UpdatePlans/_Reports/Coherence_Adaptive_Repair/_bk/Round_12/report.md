# Round 12: field-constrained coherence repair across two source models

Select epoch 2000 from each application as a scoped PH/event research candidate and close Round 12 learning. FFM retains its PH gain and improves event utility over accepted 1500; Senseiver gains further PH/event utility over accepted 500 and recovers the pressure allowance after its epoch-1000 review failure. All final pooled-member RMSE point guards pass. FFM Scale and ensemble-mean costs, and Senseiver regional and self-essential-PH costs, prevent broad SOURCE replacement. Preserve SOURCE/C8, accepted FFM1500 and the original Senseiver500 decision. The study used 34.8976 of 48 new occupied GPU-hours; no additional TEST access occurred.

| Application | Decision | Selected epoch | Trained terminal | Evidence and material costs |
| --- | --- | --- | --- | --- |
| FFM_Progressive100_MemberMSE03_BaseShape_Continue1500to2000_R12 | adopt scoped PH/event candidate and close FFM learning | 2000 | 2000 | Adopt epoch 2000 as a scoped PH/event candidate: the event score is 36.97% lower than 1500 and 29.79% lower than SOURCE, while PH retains an 11.97% SOURCE gain and is tied with 1500. All member-RMSE point guards pass (worst held-out +4.71%). Held-out Scale remains 7.58% worse than SOURCE and self-location cost persists. Mean RMSE rises as much as 10.43% on TRAIN and 5.71% on VALIDATION, with lower member spread. State and regional gains have trajectory-block sensitivity. Preserve 1500 and SOURCE/C8, and close FFM learning. |
| Senseiver_Progressive100_MemberMSE03_BaseShape_R12 | adopt scoped PH/event candidate and close additional continuation | 2000 | 2000 | Select epoch 2000 for scoped PH/event research. VALIDATION PH improves 6.05%, complete Scale 11.10% and event 35.20% versus SOURCE. All five member-RMSE point guards pass (worst held-out T +4.81%; TRAIN CH4 +1.83%). Versus 500, PH/event scores improve 1.50%/29.84% as points; State/Scale are effectively tied. Regional error rises 10.76% versus SOURCE (6.77% versus 500), and self-essential PH attraction worsens by 0.01689 frozen PH units. TRAIN gains exceed held-out gains. Preserve SOURCE/C8 and the original 500 acceptance; close learning. |

The original Senseiver epoch-500 decision was to adopt scoped deterministic repair and close learning. The later continuation was user-requested; the final decision above selects epoch 2000, while training and the terminal TRAIN800 diagnostic reach epoch 2000. The original decision is bound in the evidence index.

Retain SOURCE/C8 and the accepted FFM epoch 1500 regardless of the two application decisions. The shared frozen observer was fitted from FFM SOURCE; each architecture is compared with its own SOURCE, with no cross-architecture ranking. The FFM 1500 baseline predates this extension. VALIDATION informed development and selection; no new TEST inference or scoring was performed. The old TEST comparison was already exposed and is not independent confirmation of Round 12.

FFM reuses its preserved Round 3 SOURCE C0 and Round 7 training-law field-risk reference, fitted on distinct TRAIN800 panels. Senseiver fits its own SOURCE field risks and C0 from its matched TRAIN800. The transferred procedural controller settings are gamma 11.621005062848388, tau 1 epoch and horizon 10 epochs; they are fixed settings, not newly fitted gains. Genuine J1 has A = S and R = 0 in the deterministic score limit; stochastic spread and signed finite-ensemble correction are unavailable.

The retained update combines three fresh parameter-space ConFIG family rows for State, Scale and PH, divided by the application’s own C0, with the multiplier-weighted gradient of the 3% member-MSE PI field constraint. Clipping and AdamW remain unchanged; there is no native backbone loss. Dense paired ground truth still supplies coherence and active field gradients. The 5% pooled-member-RMSE reporting allowance is a separate held-out decision criterion; the training objective and common frozen held-out observer have distinct roles.

## Figure index

- [Figure 1: ffm tradeoff](#figure-1)
- [Figure 2: ffm epoch2000 field retention](#figure-2)
- [Figure 3: ffm epoch2000 ars 01](#figure-3)
- [Figure 4: ffm epoch2000 ars 02](#figure-4)
- [Figure 5: ffm epoch2000 scale leaves](#figure-5)
- [Figure 6: ffm 2000 minus accepted1500](#figure-6)
- [Figure 7: ffm history constraints](#figure-7)
- [Figure 8: ffm history loss 01](#figure-8)
- [Figure 9: ffm history loss 02](#figure-9)
- [Figure 10: ffm history components 01](#figure-10)
- [Figure 11: ffm history components 02](#figure-11)
- [Figure 12: ffm history components 03](#figure-12)
- [Figure 13: ffm history components 04](#figure-13)
- [Figure 14: ffm history components 05](#figure-14)
- [Figure 15: ffm history components 06](#figure-15)
- [Figure 16: ffm history components 07](#figure-16)
- [Figure 17: ffm history components 08](#figure-17)
- [Figure 18: ffm history components 09](#figure-18)
- [Figure 19: ffm history components 10](#figure-19)
- [Figure 20: ffm history components 11](#figure-20)
- [Figure 21: ffm typical fields 01](#figure-21)
- [Figure 22: ffm typical fields 02](#figure-22)
- [Figure 23: ffm typical fields 03](#figure-23)
- [Figure 24: ffm typical relation task](#figure-24)
- [Figure 25: ffm hard fields 01](#figure-25)
- [Figure 26: ffm hard fields 02](#figure-26)
- [Figure 27: ffm hard fields 03](#figure-27)
- [Figure 28: ffm hard relation task](#figure-28)
- [Figure 29: ffm typical task overlay](#figure-29)
- [Figure 30: ffm hard task overlay](#figure-30)
- [Figure 31: senseiver tradeoff](#figure-31)
- [Figure 32: senseiver epoch100 field retention](#figure-32)
- [Figure 33: senseiver epoch100 ars 01](#figure-33)
- [Figure 34: senseiver epoch100 ars 02](#figure-34)
- [Figure 35: senseiver epoch100 scale leaves](#figure-35)
- [Figure 36: senseiver epoch500 field retention](#figure-36)
- [Figure 37: senseiver epoch500 ars 01](#figure-37)
- [Figure 38: senseiver epoch500 ars 02](#figure-38)
- [Figure 39: senseiver epoch500 scale leaves](#figure-39)
- [Figure 40: senseiver epoch1000 field retention](#figure-40)
- [Figure 41: senseiver epoch1000 ars 01](#figure-41)
- [Figure 42: senseiver epoch1000 ars 02](#figure-42)
- [Figure 43: senseiver epoch1000 scale leaves](#figure-43)
- [Figure 44: senseiver epoch2000 field retention](#figure-44)
- [Figure 45: senseiver epoch2000 ars 01](#figure-45)
- [Figure 46: senseiver epoch2000 ars 02](#figure-46)
- [Figure 47: senseiver epoch2000 scale leaves](#figure-47)
- [Figure 48: senseiver history constraints](#figure-48)
- [Figure 49: senseiver history loss 01](#figure-49)
- [Figure 50: senseiver history loss 02](#figure-50)
- [Figure 51: senseiver history components 01](#figure-51)
- [Figure 52: senseiver history components 02](#figure-52)
- [Figure 53: senseiver history components 03](#figure-53)
- [Figure 54: senseiver history components 04](#figure-54)
- [Figure 55: senseiver history components 05](#figure-55)
- [Figure 56: senseiver history components 06](#figure-56)
- [Figure 57: senseiver history components 07](#figure-57)
- [Figure 58: senseiver history components 08](#figure-58)
- [Figure 59: senseiver history components 09](#figure-59)
- [Figure 60: senseiver history components 10](#figure-60)
- [Figure 61: senseiver history components 11](#figure-61)
- [Figure 62: senseiver typical fields 01](#figure-62)
- [Figure 63: senseiver typical fields 02](#figure-63)
- [Figure 64: senseiver typical fields 03](#figure-64)
- [Figure 65: senseiver typical relation task](#figure-65)
- [Figure 66: senseiver hard fields 01](#figure-66)
- [Figure 67: senseiver hard fields 02](#figure-67)
- [Figure 68: senseiver hard fields 03](#figure-68)
- [Figure 69: senseiver hard relation task](#figure-69)
- [Figure 70: senseiver typical task overlay](#figure-70)
- [Figure 71: senseiver hard task overlay](#figure-71)

## Matched held-out measurements

### Senseiver: matched checkpoint ages

Each age is compared with the same own SOURCE on the matched VALIDATION conditions. Field rows are pooled-member RMSE ratios (the separate point allowance is 1.05). Score change (%) is 100 × (child / SOURCE − 1), so a negative value is a lower score and the age differences on those rows are percentage points relative to SOURCE. Location fair-score deltas use the frozen location unit; self essential PH attraction uses the frozen PH unit. The age-difference columns are descriptive point differences, with no direct age-contrast intervals. The saved own-SOURCE paired-condition and ten-block intervals are reported for each age below.

| Measure | 500 | 1000 | 2000 | 1000 - 500 | 2000 - 1000 | 2000 - 500 |
| --- | --- | --- | --- | --- | --- | --- |
| CH4 pooled-member RMSE ratio | 1.0147 | 1.0054 | 1.0069 | -0.0092783 | 0.0015189 | -0.0077595 |
| CO pooled-member RMSE ratio | 1.0379 | 1.0304 | 1.0378 | -0.0075291 | 0.0074336 | -9.5517e-05 |
| T pooled-member RMSE ratio | 1.0346 | 1.044 | 1.0481 | 0.0094561 | 0.0040398 | 0.013496 |
| U_1 pooled-member RMSE ratio | 1.0173 | 1.0372 | 1.0343 | 0.019845 | -0.0028978 | 0.016947 |
| p pooled-member RMSE ratio | 1.0358 | 1.0903 | 1.044 | 0.054421 | -0.046223 | 0.0081987 |
| State score change (%) | -0.59524 | 4.0888 | -0.59955 | 4.684 | -4.6883 | -0.0043076 |
| Complete expanded Scale score change (%) | -11.339 | -11.147 | -11.102 | 0.19125 | 0.045169 | 0.23642 |
| PH score change (%) | -4.6154 | -3.7789 | -6.047 | 0.83654 | -2.2681 | -1.4315 |
| Event task score change (%) | -7.6306 | -12.62 | -35.198 | -4.9897 | -22.577 | -27.567 |
| Regional task score change (%) | 3.7444 | 5.2856 | 10.763 | 1.5412 | 5.4769 | 7.0181 |
| Self location fair-score delta | -0.20375 | -0.23911 | -0.18751 | -0.035359 | 0.051602 | 0.016243 |
| Mutual location fair-score delta | -0.043943 | 0.36694 | -0.061951 | 0.41088 | -0.42889 | -0.018008 |
| Self essential PH attraction delta | 0.019123 | 0.020999 | 0.016894 | 0.0018759 | -0.0041051 | -0.0022292 |

### FFM_Progressive100_MemberMSE03_BaseShape_Continue1500to2000_R12, epoch 2000

VALIDATION uses 100 matched conditions and J4; physical support: All valid 40,300 native rectilinear sites, native physical area weights; original declared field units.. Each value below compares the child with its own SOURCE.

| Field | Units | SOURCE member RMSE | Child member RMSE | RMSE ratio | Paired 95% | Ten-block 95% | 1.05 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CH4 | dataset units | 0.0092673 | 0.0095127 | 1.0265 | [1.0184, 1.0346] | [1.0147, 1.0371] | pass |
| CO | dataset units | 0.0064945 | 0.0067385 | 1.0376 | [1.03, 1.0448] | [1.0295, 1.0463] | pass |
| T | dataset units | 272.78 | 285.62 | 1.0471 | [1.0387, 1.0556] | [1.0337, 1.0602] | pass |
| U_1 | dataset units | 34.399 | 34.668 | 1.0078 | [1.0012, 1.0146] | [1.0016, 1.0158] | pass |
| p | dataset units | 5639.2 | 5544.5 | 0.98319 | [0.96305, 1.0022] | [0.9601, 1.0086] | pass |

| Field | SOURCE member MSE | Child member MSE | SOURCE mean MSE | Child mean MSE |
| --- | --- | --- | --- | --- |
| CH4 | 8.5883e-05 | 9.0492e-05 | 8.2485e-05 | 8.9003e-05 |
| CO | 4.2179e-05 | 4.5407e-05 | 3.9719e-05 | 4.4385e-05 |
| T | 74409 | 81581 | 71911 | 80171 |
| U_1 | 1183.3 | 1201.9 | 1158.6 | 1192.1 |
| p | 3.1801e+07 | 3.0741e+07 | 3.1637e+07 | 3.0633e+07 |

| Field | SOURCE mean RMSE | Child mean RMSE | SOURCE unbiased variance | Child unbiased variance |
| --- | --- | --- | --- | --- |
| CH4 | 0.0090821 | 0.0094341 | 4.53e-06 | 1.9855e-06 |
| CO | 0.0063023 | 0.0066622 | 3.2793e-06 | 1.3631e-06 |
| T | 268.16 | 283.15 | 3330.6 | 1878.9 |
| U_1 | 34.039 | 34.527 | 32.83 | 13.083 |
| p | 5624.7 | 5534.7 | 2.1889e+05 | 1.4432e+05 |

| Field | SOURCE sensor MSE | Child sensor MSE |
| --- | --- | --- |
| CH4 | unavailable | unavailable |
| CO | unavailable | unavailable |
| T | 0 | 0 |
| U_1 | unavailable | unavailable |
| p | unavailable | unavailable |

Pooled-member RMSE averages squared field errors over conditions, members and declared physical mass before taking the square root. The 1.05 point limit is equivalent to a member-MSE ratio of 1.1025 on the same panel; intervals are not additional pass criteria. Mean MSE and RMSE evaluate the ensemble-mean prediction separately; for genuine J1, mean and member errors coincide and stochastic spread and signed finite-ensemble risk are unavailable. MSE, sensor MSE and variance use squared decoded field units. Near-zero observed-T sensor error reflects the shared final-clamp operator.

| Measure | SOURCE raw | Child raw | Delta / frozen unit | Paired 95% | Ten-block 95% |
| --- | --- | --- | --- | --- | --- |
| State | 0.36045 | 0.35869 | -0.048704 | [-0.31618, 0.21765] | [-0.52441, 0.29935] |
| Complete expanded Scale | 2.2023 | 2.3692 | 0.6422 | [0.54646, 0.73311] | [0.48311, 0.77544] |
| PH | 2.7571 | 2.4271 | -0.24069 | [-0.27616, -0.20922] | [-0.32435, -0.16667] |
| Event task | 0.018868 | 0.013248 | -0.63022 | [-0.80564, -0.46214] | [-0.99604, -0.27511] |
| Regional task | 0.076473 | 0.073935 | -0.0071697 | [-0.02892, 0.01434] | [-0.045884, 0.033577] |

PH finite and essential rows are weighted attraction and positive separation contributions. Each self or mutual total is attraction minus separation, summed over its finite and essential parts. The intervals are the saved paired-condition and ten-block intervals for each displayed component.

| PH component | Child - SOURCE / frozen PH unit | Paired 95% | Ten-block 95% |
| --- | --- | --- | --- |
| Self total score | -0.14773 | [-0.17002, -0.12674] | [-0.20248, -0.1001] |
| Self finite attraction | -0.11971 | [-0.14091, -0.099646] | [-0.17423, -0.072279] |
| Self finite separation | 0.022803 | [0.015614, 0.03012] | [0.013819, 0.032089] |
| Self essential attraction | -0.0097215 | [-0.013041, -0.0062209] | [-0.01371, -0.0053522] |
| Self essential separation | -0.0044992 | [-0.0052736, -0.0037147] | [-0.0050845, -0.0040545] |
| Mutual total score | -0.092954 | [-0.10785, -0.079136] | [-0.12344, -0.062968] |
| Mutual finite attraction | -0.056458 | [-0.069763, -0.044209] | [-0.085637, -0.028019] |
| Mutual finite separation | 0.02265 | [0.019215, 0.026378] | [0.017123, 0.028473] |
| Mutual essential attraction | -0.017407 | [-0.021623, -0.012691] | [-0.021657, -0.012224] |
| Mutual essential separation | -0.0035605 | [-0.0046719, -0.0024436] | [-0.004415, -0.0025686] |

Lower fair and task scores favor the child. Complete expanded Scale is the primary Scale readout; raw core Scale remains a diagnostic. Signed and rho field and field-pair contributions are shown below. Joint, log-power and third-order blocks remain separate; the nonadditive joint anchor is not apportioned to individual leaves. Paired-condition and ten-block intervals summarize sensitivity for this development panel, which is drawn from one trajectory.

| Scale leaf | Fields | SOURCE weighted raw | Child weighted raw | Delta / Scale unit | Paired 95% | Ten-block 95% |
| --- | --- | --- | --- | --- | --- | --- |
| Self signed | CH4 | 0.017236 | 0.018666 | 0.0055044 | [0.0040942, 0.0069704] | [0.0038014, 0.007153] |
| Self signed | CO | 0.019916 | 0.022986 | 0.01182 | [0.010049, 0.013615] | [0.0099562, 0.013906] |
| Self signed | T | 0.01695 | 0.018235 | 0.0049487 | [0.0035628, 0.0063395] | [0.0031517, 0.0066481] |
| Self signed | U_1 | 0.053557 | 0.057079 | 0.013557 | [0.010023, 0.016991] | [0.0098004, 0.016937] |
| Self signed | p | 0.062569 | 0.064779 | 0.0085068 | [0.0048393, 0.012083] | [0.0032687, 0.015558] |
| Mutual signed | CH4 / CO | 0.035384 | 0.040008 | 0.017801 | [0.01524, 0.020436] | [0.015028, 0.020802] |
| Mutual signed | CH4 / T | 0.026456 | 0.028575 | 0.0081573 | [0.0061442, 0.010247] | [0.0056928, 0.010507] |
| Mutual signed | CH4 / U_1 | 0.080199 | 0.085726 | 0.021275 | [0.01653, 0.025917] | [0.015957, 0.025998] |
| Mutual signed | CH4 / p | 0.092252 | 0.096321 | 0.015662 | [0.010719, 0.020805] | [0.0083157, 0.025706] |
| Mutual signed | CO / T | 0.035109 | 0.039917 | 0.018506 | [0.015938, 0.021083] | [0.015646, 0.021489] |
| Mutual signed | CO / U_1 | 0.080694 | 0.087851 | 0.027551 | [0.022725, 0.03229] | [0.022661, 0.031942] |
| Mutual signed | CO / p | 0.091054 | 0.097861 | 0.026201 | [0.021129, 0.031432] | [0.018294, 0.036936] |
| Mutual signed | T / U_1 | 0.080036 | 0.085486 | 0.020982 | [0.016173, 0.025599] | [0.015515, 0.025718] |
| Mutual signed | T / p | 0.092245 | 0.096022 | 0.014539 | [0.0095991, 0.019636] | [0.0073324, 0.0243] |
| Mutual signed | U_1 / p | 0.11743 | 0.12412 | 0.025745 | [0.020318, 0.030972] | [0.017875, 0.033765] |
| Mutual rho | CH4 / CO | 0.0025784 | 0.0029137 | 0.0012905 | [0.00040127, 0.0021831] | [-0.00024334, 0.0025382] |
| Mutual rho | CH4 / T | 0.00019277 | 0.0002295 | 0.00014139 | [6.9507e-05, 0.00022279] | [4.1405e-05, 0.00025158] |
| Mutual rho | CH4 / U_1 | 0.0099502 | 0.01143 | 0.0056953 | [0.003222, 0.0081387] | [0.0034552, 0.0081079] |
| Mutual rho | CH4 / p | 0.014961 | 0.015131 | 0.00065461 | [-0.0019829, 0.0031299] | [-0.0021371, 0.0031763] |
| Mutual rho | CO / T | 0.0023431 | 0.0026882 | 0.0013285 | [0.00053338, 0.0021259] | [0.00021647, 0.0022892] |
| Mutual rho | CO / U_1 | 0.00979 | 0.011547 | 0.0067616 | [0.0047031, 0.0089818] | [0.0044247, 0.0097693] |
| Mutual rho | CO / p | 0.020367 | 0.021189 | 0.0031654 | [-0.000705, 0.0070326] | [-0.0032879, 0.0094688] |
| Mutual rho | T / U_1 | 0.010035 | 0.011548 | 0.0058246 | [0.0034495, 0.0082329] | [0.0038743, 0.0082873] |
| Mutual rho | T / p | 0.015827 | 0.015861 | 0.00013036 | [-0.0026396, 0.0026934] | [-0.003037, 0.0029024] |
| Mutual rho | U_1 / p | 0.02109 | 0.021868 | 0.0029945 | [-0.00092384, 0.0068928] | [-0.0027753, 0.0083898] |

### Senseiver_Progressive100_MemberMSE03_BaseShape_R12, epoch 100

VALIDATION uses 100 matched conditions and J1; physical support: All valid 40,300 native rectilinear sites, native physical area weights; original declared field units.. Each value below compares the child with its own SOURCE.

| Field | Units | SOURCE member RMSE | Child member RMSE | RMSE ratio | Paired 95% | Ten-block 95% | 1.05 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CH4 | dataset units | 0.010558 | 0.010664 | 1.0101 | [1.0047, 1.0157] | [1.0046, 1.0163] | pass |
| CO | dataset units | 0.0070147 | 0.0073729 | 1.0511 | [1.0459, 1.0563] | [1.0456, 1.0565] | above |
| T | dataset units | 284.27 | 291.72 | 1.0262 | [1.0195, 1.0326] | [1.0216, 1.0299] | pass |
| U_1 | dataset units | 33.384 | 34.334 | 1.0285 | [1.0218, 1.0354] | [1.0195, 1.0398] | pass |
| p | dataset units | 5799.1 | 5825 | 1.0045 | [0.98313, 1.0283] | [0.98703, 1.0238] | pass |

| Field | SOURCE member MSE | Child member MSE | SOURCE mean MSE | Child mean MSE |
| --- | --- | --- | --- | --- |
| CH4 | 0.00011146 | 0.00011373 | 0.00011146 | 0.00011373 |
| CO | 4.9207e-05 | 5.4359e-05 | 4.9207e-05 | 5.4359e-05 |
| T | 80812 | 85099 | 80812 | 85099 |
| U_1 | 1114.5 | 1178.8 | 1114.5 | 1178.8 |
| p | 3.3629e+07 | 3.3931e+07 | 3.3629e+07 | 3.3931e+07 |

| Field | SOURCE mean RMSE | Child mean RMSE | SOURCE unbiased variance | Child unbiased variance |
| --- | --- | --- | --- | --- |
| CH4 | 0.010558 | 0.010664 | unavailable | unavailable |
| CO | 0.0070147 | 0.0073729 | unavailable | unavailable |
| T | 284.27 | 291.72 | unavailable | unavailable |
| U_1 | 33.384 | 34.334 | unavailable | unavailable |
| p | 5799.1 | 5825 | unavailable | unavailable |

| Field | SOURCE sensor MSE | Child sensor MSE |
| --- | --- | --- |
| CH4 | unavailable | unavailable |
| CO | unavailable | unavailable |
| T | 0 | 0 |
| U_1 | unavailable | unavailable |
| p | unavailable | unavailable |

Pooled-member RMSE averages squared field errors over conditions, members and declared physical mass before taking the square root. The 1.05 point limit is equivalent to a member-MSE ratio of 1.1025 on the same panel; intervals are not additional pass criteria. Mean MSE and RMSE evaluate the ensemble-mean prediction separately; for genuine J1, mean and member errors coincide and stochastic spread and signed finite-ensemble risk are unavailable. MSE, sensor MSE and variance use squared decoded field units. Near-zero observed-T sensor error reflects the shared final-clamp operator.

| Measure | SOURCE raw | Child raw | Delta / frozen unit | Paired 95% | Ten-block 95% |
| --- | --- | --- | --- | --- | --- |
| State | 0.45626 | 0.43561 | -0.57291 | [-0.77965, -0.35549] | [-0.75923, -0.39363] |
| Complete expanded Scale | 3.0597 | 2.6981 | -1.3919 | [-1.5017, -1.2842] | [-1.5357, -1.2296] |
| PH | 4.2151 | 4.0235 | -0.13972 | [-0.16556, -0.11437] | [-0.19831, -0.081479] |
| Event task | 0.035257 | 0.026692 | -0.96051 | [-1.1008, -0.83076] | [-1.2323, -0.72773] |
| Regional task | 0.080166 | 0.079584 | -0.0016449 | [-0.019673, 0.016108] | [-0.018492, 0.018451] |

PH finite and essential rows are weighted attraction and positive separation contributions. Each self or mutual total is attraction minus separation, summed over its finite and essential parts. The intervals are the saved paired-condition and ten-block intervals for each displayed component.

| PH component | Child - SOURCE / frozen PH unit | Paired 95% | Ten-block 95% |
| --- | --- | --- | --- |
| Self total score | -0.037971 | [-0.054711, -0.021566] | [-0.076825, 0.0027914] |
| Self finite attraction | -0.060115 | [-0.076016, -0.04414] | [-0.097814, -0.019541] |
| Self finite separation | 0 | [0, 0] | [0, 0] |
| Self essential attraction | 0.022144 | [0.017646, 0.026497] | [0.015934, 0.028455] |
| Self essential separation | 0 | [0, 0] | [0, 0] |
| Mutual total score | -0.10175 | [-0.11201, -0.091615] | [-0.12166, -0.082639] |
| Mutual finite attraction | -0.09903 | [-0.10721, -0.091094] | [-0.11667, -0.0813] |
| Mutual finite separation | 0 | [0, 0] | [0, 0] |
| Mutual essential attraction | -0.0027226 | [-0.0071858, 0.0014642] | [-0.010086, 0.0029352] |
| Mutual essential separation | 0 | [0, 0] | [0, 0] |

Lower fair and task scores favor the child. Complete expanded Scale is the primary Scale readout; raw core Scale remains a diagnostic. Signed and rho field and field-pair contributions are shown below. Joint, log-power and third-order blocks remain separate; the nonadditive joint anchor is not apportioned to individual leaves. Paired-condition and ten-block intervals summarize sensitivity for this development panel, which is drawn from one trajectory.

| Scale leaf | Fields | SOURCE weighted raw | Child weighted raw | Delta / Scale unit | Paired 95% | Ten-block 95% |
| --- | --- | --- | --- | --- | --- | --- |
| Self signed | CH4 | 0.025066 | 0.025059 | -2.6044e-05 | [-0.0012893, 0.0013339] | [-0.0019678, 0.0017352] |
| Self signed | CO | 0.030839 | 0.031269 | 0.0016537 | [-0.00029995, 0.0035112] | [-0.0016859, 0.0043517] |
| Self signed | T | 0.019845 | 0.019411 | -0.0016723 | [-0.0029385, -0.00035134] | [-0.003077, -0.00025184] |
| Self signed | U_1 | 0.057787 | 0.058558 | 0.0029676 | [0.00021751, 0.0056366] | [-0.00075176, 0.0073701] |
| Self signed | p | 0.066384 | 0.067107 | 0.0027812 | [0.00030047, 0.0053268] | [-0.0002153, 0.0056964] |
| Mutual signed | CH4 / CO | 0.053377 | 0.053626 | 0.00095726 | [-0.0016359, 0.0035296] | [-0.0027881, 0.0041479] |
| Mutual signed | CH4 / T | 0.042443 | 0.041347 | -0.0042197 | [-0.0059601, -0.002386] | [-0.006066, -0.0025019] |
| Mutual signed | CH4 / U_1 | 0.090026 | 0.09101 | 0.0037882 | [-3.1178e-05, 0.0075064] | [-0.0015081, 0.01007] |
| Mutual signed | CH4 / p | 0.10171 | 0.1026 | 0.0034283 | [4.0102e-06, 0.006941] | [-0.0012325, 0.0079578] |
| Mutual signed | CO / T | 0.050937 | 0.051081 | 0.00055422 | [-0.0020803, 0.0031208] | [-0.0032134, 0.0035657] |
| Mutual signed | CO / U_1 | 0.093737 | 0.094918 | 0.004548 | [0.00085779, 0.0082067] | [-0.0011052, 0.01078] |
| Mutual signed | CO / p | 0.10471 | 0.10577 | 0.0040937 | [0.00053213, 0.0078264] | [0.00058908, 0.0077918] |
| Mutual signed | T / U_1 | 0.087357 | 0.088265 | 0.0034958 | [-0.00028278, 0.0072733] | [-0.0015386, 0.0096119] |
| Mutual signed | T / p | 0.098939 | 0.099785 | 0.0032567 | [-0.00021647, 0.0067333] | [-0.0011588, 0.0072819] |
| Mutual signed | U_1 / p | 0.12611 | 0.12781 | 0.0065451 | [0.0023631, 0.01097] | [0.0011484, 0.012503] |
| Mutual rho | CH4 / CO | 0.0042791 | 0.0045648 | 0.0010997 | [0.0002108, 0.0019504] | [-7.1786e-05, 0.0021248] |
| Mutual rho | CH4 / T | 0.0030872 | 0.0025773 | -0.0019631 | [-0.0024252, -0.0014814] | [-0.0025813, -0.0013307] |
| Mutual rho | CH4 / U_1 | 0.012553 | 0.01174 | -0.0031305 | [-0.0057249, -0.00062046] | [-0.0051807, -0.0012162] |
| Mutual rho | CH4 / p | 0.016609 | 0.016479 | -0.00049943 | [-0.0030143, 0.0019688] | [-0.0041347, 0.0028568] |
| Mutual rho | CO / T | 0.0050749 | 0.0047293 | -0.0013302 | [-0.0024507, -0.00019969] | [-0.0033752, 0.00028658] |
| Mutual rho | CO / U_1 | 0.012451 | 0.011133 | -0.0050727 | [-0.0076535, -0.002626] | [-0.0080587, -0.0024851] |
| Mutual rho | CO / p | 0.023837 | 0.023273 | -0.0021689 | [-0.0052142, 0.00094116] | [-0.0055262, 0.00092465] |
| Mutual rho | T / U_1 | 0.01256 | 0.011914 | -0.0024886 | [-0.0052009, 0.000276] | [-0.0044764, -0.00044224] |
| Mutual rho | T / p | 0.016666 | 0.016395 | -0.0010437 | [-0.0035454, 0.0014999] | [-0.0040223, 0.0016362] |
| Mutual rho | U_1 / p | 0.022475 | 0.0216 | -0.0033684 | [-0.0073368, 0.00040707] | [-0.009935, 0.0027336] |

### Senseiver_Progressive100_MemberMSE03_BaseShape_R12, epoch 500

VALIDATION uses 100 matched conditions and J1; physical support: All valid 40,300 native rectilinear sites, native physical area weights; original declared field units.. Each value below compares the child with its own SOURCE.

| Field | Units | SOURCE member RMSE | Child member RMSE | RMSE ratio | Paired 95% | Ten-block 95% | 1.05 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CH4 | dataset units | 0.010558 | 0.010712 | 1.0147 | [1.0079, 1.0214] | [1.0058, 1.0254] | pass |
| CO | dataset units | 0.0070147 | 0.0072808 | 1.0379 | [1.0334, 1.0428] | [1.031, 1.0471] | pass |
| T | dataset units | 284.27 | 294.1 | 1.0346 | [1.0258, 1.043] | [1.0249, 1.0434] | pass |
| U_1 | dataset units | 33.384 | 33.962 | 1.0173 | [1.0086, 1.026] | [1.0048, 1.0301] | pass |
| p | dataset units | 5799.1 | 6006.9 | 1.0358 | [1.0022, 1.0733] | [1.0021, 1.0719] | pass |

| Field | SOURCE member MSE | Child member MSE | SOURCE mean MSE | Child mean MSE |
| --- | --- | --- | --- | --- |
| CH4 | 0.00011146 | 0.00011475 | 0.00011146 | 0.00011475 |
| CO | 4.9207e-05 | 5.3009e-05 | 4.9207e-05 | 5.3009e-05 |
| T | 80812 | 86495 | 80812 | 86495 |
| U_1 | 1114.5 | 1153.4 | 1114.5 | 1153.4 |
| p | 3.3629e+07 | 3.6082e+07 | 3.3629e+07 | 3.6082e+07 |

| Field | SOURCE mean RMSE | Child mean RMSE | SOURCE unbiased variance | Child unbiased variance |
| --- | --- | --- | --- | --- |
| CH4 | 0.010558 | 0.010712 | unavailable | unavailable |
| CO | 0.0070147 | 0.0072808 | unavailable | unavailable |
| T | 284.27 | 294.1 | unavailable | unavailable |
| U_1 | 33.384 | 33.962 | unavailable | unavailable |
| p | 5799.1 | 6006.9 | unavailable | unavailable |

| Field | SOURCE sensor MSE | Child sensor MSE |
| --- | --- | --- |
| CH4 | unavailable | unavailable |
| CO | unavailable | unavailable |
| T | 0 | 0 |
| U_1 | unavailable | unavailable |
| p | unavailable | unavailable |

Pooled-member RMSE averages squared field errors over conditions, members and declared physical mass before taking the square root. The 1.05 point limit is equivalent to a member-MSE ratio of 1.1025 on the same panel; intervals are not additional pass criteria. Mean MSE and RMSE evaluate the ensemble-mean prediction separately; for genuine J1, mean and member errors coincide and stochastic spread and signed finite-ensemble risk are unavailable. MSE, sensor MSE and variance use squared decoded field units. Near-zero observed-T sensor error reflects the shared final-clamp operator.

| Measure | SOURCE raw | Child raw | Delta / frozen unit | Paired 95% | Ten-block 95% |
| --- | --- | --- | --- | --- | --- |
| State | 0.45626 | 0.45354 | -0.075361 | [-0.38438, 0.25231] | [-0.46132, 0.31655] |
| Complete expanded Scale | 3.0597 | 2.7128 | -1.3355 | [-1.434, -1.2336] | [-1.4812, -1.1665] |
| PH | 4.2151 | 4.0205 | -0.14189 | [-0.16961, -0.11444] | [-0.19682, -0.082501] |
| Event task | 0.035257 | 0.032567 | -0.30169 | [-0.39437, -0.209] | [-0.48281, -0.12147] |
| Regional task | 0.080166 | 0.083168 | 0.0084777 | [-0.0064526, 0.022364] | [-0.0026845, 0.019285] |

PH finite and essential rows are weighted attraction and positive separation contributions. Each self or mutual total is attraction minus separation, summed over its finite and essential parts. The intervals are the saved paired-condition and ten-block intervals for each displayed component.

| PH component | Child - SOURCE / frozen PH unit | Paired 95% | Ten-block 95% |
| --- | --- | --- | --- |
| Self total score | -0.035774 | [-0.053048, -0.018184] | [-0.069325, 0.00047668] |
| Self finite attraction | -0.054897 | [-0.071042, -0.039013] | [-0.087119, -0.018665] |
| Self finite separation | 0 | [0, 0] | [0, 0] |
| Self essential attraction | 0.019123 | [0.014981, 0.023253] | [0.014518, 0.023799] |
| Self essential separation | 0 | [0, 0] | [0, 0] |
| Mutual total score | -0.10611 | [-0.1175, -0.094192] | [-0.13097, -0.081795] |
| Mutual finite attraction | -0.097039 | [-0.10626, -0.087573] | [-0.11537, -0.076873] |
| Mutual finite separation | 0 | [0, 0] | [0, 0] |
| Mutual essential attraction | -0.0090752 | [-0.013339, -0.0048251] | [-0.017772, -0.002111] |
| Mutual essential separation | 0 | [0, 0] | [0, 0] |

Lower fair and task scores favor the child. Complete expanded Scale is the primary Scale readout; raw core Scale remains a diagnostic. Signed and rho field and field-pair contributions are shown below. Joint, log-power and third-order blocks remain separate; the nonadditive joint anchor is not apportioned to individual leaves. Paired-condition and ten-block intervals summarize sensitivity for this development panel, which is drawn from one trajectory.

| Scale leaf | Fields | SOURCE weighted raw | Child weighted raw | Delta / Scale unit | Paired 95% | Ten-block 95% |
| --- | --- | --- | --- | --- | --- | --- |
| Self signed | CH4 | 0.025066 | 0.025446 | 0.0014625 | [8.2355e-05, 0.0029091] | [-0.00060414, 0.0035424] |
| Self signed | CO | 0.030839 | 0.031125 | 0.0010987 | [-0.00035931, 0.0025083] | [-0.0012451, 0.0039151] |
| Self signed | T | 0.019845 | 0.019586 | -0.00099895 | [-0.0025379, 0.00046538] | [-0.0029335, 0.00074817] |
| Self signed | U_1 | 0.057787 | 0.058452 | 0.0025615 | [-0.00039401, 0.0053521] | [-0.0026364, 0.0072901] |
| Self signed | p | 0.066384 | 0.067988 | 0.0061712 | [0.0035255, 0.0090819] | [0.0024061, 0.011266] |
| Mutual signed | CH4 / CO | 0.053377 | 0.053856 | 0.0018454 | [-0.00035606, 0.0041717] | [-0.0014506, 0.0056166] |
| Mutual signed | CH4 / T | 0.042443 | 0.041664 | -0.0029997 | [-0.0051251, -0.00080354] | [-0.0059139, 2.1749e-05] |
| Mutual signed | CH4 / U_1 | 0.090026 | 0.091344 | 0.0050745 | [0.00088084, 0.0091229] | [-0.0020106, 0.011551] |
| Mutual signed | CH4 / p | 0.10171 | 0.10391 | 0.0084849 | [0.0048091, 0.012334] | [0.0029471, 0.01558] |
| Mutual signed | CO / T | 0.050937 | 0.050823 | -0.00044135 | [-0.0026926, 0.0018173] | [-0.0036156, 0.0029673] |
| Mutual signed | CO / U_1 | 0.093737 | 0.094849 | 0.0042806 | [6.2557e-05, 0.0080823] | [-0.0028002, 0.011412] |
| Mutual signed | CO / p | 0.10471 | 0.10691 | 0.0084682 | [0.0047755, 0.012388] | [0.0027817, 0.016157] |
| Mutual signed | T / U_1 | 0.087357 | 0.088165 | 0.0031123 | [-0.0012038, 0.0070424] | [-0.0041523, 0.0096251] |
| Mutual signed | T / p | 0.098939 | 0.10102 | 0.0079991 | [0.0043424, 0.011952] | [0.0027357, 0.015168] |
| Mutual signed | U_1 / p | 0.12611 | 0.12884 | 0.010513 | [0.0060683, 0.015376] | [0.0037698, 0.019325] |
| Mutual rho | CH4 / CO | 0.0042791 | 0.0045596 | 0.0010798 | [0.00032002, 0.0018] | [0.00017217, 0.0018427] |
| Mutual rho | CH4 / T | 0.0030872 | 0.0023827 | -0.0027121 | [-0.0031393, -0.0022682] | [-0.0033466, -0.0021008] |
| Mutual rho | CH4 / U_1 | 0.012553 | 0.011704 | -0.0032675 | [-0.0053336, -0.0011489] | [-0.0058555, -0.001136] |
| Mutual rho | CH4 / p | 0.016609 | 0.015854 | -0.0029061 | [-0.0052537, -0.00063496] | [-0.0068011, 0.0007491] |
| Mutual rho | CO / T | 0.0050749 | 0.00439 | -0.0026363 | [-0.0034918, -0.0018028] | [-0.004171, -0.0014589] |
| Mutual rho | CO / U_1 | 0.012451 | 0.011652 | -0.0030771 | [-0.0049219, -0.0012194] | [-0.0056936, -0.00037498] |
| Mutual rho | CO / p | 0.023837 | 0.022495 | -0.0051638 | [-0.0073942, -0.0029327] | [-0.0068871, -0.0034964] |
| Mutual rho | T / U_1 | 0.01256 | 0.011831 | -0.0028056 | [-0.0053617, -0.00024608] | [-0.0060671, -9.7609e-05] |
| Mutual rho | T / p | 0.016666 | 0.015985 | -0.0026218 | [-0.0050307, -0.00022978] | [-0.0071811, 0.00082797] |
| Mutual rho | U_1 / p | 0.022475 | 0.021908 | -0.002183 | [-0.0050852, 0.00070553] | [-0.0066462, 0.0024773] |

### Senseiver_Progressive100_MemberMSE03_BaseShape_R12, epoch 1000

VALIDATION uses 100 matched conditions and J1; physical support: All valid 40,300 native rectilinear sites, native physical area weights; original declared field units.. Each value below compares the child with its own SOURCE.

| Field | Units | SOURCE member RMSE | Child member RMSE | RMSE ratio | Paired 95% | Ten-block 95% | 1.05 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CH4 | dataset units | 0.010558 | 0.010614 | 1.0054 | [0.9969, 1.0133] | [0.99059, 1.0193] | pass |
| CO | dataset units | 0.0070147 | 0.0072279 | 1.0304 | [1.0242, 1.0365] | [1.0197, 1.0397] | pass |
| T | dataset units | 284.27 | 296.79 | 1.044 | [1.033, 1.0553] | [1.026, 1.062] | pass |
| U_1 | dataset units | 33.384 | 34.625 | 1.0372 | [1.0248, 1.052] | [1.0147, 1.0712] | pass |
| p | dataset units | 5799.1 | 6322.5 | 1.0903 | [1.0422, 1.1439] | [1.0171, 1.1832] | above |

| Field | SOURCE member MSE | Child member MSE | SOURCE mean MSE | Child mean MSE |
| --- | --- | --- | --- | --- |
| CH4 | 0.00011146 | 0.00011266 | 0.00011146 | 0.00011266 |
| CO | 4.9207e-05 | 5.2243e-05 | 4.9207e-05 | 5.2243e-05 |
| T | 80812 | 88083 | 80812 | 88083 |
| U_1 | 1114.5 | 1198.9 | 1114.5 | 1198.9 |
| p | 3.3629e+07 | 3.9973e+07 | 3.3629e+07 | 3.9973e+07 |

| Field | SOURCE mean RMSE | Child mean RMSE | SOURCE unbiased variance | Child unbiased variance |
| --- | --- | --- | --- | --- |
| CH4 | 0.010558 | 0.010614 | unavailable | unavailable |
| CO | 0.0070147 | 0.0072279 | unavailable | unavailable |
| T | 284.27 | 296.79 | unavailable | unavailable |
| U_1 | 33.384 | 34.625 | unavailable | unavailable |
| p | 5799.1 | 6322.5 | unavailable | unavailable |

| Field | SOURCE sensor MSE | Child sensor MSE |
| --- | --- | --- |
| CH4 | unavailable | unavailable |
| CO | unavailable | unavailable |
| T | 0 | 0 |
| U_1 | unavailable | unavailable |
| p | unavailable | unavailable |

Pooled-member RMSE averages squared field errors over conditions, members and declared physical mass before taking the square root. The 1.05 point limit is equivalent to a member-MSE ratio of 1.1025 on the same panel; intervals are not additional pass criteria. Mean MSE and RMSE evaluate the ensemble-mean prediction separately; for genuine J1, mean and member errors coincide and stochastic spread and signed finite-ensemble risk are unavailable. MSE, sensor MSE and variance use squared decoded field units. Near-zero observed-T sensor error reflects the shared final-clamp operator.

| Measure | SOURCE raw | Child raw | Delta / frozen unit | Paired 95% | Ten-block 95% |
| --- | --- | --- | --- | --- | --- |
| State | 0.45626 | 0.47492 | 0.51767 | [0.079703, 1.0176] | [-0.20971, 1.5363] |
| Complete expanded Scale | 3.0597 | 2.7186 | -1.3129 | [-1.4391, -1.1818] | [-1.5174, -1.0844] |
| PH | 4.2151 | 4.0558 | -0.11617 | [-0.14546, -0.086759] | [-0.17807, -0.053283] |
| Event task | 0.035257 | 0.030808 | -0.49897 | [-0.62343, -0.36857] | [-0.76853, -0.24173] |
| Regional task | 0.080166 | 0.084403 | 0.011967 | [-0.011835, 0.036661] | [-0.017561, 0.043263] |

PH finite and essential rows are weighted attraction and positive separation contributions. Each self or mutual total is attraction minus separation, summed over its finite and essential parts. The intervals are the saved paired-condition and ten-block intervals for each displayed component.

| PH component | Child - SOURCE / frozen PH unit | Paired 95% | Ten-block 95% |
| --- | --- | --- | --- |
| Self total score | -0.01693 | [-0.034494, 0.00081924] | [-0.054596, 0.019979] |
| Self finite attraction | -0.03793 | [-0.054163, -0.021849] | [-0.074223, -0.0016106] |
| Self finite separation | 0 | [0, 0] | [0, 0] |
| Self essential attraction | 0.020999 | [0.016481, 0.02535] | [0.017436, 0.02417] |
| Self essential separation | 0 | [0, 0] | [0, 0] |
| Mutual total score | -0.099241 | [-0.11276, -0.085179] | [-0.12652, -0.071804] |
| Mutual finite attraction | -0.095955 | [-0.10633, -0.085118] | [-0.11786, -0.07306] |
| Mutual finite separation | 0 | [0, 0] | [0, 0] |
| Mutual essential attraction | -0.0032865 | [-0.0093824, 0.00332] | [-0.011746, 0.0052895] |
| Mutual essential separation | 0 | [0, 0] | [0, 0] |

Lower fair and task scores favor the child. Complete expanded Scale is the primary Scale readout; raw core Scale remains a diagnostic. Signed and rho field and field-pair contributions are shown below. Joint, log-power and third-order blocks remain separate; the nonadditive joint anchor is not apportioned to individual leaves. Paired-condition and ten-block intervals summarize sensitivity for this development panel, which is drawn from one trajectory.

| Scale leaf | Fields | SOURCE weighted raw | Child weighted raw | Delta / Scale unit | Paired 95% | Ten-block 95% |
| --- | --- | --- | --- | --- | --- | --- |
| Self signed | CH4 | 0.025066 | 0.025333 | 0.0010294 | [-0.00073328, 0.0028896] | [-0.0029983, 0.0049439] |
| Self signed | CO | 0.030839 | 0.031425 | 0.0022545 | [0.00017146, 0.0042003] | [-0.00093456, 0.005893] |
| Self signed | T | 0.019845 | 0.019612 | -0.00089926 | [-0.0026385, 0.00090212] | [-0.0039075, 0.0024525] |
| Self signed | U_1 | 0.057787 | 0.05934 | 0.0059787 | [0.0023486, 0.0096408] | [-0.00026443, 0.012664] |
| Self signed | p | 0.066384 | 0.067405 | 0.003928 | [-0.00048479, 0.0088784] | [-0.0037007, 0.014546] |
| Mutual signed | CH4 / CO | 0.053377 | 0.05416 | 0.0030145 | [-6.7865e-05, 0.0064045] | [-0.0031294, 0.0092138] |
| Mutual signed | CH4 / T | 0.042443 | 0.041452 | -0.0038134 | [-0.006424, -0.0010283] | [-0.0094382, 0.0020392] |
| Mutual signed | CH4 / U_1 | 0.090026 | 0.092395 | 0.0091212 | [0.0041184, 0.01428] | [-0.00024636, 0.018823] |
| Mutual signed | CH4 / p | 0.10171 | 0.10313 | 0.0054667 | [-0.00060848, 0.01208] | [-0.0055674, 0.019464] |
| Mutual signed | CO / T | 0.050937 | 0.051196 | 0.00099532 | [-0.0019894, 0.0040871] | [-0.0041673, 0.0063634] |
| Mutual signed | CO / U_1 | 0.093737 | 0.096216 | 0.0095452 | [0.0044365, 0.014905] | [0.00014998, 0.019819] |
| Mutual signed | CO / p | 0.10471 | 0.10638 | 0.006439 | [0.00023472, 0.013582] | [-0.0042063, 0.020566] |
| Mutual signed | T / U_1 | 0.087357 | 0.089396 | 0.0078505 | [0.0026455, 0.013112] | [-0.00067604, 0.017087] |
| Mutual signed | T / p | 0.098939 | 0.10029 | 0.0052004 | [-0.00094936, 0.012162] | [-0.0056005, 0.019508] |
| Mutual signed | U_1 / p | 0.12611 | 0.12913 | 0.011625 | [0.0043379, 0.019837] | [-0.00078091, 0.028915] |
| Mutual rho | CH4 / CO | 0.0042791 | 0.0046152 | 0.0012935 | [0.00045284, 0.002146] | [5.9802e-06, 0.0027853] |
| Mutual rho | CH4 / T | 0.0030872 | 0.0022743 | -0.0031292 | [-0.0035591, -0.0026896] | [-0.003658, -0.0026145] |
| Mutual rho | CH4 / U_1 | 0.012553 | 0.011502 | -0.004046 | [-0.0061615, -0.0018096] | [-0.00604, -0.0020674] |
| Mutual rho | CH4 / p | 0.016609 | 0.015473 | -0.0043735 | [-0.0073898, -0.0016707] | [-0.0091238, -0.00084645] |
| Mutual rho | CO / T | 0.0050749 | 0.0043866 | -0.0026495 | [-0.0037429, -0.0015087] | [-0.0045589, -0.0010018] |
| Mutual rho | CO / U_1 | 0.012451 | 0.011118 | -0.0051295 | [-0.0070034, -0.0032544] | [-0.0065992, -0.0036417] |
| Mutual rho | CO / p | 0.023837 | 0.021298 | -0.0097727 | [-0.012763, -0.0070016] | [-0.012789, -0.0064862] |
| Mutual rho | T / U_1 | 0.01256 | 0.011485 | -0.0041385 | [-0.0063912, -0.0018099] | [-0.0064276, -0.0017946] |
| Mutual rho | T / p | 0.016666 | 0.015478 | -0.004572 | [-0.0078573, -0.0016244] | [-0.0095601, -0.0012379] |
| Mutual rho | U_1 / p | 0.022475 | 0.021204 | -0.004894 | [-0.0088685, -0.0012442] | [-0.0094148, -0.00053731] |

### Senseiver_Progressive100_MemberMSE03_BaseShape_R12, epoch 2000

VALIDATION uses 100 matched conditions and J1; physical support: All valid 40,300 native rectilinear sites, native physical area weights; original declared field units.. Each value below compares the child with its own SOURCE.

| Field | Units | SOURCE member RMSE | Child member RMSE | RMSE ratio | Paired 95% | Ten-block 95% | 1.05 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CH4 | dataset units | 0.010558 | 0.01063 | 1.0069 | [0.99829, 1.0155] | [0.99443, 1.0193] | pass |
| CO | dataset units | 0.0070147 | 0.0072801 | 1.0378 | [1.0313, 1.0445] | [1.0289, 1.0452] | pass |
| T | dataset units | 284.27 | 297.94 | 1.0481 | [1.0371, 1.0597] | [1.0308, 1.0664] | pass |
| U_1 | dataset units | 33.384 | 34.528 | 1.0343 | [1.0221, 1.0472] | [1.0106, 1.0591] | pass |
| p | dataset units | 5799.1 | 6054.4 | 1.044 | [1.0038, 1.0881] | [0.99728, 1.0941] | pass |

| Field | SOURCE member MSE | Child member MSE | SOURCE mean MSE | Child mean MSE |
| --- | --- | --- | --- | --- |
| CH4 | 0.00011146 | 0.000113 | 0.00011146 | 0.000113 |
| CO | 4.9207e-05 | 5.3e-05 | 4.9207e-05 | 5.3e-05 |
| T | 80812 | 88766 | 80812 | 88766 |
| U_1 | 1114.5 | 1192.2 | 1114.5 | 1192.2 |
| p | 3.3629e+07 | 3.6656e+07 | 3.3629e+07 | 3.6656e+07 |

| Field | SOURCE mean RMSE | Child mean RMSE | SOURCE unbiased variance | Child unbiased variance |
| --- | --- | --- | --- | --- |
| CH4 | 0.010558 | 0.01063 | unavailable | unavailable |
| CO | 0.0070147 | 0.0072801 | unavailable | unavailable |
| T | 284.27 | 297.94 | unavailable | unavailable |
| U_1 | 33.384 | 34.528 | unavailable | unavailable |
| p | 5799.1 | 6054.4 | unavailable | unavailable |

| Field | SOURCE sensor MSE | Child sensor MSE |
| --- | --- | --- |
| CH4 | unavailable | unavailable |
| CO | unavailable | unavailable |
| T | 0 | 0 |
| U_1 | unavailable | unavailable |
| p | unavailable | unavailable |

Pooled-member RMSE averages squared field errors over conditions, members and declared physical mass before taking the square root. The 1.05 point limit is equivalent to a member-MSE ratio of 1.1025 on the same panel; intervals are not additional pass criteria. Mean MSE and RMSE evaluate the ensemble-mean prediction separately; for genuine J1, mean and member errors coincide and stochastic spread and signed finite-ensemble risk are unavailable. MSE, sensor MSE and variance use squared decoded field units. Near-zero observed-T sensor error reflects the shared final-clamp operator.

| Measure | SOURCE raw | Child raw | Delta / frozen unit | Paired 95% | Ten-block 95% |
| --- | --- | --- | --- | --- | --- |
| State | 0.45626 | 0.45353 | -0.075906 | [-0.42662, 0.31828] | [-0.46721, 0.39374] |
| Complete expanded Scale | 3.0597 | 2.72 | -1.3076 | [-1.4271, -1.1849] | [-1.496, -1.1068] |
| PH | 4.2151 | 3.9602 | -0.1859 | [-0.21551, -0.15579] | [-0.24338, -0.12644] |
| Event task | 0.035257 | 0.022847 | -1.3916 | [-1.5913, -1.197] | [-1.8706, -0.93784] |
| Regional task | 0.080166 | 0.088794 | 0.024368 | [0.0032874, 0.04565] | [0.0052837, 0.050827] |

PH finite and essential rows are weighted attraction and positive separation contributions. Each self or mutual total is attraction minus separation, summed over its finite and essential parts. The intervals are the saved paired-condition and ten-block intervals for each displayed component.

| PH component | Child - SOURCE / frozen PH unit | Paired 95% | Ten-block 95% |
| --- | --- | --- | --- |
| Self total score | -0.054548 | [-0.072912, -0.035981] | [-0.091101, -0.019081] |
| Self finite attraction | -0.071442 | [-0.088672, -0.054365] | [-0.10736, -0.036015] |
| Self finite separation | 0 | [0, 0] | [0, 0] |
| Self essential attraction | 0.016894 | [0.012476, 0.021105] | [0.01369, 0.020055] |
| Self essential separation | 0 | [0, 0] | [0, 0] |
| Mutual total score | -0.13135 | [-0.14442, -0.11796] | [-0.15765, -0.10393] |
| Mutual finite attraction | -0.11644 | [-0.12657, -0.10605] | [-0.13698, -0.094839] |
| Mutual finite separation | 0 | [0, 0] | [0, 0] |
| Mutual essential attraction | -0.014911 | [-0.020961, -0.0090741] | [-0.02634, -0.0059889] |
| Mutual essential separation | 0 | [0, 0] | [0, 0] |

Lower fair and task scores favor the child. Complete expanded Scale is the primary Scale readout; raw core Scale remains a diagnostic. Signed and rho field and field-pair contributions are shown below. Joint, log-power and third-order blocks remain separate; the nonadditive joint anchor is not apportioned to individual leaves. Paired-condition and ten-block intervals summarize sensitivity for this development panel, which is drawn from one trajectory.

| Scale leaf | Fields | SOURCE weighted raw | Child weighted raw | Delta / Scale unit | Paired 95% | Ten-block 95% |
| --- | --- | --- | --- | --- | --- | --- |
| Self signed | CH4 | 0.025066 | 0.025212 | 0.00056241 | [-0.0013956, 0.0025521] | [-0.0031422, 0.0042196] |
| Self signed | CO | 0.030839 | 0.03175 | 0.0035065 | [0.0014939, 0.0056913] | [0.0012467, 0.0062642] |
| Self signed | T | 0.019845 | 0.019632 | -0.00081925 | [-0.0025046, 0.00094008] | [-0.0036153, 0.0024644] |
| Self signed | U_1 | 0.057787 | 0.058569 | 0.0030095 | [-0.00062586, 0.0067709] | [-0.0036598, 0.0096918] |
| Self signed | p | 0.066384 | 0.067326 | 0.0036239 | [-0.00044174, 0.0081006] | [-0.0027662, 0.011892] |
| Mutual signed | CH4 / CO | 0.053377 | 0.054522 | 0.0044077 | [0.0010675, 0.0080903] | [-0.00081611, 0.0101] |
| Mutual signed | CH4 / T | 0.042443 | 0.04134 | -0.0042451 | [-0.0070468, -0.0012125] | [-0.0097102, 0.0016261] |
| Mutual signed | CH4 / U_1 | 0.090026 | 0.091419 | 0.0053656 | [0.00019915, 0.010773] | [-0.0047961, 0.015543] |
| Mutual signed | CH4 / p | 0.10171 | 0.10281 | 0.0042448 | [-0.0011789, 0.0099523] | [-0.0054197, 0.015793] |
| Mutual signed | CO / T | 0.050937 | 0.051621 | 0.0026327 | [-0.00042253, 0.0059244] | [-0.0015156, 0.0072324] |
| Mutual signed | CO / U_1 | 0.093737 | 0.095436 | 0.0065425 | [0.001381, 0.011848] | [-0.0030299, 0.016636] |
| Mutual signed | CO / p | 0.10471 | 0.10641 | 0.0065751 | [0.0009829, 0.012543] | [-0.0031598, 0.018181] |
| Mutual signed | T / U_1 | 0.087357 | 0.08835 | 0.0038226 | [-0.0015184, 0.0092243] | [-0.0061115, 0.013863] |
| Mutual signed | T / p | 0.098939 | 0.10016 | 0.004718 | [-0.00092774, 0.010837] | [-0.0044227, 0.016158] |
| Mutual signed | U_1 / p | 0.12611 | 0.12825 | 0.0082095 | [0.0013154, 0.015587] | [-0.0031607, 0.022367] |
| Mutual rho | CH4 / CO | 0.0042791 | 0.0047159 | 0.0016814 | [0.00069774, 0.0027854] | [0.00010712, 0.0035174] |
| Mutual rho | CH4 / T | 0.0030872 | 0.0022544 | -0.0032059 | [-0.0037225, -0.0026784] | [-0.0037438, -0.0026862] |
| Mutual rho | CH4 / U_1 | 0.012553 | 0.012335 | -0.00083957 | [-0.003017, 0.0014062] | [-0.0026677, 0.0011474] |
| Mutual rho | CH4 / p | 0.016609 | 0.015824 | -0.0030218 | [-0.0057074, -0.00033801] | [-0.0062851, 0.00073346] |
| Mutual rho | CO / T | 0.0050749 | 0.0044776 | -0.0022993 | [-0.0034924, -0.0010451] | [-0.00376, -0.0010626] |
| Mutual rho | CO / U_1 | 0.012451 | 0.011417 | -0.0039815 | [-0.0060402, -0.001887] | [-0.0061172, -0.0017007] |
| Mutual rho | CO / p | 0.023837 | 0.022481 | -0.0052205 | [-0.0085961, -0.0019276] | [-0.0097713, -0.00026863] |
| Mutual rho | T / U_1 | 0.01256 | 0.012234 | -0.0012534 | [-0.0037715, 0.0012921] | [-0.0044283, 0.0016775] |
| Mutual rho | T / p | 0.016666 | 0.015898 | -0.0029562 | [-0.0059709, 4.863e-05] | [-0.0053653, -0.0003413] |
| Mutual rho | U_1 / p | 0.022475 | 0.0216 | -0.0033681 | [-0.0080825, 0.00095755] | [-0.0085233, 0.0020951] |

## FFM epoch 2000 compared directly with accepted epoch 1500

The first table reports pooled-member RMSE ratios and differences.

| Field | 1500 / SOURCE | 2000 / SOURCE | 2000 / 1500 | RMSE 2000 - 1500 | Paired ratio 95% | Ten-block ratio 95% |
| --- | --- | --- | --- | --- | --- | --- |
| CH4 | 1.0242 | 1.0265 | 1.0023 | 2.1422e-05 | [0.99427, 1.0105] | [0.98785, 1.0143] |
| CO | 1.0358 | 1.0376 | 1.0017 | 1.149e-05 | [0.99552, 1.008] | [0.9933, 1.0106] |
| T | 1.0444 | 1.0471 | 1.0026 | 0.73807 | [0.99455, 1.011] | [0.98826, 1.0148] |
| U_1 | 1.0127 | 1.0078 | 0.99517 | -0.16809 | [0.98704, 1.0034] | [0.98472, 1.0069] |
| p | 1.0028 | 0.98319 | 0.98048 | -110.38 | [0.96027, 0.99942] | [0.95178, 1.0091] |

The following descriptive ratios compare ensemble-mean RMSE and unbiased member variance on the same conditions, using condition-averaged squared errors or variance before forming each ratio. No intervals are calculated for these additional points.

| Field | Mean RMSE 2000 / 1500 | Unbiased variance 2000 / 1500 |
| --- | --- | --- |
| CH4 | 1.0026 | 0.96002 |
| CO | 1.0022 | 0.95905 |
| T | 1.0032 | 0.94469 |
| U_1 | 0.99477 | 1.0978 |
| p | 0.98051 | 0.94666 |

| Measure | 1500 raw | 2000 raw | Difference / frozen unit | Paired 95% | Ten-block 95% |
| --- | --- | --- | --- | --- | --- |
| State | 0.37278 | 0.35869 | -0.39099 | [-0.68317, -0.11575] | [-0.80597, 0.05655] |
| Complete expanded Scale | 2.3689 | 2.3692 | 0.0011945 | [-0.10169, 0.094006] | [-0.14519, 0.14675] |
| PH | 2.4357 | 2.4271 | -0.0062891 | [-0.024725, 0.011823] | [-0.0267, 0.013158] |
| Event task | 0.021019 | 0.013248 | -0.87144 | [-1.0561, -0.6779] | [-1.274, -0.46862] |
| Regional task | 0.076047 | 0.073935 | -0.0059653 | [-0.024971, 0.012126] | [-0.023579, 0.015546] |

| Measure | Component | 2000 - 1500 | Paired 95% | Ten-block 95% |
| --- | --- | --- | --- | --- |
| PH self | Attraction | 0.0088183 | [-0.0084336, 0.025207] | [-0.0013416, 0.019926] |
| PH self | Positive separation | 0.0069863 | [-0.00039659, 0.014418] | [-0.0020557, 0.015444] |
| PH self | Fair score | 0.001832 | [-0.014131, 0.017307] | [-0.010032, 0.015665] |
| Location self | Attraction | 0.040237 | [-0.03038, 0.10952] | [-0.018346, 0.1008] |
| Location self | Positive separation | -0.0076014 | [-0.014324, -0.00031543] | [-0.016828, 0.0011537] |
| Location self | Fair score | 0.047838 | [-0.025666, 0.1193] | [-0.011157, 0.10951] |
| PH mutual | Attraction | -0.0053173 | [-0.019134, 0.0072588] | [-0.022433, 0.01169] |
| PH mutual | Positive separation | 0.0051376 | [0.0015701, 0.0089677] | [-0.00020635, 0.010564] |
| PH mutual | Fair score | -0.010455 | [-0.023939, 0.0023835] | [-0.028571, 0.0051943] |
| Location mutual | Attraction | -0.24182 | [-0.52255, 0.032175] | [-0.6733, 0.17762] |
| Location mutual | Positive separation | -0.0055801 | [-0.013111, 0.0028803] | [-0.016586, 0.0041336] |
| Location mutual | Fair score | -0.23624 | [-0.51707, 0.039418] | [-0.66968, 0.1879] |

## Terminal TRAIN diagnostics

### FFM_Progressive100_MemberMSE03_BaseShape_Continue1500to2000_R12: epoch 2000 TRAIN800 terminal diagnostic

Matched terminal diagnostic on 800 training conditions; coherence deltas use the frozen unit and field ratios use own SOURCE. Ten-block intervals are unavailable for these cached TRAIN800 diagnostics.

| Measure | SOURCE raw | Child raw | Delta / frozen unit | Paired 95% |
| --- | --- | --- | --- | --- |
| State | 0.036038 | 0.026883 | -0.25402 | [-0.27206, -0.23757] |
| Complete expanded Scale | 0.27539 | 0.24678 | -0.11012 | [-0.12311, -0.097846] |
| PH | 1.3711 | 0.96328 | -0.29744 | [-0.30555, -0.28981] |

| Field | Units | SOURCE member RMSE | Child member RMSE | RMSE ratio | Paired 95% | Ten-block 95% | 1.05 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CH4 | dataset units | 0.0027792 | 0.0027902 | 1.004 | [0.99686, 1.0109] | unavailable | pass |
| CO | dataset units | 0.0025079 | 0.0025212 | 1.0053 | [0.99929, 1.0113] | unavailable | pass |
| T | dataset units | 82.422 | 83.534 | 1.0135 | [1.0074, 1.0195] | unavailable | pass |
| U_1 | dataset units | 7.8246 | 7.9841 | 1.0204 | [1.0151, 1.0257] | unavailable | pass |
| p | dataset units | 850.05 | 852.89 | 1.0033 | [0.99389, 1.0124] | unavailable | pass |

| Field | SOURCE member MSE | Child member MSE | SOURCE mean MSE | Child mean MSE |
| --- | --- | --- | --- | --- |
| CH4 | 7.7238e-06 | 7.7853e-06 | 5.5521e-06 | 6.7712e-06 |
| CO | 6.2894e-06 | 6.3564e-06 | 4.6477e-06 | 5.6649e-06 |
| T | 6793.3 | 6978 | 5227.3 | 6000.5 |
| U_1 | 61.225 | 63.745 | 48.257 | 57.366 |
| p | 7.2259e+05 | 7.2742e+05 | 6.3263e+05 | 6.5464e+05 |

| Field | SOURCE mean RMSE | Child mean RMSE | SOURCE unbiased variance | Child unbiased variance |
| --- | --- | --- | --- | --- |
| CH4 | 0.0023563 | 0.0026022 | 2.8956e-06 | 1.3521e-06 |
| CO | 0.0021558 | 0.0023801 | 2.189e-06 | 9.2201e-07 |
| T | 72.3 | 77.463 | 2088.1 | 1303.4 |
| U_1 | 6.9468 | 7.5741 | 17.29 | 8.5052 |
| p | 795.38 | 809.1 | 1.1995e+05 | 97042 |

| Field | SOURCE sensor MSE | Child sensor MSE |
| --- | --- | --- |
| CH4 | unavailable | unavailable |
| CO | unavailable | unavailable |
| T | 0 | 0 |
| U_1 | unavailable | unavailable |
| p | unavailable | unavailable |

Pooled-member RMSE averages squared field errors over conditions, members and declared physical mass before taking the square root. The 1.05 point limit is equivalent to a member-MSE ratio of 1.1025 on the same panel; intervals are not additional pass criteria. Mean MSE and RMSE evaluate the ensemble-mean prediction separately; for genuine J1, mean and member errors coincide and stochastic spread and signed finite-ensemble risk are unavailable. MSE, sensor MSE and variance use squared decoded field units. Near-zero observed-T sensor error reflects the shared final-clamp operator.

### Senseiver_Progressive100_MemberMSE03_BaseShape_R12: epoch 2000 TRAIN800 terminal diagnostic

Matched terminal diagnostic on 800 training conditions; coherence deltas use the frozen unit and field ratios use own SOURCE. Ten-block intervals are unavailable for these cached TRAIN800 diagnostics.

| Measure | SOURCE raw | Child raw | Delta / frozen unit | Paired 95% |
| --- | --- | --- | --- | --- |
| State | 0.123 | 0.083561 | -1.0943 | [-1.1091, -1.0797] |
| Complete expanded Scale | 1.1501 | 0.6421 | -1.9556 | [-1.9987, -1.9156] |
| PH | 2.7628 | 2.4186 | -0.25104 | [-0.25975, -0.24147] |

| Field | Units | SOURCE member RMSE | Child member RMSE | RMSE ratio | Paired 95% | Ten-block 95% | 1.05 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CH4 | dataset units | 0.0027486 | 0.002799 | 1.0183 | [1.0055, 1.0315] | unavailable | pass |
| CO | dataset units | 0.0024887 | 0.0025232 | 1.0139 | [1.0028, 1.0247] | unavailable | pass |
| T | dataset units | 216.02 | 195.42 | 0.90463 | [0.9021, 0.90714] | unavailable | pass |
| U_1 | dataset units | 8.8797 | 8.9696 | 1.0101 | [1.0043, 1.0163] | unavailable | pass |
| p | dataset units | 1066.6 | 1081.8 | 1.0143 | [1.0078, 1.0206] | unavailable | pass |

| Field | SOURCE member MSE | Child member MSE | SOURCE mean MSE | Child mean MSE |
| --- | --- | --- | --- | --- |
| CH4 | 7.5549e-06 | 7.8347e-06 | 7.5549e-06 | 7.8347e-06 |
| CO | 6.1934e-06 | 6.3664e-06 | 6.1934e-06 | 6.3664e-06 |
| T | 46664 | 38188 | 46664 | 38188 |
| U_1 | 78.849 | 80.453 | 78.849 | 80.453 |
| p | 1.1376e+06 | 1.1703e+06 | 1.1376e+06 | 1.1703e+06 |

| Field | SOURCE mean RMSE | Child mean RMSE | SOURCE unbiased variance | Child unbiased variance |
| --- | --- | --- | --- | --- |
| CH4 | 0.0027486 | 0.002799 | unavailable | unavailable |
| CO | 0.0024887 | 0.0025232 | unavailable | unavailable |
| T | 216.02 | 195.42 | unavailable | unavailable |
| U_1 | 8.8797 | 8.9696 | unavailable | unavailable |
| p | 1066.6 | 1081.8 | unavailable | unavailable |

| Field | SOURCE sensor MSE | Child sensor MSE |
| --- | --- | --- |
| CH4 | unavailable | unavailable |
| CO | unavailable | unavailable |
| T | 0 | 0 |
| U_1 | unavailable | unavailable |
| p | unavailable | unavailable |

Pooled-member RMSE averages squared field errors over conditions, members and declared physical mass before taking the square root. The 1.05 point limit is equivalent to a member-MSE ratio of 1.1025 on the same panel; intervals are not additional pass criteria. Mean MSE and RMSE evaluate the ensemble-mean prediction separately; for genuine J1, mean and member errors coincide and stochastic spread and signed finite-ensemble risk are unavailable. MSE, sensor MSE and variance use squared decoded field units. Near-zero observed-T sensor error reflects the shared final-clamp operator.

## Training, engineering and cost

Retain the independently qualified FFM joint-selected-family-field executor. Reject optional Scale fixed-invariant reuse: balanced complete-epoch reduction was 0.3176%, too small to retain extra code. Reject the joint executor for this Senseiver application: its isolated active action exceeded unchanged elementwise tolerances in the Shape row and two actual Adam displacement elements. Adopt the incumbent factored executor after actual fresh-process recovery and active PI action checks passed; repeated active actions matched exactly. Reuse completed own-SOURCE calibration, bank and common prefit. These qualifications establish execution, not learning efficacy; no joint Senseiver speed claim is made.

| Application | Saved family VJP executor |
| --- | --- |
| FFM_Progressive100_MemberMSE03_BaseShape_Continue1500to2000_R12 | joint_selected_family_field |
| Senseiver_Progressive100_MemberMSE03_BaseShape_R12 | factored |

Executor names come from each completed lane’s saved training configuration. The engineering disposition explains qualification and rejected attempts; their occupied-GPU costs are reported below when available.

| Application | Terminal epoch | Objective visits | TRAIN8000 pass equivalents | Timed epochs | Median complete epoch (s) | Complete-epoch wall (s) |
| --- | --- | --- | --- | --- | --- | --- |
| FFM_Progressive100_MemberMSE03_BaseShape_Continue1500to2000_R12 | 2000 | 1536000 | 192 | 2000 | 80.965 | 1.7366e+05 |
| Senseiver_Progressive100_MemberMSE03_BaseShape_R12 | 2000 | 1536000 | 192 | 2000 | 33.375 | 74018 |

Complete-epoch timing includes data wait and callbacks where recorded; device occupation and assessment CPU work are separate. The table includes inherited FFM history, and is not the newly occupied campaign GPU time.

| Application | Round 12 epoch span | Timed complete epochs | Median complete epoch (s) | Complete-epoch wall (s) |
| --- | --- | --- | --- | --- |
| FFM_Progressive100_MemberMSE03_BaseShape_Continue1500to2000_R12 | 1500 to 2000 | 500 | 81.378 | 47974 |
| Senseiver_Progressive100_MemberMSE03_BaseShape_R12 | 0 to 2000 | 2000 | 33.375 | 74018 |

The Round 12 timing rows include only completed recorded epochs after the campaign boundaries; they exclude partial epochs, preparation, assessment and any lease overhead. Occupied GPU-hours, including failures, are reported separately below.

| Recorded scope | Value | Evidence and interpretation |
| --- | --- | --- |
| Occupied GPU-hours including failures | 34.898 | 19 unique closed leases, 34.897644 GPU-h of the 48 GPU-h cap; 0.518344 GPU-h are the two failed preparation attempts. Enclosing leases counted once. |
| Assessment GPU generation | 818.2 | 818.202 GPU-seconds across nine SOURCE, intermediate and endpoint generation leases; CPU scoring is separate. |
| CPU score work and wall | 3679.6 | 3679.633 known external child CPU-seconds and 2473.480 summed external job-wall seconds, including baseline, bank and scoring jobs. Some clocks unavailable; job wall intervals can overlap each other and GPU time. CPU inside GPU leases excluded. |
| Final CPU queue tail | 185.61 | Senseiver epoch2000: 185.447 s from final TRAIN generation lease end to last required score/position stage, 185.607 s to parent bundle receipt. FFM terminal tail was 620.833 s to its last required stage. Report work is excluded. |
| Peak allocated and reserved memory | FFM 37.067/42.023 GiB; Senseiver 6.709/8.111 GiB | Maximum observed allocated/reserved peaks across production training segments after the trainer reset its peak counters; earlier preparation and assessment peaks are not comprehensively measured. Models ran on separate devices. |
| Device and qualification failures | 2 failed preparation leases | Both were Senseiver preparation; 1866.040 GPU-seconds are already included. Both historical devices were NVIDIA RTX 6000 Ada Generation. The unsuccessful optional Scale candidate was measured and rejected; this is not an additional failed lease. |
| Successful learning occupied GPU-hours | FFM 13.329424 h; Senseiver 20.570913 h | FFM adds 500 epochs to its protected epoch1500 state; Senseiver adds 2000 epochs from its own SOURCE. Values are separate-device lease totals including setup, not matched architecture timing comparisons. |
| Preparation and qualification occupied GPU-hours | 0.77003 | Includes optional Scale qualification and both failed attempts; no nested stage is charged again. |
| Elapsed campaign time through final CPU receipt | 28.486 | 28.486464 h from execution scope start to final assessment-bundle receipt, including offline time, monitoring and scheduling waits, overlapping GPU/CPU work and intervening gaps. Final report production is excluded; this is not summed GPU time. |

## Figures

Example panels use the selected checkpoint when its matched assessment is present; if the selected checkpoint is SOURCE or the retained FFM 1500 without a matching Round 12 assessment, they instead show the labeled terminal diagnostic. Conditions were selected from SOURCE before examining child outcomes.

### Figure 1

![ffm tradeoff](figures/ffm_tradeoff.png)

Figure 1. Each point is an actually assessed age, with its own SOURCE denominator. Lower fair score favors the child. Results are development-panel evidence and the two architectures are not ranked against each other. [PDF master](figures/ffm_tradeoff.pdf).

### Figure 2

![ffm epoch2000 field retention](figures/ffm_epoch2000_field_retention.png)

Figure 2. Each field uses its declared physical mask and decoded dataset units. Blue and orange intervals denote paired-condition and ten-block 95% intervals, respectively; dashed red denotes the 5% pooled-member-RMSE allowance. Member and mean ratios use their own SOURCE denominators. For J4, the ensemble-mean prediction error is shown separately from pooled-member error. [PDF master](figures/ffm_epoch2000_field_retention.pdf).

### Figure 3

![ffm epoch2000 ars 01](figures/ffm_epoch2000_ars_01.png)

Figure 3. Child minus own SOURCE; black dots are paired mean differences, blue intervals are paired-condition 95% and orange intervals are ten-block 95%. A/R/S means attraction, positive separation and fair score; S = A - R. State and complete Scale are divided by their frozen units; PH uses raw observer units and location uses its TRAIN unit. Complete expanded Scale is the primary Scale definition. [PDF master](figures/ffm_epoch2000_ars_01.pdf).

### Figure 4

![ffm epoch2000 ars 02](figures/ffm_epoch2000_ars_02.png)

Figure 4. Child minus own SOURCE; black dots are paired mean differences, blue intervals are paired-condition 95% and orange intervals are ten-block 95%. A/R/S means attraction, positive separation and fair score; S = A - R. State and complete Scale are divided by their frozen units; PH uses raw observer units and location uses its TRAIN unit. Scale block A/R/S are shown in their saved raw block units divided by the frozen Scale unit; they are not separately weighted aggregate contributions. [PDF master](figures/ffm_epoch2000_ars_02.pdf).

### Figure 5

![ffm epoch2000 scale leaves](figures/ffm_epoch2000_scale_leaves.png)

Figure 5. Every signed self, signed mutual and rho mutual leaf is named by its actual field or field pair. Dots are child-minus-own-SOURCE differences in the weighted expanded contribution divided by the frozen Scale unit; blue and orange intervals are paired-condition and ten-block 95% intervals. Signed and rho leaves reconstruct their respective weighted blocks. Joint, log-power and third-order blocks remain separate; the nonadditive joint anchor is not apportioned among these leaves. [PDF master](figures/ffm_epoch2000_scale_leaves.pdf).

### Figure 6

![ffm 2000 minus accepted1500](figures/ffm_2000_minus_accepted1500.png)

Figure 6. Matched epoch 2000 versus accepted epoch 1500; blue and orange show paired-condition and ten-block 95% intervals. Pooled-member field RMSE ratios and score changes use the same saved conditions, with no additional inference. Lower scores favor epoch 2000. [PDF master](figures/ffm_2000_minus_accepted1500.pdf).

### Figure 7

![ffm history constraints](figures/ffm_history_constraints.png)

Figure 7. Changing-draw sampled TRAIN risk and feedback, reconstructed from every saved action; the 3% member-MSE training allowance is separate from the 5% held-out member-RMSE decision allowance. No scalar ConFIG objective is implied. The vertical dotted line marks inherited epoch 1500; epochs 1501 to 2000 are new Round 12 training. [PDF master](figures/ffm_history_constraints.pdf).

### Figure 8

![ffm history loss 01](figures/ffm_history_loss_01.png)

Figure 8. Recorded sampled training losses and gradient-direction diagnostics are displayed individually; the plotted quantities do not define a scalar ConFIG objective. The vertical dotted line marks inherited epoch 1500; epochs 1501 to 2000 are new Round 12 training. [PDF master](figures/ffm_history_loss_01.pdf).

### Figure 9

![ffm history loss 02](figures/ffm_history_loss_02.png)

Figure 9. Recorded sampled training losses and gradient-direction diagnostics are displayed individually; the plotted quantities do not define a scalar ConFIG objective. The vertical dotted line marks inherited epoch 1500; epochs 1501 to 2000 are new Round 12 training. [PDF master](figures/ffm_history_loss_02.pdf).

### Figure 10

![ffm history components 01](figures/ffm_history_components_01.png)

Figure 10. All saved component columns are shown with their original family, term and unit labels; missing historical prefixes stay missing. These changing-draw sampled values are distinct from held-out observer scores. The vertical dotted line marks inherited epoch 1500; epochs 1501 to 2000 are new Round 12 training. [PDF master](figures/ffm_history_components_01.pdf).

### Figure 11

![ffm history components 02](figures/ffm_history_components_02.png)

Figure 11. All saved component columns are shown with their original family, term and unit labels; missing historical prefixes stay missing. These changing-draw sampled values are distinct from held-out observer scores. The vertical dotted line marks inherited epoch 1500; epochs 1501 to 2000 are new Round 12 training. [PDF master](figures/ffm_history_components_02.pdf).

### Figure 12

![ffm history components 03](figures/ffm_history_components_03.png)

Figure 12. All saved component columns are shown with their original family, term and unit labels; missing historical prefixes stay missing. These changing-draw sampled values are distinct from held-out observer scores. The vertical dotted line marks inherited epoch 1500; epochs 1501 to 2000 are new Round 12 training. [PDF master](figures/ffm_history_components_03.pdf).

### Figure 13

![ffm history components 04](figures/ffm_history_components_04.png)

Figure 13. All saved component columns are shown with their original family, term and unit labels; missing historical prefixes stay missing. These changing-draw sampled values are distinct from held-out observer scores. The vertical dotted line marks inherited epoch 1500; epochs 1501 to 2000 are new Round 12 training. [PDF master](figures/ffm_history_components_04.pdf).

### Figure 14

![ffm history components 05](figures/ffm_history_components_05.png)

Figure 14. All saved component columns are shown with their original family, term and unit labels; missing historical prefixes stay missing. These changing-draw sampled values are distinct from held-out observer scores. The vertical dotted line marks inherited epoch 1500; epochs 1501 to 2000 are new Round 12 training. [PDF master](figures/ffm_history_components_05.pdf).

### Figure 15

![ffm history components 06](figures/ffm_history_components_06.png)

Figure 15. All saved component columns are shown with their original family, term and unit labels; missing historical prefixes stay missing. These changing-draw sampled values are distinct from held-out observer scores. The vertical dotted line marks inherited epoch 1500; epochs 1501 to 2000 are new Round 12 training. [PDF master](figures/ffm_history_components_06.pdf).

### Figure 16

![ffm history components 07](figures/ffm_history_components_07.png)

Figure 16. All saved component columns are shown with their original family, term and unit labels; missing historical prefixes stay missing. These changing-draw sampled values are distinct from held-out observer scores. The vertical dotted line marks inherited epoch 1500; epochs 1501 to 2000 are new Round 12 training. [PDF master](figures/ffm_history_components_07.pdf).

### Figure 17

![ffm history components 08](figures/ffm_history_components_08.png)

Figure 17. All saved component columns are shown with their original family, term and unit labels; missing historical prefixes stay missing. These changing-draw sampled values are distinct from held-out observer scores. The vertical dotted line marks inherited epoch 1500; epochs 1501 to 2000 are new Round 12 training. [PDF master](figures/ffm_history_components_08.pdf).

### Figure 18

![ffm history components 09](figures/ffm_history_components_09.png)

Figure 18. All saved component columns are shown with their original family, term and unit labels; missing historical prefixes stay missing. These changing-draw sampled values are distinct from held-out observer scores. The vertical dotted line marks inherited epoch 1500; epochs 1501 to 2000 are new Round 12 training. [PDF master](figures/ffm_history_components_09.pdf).

### Figure 19

![ffm history components 10](figures/ffm_history_components_10.png)

Figure 19. All saved component columns are shown with their original family, term and unit labels; missing historical prefixes stay missing. These changing-draw sampled values are distinct from held-out observer scores. The vertical dotted line marks inherited epoch 1500; epochs 1501 to 2000 are new Round 12 training. [PDF master](figures/ffm_history_components_10.pdf).

### Figure 20

![ffm history components 11](figures/ffm_history_components_11.png)

Figure 20. All saved component columns are shown with their original family, term and unit labels; missing historical prefixes stay missing. These changing-draw sampled values are distinct from held-out observer scores. The vertical dotted line marks inherited epoch 1500; epochs 1501 to 2000 are new Round 12 training. [PDF master](figures/ffm_history_components_11.pdf).

### Figure 21

![ffm typical fields 01](figures/ffm_typical_fields_01.png)

Figure 21. The condition was selected before child outcomes using own-SOURCE field errors. Displayed error-panel RMSE is recomputed from the displayed prediction and reference with native positive physical masses, in the shown decoded field units. FFM panels show J4 ensemble means; Senseiver panels show its genuine J1 prediction. [PDF master](figures/ffm_typical_fields_01.pdf).

### Figure 22

![ffm typical fields 02](figures/ffm_typical_fields_02.png)

Figure 22. The condition was selected before child outcomes using own-SOURCE field errors. Displayed error-panel RMSE is recomputed from the displayed prediction and reference with native positive physical masses, in the shown decoded field units. FFM panels show J4 ensemble means; Senseiver panels show its genuine J1 prediction. [PDF master](figures/ffm_typical_fields_02.pdf).

### Figure 23

![ffm typical fields 03](figures/ffm_typical_fields_03.png)

Figure 23. The condition was selected before child outcomes using own-SOURCE field errors. Displayed error-panel RMSE is recomputed from the displayed prediction and reference with native positive physical masses, in the shown decoded field units. FFM panels show J4 ensemble means; Senseiver panels show its genuine J1 prediction. [PDF master](figures/ffm_typical_fields_03.pdf).

### Figure 24

![ffm typical relation task](figures/ffm_typical_relation_task.png)

Figure 24. Same-condition saved PH, position, complete expanded Scale and frozen event/regional task diagnostics from the same predictions. A/R/S are attraction, positive separation and fair score. Task scores have different raw definitions and units; compare SOURCE and child within each task. [PDF master](figures/ffm_typical_relation_task.pdf).

### Figure 25

![ffm hard fields 01](figures/ffm_hard_fields_01.png)

Figure 25. The condition was selected before child outcomes using own-SOURCE field errors. Displayed error-panel RMSE is recomputed from the displayed prediction and reference with native positive physical masses, in the shown decoded field units. FFM panels show J4 ensemble means; Senseiver panels show its genuine J1 prediction. [PDF master](figures/ffm_hard_fields_01.pdf).

### Figure 26

![ffm hard fields 02](figures/ffm_hard_fields_02.png)

Figure 26. The condition was selected before child outcomes using own-SOURCE field errors. Displayed error-panel RMSE is recomputed from the displayed prediction and reference with native positive physical masses, in the shown decoded field units. FFM panels show J4 ensemble means; Senseiver panels show its genuine J1 prediction. [PDF master](figures/ffm_hard_fields_02.pdf).

### Figure 27

![ffm hard fields 03](figures/ffm_hard_fields_03.png)

Figure 27. The condition was selected before child outcomes using own-SOURCE field errors. Displayed error-panel RMSE is recomputed from the displayed prediction and reference with native positive physical masses, in the shown decoded field units. FFM panels show J4 ensemble means; Senseiver panels show its genuine J1 prediction. [PDF master](figures/ffm_hard_fields_03.pdf).

### Figure 28

![ffm hard relation task](figures/ffm_hard_relation_task.png)

Figure 28. Same-condition saved PH, position, complete expanded Scale and frozen event/regional task diagnostics from the same predictions. A/R/S are attraction, positive separation and fair score. Task scores have different raw definitions and units; compare SOURCE and child within each task. [PDF master](figures/ffm_hard_relation_task.pdf).

### Figure 29

![ffm typical task overlay](figures/ffm_typical_task_overlay.png)

Figure 29. Frozen event cuts are T > 2068.5 [dataset units], CO > 0.022085 [dataset units], CH4 < 0.00012807 [dataset units]. SOURCE and child maps show the fraction of their saved members satisfying all cuts at each native site; J1 is a binary deterministic map. Cyan dashed contours mark the frozen CO/U1 regional-covariance support. Displayed dimensionless RMSE compares each event map with the reference on positive native physical masses; it is a map diagnostic, not the frozen event fair score. PH and location scores are nonlocal observer summaries and are shown as same-condition A/R/S bars rather than attributed to map pixels. [PDF master](figures/ffm_typical_task_overlay.pdf).

### Figure 30

![ffm hard task overlay](figures/ffm_hard_task_overlay.png)

Figure 30. Frozen event cuts are T > 2068.5 [dataset units], CO > 0.022085 [dataset units], CH4 < 0.00012807 [dataset units]. SOURCE and child maps show the fraction of their saved members satisfying all cuts at each native site; J1 is a binary deterministic map. Cyan dashed contours mark the frozen CO/U1 regional-covariance support. Displayed dimensionless RMSE compares each event map with the reference on positive native physical masses; it is a map diagnostic, not the frozen event fair score. PH and location scores are nonlocal observer summaries and are shown as same-condition A/R/S bars rather than attributed to map pixels. [PDF master](figures/ffm_hard_task_overlay.pdf).

### Figure 31

![senseiver tradeoff](figures/senseiver_tradeoff.png)

Figure 31. Each point is an actually assessed age, with its own SOURCE denominator. Lower fair score favors the child. Results are development-panel evidence and the two architectures are not ranked against each other. [PDF master](figures/senseiver_tradeoff.pdf).

### Figure 32

![senseiver epoch100 field retention](figures/senseiver_epoch100_field_retention.png)

Figure 32. Each field uses its declared physical mask and decoded dataset units. Blue and orange intervals denote paired-condition and ten-block 95% intervals, respectively; dashed red denotes the 5% pooled-member-RMSE allowance. Member and mean ratios use their own SOURCE denominators. For J1, member and mean RMSE coincide, while stochastic variance is unavailable. [PDF master](figures/senseiver_epoch100_field_retention.pdf).

### Figure 33

![senseiver epoch100 ars 01](figures/senseiver_epoch100_ars_01.png)

Figure 33. Child minus own SOURCE; black dots are paired mean differences, blue intervals are paired-condition 95% and orange intervals are ten-block 95%. A/R/S means attraction, positive separation and fair score; S = A - R. State and complete Scale are divided by their frozen units; PH uses raw observer units and location uses its TRAIN unit. Complete expanded Scale is the primary Scale definition. [PDF master](figures/senseiver_epoch100_ars_01.pdf).

### Figure 34

![senseiver epoch100 ars 02](figures/senseiver_epoch100_ars_02.png)

Figure 34. Child minus own SOURCE; black dots are paired mean differences, blue intervals are paired-condition 95% and orange intervals are ten-block 95%. A/R/S means attraction, positive separation and fair score; S = A - R. State and complete Scale are divided by their frozen units; PH uses raw observer units and location uses its TRAIN unit. Scale block A/R/S are shown in their saved raw block units divided by the frozen Scale unit; they are not separately weighted aggregate contributions. [PDF master](figures/senseiver_epoch100_ars_02.pdf).

### Figure 35

![senseiver epoch100 scale leaves](figures/senseiver_epoch100_scale_leaves.png)

Figure 35. Every signed self, signed mutual and rho mutual leaf is named by its actual field or field pair. Dots are child-minus-own-SOURCE differences in the weighted expanded contribution divided by the frozen Scale unit; blue and orange intervals are paired-condition and ten-block 95% intervals. Signed and rho leaves reconstruct their respective weighted blocks. Joint, log-power and third-order blocks remain separate; the nonadditive joint anchor is not apportioned among these leaves. [PDF master](figures/senseiver_epoch100_scale_leaves.pdf).

### Figure 36

![senseiver epoch500 field retention](figures/senseiver_epoch500_field_retention.png)

Figure 36. Each field uses its declared physical mask and decoded dataset units. Blue and orange intervals denote paired-condition and ten-block 95% intervals, respectively; dashed red denotes the 5% pooled-member-RMSE allowance. Member and mean ratios use their own SOURCE denominators. For J1, member and mean RMSE coincide, while stochastic variance is unavailable. [PDF master](figures/senseiver_epoch500_field_retention.pdf).

### Figure 37

![senseiver epoch500 ars 01](figures/senseiver_epoch500_ars_01.png)

Figure 37. Child minus own SOURCE; black dots are paired mean differences, blue intervals are paired-condition 95% and orange intervals are ten-block 95%. A/R/S means attraction, positive separation and fair score; S = A - R. State and complete Scale are divided by their frozen units; PH uses raw observer units and location uses its TRAIN unit. Complete expanded Scale is the primary Scale definition. [PDF master](figures/senseiver_epoch500_ars_01.pdf).

### Figure 38

![senseiver epoch500 ars 02](figures/senseiver_epoch500_ars_02.png)

Figure 38. Child minus own SOURCE; black dots are paired mean differences, blue intervals are paired-condition 95% and orange intervals are ten-block 95%. A/R/S means attraction, positive separation and fair score; S = A - R. State and complete Scale are divided by their frozen units; PH uses raw observer units and location uses its TRAIN unit. Scale block A/R/S are shown in their saved raw block units divided by the frozen Scale unit; they are not separately weighted aggregate contributions. [PDF master](figures/senseiver_epoch500_ars_02.pdf).

### Figure 39

![senseiver epoch500 scale leaves](figures/senseiver_epoch500_scale_leaves.png)

Figure 39. Every signed self, signed mutual and rho mutual leaf is named by its actual field or field pair. Dots are child-minus-own-SOURCE differences in the weighted expanded contribution divided by the frozen Scale unit; blue and orange intervals are paired-condition and ten-block 95% intervals. Signed and rho leaves reconstruct their respective weighted blocks. Joint, log-power and third-order blocks remain separate; the nonadditive joint anchor is not apportioned among these leaves. [PDF master](figures/senseiver_epoch500_scale_leaves.pdf).

### Figure 40

![senseiver epoch1000 field retention](figures/senseiver_epoch1000_field_retention.png)

Figure 40. Each field uses its declared physical mask and decoded dataset units. Blue and orange intervals denote paired-condition and ten-block 95% intervals, respectively; dashed red denotes the 5% pooled-member-RMSE allowance. Member and mean ratios use their own SOURCE denominators. For J1, member and mean RMSE coincide, while stochastic variance is unavailable. [PDF master](figures/senseiver_epoch1000_field_retention.pdf).

### Figure 41

![senseiver epoch1000 ars 01](figures/senseiver_epoch1000_ars_01.png)

Figure 41. Child minus own SOURCE; black dots are paired mean differences, blue intervals are paired-condition 95% and orange intervals are ten-block 95%. A/R/S means attraction, positive separation and fair score; S = A - R. State and complete Scale are divided by their frozen units; PH uses raw observer units and location uses its TRAIN unit. Complete expanded Scale is the primary Scale definition. [PDF master](figures/senseiver_epoch1000_ars_01.pdf).

### Figure 42

![senseiver epoch1000 ars 02](figures/senseiver_epoch1000_ars_02.png)

Figure 42. Child minus own SOURCE; black dots are paired mean differences, blue intervals are paired-condition 95% and orange intervals are ten-block 95%. A/R/S means attraction, positive separation and fair score; S = A - R. State and complete Scale are divided by their frozen units; PH uses raw observer units and location uses its TRAIN unit. Scale block A/R/S are shown in their saved raw block units divided by the frozen Scale unit; they are not separately weighted aggregate contributions. [PDF master](figures/senseiver_epoch1000_ars_02.pdf).

### Figure 43

![senseiver epoch1000 scale leaves](figures/senseiver_epoch1000_scale_leaves.png)

Figure 43. Every signed self, signed mutual and rho mutual leaf is named by its actual field or field pair. Dots are child-minus-own-SOURCE differences in the weighted expanded contribution divided by the frozen Scale unit; blue and orange intervals are paired-condition and ten-block 95% intervals. Signed and rho leaves reconstruct their respective weighted blocks. Joint, log-power and third-order blocks remain separate; the nonadditive joint anchor is not apportioned among these leaves. [PDF master](figures/senseiver_epoch1000_scale_leaves.pdf).

### Figure 44

![senseiver epoch2000 field retention](figures/senseiver_epoch2000_field_retention.png)

Figure 44. Each field uses its declared physical mask and decoded dataset units. Blue and orange intervals denote paired-condition and ten-block 95% intervals, respectively; dashed red denotes the 5% pooled-member-RMSE allowance. Member and mean ratios use their own SOURCE denominators. For J1, member and mean RMSE coincide, while stochastic variance is unavailable. [PDF master](figures/senseiver_epoch2000_field_retention.pdf).

### Figure 45

![senseiver epoch2000 ars 01](figures/senseiver_epoch2000_ars_01.png)

Figure 45. Child minus own SOURCE; black dots are paired mean differences, blue intervals are paired-condition 95% and orange intervals are ten-block 95%. A/R/S means attraction, positive separation and fair score; S = A - R. State and complete Scale are divided by their frozen units; PH uses raw observer units and location uses its TRAIN unit. Complete expanded Scale is the primary Scale definition. [PDF master](figures/senseiver_epoch2000_ars_01.pdf).

### Figure 46

![senseiver epoch2000 ars 02](figures/senseiver_epoch2000_ars_02.png)

Figure 46. Child minus own SOURCE; black dots are paired mean differences, blue intervals are paired-condition 95% and orange intervals are ten-block 95%. A/R/S means attraction, positive separation and fair score; S = A - R. State and complete Scale are divided by their frozen units; PH uses raw observer units and location uses its TRAIN unit. Scale block A/R/S are shown in their saved raw block units divided by the frozen Scale unit; they are not separately weighted aggregate contributions. [PDF master](figures/senseiver_epoch2000_ars_02.pdf).

### Figure 47

![senseiver epoch2000 scale leaves](figures/senseiver_epoch2000_scale_leaves.png)

Figure 47. Every signed self, signed mutual and rho mutual leaf is named by its actual field or field pair. Dots are child-minus-own-SOURCE differences in the weighted expanded contribution divided by the frozen Scale unit; blue and orange intervals are paired-condition and ten-block 95% intervals. Signed and rho leaves reconstruct their respective weighted blocks. Joint, log-power and third-order blocks remain separate; the nonadditive joint anchor is not apportioned among these leaves. [PDF master](figures/senseiver_epoch2000_scale_leaves.pdf).

### Figure 48

![senseiver history constraints](figures/senseiver_history_constraints.png)

Figure 48. Changing-draw sampled TRAIN risk and feedback, reconstructed from every saved action; the 3% member-MSE training allowance is separate from the 5% held-out member-RMSE decision allowance. No scalar ConFIG objective is implied. [PDF master](figures/senseiver_history_constraints.pdf).

### Figure 49

![senseiver history loss 01](figures/senseiver_history_loss_01.png)

Figure 49. Recorded sampled training losses and gradient-direction diagnostics are displayed individually; the plotted quantities do not define a scalar ConFIG objective. [PDF master](figures/senseiver_history_loss_01.pdf).

### Figure 50

![senseiver history loss 02](figures/senseiver_history_loss_02.png)

Figure 50. Recorded sampled training losses and gradient-direction diagnostics are displayed individually; the plotted quantities do not define a scalar ConFIG objective. [PDF master](figures/senseiver_history_loss_02.pdf).

### Figure 51

![senseiver history components 01](figures/senseiver_history_components_01.png)

Figure 51. All saved component columns are shown with their original family, term and unit labels; missing historical prefixes stay missing. These changing-draw sampled values are distinct from held-out observer scores. [PDF master](figures/senseiver_history_components_01.pdf).

### Figure 52

![senseiver history components 02](figures/senseiver_history_components_02.png)

Figure 52. All saved component columns are shown with their original family, term and unit labels; missing historical prefixes stay missing. These changing-draw sampled values are distinct from held-out observer scores. [PDF master](figures/senseiver_history_components_02.pdf).

### Figure 53

![senseiver history components 03](figures/senseiver_history_components_03.png)

Figure 53. All saved component columns are shown with their original family, term and unit labels; missing historical prefixes stay missing. These changing-draw sampled values are distinct from held-out observer scores. [PDF master](figures/senseiver_history_components_03.pdf).

### Figure 54

![senseiver history components 04](figures/senseiver_history_components_04.png)

Figure 54. All saved component columns are shown with their original family, term and unit labels; missing historical prefixes stay missing. These changing-draw sampled values are distinct from held-out observer scores. [PDF master](figures/senseiver_history_components_04.pdf).

### Figure 55

![senseiver history components 05](figures/senseiver_history_components_05.png)

Figure 55. All saved component columns are shown with their original family, term and unit labels; missing historical prefixes stay missing. These changing-draw sampled values are distinct from held-out observer scores. [PDF master](figures/senseiver_history_components_05.pdf).

### Figure 56

![senseiver history components 06](figures/senseiver_history_components_06.png)

Figure 56. All saved component columns are shown with their original family, term and unit labels; missing historical prefixes stay missing. These changing-draw sampled values are distinct from held-out observer scores. [PDF master](figures/senseiver_history_components_06.pdf).

### Figure 57

![senseiver history components 07](figures/senseiver_history_components_07.png)

Figure 57. All saved component columns are shown with their original family, term and unit labels; missing historical prefixes stay missing. These changing-draw sampled values are distinct from held-out observer scores. [PDF master](figures/senseiver_history_components_07.pdf).

### Figure 58

![senseiver history components 08](figures/senseiver_history_components_08.png)

Figure 58. All saved component columns are shown with their original family, term and unit labels; missing historical prefixes stay missing. These changing-draw sampled values are distinct from held-out observer scores. [PDF master](figures/senseiver_history_components_08.pdf).

### Figure 59

![senseiver history components 09](figures/senseiver_history_components_09.png)

Figure 59. All saved component columns are shown with their original family, term and unit labels; missing historical prefixes stay missing. These changing-draw sampled values are distinct from held-out observer scores. [PDF master](figures/senseiver_history_components_09.pdf).

### Figure 60

![senseiver history components 10](figures/senseiver_history_components_10.png)

Figure 60. All saved component columns are shown with their original family, term and unit labels; missing historical prefixes stay missing. These changing-draw sampled values are distinct from held-out observer scores. [PDF master](figures/senseiver_history_components_10.pdf).

### Figure 61

![senseiver history components 11](figures/senseiver_history_components_11.png)

Figure 61. All saved component columns are shown with their original family, term and unit labels; missing historical prefixes stay missing. These changing-draw sampled values are distinct from held-out observer scores. [PDF master](figures/senseiver_history_components_11.pdf).

### Figure 62

![senseiver typical fields 01](figures/senseiver_typical_fields_01.png)

Figure 62. The condition was selected before child outcomes using own-SOURCE field errors. Displayed error-panel RMSE is recomputed from the displayed prediction and reference with native positive physical masses, in the shown decoded field units. FFM panels show J4 ensemble means; Senseiver panels show its genuine J1 prediction. [PDF master](figures/senseiver_typical_fields_01.pdf).

### Figure 63

![senseiver typical fields 02](figures/senseiver_typical_fields_02.png)

Figure 63. The condition was selected before child outcomes using own-SOURCE field errors. Displayed error-panel RMSE is recomputed from the displayed prediction and reference with native positive physical masses, in the shown decoded field units. FFM panels show J4 ensemble means; Senseiver panels show its genuine J1 prediction. [PDF master](figures/senseiver_typical_fields_02.pdf).

### Figure 64

![senseiver typical fields 03](figures/senseiver_typical_fields_03.png)

Figure 64. The condition was selected before child outcomes using own-SOURCE field errors. Displayed error-panel RMSE is recomputed from the displayed prediction and reference with native positive physical masses, in the shown decoded field units. FFM panels show J4 ensemble means; Senseiver panels show its genuine J1 prediction. [PDF master](figures/senseiver_typical_fields_03.pdf).

### Figure 65

![senseiver typical relation task](figures/senseiver_typical_relation_task.png)

Figure 65. Same-condition saved PH, position, complete expanded Scale and frozen event/regional task diagnostics from the same predictions. A/R/S are attraction, positive separation and fair score. Task scores have different raw definitions and units; compare SOURCE and child within each task. [PDF master](figures/senseiver_typical_relation_task.pdf).

### Figure 66

![senseiver hard fields 01](figures/senseiver_hard_fields_01.png)

Figure 66. The condition was selected before child outcomes using own-SOURCE field errors. Displayed error-panel RMSE is recomputed from the displayed prediction and reference with native positive physical masses, in the shown decoded field units. FFM panels show J4 ensemble means; Senseiver panels show its genuine J1 prediction. [PDF master](figures/senseiver_hard_fields_01.pdf).

### Figure 67

![senseiver hard fields 02](figures/senseiver_hard_fields_02.png)

Figure 67. The condition was selected before child outcomes using own-SOURCE field errors. Displayed error-panel RMSE is recomputed from the displayed prediction and reference with native positive physical masses, in the shown decoded field units. FFM panels show J4 ensemble means; Senseiver panels show its genuine J1 prediction. [PDF master](figures/senseiver_hard_fields_02.pdf).

### Figure 68

![senseiver hard fields 03](figures/senseiver_hard_fields_03.png)

Figure 68. The condition was selected before child outcomes using own-SOURCE field errors. Displayed error-panel RMSE is recomputed from the displayed prediction and reference with native positive physical masses, in the shown decoded field units. FFM panels show J4 ensemble means; Senseiver panels show its genuine J1 prediction. [PDF master](figures/senseiver_hard_fields_03.pdf).

### Figure 69

![senseiver hard relation task](figures/senseiver_hard_relation_task.png)

Figure 69. Same-condition saved PH, position, complete expanded Scale and frozen event/regional task diagnostics from the same predictions. A/R/S are attraction, positive separation and fair score. Task scores have different raw definitions and units; compare SOURCE and child within each task. [PDF master](figures/senseiver_hard_relation_task.pdf).

### Figure 70

![senseiver typical task overlay](figures/senseiver_typical_task_overlay.png)

Figure 70. Frozen event cuts are T > 2068.5 [dataset units], CO > 0.022085 [dataset units], CH4 < 0.00012807 [dataset units]. SOURCE and child maps show the fraction of their saved members satisfying all cuts at each native site; J1 is a binary deterministic map. Cyan dashed contours mark the frozen CO/U1 regional-covariance support. Displayed dimensionless RMSE compares each event map with the reference on positive native physical masses; it is a map diagnostic, not the frozen event fair score. PH and location scores are nonlocal observer summaries and are shown as same-condition A/R/S bars rather than attributed to map pixels. [PDF master](figures/senseiver_typical_task_overlay.pdf).

### Figure 71

![senseiver hard task overlay](figures/senseiver_hard_task_overlay.png)

Figure 71. Frozen event cuts are T > 2068.5 [dataset units], CO > 0.022085 [dataset units], CH4 < 0.00012807 [dataset units]. SOURCE and child maps show the fraction of their saved members satisfying all cuts at each native site; J1 is a binary deterministic map. Cyan dashed contours mark the frozen CO/U1 regional-covariance support. Displayed dimensionless RMSE compares each event map with the reference on positive native physical masses; it is a map diagnostic, not the frozen event fair score. PH and location scores are nonlocal observer summaries and are shown as same-condition A/R/S bars rather than attributed to map pixels. [PDF master](figures/senseiver_hard_task_overlay.pdf).

## Evidence and limits

The [implementation and checks note](evidence/Implementation_and_Checks.md) describes the executed command patterns, qualified configurations and completed checks, with local receipt locators.

VALIDATION was used for development and selection; no new TEST inference or scoring is included. Historical SOURCE-versus-1500 TEST evidence was already exposed.

The matched TRAIN800 and VALIDATION100 conditions come from one trajectory. Paired-condition intervals and ten-block sensitivity do not establish population-wide generalization.

The common primary observer is conditioned on FFM SOURCE. Each child is compared with its own SOURCE; raw scores and percentage gains do not rank the architectures.

The local Senseiver adapter is a compact Senseiver-style model, not the authors' exact pretrained model. Genuine J1 provides no stochastic-member variance or uncertainty-calibration evidence.

The finite overlapping State/Scale/PH observables do not identify the complete physical law. Dense paired reference fields supervise both coherence and active field-constraint gradients.

The [compact evidence index](evidence/index.json) binds artifact identities; DATA2 paths identify local evidence.
