# Round 11 formal-run proposal

Recommend against another unchanged long run. Genuine CO recovery from epoch 500 to 1000 does not produce all-field 1.03 or 1.05 retention, additional held-out PH gain or a better chemistry–PH tradeoff than epoch 300, while State, Scale, location and event costs persist. This does not assert TRAIN convergence: the final histories still improve slowly and fluctuate. The preferred checkpoint is the actual 3% epoch-300 state with its original Adam/PI/RNG/cursors; the last checkpoint at epoch 1000 and its complete TRAIN transfer remain separate. A hypothetical continuation from epoch 300 to 2000 would add 1700 epochs and about 39.183 training GPU-hours at the measured final-500-epoch rate of 82.9749 seconds/epoch, before assessment, recovery or CPU tail. Continuing the last checkpoint at epoch 1000 to epoch 2000 would add 1000 epochs and about 23.049 training GPU-hours. Neither route is recommended or queued.

Recommendation: **recommend no further run**. The preferred assessed checkpoint is `Progressive100_MemberMSE03_BaseShape` at actual epoch 300, SHA-256 `506052150ee2c4d20305b284ea4570ca87d19248a5b6439c2210850c6b356e63`. Its source checkpoint path is a local DATA2 provenance locator recorded in `evidence/index.json`.

The selected recipe actually trained through epoch 1000; its complete TRAIN800 transfer assessment belongs to that terminal age. The nominated earlier checkpoint has no additional implied TRAIN800 evaluation.

The checkpoint retains relative member-MSE allowance 3%, its saved observations/members and physical support, AdamW LR 5e-05, betas (0.9, 0.999), weight decay 1e-06, and the saved PI/multiplier, RNG, sampler and recording state. Model/Adam/PI/RNG state presence is verified in this literal checkpoint; this document does not reset or relabel its age.

The saved training law uses 12 accepted B64 actions per reporting epoch, J2 latent members, random T-observation counts 192 to 384, 4096 fixed selected points plus 512 rotating complement points, and 4 euler stages. The 100-epoch field-bound release and 50-epoch LR warmup are already completed at the nominated age; the saved full-TRAIN sampling law, frozen observer/reference hashes and complete recording definitions remain bound in the evidence index.

Useful future question: Preserve the epoch-300 state as a research reference. The unresolved scientific issue is transfer from sampled TRAIN native-field feedback to held-out field retention and unoptimized relations under these frozen observers. Any follow-up needs a separate bounded proposal identifying a concrete mechanism and comparison; declining TRAIN loss alone does not justify another unchanged long fit.

Retain SOURCE/C8 operationally and keep TEST locked. Any run beyond 1000 needs a separate user decision; this proposal launches and queues nothing.
