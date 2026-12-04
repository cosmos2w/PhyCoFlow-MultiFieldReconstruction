# Round 11 coherence-assessment outcome and formal-run proposal

Recommend one separately authorized exact-state continuation from last 1500 through 1700 to test whether the resolved late VALIDATION PH improvement over 1000 continues within the accepted 5% pooled-member-RMSE guard, while jointly measuring State/Scale, location and task costs. Continued TRAIN improvement and the late PH gain leave a useful learning question; passing the old 3%/5% MSE flags is not required by the clarified reporting priority. The fixed TEST result confirms a PH benefit but also resolves State/Scale and location deterioration plus a worse event task, so the proposal makes no promise of broad repair. Its selection evidence is the existing TRAIN/VALIDATION trajectory; do not reuse TEST for choosing the next checkpoint. No training beyond 1500 is currently authorized or queued.

Recommendation: **propose continuation**. The assessed terminal checkpoint is `Progressive100_MemberMSE03_BaseShape` at actual epoch 1500, SHA-256 `f62502d67ab28c2c8ffea12cf8530956dbe82dcff26bec2e59c82e4d5dc125f8`. Its source checkpoint path is a local DATA2 provenance locator recorded in `evidence/index.json`.

The selected recipe actually trained through epoch 1500; its complete TRAIN800 transfer assessment belongs to that terminal age. The TRAIN transfer assessment belongs to this terminal state.

The checkpoint retains relative member-MSE allowance 3%, its saved observations/members and physical support, AdamW LR 5e-05, betas (0.9, 0.999), weight decay 1e-06, and the saved PI/multiplier, RNG, sampler and recording state. Model/Adam/PI/RNG state presence is verified in this literal checkpoint; this document does not reset or relabel its age.

The user clarified the reporting priority after training: coherence improvement is primary, with at most 5% pooled-member-RMSE increase (member-MSE ratio 1.1025). This reporting guard does not modify the saved 3% member-MSE training constraint, its PI gains, LR, observer definitions or completed trajectory. The original 3%/5% MSE flags are retained as historical diagnostics.

The saved training law uses 12 accepted B64 actions per reporting epoch, J2 latent members, random T-observation counts 192 to 384, 4096 fixed selected points plus 512 rotating complement points, and 4 euler stages. The 100-epoch field-bound release and 50-epoch LR warmup are already completed at the assessed terminal age; the saved full-TRAIN sampling law, frozen observer/reference hashes and complete recording definitions remain bound in the evidence index.

Useful future question: Does the resolved late VALIDATION PH improvement over epoch 1000 continue from actual epoch 1500 to 1700 within the accepted 5% pooled-member-RMSE guard, and what State/Scale, location and event/regional costs accompany it?

A continuation from actual epoch 1500 to 1700 would add 200 reporting epochs. At the measured complete-epoch mean for epochs 1001–1500, 80.93 seconds, training alone forecasts 4.496 additional GPU-hours before generation, recovery and final CPU tail. Requested assessment ages are `[1700]`; retain the exact declared final bound, completed release and epoch-valued LR unless a separately named scientific question changes them.

The endpoint-derived assessment budget is 0.11 GPU-hours and the explicit recovery reserve is 0.35, for 4.956045 additional GPU-hours and 47.714222 inclusive GPU-hours against the existing 48-hour cap. CPU scoring is separately budgeted at 10–15 wall minutes plus final reporting.

One matched VALIDATION100/J4/T256 endpoint and terminal TRAIN800/J4 using frozen SOURCE caches; no more TEST. Ten-epoch curves continue.

Judge new PH gain jointly with State/Scale, location/task changes and the inclusive 5% per-field pooled-member-RMSE guard against cached 1500/1250 VALIDATION; retain separate uncertainty summaries. An unresolved endpoint tie closes this bounded comparison without an automatic further extension.

No launch without separate user authorization; proposed learning ceiling 1700 and existing inclusive 48 GPU-hour cap. Current authorized learning ceiling remains 1500. GPU1 only; no fallback.

SOURCE/C8 remains protected; completed last-1500 state and all history remain intact. No further learning is queued. The separately authorized fixed TEST100 assessment is complete; other TEST data remain unopened. Any run beyond 1500 needs a separate user decision; this proposal launches and queues nothing.
