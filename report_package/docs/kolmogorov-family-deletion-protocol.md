# Fixed-coefficient A/B/C deletion controls

Status: prospective diagnostic protocol, before production deletion outcomes.
The shared ABC candidate is still selected only by the unchanged three-source
Stage-II validation rule. This document does not add candidates to that search,
alter its selected settings, or permit opening fresh confirmation outcomes.

## Question and controlled objective

The original trainer averages enabled calibrated families. Its ABC objective is

`endpoint MSE + 0.1 * native diffusion loss + (lambda / 3) * (s_A A + s_B B + s_C C)`.

For each nonempty proper subset S of A/B/C, retain **lambda/3** times each
original source-specific calibration scale, and set absent family coefficients
to zero. Implement this through the unchanged averaging trainer using weight
`lambda * |S| / 3`. Thus singles use lambda/3 and pairs use 2*lambda/3. These are
off-grid diagnostic settings, not new members of the frozen main search.
The ABC anchor retains its original stored lambda without a multiply/divide
round trip. Algebraically equivalent floating-point loss groupings need not be
bitwise identical; test them with a stated numerical tolerance. Reusing the
original trainer at the adjusted weight must reproduce its updates exactly.

Use the original A and C and frozen `B_relF_v1 = full_complex_p0_b1`. Reuse the
already saved A/B/C training-only calibration from each source's main coherence
profile. Do not recalibrate a subset or transfer one source's scales to another.
Keep paired dense training references; these are not unpaired or no-reference
experiments. No PDE term or DNS temporal-derivative label is added to coherence.

## Candidate, cohort and controls

Read the ABC group from the complete-matrix development selection artifact.
Use exactly that shared lambda for source seeds 142–146. The additional sources
must already have completed the shared selected ABC recipe and Data continuation.
If no ABC candidate is eligible under the original validation MSE rule, record
that condition and withhold this selected-ABC diagnostic; do not choose a new
lambda from deletion or confirmation outcomes.

Train A, B, C, AB, AC and BC in the separate `post_family_deletion_v1` profile.
Reuse the main ABC and Data checkpoint files as anchors rather than retraining
them or changing their selection. The implementation may replay anchors on tiny
engineering fixtures to verify compatibility; fixture outcomes are not evidence
of turbulent reconstruction performance.

Copy the anchor's 200 updates, learning rate 1e-5, batch size four, 8-step DDIM,
native retention, optimizer/weight decay, gradient clipping and validation cadence.
The trainer resets the same per-step sampling seed and reconstruction generator,
so every subset sees the same trajectory/frame/sensor/noise realizations as its
source's anchor. Retained-loss coefficients are fixed; optimizer dynamics and
gradient clipping can still interact with the removed term. This is an ablation
of the training procedure, not a decomposition of the final model's error.

## Evaluation and claim limits

Primary comparisons use **final step 200** for ABC and every deletion. Compare
all six deletions, with AB/AC/BC serving as the one-family-at-a-time removals.
Also report Data-final and Base. Keep validation-MSE-selected checkpoints as a
separately labeled procedural sensitivity; do not use varying stopping times as
the only evidence about a family's contribution.

Export all established static physical metrics on the existing paired validation
cells. These development results are descriptive. Fresh confirmation evaluation,
if performed, must bind these exact checkpoints and contrasts in its analysis
lock before opening outcomes. Use the existing cell-level paired design; pixels,
frames and diffusion draws are not additional independent source runs.

The primary family-combination claim still compares independently selected recipes
under the original analysis plan. This diagnostic addresses a different question:
whether removing a family at fixed retained coefficients changes performance.
Report null and unfavorable deletions. No "all three terms are necessary" or
universal synergy claim follows from a single favorable mean, a reduction in
training penalties, or better ABC-versus-Data performance alone. Any confirmatory
necessity claim requires separately locked endpoints and multiplicity treatment;
these diagnostics do not silently add such a claim.

## Integrity and behavioral verification

Bind the complete selection file, source configurations/checkpoints, donor
calibration and protocol, frozen implementation identities and this protocol in
each deletion manifest. Refuse changed identities on reuse or resume. Keep the
original candidate grid and artifacts untouched. Require completed anchors before
production deletion training and preserve best/final checkpoints and optimizer
resume states separately.

Test through the existing real tiny-DNS/model interfaces: exact adjusted-weight
replay after interruption, all subset updates against the explicit lambda/3
objective, unchanged ABC/Data anchors, donor/source immutability, changed/malformed
calibration refusal, and selection-driven runner/evaluator integration. Engineering
checks verify implementation mechanics, not scientific success.
