# Completed-cohort verification

`seed144.json` records the earlier two-case verification. The authoritative KS
source-145 record is `ks-seed145-v2.json`: 1,408 rows across 14 primary and eight
supplementary arms, with 63 authenticated input artifacts. Checks include the
frozen arm set and filter selection, checkpoint identity, exact 32-IC/two-draw
coverage, configuration and sensors, and agreement of supplementary native
metrics with their primary replay. This is artifact verification, not a new
performance analysis or selection.

`brusselator-seed145.json` now records 3,456 rows across 12 primary and six
supplementary arms, with 53 authenticated input artifacts. All 32 ICs, three
frames and two draws are present for every arm; the same frozen-selection,
checkpoint, sensor and native-replay checks passed. The verifier initially
rejected this cohort while its supplementary status was absent, then succeeded
after that worker completed. Both cases now have completed sources 142–145;
source 146 and the complete five-source report remain pending.

`ks-seed146.json` subsequently verified KS's final source: 1,408 rows across
14 primary/eight supplementary arms and 63 authenticated inputs. The verifier
first rejected the absent supplementary completion record, then passed once it
was present. All five KS cohorts are now complete; the final Brusselator cohort
and complete two-case report remain pending. No interim performance selection
was performed.

`brusselator-seed146.json` verified the final archived cohort at
2026-09-08 06:22:39 UTC: 3,456 rows across 12 primary/six supplementary arms and
53 authenticated inputs. All ten case/source evaluation cohorts are now complete.
The queued combined report and its independent numerical and visual verification
remain separate work; cohort completion alone establishes no success verdict.

The initial `ks-seed145.json` is retained. Its verifier is archived as
`verify_completed_seed_initial.py`; v2 adds explicit expected-arm and filter-lock
checks plus row-level native replay comparison. The active verifier is
`../verify_completed_seed.py`. An invocation on unfinished source 146 rejected
the missing completion record and created no output.

Run the verifier only after both primary and supplementary phases complete:

```sh
.venv/bin/python docs/canonical-extension-development-results/verify_completed_seed.py --seed 145 --cases brusselator --output docs/canonical-extension-development-results/cohort-verification/brusselator-seed145.json
```

The verification reads dataset split/trajectory metadata but does not rehash all
dataset bytes or rerun the model. Full five-source reporting remains separate.
