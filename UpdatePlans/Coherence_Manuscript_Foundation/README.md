# Coherence manuscript foundation

R13 publishes these current ordinary-file sources for collaborators. The previous DATA2 archive, its protected premise study and historical render receipts remain unchanged and locally addressable; they are not dependencies of this portable reading copy.

Start with [the manuscript guide](00_Overall/MANUSCRIPT_GUIDE.md). This foundation connects the scientific premise and LPC organization, finite data-driven coherence computation, and constrained post-training into one paper. It is a maintained conceptual source, not an experiment launcher.

| Layer | Formal chapter | Evidence companion |
| --- | --- | --- |
| Overall argument and paper design | [MANUSCRIPT_GUIDE.md](00_Overall/MANUSCRIPT_GUIDE.md) | [MANUSCRIPT_EVIDENCE.md](00_Overall/MANUSCRIPT_EVIDENCE.md) |
| LPC, finite-error premise and mathematical foundations | [LPC_THEORY.md](01_Theory/LPC_THEORY.md) | [LPC_EVIDENCE.md](01_Theory/LPC_EVIDENCE.md) |
| State, Scale and Shape definitions and computation | [SSS_COMPUTATION.md](02_Computation/SSS_COMPUTATION.md) | [SSS_EVIDENCE.md](02_Computation/SSS_EVIDENCE.md) |
| Fidelity-constrained refinement and solver interpretation | [POSTTRAINING_STRATEGY.md](03_Posttraining/POSTTRAINING_STRATEGY.md) | [POSTTRAINING_EVIDENCE.md](03_Posttraining/POSTTRAINING_EVIDENCE.md) |

## Permanent maintenance convention

1. Each numbered chapter directory contains **exactly two Markdown files**: one formal chapter and one evidence companion. The formal chapter records the complete background, definitions, assumptions, formulas, method design and narrative. The companion records checked literature, code/experiment identities, supporting calculations, open issues and validation priorities. Do not create another review, notes, draft, figure or receipt directory inside a numbered chapter.
2. [Theory §2](01_Theory/LPC_THEORY.md#2-common-notation) is the mathematical symbol authority. The overall guide gives the cross-chapter contract. Use the same field order, probability space, units, spatial measure and estimator identity throughout. Reserve $J$ for conditional draws, $M$ for retained modes and $B$ for minibatch size; distinguish the mass matrix $\mathbf M$ from $M$ and observation operator $\mathcal M$.
3. Figures live under `assets/<chapter>/` (or `assets/shared/`); preserve PDF masters and embed relative PNG previews with one-line captions and separate PDF links. Historical render/consolidation helpers remain in the original local archive; new generated HTML/PDF reading copies, screenshots and validation receipts live in the task-owned DATA2 campaign, outside this source library. No generated files sit beside a formal chapter.
4. The original DATA2 collection retains its `_archive/`, historical studies and receipts byte-for-byte. This portable source does not copy that entire local payload. The R13 foundation publication receipt records original paths/hashes. Historical assertions retain their original scope.
5. Update a formal definition only with a stated mathematical contract. A numerical or semantic change needs its own metric identity and evidence entry; a new default needs resolved config/call/evaluator checks. Record implementation status against an immutable commit or explicit patch identity. Do not promote an active working-tree edit, passing unit tests, or an experiment plan into a learning result.
6. `02_Computation/` remains a living interface during the coherence-development work. Preserve its two canonical filenames, update its evidence status when the implementation is verified, and align theory/training if the scientific contract changes. Experiment budgets, launch details and checkpoint selection stay in the corresponding workplan/run, not in the formal chapter.
7. `Premise_Visualization_Study/` is protected in this consolidation. Its files, original estimator definitions and exposed cohorts are not rewritten. The foundation may cite its existing reports with their original evidence limits; this is not permission to refresh inference, reselect examples or relabel exposed data as independent TEST.
8. Current chapters and selected figure assets are tracked under `UpdatePlans/Coherence_Manuscript_Foundation/` for this collaborator release. Raw datasets, predictions, historical renders and temporary review payloads remain DATA2-owned. This R13 publication supersedes the earlier local-only source convention.

The original consolidation receipt remains at the archived locator `_validation/20261106_consolidation/validation.json`. For the portable release, run the repository Markdown link checker and inspect changed figures; the old consolidation helper describes its original local archive, not a requirement to recreate all historical payloads.
