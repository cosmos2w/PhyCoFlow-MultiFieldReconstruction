# Round 10 planning bundle

> Historical planning reading copy. The separately authorized [dual-1000 continuation](CONTINUATION_AUTHORIZATION_1000.md) updates the original 500-epoch plan. The dated text below records the planning state; the [Round 10 report](../../../../_Reports/Coherence_Adaptive_Repair/_bk/Round_10/report.md) supplies endpoint evidence and disposition once published.

28 November 2026. Planning baseline `ded38d3263e532c8ad4dbbdf1667ef9b24b7c3dc`, branch `Coherence_Adaptive_Repair`. This bundle proposes future work; no Round 10 model training or production change has been performed.

Start with the [review and decisions](REVIEW_AND_DECISIONS.md), then the authoritative [workplan](WORKPLAN.md). The [execution prompt](EXECUTION_PROMPT.md) is a future handoff, not an executed command. The workplan owns final candidate names, scope, budgets and continuation rules if an audit contains an illustrative proposal.

The two proposed candidates are `Progressive100_BaseShape` and `Progressive100_PH_Preserving_SpatialShape`. Both retain a 50-epoch LR warmup, release the field allowance over 100 epochs, and receive a planned 500-epoch primary comparison. The second introduces a TRAIN-calibrated location term inside Shape. The core forecast is approximately 40 occupied GPU-hours, with a proposed 64-hour aggregate cap and conditional replication/extension. GPUs 0 and 1 are runtime preferences, not frozen scientific identifiers.

## Evidence bundle

| Document | Role |
| --- | --- |
| [Control and fidelity audit](evidence/CONTROL_AND_FIDELITY_AUDIT.md) | Verified PI semantics, release proposal, code identities, primary control papers and author implementations |
| [Spatial and Scale audit](evidence/SPATIAL_AND_SCALE_AUDIT.md) | Active positional construction, internal gradient weighting, A/R/S evidence, genericity and public spatial/scoring implementations |
| [Evidence, cost and design audit](evidence/EVIDENCE_COST_AND_DESIGN_AUDIT.md) | R8/R9 endpoint and lineage identities, scientific decisions, preparation scope and full cost forecast |
| [Planning checks](evidence/PLANNING_CHECKS.md) | Checks performed on this planning delivery and limits of verification |

The audits were prepared collaboratively with three GPT‑6.1 sol agents at maximum reasoning. Findings were reconciled into the main plan; independent suggestions are not additional required experiments. No external repository was installed, no production test suite was rerun, and no population model evaluation was performed for planning.

## Retained evidence and ownership

The [Round 8 report](../../../../_Reports/Coherence_Adaptive_Repair/_bk/Round_8/report.md), [Round 9 report](../../../../_Reports/Coherence_Adaptive_Repair/_bk/Round_9/ROUND9_REPORT.md), [R9 startup diagnosis](../../../../_Reports/Coherence_Adaptive_Repair/_bk/Round_9/ROUND9_DIAGNOSIS.md) and [archived R9 plan](../Round_9/PHYCOFLOW_ROUND9_WORKPLAN.md) remain unchanged. Static BaseShape at 300 is the PH-focused research incumbent; SOURCE/C8 is the operational reference. TEST stays locked.

Literal raw campaign locators and hashes are retained in the audits. Raw runs are DATA2-owned and are not portable Markdown dependencies. This new bundle contains ordinary planning files; no raw campaign aliases, report symlinks, PDFs or generated figures are created here. Current library navigation points to this bundle without reopening the closed rounds.
