# Round 11: tighter fidelity with exact executor improvements

Original planning bundle, 29 November 2026. Reviewed source: `Coherence_Adaptive_Repair`, commit `58cf14ca0c7f8bfa9667a0916dc5cad65408e64b`. The protocol and audits below preserve that planning lineage; subsequent authorized execution is recorded separately. Rounds 1–10 remain closed and TEST remains locked.

**Execution update, 1 December 2026:** both recipes completed epoch 300, and the selected 3% recipe completed epochs 500 and 1000 with matched VALIDATION100/J4 results. Learning stopped at 1000 and terminal TRAIN800/J4 scoring is complete, within 31.371296/48 occupied GPU-hours. The preferred assessed research checkpoint remains the actual epoch-300 state, separately from the last state at 1000. Neither satisfies the held-out all-field 3% or 5% point rule. SOURCE/C8 remains operational; another unchanged long run is not recommended. See the [execution record](EXECUTION_STATUS.md) for decisions and literal evidence identities.

**Original recommendation:** frontload a small executor/reduction cleanup and actual-action qualification; compare fresh-SOURCE BaseShape with progressive final member-MSE allowances of 5% and 3% through epoch 300; select one continuation to at most epoch 1000. Produce one evidence-based proposal for a later formal continuation to 2000, requiring separate user authorization. The execution envelope is 48 occupied GPU-hours, with no automatic additional training.

**Current runtime restriction, 30 November 2026:** preserve the selected 3% continuation on physical GPU1. All subsequent Round 11 GPU activity must use physical GPU1 only; no GPU0 or other-device reservation, use or fallback is permitted. The original 29 November primary-GPU0 plan and completed parallel initial execution remain historical evidence. Use the current guarded launch instructions in [execution commands](EXECUTION_COMMANDS.md); do not rerun completed preparation or alter frozen scientific capsules, saved configurations or hash-bound runtime files. If GPU1 is unavailable, preserve state and report the block.

| Reading | Purpose |
| --- | --- |
| [Review and decisions](REVIEW_AND_DECISIONS.md) | What the R9–R10 evidence supports, and why the next question changes |
| [Workplan](WORKPLAN.md) | Mathematics, implementation, tests, learning, cost and decision rules |
| [Execution record](EXECUTION_STATUS.md) | Authorized decisions, actual endpoints and final-action ownership |
| [Execution commands](EXECUTION_COMMANDS.md) | Guarded runtime operations and the fixed epoch-1000 maximum |
| [Execution prompt](EXECUTION_PROMPT.md) | Concise handoff for a separately started execution task |
| [Compute audit](evidence/COMPUTE_AND_IMPLEMENTATION_AUDIT.md) | Exact VJP scheduling opportunity and prior cache failures |
| [Fidelity audit](evidence/FIDELITY_AND_UPDATE_AUDIT.md) | Controller equations, CPU replay and actual-action evidence |
| [Science audit](evidence/SCIENCE_AND_GENERALITY_AUDIT.md) | Learning/transfer distinction, N-field scope and primary literature |
| [Planning checks](evidence/PLANNING_CHECKS.md) | Checks actually performed for this planning delivery |

Three GPT-6.1-sol subagents at maximum reasoning independently audited computation, fidelity/update execution and scientific generality; the primary agent reconciled their recommendations. The workplan owns the final candidate names, resource allocation and decision policy if an audit describes a broader possibility.
