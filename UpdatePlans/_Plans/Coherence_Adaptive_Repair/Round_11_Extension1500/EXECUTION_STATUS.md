# Extension launch and action ownership

The authorized exact-state continuation launched on **1 December 2026 at 18:55:41 UTC**, in `phycoflow_env` on physical GPU1. This is an active extension, not a completed scientific result. Training stops at epoch 1500. SOURCE/C8 remains protected and TEST locked.

| Identity | Value |
| --- | --- |
| Retained run | `Progressive100_MemberMSE03_BaseShape/20261130T043329Z_d121ec0e` |
| Exact initial state | Last@1000, step 12000, checkpoint SHA256 `e73c2b9ae2ab154425a360aa7996250083e362ecde83d49840bfe0cef9510dfa` |
| Sequence | `Selected03_Last1000_Through1500_v1` |
| tmux session | `car_r11_extension1500_v1` |
| Coordinator / initial training PID | `2750843` / `2750981` |
| Initial lease | `48cd437ffb77462aa522dba2deb7d15d` |
| Extension authorization SHA256 | `1b22b2fc879120d4decbae8f89275b9b5a45ee7183152b2ae017fd275fcb608a` |
| Qualified scientific capsule receipt SHA256 | `c2a27762ca12862806d0f01f91cb317643a405aad37650e7298cdac30bd6e6a9` |

The one bounded launch check confirmed the pipeline running and its training process on physical GPU1 at 100% utilization. No other device was reserved or used. The initial learning lease is 27000 seconds. All new stages use the existing runtime guard, and the whole remaining reservation is checked against the shared ledger before each GPU lease. GPU1 unavailability preserves state and reports without fallback or retry.

Before launch, the ledger contained 31.371296 occupied GPU-hours and no active lease. Measured and conservative forecasts for the full campaign are approximately **43.02–44.69 GPU-hours**; all stated reservations plus prior costs total **46.787962 hours**. Historical GPU0 costs remain charged. The first 250 additional epochs and assessment are forecast for **2 December, 00:44–01:37 UTC**. Epoch 1500 and all terminal scoring are forecast for **06:54–09:18 UTC**. These are forecasts, not measured completion times.

Ten real fresh-process/runtime-horizon and late-clock recording checks passed, followed by 24 focused admission, recovery, cached-assessment and original-limit checks. The two late-clock cases were excluded from the second command because they had already passed. The first admission attempt had a fixture-only capsule-path mismatch; that failed attempt is retained. Existing production action and B64/J2 fresh-process qualifications remain applicable. No scientific trainer change or new GPU qualification was needed.

All raw identities below are relative to the existing case-owned `cases/turbulent_combustion/runs/coherence_adaptive_repair/round_11` campaign alias:

- `operations/Extension1500_v1/launch_identity.json`: actual process/device identity and absolute forecast.
- `operations/Extension1500_v1/authorization.json` and `operational_code_receipt.json`: separately frozen operational support and immutable approved plan copy.
- `operations/Extension1500_v1/Execution_v1/receipt.json`: active sequence and retained stage receipts.
- `operations/Extension1500_Preparation_v1/Launch_Qualification_v1.json`: affected tests and reused qualifications.
- `operations/Extension1500_Preparation_v1/PreExtension1000_v1/receipt.json`: preserved journals, definitions, curves and the seven original published-history reference mappings.

`Round11_Luna_RunMonitor` receives the coordinator PID and atomic 1250 event. It activates `/root/round11_campaign_harness` immediately at the review, completion or failure, and notifies main. Sparse fallback observations are scheduled for **2 December 01:40 UTC and 09:20 UTC**, with an updated estimate only if a scheduled observation warrants it. Read-only monitoring does not restart or alter training. The coordinator automatically proceeds from the 1250 assessment to 1500; checkpoint quality is not an early-abort gate.

The Sol action owner prepares the cached terminal companions, matched readout and separate extension publication while training runs. Epochs 1250 and 1500 each generate one unchanged VALIDATION100/J4/T256 bank; terminal 1500 generates one TRAIN800/J4/T256 bank. Comparisons reuse cached 300/500/1000 evidence. Final delivery must distinguish last from preferred assessed checkpoint, report field/coherence/task costs and complete device-specific occupation, verify portable figures and a clean Git export, and commit/push the measured report. The launch is not that final delivery.
