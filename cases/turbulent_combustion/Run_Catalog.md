# Finding and registering combustion runs

Use the three numbered directories under `cases/turbulent_combustion/runs/` on the development host. The root `README.md` lists the local endpoints, their uses and the historical campaign indexes. The case owns the logical path and DATA2 owns the payloads. The small local `run_catalog.json` records the immutable checkpoint identity for each listed endpoint. Training and evaluation continue to use native run directories.

| Directory | What belongs here | How to use it |
| --- | --- | --- |
| `01_Pretrained/` | Named endpoints from base training, with the actual checkpoint age and weight view. `_Campaigns/` holds native attempts and `_Sources/` holds frozen source snapshots. | An endpoint's `run` opens its native training attempt and `checkpoint.pt` selects the exact weights. The two Senseiver entries distinguish the six-model comparison from the parent used in repair. |
| `02_Posttrained/` | Named repaired endpoints with a recorded decision and use. `_Campaigns/` holds the working attempts and their evidence before nomination. | Use the local index to choose the model and age for a figure, a benchmark or a continuation. Full rolling checkpoints are required for continuations. |
| `03_Archive/` | The physical owners of historical campaigns, older source variants, comparison controls, unsuccessful pilots and manuscript prediction banks. | Start with the branch or campaign, then its round. The original logs and manifests identify the exact code commit, config, parent, split and checkpoint. `Legacy_Path_Map.tsv` gives the current location of each former root. |

## Opening a checkpoint

From the repository root, `readlink -f cases/turbulent_combustion/runs/01_Pretrained/Senseiver_PosttrainingSource_Epoch4930/checkpoint.pt` returns the native `best.pt`. For a new post-training configuration, pass the corresponding `run` as `source_run` and the literal native filename as `source_checkpoint`. For example, the case-relative values for this endpoint are `runs/01_Pretrained/Senseiver_PosttrainingSource_Epoch4930/run` and `best.pt`. Use the saved SOURCE admission and weight view for a matched scientific continuation. A still-open or paused base attempt requires a hash-bound frozen snapshot for formal source admission. The local pretrained index lists those snapshots. A native prediction bank contains the sampled outputs used for scoring; its inference export omits training state.

## Writing and promoting a new run

1. Create new base and post-training attempts through the existing case launcher. Use a descriptive, nested `output.experiment_name`, for example `01_Pretrained/_Campaigns/LatentFM_Combustion/runs/formal/Stage0_Dense_Codec` or `02_Posttrained/_Campaigns/Theory_Repair/Round_01/runs/formal/FFM_Complete_Scale_Queries`. RunStore appends the immutable attempt ID. Put branch, round, backbone and intervention in the path. Record the requested horizon and actual hardware in the configuration and operation receipt. A shared name is independent of the GPU used.
2. At assessment, record absolute reporting epoch, checkpoint and SHA-256, weight view, source and parent, field and observer contract, member convention, sampled split and decision. Give each selected endpoint a new name. An entry can identify a useful candidate for a particular physical question. A failed transfer or an equal-age comparison control belongs in the appropriate archive group, with the result and the follow-up question.
3. Append a row to the local `runs/run_catalog.json`. An endpoint row has `entry`, `run`, `checkpoint`, `epoch`, `sha256` and `role`. Use runs-relative paths and retain the evidence locator. A historical collection row has `entry` under `03_Archive/` and the runs-relative `target` for the existing payload. Physically archived collections are ordinary directories. Update the tier's reading index with the decision, then install and verify the named links.

```bash
python tools/storage/run_catalog.py install --root cases/turbulent_combustion/runs --hash
python tools/storage/run_catalog.py check --root cases/turbulent_combustion/runs --hash
```

The installer checks the whole catalog before adding missing relative links. Existing targets and occupied names are protected. The check command is read-only. Store each closed campaign once under its archive group. Keep an old-path symlink only when a maintained reader or launch configuration requires it, and record the reason in the map. Preserve the original files and verify the inventory and current aliases during relocation. New physical campaign outputs go directly to the appropriate numbered tier. [Project artifact and migration rules](../../docs/Experiment_Artifacts.md)
