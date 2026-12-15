# SPACEtomo run state

`run.py` keeps a record of its pipeline steps for each grid in `<grid dir>/SPACEtomo_run_state.json`. It shows where a run stopped and why, both to the operator (in the log of the next run) and to monitoring tools that read the file.

## How resuming works

A rerun of `run.py` repeats every step. Each step skips the work that already exists:

| Step | Skipped on rerun when … |
|---|---|
| `wg_map` | WG montage exists in the navigator (grid is realigned if it was reloaded); `_wg.png` and `_wg_boxes.json` exist; `_wg_inspected.txt` exists; PP polygons exist |
| `im_align` | PP items are already IM maps and FP polygons exist (per ROI) |
| `mm_map` | the MM map of an ROI exists in the navigator (an aborted montage file without a navigator item is deleted and collected again); `_reacquire.json` triggers recollection |
| `target_setup` | a `_tgts.txt` file exists for the map |

The run state does **not** decide what runs. Skipping a step based on the record alone does not work in `run.py`: later steps need what earlier steps set up in memory (navigator, models, ROI and map IDs, grid realignment after a reload). It also never deletes files. Partial results are handled by the checks above, and operator edits (`_wg_boxes.json`, `_points*.json`, `_inspected.txt`) must survive a restart.

## Steps and statuses

| Step | Started when | Completed when |
|---|---|---|
| `wg_map` | level ≥ 1 | ROI polygons and virtual IM reference maps exist (after inspection, if selected) |
| `im_align` | level ≥ 2 | IM alignment is saved (also when no ROI was found; the note gives the count) |
| `mm_map` | level ≥ 2 | all MM montages are collected and queued for segmentation (level 3) |
| `target_setup` | level ≥ 4 | target files are written; the note says if maps were left to the post action (level 5) |

Acquisition (level 5) runs in Acquire at Items after `run.py` ends and is not tracked here.

| Status | Meaning |
|---|---|
| `not_started` | never ran on this grid |
| `in_progress` | running now |
| `completed` | ended normally |
| `failed` | raised an error, or aborted with `sys.exit()` after logging an ERROR; the note has the exception |
| `interrupted` | user STOP in SerialEM (`SEMexited`), or the run ended without reporting back (crash, SerialEM closed). A step still `in_progress` when the grid is loaded again is changed to `interrupted`. |

Steps above the current automation level keep their status from earlier runs.

## State file

```json
{
  "version": 1,
  "grid_name": "G01",
  "updated": "2026-12-15T10:22:11",
  "steps": {
    "wg_map":       {"status": "completed",   "time": "2026-12-15T10:12:34", "note": "4 ROIs"},
    "im_align":     {"status": "completed",   "time": "2026-12-15T10:15:00", "note": "4 ROIs"},
    "mm_map":       {"status": "interrupted", "time": "2026-12-15T10:16:02", "note": "User STOP"},
    "target_setup": {"status": "not_started", "time": "", "note": ""}
  }
}
```

`time` is when the step got its current status. For `interrupted` steps found at load, it stays the time the step started. The file is written through a temporary file and replaced, so readers never see half a file. If saving fails (for example, a reader keeps the file open on Windows), the run logs a warning and continues.

## Usage (`modules/state.py`)

```python
from SPACEtomo.modules.state import RunState, Step

run_state = RunState(CUR_DIR, grid_name)      # logs where the previous run ended, if it did not complete
run_state.start(Step.WG_MAP)
...
run_state.complete(Step.WG_MAP, note="4 ROIs")
```

`run.main()` wraps the pipeline and calls `RunState.stopActive(err)` when it raises, which marks the open step `failed` or `interrupted`. The normal `Exit()` at the end of a run happens with no step open and changes nothing.

Helpers: `getStatus(step)`, `getNote(step)`, `isCompleted(step)`, `summary()`.

Only the run working on the grid creates a `RunState`: creating one changes steps still `in_progress` to `interrupted`. Monitoring tools should read the JSON file directly.
