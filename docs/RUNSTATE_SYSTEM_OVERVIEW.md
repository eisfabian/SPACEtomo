# SPACEtomo RunState System

## Purpose

Centralized step-tracking for `run.py` that enables:
- **Recovery**: Resume from the correct step after a crash or error
- **Monitoring**: Read `SPACEtomo_run_state.json` from any tool to check progress
- **Debugging**: See which step failed and why

---

## Components

### `modules/state.py`

**`Step` enum** — pipeline steps in execution order:
```
Step.WG_MAP        automation_level >= 1
Step.IM_ALIGN      automation_level >= 2
Step.MM_MAP        automation_level >= 2
Step.TARGET_SETUP  automation_level >= 4
Step.ACQUISITION   automation_level >= 5
```

**`StepStatus` enum**:
```
NOT_STARTED   never attempted
IN_PROGRESS   running (or script crashed mid-step)
COMPLETED     successfully finished
FAILED        exception was caught and recorded
```

**`RunState`** — one instance per grid:
```python
# Pass map_dir to enable automatic cleanup of partial files on retry
grid_state = RunState(CUR_DIR, grid_name, MAP_DIR)

# Sync state from existing files (for grids processed before state tracking,
# or after a state file was deleted)
grid_state.syncFromFiles()

# Checking
grid_state.isCompleted(Step.WG_MAP)   # True / False
grid_state.isStarted(Step.MM_MAP)     # True if any status except NOT_STARTED
grid_state.getStatus(Step.IM_ALIGN)   # returns StepStatus

# Updating — markInProgress auto-cleans partial files if retrying a crashed step
grid_state.markInProgress(Step.WG_MAP)
grid_state.markCompleted(Step.WG_MAP)
grid_state.markFailed(Step.WG_MAP, reason)

# Recovery
grid_state.reset()               # reset all steps to NOT_STARTED
grid_state.reset(Step.MM_MAP)    # reset one step

# Diagnostics
log(grid_state.summary())
```

### `modules/state_helpers.py`

Utilities for cleaner integration into `run.py`:

| Utility | Description |
|---|---|
| `@trackStep(step)` | Decorator: skip if completed, mark in_progress/completed/failed automatically |
| `stepContext(grid_state, step)` | Context manager: same as trackStep but for code blocks |
| `StepGuard(grid_state, step)` | One-shot status snapshot with `.shouldExecute()`, `.shouldRetry()`, `.isCompleted()` |
| `ensureStepCompleted(grid_state, step, func)` | Run a lambda only if step is not yet done |

---

## State File

Each grid writes `SPACEtomo_run_state.json` in its grid directory:

```json
{
  "grid_name": "grid_01",
  "steps": {
    "wg_map":       "completed",
    "im_align":     "completed",
    "mm_map":       "in_progress",
    "target_setup": "not_started",
    "acquisition":  "not_started"
  },
  "timestamps": {
    "wg_map":    "2026-03-06T10:12:34.123456",
    "im_align":  "2026-03-06T10:15:00.234567",
    "mm_map":    "2026-03-06T10:22:11.345678"
  },
  "notes": {
    "mm_map": "collectMap failed: stage timeout"
  }
}
```

`IN_PROGRESS` at startup means the script was interrupted mid-step (crash). The helpers automatically retry these on the next run.

---

## Automatic Cleanup of Partial Files

Several modules in SPACEtomo silently skip work when output files already exist:

| Module | Guard | Affected step |
|---|---|---|
| `buf.saveImg(overwrite=False)` | skips PNG save if file exists | WG, IM, MM maps |
| `mma.saveMap()` | outer `if not png.exists():` guard | MM_MAP |
| `WGModel.findLamellae()` | skips model if `_boxes.json` exists | WG_MAP, IM_ALIGN |
| `tgt.prepareForAcquisition()` | no guard → duplicate nav entries on retry | TARGET_SETUP |

When `markInProgress()` is called for a step that was previously `IN_PROGRESS`
(crash) or `FAILED`, `RunState` automatically deletes that step's known partial
outputs before the step executes again.  This ensures all "skip if exists"
guards are bypassed correctly.

**Per-step cleanup table:**

| Step | Files deleted |
|---|---|
| WG_MAP | `{grid_name}_wg.png`, `_wg.json`, `_wg_boxes.json` in MAP_DIR |
| IM_ALIGN | `{grid_name}_*_IM_wg.png`, `_IM_wg.json`, `_IM_boxes.json` in MAP_DIR; `IM_alignment.json` in CUR_DIR |
| MM_MAP | `{grid_name}_*.png` and `_*.json` in MAP_DIR that have no `_wg`, `_IM`, or `_boxes` in their name (MM map PNGs + metadata) |
| TARGET_SETUP | `*_tgt_*_view.mrc` in CUR_DIR (virtual crop files) |
| ACQUISITION | nothing |

Nav file entries cannot be cleaned from Python. Those are handled by the
per-ROI guards already present in `IMAlignment.checkNecessity()` and
`MMMAcquisition.collectMap()`.

---

## Integration Pattern for run.py

### Minimal (phase 1)
```python
from SPACEtomo.modules.state import RunState, Step

# Once per grid, after MAP_DIR is known
grid_state = RunState(CUR_DIR, grid_name, MAP_DIR)
grid_state.syncFromFiles()   # bootstrap if no state file exists

# Around each step — markInProgress cleans partial files automatically on retry
if not grid_state.isCompleted(Step.WG_MAP):
    grid_state.markInProgress(Step.WG_MAP)
    try:
        collectWGMap(...)
        grid_state.markCompleted(Step.WG_MAP)
    except Exception as e:
        grid_state.markFailed(Step.WG_MAP, str(e))
        raise
```

### With context manager (phase 2)
```python
from SPACEtomo.modules.state_helpers import stepContext

with stepContext(grid_state, Step.WG_MAP) as skipped:
    if not skipped:
        collectWGMap(...)
        # automatically marked completed on exit
```

### With decorator (phase 3)
```python
from SPACEtomo.modules.state_helpers import trackStep

@trackStep(Step.WG_MAP)
def collectWGMap(grid_state: RunState, microscope, imaging_params, WG_model):
    # grid_state MUST be the first argument
    return microscope.collectFullMontage(imaging_params, WG_model)
```

---

## File-Based Sync (`syncFromFiles`)

When the state file does not exist (first use, or deleted), `syncFromFiles()` uses
these file indicators to bootstrap completed steps without nav file access.
Requires `map_dir` to be set (passed to the constructor or assigned afterward).

| Step | File indicator (in `utils.py`) |
|---|---|
| WG_MAP | `{grid_name}_wg.png` in MAP_DIR |
| IM_ALIGN | `{grid_name}_IM*_wg.png` in MAP_DIR |
| MM_MAP | `*.mrc` in CUR_DIR or MAP_DIR |
| TARGET_SETUP | `*_tgts.txt` in CUR_DIR |
| ACQUISITION | not detectable from files |

Only NOT_STARTED steps are updated — already-tracked steps are never downgraded.

---

## Recovery Scenarios

### Script crashes during MM map collection
```
State file shows: mm_map = in_progress

Next run:
  wg_map, im_align  → isCompleted() = True, skipped
  mm_map            → IN_PROGRESS treated as crash
                       markInProgress() cleans partial PNGs/JSONs in MAP_DIR
                       mma.collectMap() re-collects any incomplete montages
                       mma.saveMap() saves fresh PNGs
```

### Retry a single failed step manually
```python
grid_state.cleanupPartialFiles(Step.TARGET_SETUP)  # clean files first if needed
grid_state.reset(Step.TARGET_SETUP)                # reset state
# next run re-executes target setup, skips all prior steps
```

### ensureStepCompleted retry rules
| Current status | retry_on_failure=False | retry_on_failure=True |
|---|---|---|
| NOT_STARTED | executes | executes |
| IN_PROGRESS (crashed) | retried | retried |
| FAILED | skipped | retried |
| COMPLETED | skipped | skipped |
