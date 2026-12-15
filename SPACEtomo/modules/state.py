#!/usr/bin/env python
# ===================================================================
# Purpose:      Run state record for SPACEtomo: which pipeline step of a grid ran last
#               and how it ended, for resuming after a stop or crash and for monitoring.
# Author:       Fabian Eisenstein
# Created:      2026/02/28
# Revision:     v1.4
# Last Change:  2026/12/15: reworked into a step record for run.py (no step skipping, no file cleanup)
#               2026/03/06: removed in-memory cache, removed GridRunManager,
#                            removed loadCriticalData, fixed timestamps,
#                            added syncFromFiles, added cleanupPartialFiles
# ===================================================================

import json
import time
from datetime import datetime
from enum import Enum
from pathlib import Path
from SPACEtomo.modules.utils import log


class Step(Enum):
    """Pipeline steps of run.py, in order of execution."""
    WG_MAP = "wg_map"                   # WG montage, lamella detection, inspection, ROIs in navigator (level 1)
    IM_ALIGN = "im_align"               # IM alignment of ROIs (level 2)
    MM_MAP = "mm_map"                   # MM montages (level 2) and queueing of segmentation (level 3)
    TARGET_SETUP = "target_setup"       # Target setup from point files (level 4)


class StepStatus(Enum):
    """How a step ended (or that it is running)."""
    NOT_STARTED = "not_started"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"                   # Raised an error
    INTERRUPTED = "interrupted"         # Stopped by the user, or the run ended without reporting back (crash, closed SerialEM)


class RunState:
    """Record of the pipeline steps of one grid, saved as JSON in the grid directory.

    run.py resumes by repeating every step: each step skips what already exists in the navigator or
    on disk (WG montage, IM maps, MM maps, targets files). The record does not decide what runs; it
    tells the operator (and monitoring tools) where the previous run ended and why.

    Usage in run.py::

        run_state = RunState(CUR_DIR, grid_name)    # logs where a previous run ended
        run_state.start(Step.WG_MAP)
        ...
        run_state.complete(Step.WG_MAP)

    main() calls RunState.stopActive(err) when the run raises, which records the open step as
    FAILED or INTERRUPTED. A step left IN_PROGRESS by a run that could not record anything
    (crash, SerialEM closed) is shown as INTERRUPTED the next time the grid is loaded.

    Only the run that works on the grid creates a RunState (creating one rewrites steps still in
    progress). Monitoring tools read the JSON file directly.
    """

    STATE_FILE = "SPACEtomo_run_state.json"
    VERSION = 1

    _active = None                      # RunState with the open step (run.py handles one grid at a time)

    def __init__(self, grid_dir, grid_name):
        self.grid_dir = Path(grid_dir)
        self.grid_name = grid_name
        self.state_file = self.grid_dir / self.STATE_FILE
        self.current = None             # Step started by this run and not yet ended
        self.steps = self._load()

        # Steps still in progress were left by an earlier run that ended without recording it
        left_open = [step for step in Step if self.steps[step]["status"] == StepStatus.IN_PROGRESS]
        for step in left_open:
            self.steps[step]["status"] = StepStatus.INTERRUPTED          # Keep the time the step started
            self.steps[step]["note"] = "Run ended during this step without reporting back (crash or SerialEM closed)."
        if left_open:
            self._save()

        self._logPrevious()

    def _load(self):
        """Reads the state file, tolerating missing or unknown entries; returns a fresh record if there is none."""

        steps = {step: {"status": StepStatus.NOT_STARTED, "time": "", "note": ""} for step in Step}
        if not self.state_file.exists():
            return steps

        try:
            with open(self.state_file, "r") as f:
                data = json.load(f)
            saved_steps = data["steps"]
            if not isinstance(saved_steps, dict):
                raise ValueError("steps is not a dictionary")
        except (OSError, ValueError, KeyError, TypeError) as err:
            log(f"WARNING: Run state file of grid [{self.grid_name}] could not be read ({err}). Starting a new record.")
            return steps

        for step in Step:
            entry = saved_steps.get(step.value)
            if isinstance(entry, str):          # Status only
                entry = {"status": entry}
            if not isinstance(entry, dict):
                continue
            try:
                status = StepStatus(entry.get("status"))
            except ValueError:
                continue
            steps[step] = {"status": status, "time": str(entry.get("time", "")), "note": str(entry.get("note", ""))}
        return steps

    def _save(self):
        """Writes the state file via a temporary file, so readers never see a half-written file. Never raises."""

        data = {
            "version": self.VERSION,
            "grid_name": self.grid_name,
            "updated": datetime.now().isoformat(timespec="seconds"),
            "steps": {step.value: {"status": entry["status"].value, "time": entry["time"], "note": entry["note"]} for step, entry in self.steps.items()},
        }
        tmp_file = self.state_file.with_name(self.state_file.name + ".tmp")
        try:
            with open(tmp_file, "w") as f:
                json.dump(data, f, indent=2)
            # On Windows, replacing fails while another process (e.g. a monitor) has the file open
            for attempt in range(5):
                try:
                    tmp_file.replace(self.state_file)
                    break
                except PermissionError:
                    if attempt == 4:
                        raise
                    time.sleep(0.2)
        except OSError as err:
            log(f"WARNING: Run state of grid [{self.grid_name}] could not be saved: {err}")

    def _set(self, step, status, note="", save=True):
        self.steps[step] = {"status": status, "time": datetime.now().isoformat(timespec="seconds"), "note": note}
        if save:
            self._save()

    def _logPrevious(self):
        """Logs where the previous run ended if its last step did not complete."""

        recorded = [step for step in Step if self.steps[step]["time"]]
        if not recorded:
            return
        last = max(recorded, key=lambda step: (self.steps[step]["time"], list(Step).index(step)))     # ISO times sort chronologically, later step wins ties
        entry = self.steps[last]
        if entry["status"] in (StepStatus.FAILED, StepStatus.INTERRUPTED):
            log(f"NOTE: The previous run on grid [{self.grid_name}] ended in step [{last.value}] ({entry['status'].value}, {entry['time']}): {entry['note']}")
            log(f"NOTE: Resuming. Navigator items and files from the previous run are reused.")

    # ------------------------------------------------------------------
    # Status
    # ------------------------------------------------------------------

    def getStatus(self, step):
        """Returns the StepStatus of step."""
        return self.steps[step]["status"]

    def getNote(self, step):
        """Returns the note recorded with the last status of step."""
        return self.steps[step]["note"]

    def isCompleted(self, step):
        """True if step ended successfully the last time it ran."""
        return self.getStatus(step) == StepStatus.COMPLETED

    # ------------------------------------------------------------------
    # Updates
    # ------------------------------------------------------------------

    def start(self, step):
        """Records that step is running."""

        if self.current is not None and self.current != step:
            log(f"DEBUG: Run state step [{self.current.value}] was not ended before starting [{step.value}].")
            self._set(self.current, StepStatus.INTERRUPTED, f"Not ended before step [{step.value}] started.", save=False)
        self.current = step
        RunState._active = self
        self._set(step, StepStatus.IN_PROGRESS)

    def complete(self, step, note=""):
        """Records that step ended successfully."""

        self._set(step, StepStatus.COMPLETED, note)
        if self.current == step:
            self.current = None
            if RunState._active is self:
                RunState._active = None

    def stop(self, err):
        """Records how the open step ended when the run raised err (no-op if no step is open)."""

        if self.current is None:
            return
        # User STOP in SerialEM raises serialem.SEMexited (checked by name, so this module does not need serialem)
        if isinstance(err, KeyboardInterrupt) or type(err).__name__ == "SEMexited":
            status = StepStatus.INTERRUPTED
            note = str(err) or type(err).__name__
        elif isinstance(err, SystemExit):
            # SPACEtomo calls sys.exit() after logging an ERROR
            status = StepStatus.FAILED
            note = "Run aborted after an ERROR (see log)." + (f" Exit code: {err.code}" if err.code not in (None, 0) else "")
        else:
            status = StepStatus.FAILED
            note = f"{type(err).__name__}: {err}"
        self._set(self.current, status, note)
        self.current = None
        if RunState._active is self:
            RunState._active = None

    @classmethod
    def stopActive(cls, err):
        """Records the open step of the active grid as ended by err."""

        if cls._active is not None:
            cls._active.stop(err)

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def summary(self):
        """Returns a human-readable summary of all steps."""

        lines = [f"Run state of grid [{self.grid_name}]:"]
        for step in Step:
            entry = self.steps[step]
            time_str = f" ({entry['time']})" if entry["time"] else ""
            note_str = f" - {entry['note']}" if entry["note"] else ""
            lines.append(f"  {step.value:15s}: {entry['status'].value:12s}{time_str}{note_str}")
        return "\n".join(lines)
