#!/usr/bin/env python
# ===================================================================
# Purpose:      Run state management for SPACEtomo script recovery and monitoring.
#               Tracks which pipeline steps have been completed and their outcomes,
#               enabling recovery after crashes and external progress monitoring.
# Author:       Fabian Eisenstein
# Created:      2026/02/28
# Revision:     v1.4
# Last Change:  2026/03/06: removed in-memory cache, removed GridRunManager,
#                            removed loadCriticalData, fixed timestamps,
#                            added syncFromFiles, added cleanupPartialFiles
# ===================================================================

import json
from datetime import datetime
from pathlib import Path
from enum import Enum
from typing import Optional
from SPACEtomo.modules.utils import log


class Step(Enum):
    """Pipeline execution steps, in order of execution."""
    WG_MAP = "wg_map"
    IM_ALIGN = "im_align"
    MM_MAP = "mm_map"
    TARGET_SETUP = "target_setup"
    ACQUISITION = "acquisition"


class StepStatus(Enum):
    """Execution status for each step."""
    NOT_STARTED = "not_started"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"


class RunState:
    """
    Manages run state persistence for SPACEtomo grid processing.

    Tracks which pipeline steps have been completed and their outcomes.
    State is persisted to a JSON file in the grid directory so that:
      - run.py can resume from the correct step after a crash
      - external monitoring tools can read progress without access to the script

    When map_dir is provided, partial output files are automatically cleaned up
    before retrying a step that previously crashed (IN_PROGRESS) or failed.

    Usage::

        grid_state = RunState(CUR_DIR, grid_name, MAP_DIR)

        # On resume: bootstrap state from files if state file is absent
        grid_state.syncFromFiles()

        # Check before each step — cleanup of partial files is automatic
        if not grid_state.isCompleted(Step.WG_MAP):
            grid_state.markInProgress(Step.WG_MAP)   # cleans partials if retrying
            try:
                collectWGMap(...)
                grid_state.markCompleted(Step.WG_MAP)
            except Exception as e:
                grid_state.markFailed(Step.WG_MAP, str(e))
                raise
    """

    STATE_FILE = "SPACEtomo_run_state.json"

    def __init__(self, grid_dir: Path, grid_name: str, map_dir: Optional[Path] = None):
        self.grid_dir = Path(grid_dir)
        self.grid_name = grid_name
        self.map_dir = Path(map_dir) if map_dir is not None else None
        self.state_file = self.grid_dir / self.STATE_FILE
        self._state = self._loadState()

    def _loadState(self) -> dict:
        """Load persisted state from file, or create a fresh state."""
        if self.state_file.exists():
            try:
                with open(self.state_file, "r") as f:
                    return json.load(f)
            except (json.JSONDecodeError, OSError):
                log("WARNING: Run state file corrupted. Starting fresh.")
        return self._newState()

    def _newState(self) -> dict:
        """Create an empty state structure for all known steps."""
        return {
            "grid_name": self.grid_name,
            "steps": {step.value: StepStatus.NOT_STARTED.value for step in Step},
            "timestamps": {},
            "notes": {},
        }

    def _saveState(self) -> None:
        """Persist current state to the JSON file."""
        self.grid_dir.mkdir(parents=True, exist_ok=True)
        with open(self.state_file, "w") as f:
            json.dump(self._state, f, indent=2)

    # ------------------------------------------------------------------
    # Status checks
    # ------------------------------------------------------------------

    def getStatus(self, step: Step) -> StepStatus:
        """Return the current status of a step."""
        status_str = self._state["steps"].get(step.value, StepStatus.NOT_STARTED.value)
        return StepStatus(status_str)

    def isCompleted(self, step: Step) -> bool:
        """Return True if the step has been successfully completed."""
        return self.getStatus(step) == StepStatus.COMPLETED

    def isStarted(self, step: Step) -> bool:
        """Return True if the step has been attempted (any state except NOT_STARTED)."""
        return self.getStatus(step) != StepStatus.NOT_STARTED

    # ------------------------------------------------------------------
    # Status updates
    # ------------------------------------------------------------------

    def setStatus(self, step: Step, status: StepStatus, note: str = "") -> None:
        """Update the status of a step and persist to file."""
        self._state["steps"][step.value] = status.value
        if note:
            self._state["notes"][step.value] = note
        self._state["timestamps"][step.value] = datetime.now().isoformat()
        self._saveState()

    def markInProgress(self, step: Step) -> None:
        """
        Mark a step as currently executing.

        If the step was previously IN_PROGRESS (script crashed) or FAILED and
        map_dir is set, partial output files are deleted first so that the step
        can run cleanly without hitting "skip if file exists" guards in the
        individual modules (saveImg, findLamellae, saveMap, etc.).
        """
        prev_status = self.getStatus(step)
        if prev_status in (StepStatus.IN_PROGRESS, StepStatus.FAILED):
            self.cleanupPartialFiles(step)
        self.setStatus(step, StepStatus.IN_PROGRESS)

    def markCompleted(self, step: Step, note: str = "") -> None:
        """Mark a step as successfully completed."""
        self.setStatus(step, StepStatus.COMPLETED, note)

    def markFailed(self, step: Step, reason: str = "") -> None:
        """Mark a step as failed, recording the reason."""
        self.setStatus(step, StepStatus.FAILED, reason)

    # ------------------------------------------------------------------
    # Partial file cleanup
    # ------------------------------------------------------------------

    def cleanupPartialFiles(self, step: Step) -> None:
        """
        Delete known partial output files for a step before retrying it.

        Called automatically by markInProgress() when the step was previously
        IN_PROGRESS (crash) or FAILED.  Requires map_dir to be set; logs a
        warning and does nothing if it is not.

        Background — several modules silently skip work when output files
        already exist on disk::

            buf.saveImg(overwrite=False)      -- skips PNG if file exists
            mma.saveMap()                     -- skips PNG via extra guard
            WGModel.findLamellae()            -- skips model if _boxes.json exists
            prepareForAcquisition()           -- adds duplicate nav entries on retry

        By deleting these files before re-running a step, all the "skip if
        exists" guards behave correctly again.  Nav file entries cannot be
        cleaned from Python here; those are managed by the per-ROI guards
        already present in IMAlignment and MMMAcquisition.
        """
        if self.map_dir is None:
            log(f"WARNING: map_dir not set on RunState — cannot clean up partial files for step {step.value}.")
            return

        files: list[Path] = []

        if step == Step.WG_MAP:
            # PNG save (buf.saveImg) and lamella detection (WGModel.findLamellae)
            # both skip if their output files exist.
            files = [
                self.map_dir / f"{self.grid_name}_wg.png",
                self.map_dir / f"{self.grid_name}_wg.json",          # metadata saved alongside PNG
                self.map_dir / f"{self.grid_name}_wg_boxes.json",
            ]

        elif step == Step.IM_ALIGN:
            # IM images and box files cause skipping in saveImg / findLamellae.
            # IM_alignment.json is overwritten anyway but clean it for consistency.
            files = (
                list(self.map_dir.glob(f"{self.grid_name}_*_IM_wg.png"))
                + list(self.map_dir.glob(f"{self.grid_name}_*_IM_wg.json"))
                + list(self.map_dir.glob(f"{self.grid_name}_*_IM_boxes.json"))
                + [self.grid_dir / "IM_alignment.json"]
            )

        elif step == Step.MM_MAP:
            # MM map PNGs/JSONs are named {grid_name}_{display_label}.png/.json —
            # no "_wg" or "_IM" or "_boxes" in their names.
            # WG and IM files are excluded by those substrings.
            candidates = (
                list(self.map_dir.glob(f"{self.grid_name}_*.png"))
                + list(self.map_dir.glob(f"{self.grid_name}_*.json"))
            )
            files = [
                f for f in candidates
                if "_wg" not in f.stem and "_IM" not in f.stem and "_boxes" not in f.stem
            ]

        elif step == Step.TARGET_SETUP:
            # Virtual crop MRC files are overwritten by writeMrc anyway, but
            # cleaning them avoids orphaned nav entries from a partial previous run.
            # nav entries themselves cannot be cleaned here.
            files = list(self.grid_dir.glob("*_tgt_*_view.mrc"))

        elif step == Step.ACQUISITION:
            pass  # No output files to clean for this step

        deleted = []
        for f in files:
            if isinstance(f, Path) and f.exists():
                try:
                    f.unlink()
                    deleted.append(f.name)
                except OSError as e:
                    log(f"WARNING: Could not remove partial file {f.name}: {e}")

        if deleted:
            log(f"Removed {len(deleted)} partial file(s) before retrying {step.value}: {', '.join(deleted)}")

    # ------------------------------------------------------------------
    # Recovery
    # ------------------------------------------------------------------

    def reset(self, step: Optional[Step] = None) -> None:
        """
        Reset step state to NOT_STARTED for retry.

        Does NOT delete partial output files — call cleanupPartialFiles() first
        if you also want to clean the filesystem.

        Args:
            step: If given, reset only this step. Otherwise reset all steps.
        """
        if step:
            self._state["steps"][step.value] = StepStatus.NOT_STARTED.value
            self._state["notes"].pop(step.value, None)
            self._state["timestamps"].pop(step.value, None)
        else:
            self._state = self._newState()
        self._saveState()

    def syncFromFiles(self) -> None:
        """
        Bootstrap step completion state from filesystem indicators.

        Uses file-based checks (map files, target files, IM images, etc.) to
        mark steps as completed when the state file is absent or incomplete —
        for example, when processing a grid that was run before state tracking
        was introduced, or after a state file was deleted.

        Only updates steps that are currently NOT_STARTED. Does not downgrade
        steps that are already tracked as in_progress, completed, or failed.

        Requires map_dir to be set; logs a warning and does nothing if it is not.
        """
        if self.map_dir is None:
            log("WARNING: map_dir not set on RunState — cannot sync state from files.")
            return

        from SPACEtomo.modules import utils

        checks = [
            (Step.WG_MAP,       utils.hasWGMap),
            (Step.IM_ALIGN,     utils.hasIMAlign),
            (Step.MM_MAP,       utils.hasMMMap),
            (Step.TARGET_SETUP, utils.hasTargetSetup),
        ]
        for step, check_func in checks:
            if not self.isStarted(step) and check_func(self.grid_dir, self.map_dir, self.grid_name):
                log(f"Recovering state: marking {step.value} as completed based on existing files.")
                self.markCompleted(step, "Recovered from filesystem")

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def summary(self) -> str:
        """Return a human-readable summary of all step statuses."""
        lines = [f"Run state for [{self.grid_name}]:"]
        for step in Step:
            status = self.getStatus(step)
            note = self._state["notes"].get(step.value, "")
            timestamp = self._state["timestamps"].get(step.value, "")
            note_str = f" - {note}" if note else ""
            time_str = f" ({timestamp})" if timestamp else ""
            lines.append(f"  {step.value:15s}: {status.value:12s}{note_str}{time_str}")
        return "\n".join(lines)
