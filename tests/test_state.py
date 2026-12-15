"""Tests for the run state record (modules/state.py) and how run.main records a step that raises."""

import json

import pytest

from SPACEtomo.modules.state import RunState, Step, StepStatus


@pytest.fixture(autouse=True)
def no_active_state():
    RunState._active = None
    yield
    RunState._active = None


def _saved(grid_dir):
    return json.loads((grid_dir / RunState.STATE_FILE).read_text())


def test_fresh_state_is_not_written_until_a_step_starts(tmp_path):
    state = RunState(tmp_path, "G01")
    assert all(state.getStatus(step) == StepStatus.NOT_STARTED for step in Step)
    assert not (tmp_path / RunState.STATE_FILE).exists()


def test_steps_are_saved_and_read_back(tmp_path):
    state = RunState(tmp_path, "G01")
    state.start(Step.WG_MAP)
    assert _saved(tmp_path)["steps"]["wg_map"]["status"] == "in_progress"
    state.complete(Step.WG_MAP, note="3 ROIs")
    state.start(Step.IM_ALIGN)
    state.complete(Step.IM_ALIGN)

    saved = _saved(tmp_path)
    assert saved["grid_name"] == "G01"
    assert saved["steps"]["wg_map"]["status"] == "completed"
    assert saved["steps"]["wg_map"]["note"] == "3 ROIs"
    assert saved["steps"]["mm_map"]["status"] == "not_started"
    assert not list(tmp_path.glob("*.tmp")), "temporary file left behind"

    reloaded = RunState(tmp_path, "G01")
    assert reloaded.isCompleted(Step.WG_MAP)
    assert reloaded.isCompleted(Step.IM_ALIGN)
    assert reloaded.getNote(Step.WG_MAP) == "3 ROIs"
    assert reloaded.getStatus(Step.MM_MAP) == StepStatus.NOT_STARTED


def test_step_left_in_progress_is_interrupted_on_next_load(tmp_path, capsys):
    state = RunState(tmp_path, "G01")
    state.start(Step.WG_MAP)
    state.complete(Step.WG_MAP)
    state.start(Step.MM_MAP)
    started = state.steps[Step.MM_MAP]["time"]
    # Process dies here without recording anything (crash, SerialEM closed)
    capsys.readouterr()

    reloaded = RunState(tmp_path, "G01")
    assert reloaded.getStatus(Step.MM_MAP) == StepStatus.INTERRUPTED
    assert reloaded.steps[Step.MM_MAP]["time"] == started, "time of the interrupted step should stay the time it started"
    assert _saved(tmp_path)["steps"]["mm_map"]["status"] == "interrupted"
    out = capsys.readouterr().out
    assert "ended in step [mm_map] (interrupted" in out
    assert reloaded.isCompleted(Step.WG_MAP)


def test_user_stop_is_recorded_as_interrupted(tmp_path):
    import serialem as sem

    state = RunState(tmp_path, "G01")
    state.start(Step.MM_MAP)
    RunState.stopActive(sem.SEMexited("User STOP"))

    assert state.getStatus(Step.MM_MAP) == StepStatus.INTERRUPTED
    assert state.getNote(Step.MM_MAP) == "User STOP"
    assert RunState._active is None
    assert _saved(tmp_path)["steps"]["mm_map"] == {"status": "interrupted", "time": state.steps[Step.MM_MAP]["time"], "note": "User STOP"}


def test_keyboard_interrupt_is_recorded_as_interrupted(tmp_path):
    state = RunState(tmp_path, "G01")
    state.start(Step.WG_MAP)
    RunState.stopActive(KeyboardInterrupt())
    assert state.getStatus(Step.WG_MAP) == StepStatus.INTERRUPTED
    assert state.getNote(Step.WG_MAP) == "KeyboardInterrupt"


def test_sys_exit_after_error_is_recorded_as_failed(tmp_path):
    state = RunState(tmp_path, "G01")
    state.start(Step.MM_MAP)
    RunState.stopActive(SystemExit())           # e.g. ImagingParams.getViewParams after logging an ERROR
    assert state.getStatus(Step.MM_MAP) == StepStatus.FAILED
    assert "ERROR" in state.getNote(Step.MM_MAP)


def test_error_is_recorded_as_failed_with_reason(tmp_path, capsys):
    state = RunState(tmp_path, "G01")
    state.start(Step.TARGET_SETUP)
    RunState.stopActive(ValueError("bad point file"))
    assert state.getStatus(Step.TARGET_SETUP) == StepStatus.FAILED
    assert state.getNote(Step.TARGET_SETUP) == "ValueError: bad point file"

    capsys.readouterr()
    RunState(tmp_path, "G01")
    assert "ended in step [target_setup] (failed" in capsys.readouterr().out


def test_exit_without_open_step_changes_nothing(tmp_path):
    import serialem as sem

    state = RunState(tmp_path, "G01")
    state.start(Step.WG_MAP)
    state.complete(Step.WG_MAP)
    before = (tmp_path / RunState.STATE_FILE).read_text()
    RunState.stopActive(sem.SEMexited("Normal exit"))      # exitSPACEtomo() at the end of a run
    assert (tmp_path / RunState.STATE_FILE).read_text() == before
    assert state.isCompleted(Step.WG_MAP)


def test_restart_of_completed_step_and_resume_message(tmp_path, capsys):
    state = RunState(tmp_path, "G01")
    for step in (Step.WG_MAP, Step.IM_ALIGN, Step.MM_MAP):
        state.start(step)
        state.complete(step)
    capsys.readouterr()

    # A completed run does not log a resume message, and rerunning a step marks it running again
    rerun = RunState(tmp_path, "G01")
    assert "previous run" not in capsys.readouterr().out
    rerun.start(Step.WG_MAP)
    assert rerun.getStatus(Step.WG_MAP) == StepStatus.IN_PROGRESS


def test_only_the_last_step_decides_the_resume_message(tmp_path, capsys):
    # A failure that a later run already got past is not reported again
    (tmp_path / RunState.STATE_FILE).write_text(json.dumps({"steps": {
        "wg_map": {"status": "completed", "time": "2026-12-15T10:00:05", "note": ""},
        "target_setup": {"status": "failed", "time": "2026-12-14T09:00:00", "note": "old"},
    }}))
    RunState(tmp_path, "G01")
    assert "previous run" not in capsys.readouterr().out


def test_starting_a_step_while_another_is_open_interrupts_the_open_one(tmp_path):
    state = RunState(tmp_path, "G01")
    state.start(Step.WG_MAP)
    state.start(Step.IM_ALIGN)
    assert state.getStatus(Step.WG_MAP) == StepStatus.INTERRUPTED
    assert state.getStatus(Step.IM_ALIGN) == StepStatus.IN_PROGRESS


def test_corrupt_state_file_starts_new_record(tmp_path, capsys):
    (tmp_path / RunState.STATE_FILE).write_text("{\"steps\": {\"wg_map\": ")
    state = RunState(tmp_path, "G01")
    assert "WARNING: Run state file of grid [G01] could not be read" in capsys.readouterr().out
    assert all(state.getStatus(step) == StepStatus.NOT_STARTED for step in Step)
    state.start(Step.WG_MAP)
    assert _saved(tmp_path)["steps"]["wg_map"]["status"] == "in_progress"


@pytest.mark.parametrize("content", ["[]", "{}", "{\"steps\": []}", "null"])
def test_state_file_with_wrong_structure_starts_new_record(tmp_path, capsys, content):
    (tmp_path / RunState.STATE_FILE).write_text(content)
    state = RunState(tmp_path, "G01")
    assert "could not be read" in capsys.readouterr().out
    assert state.getStatus(Step.WG_MAP) == StepStatus.NOT_STARTED


def test_unknown_and_status_only_entries_are_tolerated(tmp_path):
    # Format of the unreleased draft: status strings, plus a step this version does not track
    (tmp_path / RunState.STATE_FILE).write_text(json.dumps({
        "grid_name": "G01",
        "steps": {"wg_map": "completed", "im_align": "bogus", "mm_map": 5, "acquisition": "in_progress"},
        "timestamps": {}, "notes": {},
    }))
    state = RunState(tmp_path, "G01")
    assert state.isCompleted(Step.WG_MAP)
    assert state.getStatus(Step.IM_ALIGN) == StepStatus.NOT_STARTED
    assert state.getStatus(Step.MM_MAP) == StepStatus.NOT_STARTED


def test_failed_save_does_not_stop_the_run(tmp_path, monkeypatch, capsys):
    from pathlib import Path
    import SPACEtomo.modules.state as state_module

    def locked(self, target):
        raise PermissionError("file is open in another process")

    monkeypatch.setattr(Path, "replace", locked)
    monkeypatch.setattr(state_module.time, "sleep", lambda s: None)
    state = RunState(tmp_path, "G01")
    state.start(Step.WG_MAP)                    # must not raise
    assert state.getStatus(Step.WG_MAP) == StepStatus.IN_PROGRESS
    assert "WARNING: Run state of grid [G01] could not be saved" in capsys.readouterr().out


def test_replace_is_retried_while_file_is_locked(tmp_path, monkeypatch):
    from pathlib import Path
    import SPACEtomo.modules.state as state_module

    real_replace = Path.replace
    calls = []

    def locked_once(self, target):
        calls.append(target)
        if len(calls) == 1:
            raise PermissionError("file is open in another process")
        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", locked_once)
    monkeypatch.setattr(state_module.time, "sleep", lambda s: None)
    RunState(tmp_path, "G01").start(Step.WG_MAP)
    assert len(calls) == 2
    assert _saved(tmp_path)["steps"]["wg_map"]["status"] == "in_progress"


def test_summary_lists_all_steps(tmp_path):
    state = RunState(tmp_path, "G01")
    state.start(Step.WG_MAP)
    state.complete(Step.WG_MAP, note="2 ROIs")
    summary = state.summary()
    assert "Run state of grid [G01]" in summary
    assert all(step.value in summary for step in Step)
    assert "2 ROIs" in summary


def test_run_main_records_step_that_raises(session_dir, monkeypatch):
    """run.main records the open step of the current grid when the pipeline raises (here: user STOP during WG map)."""
    import importlib
    import serialem as sem
    import SPACEtomo.run as run_module

    importlib.reload(run_module)

    def stop_during_wg(self, *args, **kwargs):
        raise sem.SEMexited("User STOP")

    monkeypatch.setattr(run_module.WGModel, "__init__", stop_during_wg)
    sem.SetPersistentVar("ses_dir", str(session_dir))
    run_module.SES_DIR = session_dir
    with pytest.raises(sem.SEMexited, match="User STOP"):
        run_module.main()

    saved = _saved(session_dir / "G01")
    assert saved["steps"]["wg_map"]["status"] == "interrupted"
    assert saved["steps"]["wg_map"]["note"] == "User STOP"
    assert RunState._active is None
