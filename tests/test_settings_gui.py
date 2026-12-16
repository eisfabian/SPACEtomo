"""Settings GUI started from SerialEM (SPACEtomo_run_gui.py): imaging states and autoloader from SerialEM, settings read by run.py."""

import json
import runpy
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

pytest.importorskip("dearpygui")
import dearpygui.dearpygui as dpg                               # noqa: E402
import serialem as sem                                          # noqa: E402

import SPACEtomo.config as config                               # noqa: E402
from SPACEtomo.modules import utils                             # noqa: E402
from SPACEtomo.modules import utils_sem as usem                 # noqa: E402
from SPACEtomo.modules.gui import set as setgui                 # noqa: E402

LAUNCHER = Path(setgui.__file__).parent.parent.parent / "SerialEM_scripts" / "SPACEtomo_run_gui.py"

# Imaging state table as on a microscope: Low Dose states not last, two of them for MM maps
# (index, name, low_dose, camera, mag_index, pixel_size) like usem.getImagingStates
SCOPE_STATES = [(1, "MM Record", 3, 1, 20, 0.2), (2, "WG", -1, 1, 5, 500.0), (3, "IM", -1, 1, 15, 20.0), (4, "MM View", 0, 1, 12, 1.5)]


@pytest.fixture
def headless(monkeypatch, tmp_path):
    """Builds the settings GUI without a viewport; last used settings go to tmp_path."""

    for name in ("create_viewport", "setup_dearpygui", "show_viewport", "set_primary_window", "set_viewport_resize_callback"):
        monkeypatch.setattr(dpg, name, lambda *args, **kwargs: None)
    monkeypatch.setattr(dpg, "is_dearpygui_running", lambda: False)
    monkeypatch.setattr(dpg, "get_viewport_client_width", lambda: 1600)
    monkeypatch.setattr(dpg, "get_viewport_client_height", lambda: 1000)
    monkeypatch.setattr(setgui, "DEFAULT_SETTINGS_FILE", tmp_path / "pkg_config" / "default_settings.ini")

    contexts = []

    def build(session_dir, imaging_states=None, autoloader=None, run_mode=True):
        session_dir = Path(session_dir)
        session_dir.mkdir(parents=True, exist_ok=True)
        if imaging_states is not None:
            (session_dir / "imaging_states.json").write_text(json.dumps(imaging_states))
        if autoloader is not None:
            (session_dir / "autoloader.json").write_text(json.dumps(autoloader))
        if contexts:
            dpg.destroy_context()
        dpg.create_context()
        contexts.append(True)
        gui = setgui.SettingsGUI(str(session_dir), run_mode=run_mode)
        gui.show()
        return gui

    yield build
    if contexts:
        dpg.destroy_context()


def value(menu, tag):
    return dpg.get_value(menu.all_elements[tag])


def select(menu, tag, text):
    """Selects the combo item containing text like a user."""
    items = dpg.get_item_configuration(menu.all_elements[tag])["items"]
    dpg.set_value(menu.all_elements[tag], next(item for item in items if text in item))


def fill_required(gui):
    if dpg.is_item_enabled(gui.menu1.all_elements["set_grid_1"]):
        dpg.set_value(gui.menu1.all_elements["set_grid_1"], True)
    select(gui.menu2, "set_is_wg", "WG")
    select(gui.menu3, "set_is_im", "IM")
    select(gui.menu3, "set_is_mm0", "MM")


def test_fresh_gui_keeps_all_lamella_classes_but_gone(headless, tmp_path):
    """Checkboxes are labelled 'Keep lamellae of class': a fresh GUI must exclude only 'gone' lamellae, not all others."""

    gui = headless(tmp_path / "ses", SCOPE_STATES)
    fill_required(gui)
    assert gui.saveSettings()

    settings = utils.loadSettings(tmp_path / "ses" / "SPACEtomo_settings.ini")
    assert settings["exclude_lamella_classes"] == ["gone"]


def test_fresh_gui_preselects_no_imaging_states(headless, tmp_path):
    """Combo boxes default to their first item: WG and IM would both be the first non-Low Dose state (run.py aborts on duplicate mags)."""

    gui = headless(tmp_path / "ses", SCOPE_STATES)
    assert (value(gui.menu2, "set_is_wg"), value(gui.menu3, "set_is_im"), gui.getMMStates()) == ("", "", [])
    dpg.set_value(gui.menu1.all_elements["set_grid_1"], True)
    assert not gui.checkRunReady()


def test_lamella_classes_round_trip(headless, tmp_path):
    gui = headless(tmp_path / "ses", SCOPE_STATES)
    gui.updateSettings({"exclude_lamella_classes": ["broken", "gone"]})

    assert not value(gui.menu_lamella, "set_exclude_broken")
    assert value(gui.menu_lamella, "set_exclude_good")
    fill_required(gui)
    gui.saveSettings()
    assert utils.loadSettings(tmp_path / "ses" / "SPACEtomo_settings.ini")["exclude_lamella_classes"] == ["broken", "gone"]


def test_settings_with_states_from_scope_round_trip(headless, tmp_path):
    """Loading saved settings must not depend on the MM state being the last imaging state in SerialEM, and all MM states are kept."""

    gui = headless(tmp_path / "ses", SCOPE_STATES)
    fill_required(gui)
    gui.showMMCombo(None, None, None)
    select(gui.menu3, "set_is_mm1", "MM View")
    assert gui.saveSettings()

    saved = utils.loadSettings(tmp_path / "ses" / "SPACEtomo_settings.ini")
    assert (saved["WG_image_state"], saved["IM_image_state"], saved["MM_image_state"]) == (2, 3, [1, 4])

    # Next start: last used settings are loaded
    gui = headless(tmp_path / "ses2", SCOPE_STATES)
    gui.loadLastSettings()
    assert value(gui.menu2, "set_is_wg") == setgui.SettingsGUI.imagingStateLabel(SCOPE_STATES[1])
    assert value(gui.menu2, "set_is_wg") in dpg.get_item_configuration(gui.menu2.all_elements["set_is_wg"])["items"]
    assert value(gui.menu3, "set_is_mm0").startswith("1: MM Record")
    assert value(gui.menu3, "set_is_mm1").startswith("4: MM View")
    assert dpg.is_item_shown(gui.menu3.all_elements["set_is_mm1"])
    assert gui.getMMStates() == ["1", "4"]


def test_reset_to_defaults_and_missing_state(headless, tmp_path):
    """Menu 'Reset to Defaults' (empty states) and settings naming a state that no longer exists in SerialEM."""

    gui = headless(tmp_path / "ses", SCOPE_STATES)
    fill_required(gui)

    gui.updateSettings(setgui.DEFAULT_SETTINGS)
    assert value(gui.menu2, "set_is_wg") == ""
    assert gui.getMMStates() == []

    gui.updateSettings({"WG_image_state": "Old WG", "IM_image_state": 3, "MM_image_state": ["MM View", "gone"]})
    assert value(gui.menu2, "set_is_wg") == ""
    assert value(gui.menu3, "set_is_im").startswith("3: IM")
    assert gui.getMMStates() == ["4"]


def test_script_numbers_and_level_loaded(headless, tmp_path):
    gui = headless(tmp_path / "ses", SCOPE_STATES)
    gui.updateSettings({"automation_level": 5, "script_numbers": [12, 13, 14]})

    assert [value(gui.menu1, f"set_script_{i}") for i in range(1, 4)] == ["12", "13", "14"]
    assert "row_scripts" in gui.menu1.rows                    # unlocked for level 5 like moving the slider


def test_run_mode_saves_to_session_dir_from_serialem(headless, tmp_path, monkeypatch):
    """The GUI process inherits the working dir of SerialEM's Python, not the session dir; run.py reads the settings from the session dir."""

    other = tmp_path / "previous_session"
    other.mkdir()
    gui = headless(tmp_path / "previous_session_gui", SCOPE_STATES, run_mode=False)
    dpg.set_value(gui.menu1.all_elements["session_dir_path"], str(other))
    fill_required(gui)
    assert gui.saveSettings()                                  # last used settings now name the previous session

    monkeypatch.chdir(tmp_path)
    gui = headless(tmp_path / "ses", SCOPE_STATES, run_mode=True)
    gui.loadLastSettings()
    assert value(gui.menu1, "session_dir_path") == str(tmp_path / "ses")
    assert gui.saveSettings()
    assert (tmp_path / "ses" / "SPACEtomo_settings.ini").exists()
    assert not (tmp_path / "SPACEtomo_settings.ini").exists()


@pytest.mark.parametrize("level, missing", [(1, "set_is_wg"), (2, "set_is_im"), (2, "set_is_mm0")])
def test_run_needs_imaging_states_of_level(headless, tmp_path, level, missing):
    """run.py uses the WG state from level 1 and the IM and MM states from level 2."""

    gui = headless(tmp_path / "ses", SCOPE_STATES)
    fill_required(gui)
    dpg.set_value(gui.menu1.all_elements["set_level"], level)
    assert gui.checkRunReady()

    menu = gui.menu2 if missing == "set_is_wg" else gui.menu3
    dpg.set_value(menu.all_elements[missing], "")
    assert not gui.checkRunReady()


def test_grid_on_stage_without_autoloader(headless, tmp_path):
    """Without cassette, Microscope.checkAutoloader stores the grid on the stage under the key 'stage' (run.py: grid_list ["stage"])."""

    gui = headless(tmp_path / "ses", SCOPE_STATES, autoloader={"stage": "MyGrid"})
    assert not any(dpg.is_item_enabled(gui.menu1.all_elements[f"set_grid_{i + 1}"]) for i in range(12))
    assert gui.getGridList() == ["stage"]

    gui.updateSettings({"grid_list": [1, 3]})                   # last used settings from a microscope with cassette
    assert gui.getGridList() == []
    gui.updateSettings({"grid_list": ["stage"]})
    fill_required(gui)
    assert gui.checkRunReady()
    assert gui.saveSettings()
    assert utils.loadSettings(tmp_path / "ses" / "SPACEtomo_settings.ini")["grid_list"] == ["stage"]


def test_session_dir_changed_in_run_mode(headless, tmp_path):
    gui = headless(tmp_path / "ses", SCOPE_STATES, run_mode=True)
    new_dir = tmp_path / "new_session"
    new_dir.mkdir()
    dpg.set_value(gui.menu1.all_elements["session_dir_path"], str(new_dir))
    fill_required(gui)
    gui.startRun(None, None, None)

    assert (new_dir / "SPACEtomo_settings.ini").exists()
    assert (tmp_path / "ses" / setgui.START_RUN_FILE).read_text() == str(new_dir)


# Usability (T-53)

def test_missing_settings_are_listed(headless, tmp_path):
    gui = headless(tmp_path / "ses", SCOPE_STATES)
    gui.configureAvailableTabs()
    issues = value(gui.menu_run, "summary_issues")
    assert "No grid selected." in issues and "(WG)" in issues and "(IM)" in issues and "(MM)" in issues
    assert dpg.is_item_shown(gui.menu_run.all_elements["summary_issues"])

    fill_required(gui)
    gui.configureAvailableTabs()
    assert gui.getRunIssues() == []
    assert not dpg.is_item_shown(gui.menu_run.all_elements["summary_issues"])


def test_imaging_state_conflicts(headless, tmp_path):
    """run.py aborts on WG and IM states with the same magnification; duplicate MM states make no sense."""

    states = SCOPE_STATES + [(5, "WG copy", -1, 1, 5, 500.0)]
    gui = headless(tmp_path / "ses", states)
    fill_required(gui)
    select(gui.menu3, "set_is_im", "WG copy")
    assert any("same magnification" in issue for issue in gui.getRunIssues())

    select(gui.menu3, "set_is_im", "IM")
    gui.showMMCombo(None, None, None)
    select(gui.menu3, "set_is_mm1", "MM Record")
    assert any("more than once" in issue for issue in gui.getRunIssues())


def test_unknown_target_classes_and_script_numbers(headless, tmp_path):
    gui = headless(tmp_path / "ses", SCOPE_STATES)
    gui.model = SimpleNamespace(categories={"mitos": 1, "black": 2, "white": 3})
    fill_required(gui)
    dpg.set_value(gui.menu_target.all_elements["target_list"], "mitos, nucleus")
    dpg.set_value(gui.menu_target.all_elements["avoid_list"], "black, white")
    assert any("nucleus" in issue for issue in gui.getRunIssues())
    dpg.set_value(gui.menu_target.all_elements["target_list"], "lamella")
    assert gui.getRunIssues() == []
    dpg.set_value(gui.menu_target.all_elements["target_list"], "")
    assert any("No target classes" in issue for issue in gui.getRunIssues())   # TgtParams uses target_list[0]

    dpg.set_value(gui.menu_target.all_elements["target_list"], "mitos")
    dpg.set_value(gui.menu1.all_elements["set_level"], 5)
    dpg.set_value(gui.menu1.all_elements["set_script_2"], value(gui.menu1, "set_script_1"))
    assert any("Script numbers" in issue for issue in gui.getRunIssues())


def test_session_dir_checks(headless, tmp_path):
    gui = headless(tmp_path / "ses", SCOPE_STATES, run_mode=False)
    fill_required(gui)
    def status():
        issues = gui.getRunIssues()                              # checks the session dir
        return value(gui.menu1, "session_dir_status"), issues

    dpg.set_value(gui.menu1.all_elements["session_dir_path"], str(tmp_path / "missing" / "new"))
    text, issues = status()
    assert "cannot be created" in text and issues

    dpg.set_value(gui.menu1.all_elements["session_dir_path"], str(tmp_path / "new"))
    text, issues = status()
    assert "will be created" in text and issues == []
    assert gui.saveSettings()
    assert (tmp_path / "new" / "SPACEtomo_settings.ini").exists()

    grid_dir = tmp_path / "G01"
    grid_dir.mkdir()
    (grid_dir / "G01.nav").write_text("")
    dpg.set_value(gui.menu1.all_elements["session_dir_path"], str(grid_dir))
    text, issues = status()
    assert "grid folder" in text and issues == []


def test_settings_forced_without_lamellae(headless, tmp_path):
    """run.py forces WG inspection and manual target selection without lamellae."""

    gui = headless(tmp_path / "ses", SCOPE_STATES)
    for tag, menu in (("set_inspect_grid", gui.menu2), ("set_select_tgt", gui.menu3)):
        dpg.set_value(menu.all_elements[tag], False)
    dpg.set_value(gui.menu1.all_elements["set_lamella"], False)
    gui.isLamella(None, False, None)
    for tag, menu in (("set_inspect_grid", gui.menu2), ("set_select_tgt", gui.menu3), ("set_inspect_tgt", gui.menu3)):
        assert value(menu, tag) and not dpg.is_item_enabled(menu.all_elements[tag]), tag

    gui.changeLevel(None, 1, None)                              # level 1 unchecks grid inspection otherwise
    assert value(gui.menu2, "set_inspect_grid")
    assert value(gui.menu1, "set_level_desc") == setgui.LEVEL_DESCRIPTIONS[1]

    gui.updateSettings({"lamella": True})
    assert dpg.is_item_enabled(gui.menu2.all_elements["set_inspect_grid"])
    assert dpg.is_item_enabled(gui.menu3.all_elements["set_select_tgt"])


def test_labels_show_grid_names_and_low_dose_areas(headless, tmp_path):
    gui = headless(tmp_path / "ses", SCOPE_STATES + [(5, "No cam", -1, 0, 7, None)], autoloader={"1": "MyLongGridName123", "2": "G02"})
    labels = [dpg.get_item_label(gui.menu1.all_elements[f"set_grid_{i}"]) for i in (1, 2, 3)]
    assert labels[0].startswith("1 : MyLongGrid") and "G02" in labels[1] and labels[2].strip() == "3"

    label = setgui.SettingsGUI.imagingStateLabel
    assert label(SCOPE_STATES[0]) == "1: MM Record (Low Dose Record, 2 Å/px at bin 1)"
    assert label(SCOPE_STATES[1]) == "2: WG (5000 Å/px at bin 1)"
    assert label((5, "No cam", -1, 0, 7, None)) == "5: No cam (camera not available)"


# Launcher script run from SerialEM (against the mock)

@pytest.fixture
def launcher(monkeypatch, tmp_path, headless):
    """Runs SPACEtomo_run_gui.py with the mock SerialEM; gui(session_dir) is called instead of the GUI process."""

    ses_dir = tmp_path / "ses"
    ses_dir.mkdir()
    sem.SetPersistentVar("ses_dir", str(ses_dir))
    sem.SetDirectory(str(tmp_path))

    started = []
    fake_run = ModuleType("SPACEtomo.run")
    fake_run.main = lambda: started.append(True)
    monkeypatch.setitem(sys.modules, "SPACEtomo.run", fake_run)

    def run(gui):
        def guiProcess(gui_type, file_path="", auto_close=False, blocking=False, extra_args=None):
            assert (gui_type, blocking, extra_args) == ("settings", True, ["--run_mode"])
            return SimpleNamespace(returncode=gui(Path(file_path)))
        monkeypatch.setattr(utils, "guiProcess", guiProcess)
        runpy.run_path(str(LAUNCHER), run_name="__main__")
        return started

    yield run, ses_dir
    sem.ClearPersistentVars()


def settings_gui_process(headless, monkeypatch, action, returncode=0, new_session_dir=None):
    """Stand-in for the GUI process: builds the GUI from the session dir, then 'start' (Start Run), 'save' (menu Save as File) or nothing."""

    def gui(session_dir):
        monkeypatch.setattr(utils, "SERIALEM", False)           # GUI process cannot import serialem (or SerialEM is busy with the script)
        settings_gui = headless(session_dir)                    # uses the JSON files the launcher fetched from SerialEM
        assert settings_gui.imaging_states == [tuple(state) for state in usem.getImagingStates()]
        assert settings_gui.autoloader
        fill_required(settings_gui)
        if new_session_dir:
            dpg.set_value(settings_gui.menu1.all_elements["session_dir_path"], str(new_session_dir))
        if action == "start":
            settings_gui.startRun(None, None, None)
        elif action == "save":
            settings_gui.saveSettings()
        elif action == "cancel":
            settings_gui.cancelRun(None, None, None)
        return returncode
    return gui


@pytest.mark.parametrize("returncode", [0, -11])               # -11: GUI crashed while closing after Start Run
def test_launcher_runs_with_settings_from_gui(launcher, headless, monkeypatch, tmp_path, returncode):
    run, ses_dir = launcher
    monkeypatch.chdir(tmp_path)                                 # like SerialEM's Python process: not in the session dir

    assert run(settings_gui_process(headless, monkeypatch, "start", returncode)) == [True]
    assert utils.loadSettings(ses_dir / "SPACEtomo_settings.ini")["grid_list"] == [1]
    assert not (ses_dir / setgui.START_RUN_FILE).exists()
    assert sem.GetVariable("ses_dir") == str(ses_dir)


def test_launcher_switches_serialem_to_session_dir_from_gui(launcher, headless, monkeypatch, tmp_path):
    run, ses_dir = launcher
    new_dir = tmp_path / "new_session"
    new_dir.mkdir()
    sem.SetPersistentVar("grid_list", "3,4")                    # remaining grids of the previous session (level 5)

    assert run(settings_gui_process(headless, monkeypatch, "start", new_session_dir=new_dir)) == [True]
    assert sem.GetVariable("ses_dir") == str(new_dir)           # run.py: usem.getSessionDir()
    assert sem.IsVariableDefined("grid_list") == 0
    assert sem.ReportDirectory() == str(new_dir)
    assert (new_dir / "SPACEtomo_settings.ini").exists()
    assert not (ses_dir / setgui.START_RUN_FILE).exists()


@pytest.mark.parametrize("action, returncode", [(None, 0), (None, 1), ("save", 0), ("save", 1), ("cancel", 0)])
def test_launcher_aborts_without_start_run(launcher, headless, monkeypatch, action, returncode):
    """GUI crashed or closed without Start Run (also after saving, or with a marker left from before): the run must not start."""

    run, ses_dir = launcher
    utils.saveSettings(ses_dir / "SPACEtomo_settings.ini", {"automation_level": 4, "external_map_dir": ""})
    (ses_dir / setgui.START_RUN_FILE).write_text("left from an earlier start")

    with pytest.raises(sem.SEMexited):
        run(settings_gui_process(headless, monkeypatch, action, returncode))
