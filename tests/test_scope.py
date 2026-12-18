"""Tests for SPACEtomo.modules.scope against the mock SerialEM module."""

import pytest
import serialem as sem

from SPACEtomo.modules import utils_sem as usem
from SPACEtomo.modules.scope import Microscope


@pytest.mark.parametrize("state, low_dose, area", [("MM1", True, "V"), ("WG", False, None)])
def test_changeImagingState_keeps_low_dose_area_as_letter(state, low_dose, area):
    """ReportLowDose reports the area as a number (0-4 for V F T R S, -1 if undefined), never as a letter."""

    microscope = Microscope()
    microscope.changeImagingState(state)

    assert microscope.low_dose is low_dose
    assert microscope.low_dose_area == area


def test_getLowDoseParams_parses_serialem_text(sem_version):
    """GetLowDoseAreaParams stores the parameters as one text line (SerialEM 4.3+)."""

    params = usem.getLowDoseParams("V")

    if sem_version == "4.2":
        assert params is None
        return
    assert params["low_dose_area"] == 0
    assert params["mag_index"] == sem._sim_module.LD_AREAS["V"][0]
    assert params["spot_size"] == sem._state.spot_size


# --- Imaging states and autoloader (values from SerialEM are floats) ---

def test_getImagingStates_with_serialem_floats():
    """ImagingStateProperties reports camera and mag index as floats; CameraProperties only accepts ints."""

    states = usem.getImagingStates()

    assert [state[1] for state in states] == ["WG", "IM", "MM1"]
    assert all(state[5] > 0 for state in states)


def test_getImagingStates_skips_pixel_size_of_unavailable_camera(monkeypatch):
    """Camera 0 means the state's camera is not available; SerialEM cannot report its pixel size."""

    real = sem.ImagingStateProperties
    monkeypatch.setattr(sem, "ImagingStateProperties", lambda name: (0.0, 1.0, -1.0, 0.0, 15.0, "Other") if name == "1" else real(name))

    states = usem.getImagingStates()

    assert states[0][1] == "Other" and states[0][5] is None


def test_checkAutoloader_jeol_cartridge_without_name(monkeypatch):
    """JEOL inventory reports cartridge ID, location, slot, type, angle, name (numbers as floats)."""

    inventory = {1: (101.0, 3.0, 1.0, 0.0, 0.0, "!NONAME!"), 2: (102.0, 1.0, 2.0, 0.0, 0.0, "MyGrid")}
    monkeypatch.setattr(sem, "ReportSlotStatus", lambda index: inventory.get(index, -1.0))

    microscope = Microscope()
    microscope.checkAutoloader()

    assert microscope.autoloader == {1: "Grid101", 2: "MyGrid"}
    assert microscope.loaded_grid == 1


# --- Grid on the stage (ReportLoadedSlot: SerialEM 4.3, Thermo/FEI with UTAPI loader service) ---

def _no_question(text):
    raise AssertionError(f"Unexpected YesNoBox: {text}")


def test_checkAutoloader_thermo_grid_on_stage(monkeypatch, sem_version):
    """The slot of the grid on the stage reports empty; SerialEM 4.3 reports the slot instead of asking the user."""

    sem._sim.loaded_slot = 3
    questions = []
    monkeypatch.setattr(sem, "YesNoBox", lambda text: questions.append(text) or 1)

    microscope = Microscope()
    microscope.checkAutoloader()

    assert microscope.loaded_grid == 3
    assert microscope.autoloader[3] == "G03" and len(microscope.autoloader) == 12
    assert len(questions) == (1 if sem_version == "4.2" else 0)


def test_checkAutoloader_thermo_without_utapi_asks(monkeypatch, sem_version):
    """Without the UTAPI loader service ReportLoadedSlot fails and the user is asked as before."""

    sem._sim.loaded_slot = 3
    sem._state.utapi_loader = False
    questions = []
    monkeypatch.setattr(sem, "YesNoBox", lambda text: questions.append(text) or 1)

    microscope = Microscope()
    microscope.checkAutoloader()

    assert microscope.loaded_grid == 3
    assert len(questions) == 1


def test_checkAutoloader_thermo_named_empty_slot_not_on_stage(monkeypatch, sem_version):
    """A named empty slot whose grid is not on the stage is not offered for loading when SerialEM reports the loaded slot."""

    if sem_version == "4.2":
        pytest.skip("ReportLoadedSlot needs SerialEM 4.3")
    real = sem.ReportSlotStatus
    monkeypatch.setattr(sem, "ReportSlotStatus", lambda slot: (0.0, "Gone") if slot == 5 else real(slot))
    monkeypatch.setattr(sem, "YesNoBox", _no_question)

    microscope = Microscope()
    microscope.checkAutoloader()

    assert microscope.loaded_grid is None
    assert 5 not in microscope.autoloader and len(microscope.autoloader) == 11


def test_checkAutoloader_thermo_unnamed_grid_on_stage(monkeypatch, sem_version):
    """The grid on the stage gets a default name if its slot has no name."""

    if sem_version == "4.2":
        pytest.skip("ReportLoadedSlot needs SerialEM 4.3")
    sem._sim.loaded_slot = 2
    real = sem.ReportSlotStatus
    monkeypatch.setattr(sem, "ReportSlotStatus", lambda slot: (0.0, "!NONAME!") if slot == 2 else real(slot))
    monkeypatch.setattr(sem, "YesNoBox", _no_question)

    microscope = Microscope()
    microscope.checkAutoloader()

    assert microscope.loaded_grid == 2 and microscope.autoloader[2] == "G02"


def test_loadGrid_checks_loaded_slot(monkeypatch, sem_version):
    """loadGrid fails if SerialEM reports another slot on the stage after loading (only detectable with ReportLoadedSlot)."""

    microscope = Microscope()
    microscope.checkAutoloader()
    assert microscope.loadGrid(4) is True
    assert microscope.loaded_grid == 4

    monkeypatch.setattr(sem, "LoadCartridge", lambda slot: None)   # Load did not happen
    loaded = microscope.loadGrid(6)

    if sem_version == "4.2":
        assert loaded is True and microscope.loaded_grid == 6
    else:
        assert loaded is False and microscope.loaded_grid == 4


def test_reportLoadedSlot_not_used_for_jeol(monkeypatch):
    """JEOL reports a 0-based inventory index; the inventory already lists the cartridge on the stage."""

    monkeypatch.setattr(sem, "ReportLoadedSlot", lambda: _no_question("ReportLoadedSlot"), raising=False)
    microscope = Microscope()
    microscope.autoloader_type = "jeol"

    assert microscope.reportLoadedSlot() is None


def test_checkAutoloader_thermo_reported_slot_with_unknown_status(monkeypatch, sem_version):
    """The slot SerialEM reports on the stage counts as loaded even if its status is unknown (-1)."""

    if sem_version == "4.2":
        pytest.skip("ReportLoadedSlot needs SerialEM 4.3")
    sem._sim.loaded_slot = 7
    real = sem.ReportSlotStatus
    monkeypatch.setattr(sem, "ReportSlotStatus", lambda slot: -1.0 if slot == 7 else real(slot))
    monkeypatch.setattr(sem, "YesNoBox", _no_question)

    microscope = Microscope()
    microscope.checkAutoloader()

    assert microscope.loaded_grid == 7 and microscope.autoloader[7] == "G07"
