"""manMap without imaging states (#11, T-56): an empty MM_image_state uses the current Low Dose presets, and a
SerialEM dummy instance (no microscope) uses the mic_params.json saved by a run on the microscope."""

import numpy as np
import pytest
import serialem as sem

from SPACEtomo.modules import utils_sem as usem
from SPACEtomo.modules.scope import ImagingParams, Microscope


def _forbid(monkeypatch, *commands):
    """Makes the given SerialEM commands fail the test when called."""

    def fail(name):
        def call(*args):
            pytest.fail(f"sem.{name} must not be called")
        return call

    for name in commands:
        monkeypatch.setattr(sem, name, fail(name))


def _params(params):
    """Imaging parameters that are compared between runs (pixel sizes, matrices, beam diameters per area)."""

    return {key: np.asarray(value).tolist() for key, value in vars(params).items()
            if key.split("_")[0] in ("view", "search", "rec", "focus") and value is not None}


# --- Empty MM_image_state: current Low Dose presets ---

def test_changeImagingState_without_state_turns_on_low_dose():
    """Without an imaging state, Low Dose is turned on with its current presets instead of loading a state."""

    sem.SetLowDoseMode(0)
    microscope = Microscope()

    assert microscope.changeImagingState([], low_dose_expected=True)
    assert microscope.low_dose


def test_changeImagingState_without_state_keeps_low_dose_on(monkeypatch):
    """Low Dose must not be switched off (as before loading a state) when no state will be loaded."""

    sem.GoToImagingState("MM1")
    microscope = Microscope()
    _forbid(monkeypatch, "GoToImagingState", "SetLowDoseMode")

    assert microscope.changeImagingState([], low_dose_expected=True)
    assert microscope.low_dose


def test_getMMParams_without_state_matches_imaging_state(monkeypatch):
    """The current Low Dose presets give the same parameters as the imaging state, without loading a state or
    changing the C2 aperture (the operator set up the conditions)."""

    reference = ImagingParams(None, None, ["MM1"])
    reference.getMMParams(Microscope())

    sem.SetLowDoseMode(0)
    params = ImagingParams(None, None, [])
    _forbid(monkeypatch, "GoToImagingState", "SetApertureSize")
    params.getMMParams(Microscope())

    assert params.rec_pix_size is not None and params.search_pix_size is not None
    assert _params(params) == _params(reference)


def test_param_fallback_without_state_keeps_low_dose(monkeypatch):
    """The get*Params fallback (wrong Low Dose area) returns to the current presets instead of loading a state."""

    sem.GoToImagingState("MM1")
    microscope = Microscope()
    microscope.changeImagingState([], low_dose_expected=True)
    microscope.changeLowDoseArea("R")
    params = ImagingParams(None, None, [])
    _forbid(monkeypatch, "GoToImagingState", "SetApertureSize")

    params.getViewParams(microscope)

    assert microscope.low_dose_area == "V"
    assert params.view_pix_size is not None


# --- SerialEM dummy instance ---

def test_isDummyInstance():
    assert not usem.isDummyInstance()
    sem._state.properties["DummyInstance"] = 1.0
    assert usem.isDummyInstance()


def test_isDummyInstance_unknown_property(monkeypatch):
    """Older SerialEM versions may not report the property: treat as a normal instance."""

    def report(name):
        raise sem.SEMerror("unknown property")
    monkeypatch.setattr(sem, "ReportProperty", report)

    assert not usem.isDummyInstance()


@pytest.mark.parametrize("states", [["MM1"], []])
def test_dummy_instance_uses_saved_params(monkeypatch, tmp_path, states):
    """On the microscope, manMap saves mic_params.json; a dummy instance reads it and never touches imaging states."""

    from SPACEtomo import run_manual

    scope_params = run_manual.getImagingParams(Microscope(), states, tmp_path)
    scope_params.export(tmp_path)

    sem._state.properties["DummyInstance"] = 1.0
    _forbid(monkeypatch, "GoToImagingState", "ImagingStateProperties", "SetLowDoseMode", "GoToLowDoseArea", "SetApertureSize")
    params = run_manual.getImagingParams(Microscope(), states, tmp_path)

    assert params is not None
    assert _params(params) == _params(scope_params)
    assert params.IS_limit == scope_params.IS_limit


@pytest.mark.parametrize("saved_states, states", [(None, ["MM1"]), (None, []), (["MM1"], ["other"]), (["MM1"], []), ([], ["MM1"])])
def test_dummy_instance_without_matching_params(tmp_path, saved_states, states):
    """Missing mic_params.json or one saved for another imaging state (or the Low Dose presets): manMap stops with an error."""

    from SPACEtomo import run_manual

    if saved_states is not None:
        run_manual.getImagingParams(Microscope(), saved_states, tmp_path).export(tmp_path)

    sem._state.properties["DummyInstance"] = 1.0
    assert run_manual.getImagingParams(Microscope(), states, tmp_path) is None


def test_scope_run_without_state_ignores_saved_state(monkeypatch, tmp_path):
    """MM_image_state = [] on the microscope must not load the state of an older mic_params.json."""

    from SPACEtomo import run_manual

    run_manual.getImagingParams(Microscope(), ["MM1"], tmp_path).export(tmp_path)
    sem.SetLowDoseMode(0)
    _forbid(monkeypatch, "GoToImagingState")

    params = run_manual.getImagingParams(Microscope(), [], tmp_path)

    assert params.MM_image_state == []
