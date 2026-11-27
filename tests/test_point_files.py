"""Point files (<map>_points*.json) are written by the target GUI and automatic target selection while the pipeline
(run.py, run_manual.py, post action) and the GUI read them: readers must never see a missing, partial or stale set."""

import json

import numpy as np
import pytest

from SPACEtomo.modules import ext, utils
from SPACEtomo.modules.tgt import TargetArea, Targets


def _area(n):
    area = TargetArea()
    area.points = np.array([[10.0 * i, 20.0] for i in range(1, n + 1)])
    area.scores = np.ones(n)
    area.ld_areas = np.array(["R"] * n)
    area.geo_points = np.empty([0, 2])
    return area


def _targets(tmp_path, areas):
    targets = Targets.__new__(Targets)
    targets.map_dir, targets.map_name = tmp_path, "G01_FP01"
    targets.map_dims, targets.map_pix_size = (1000, 1000), 2.0
    targets.areas, targets.settings = areas, None
    return targets


def _read(file):
    return json.loads(file.read_text(), object_hook=utils.revertTaggedString)


def _points(tmp_path, a, n):
    (tmp_path / f"G01_FP01_points{a}.json").write_text(json.dumps({"points": [[1.0, 1.0]] * n, "scores": [1.0] * n, "geo_points": []}))


def test_failed_save_keeps_previous_targets(tmp_path, monkeypatch):
    """Saving fails while writing (disk full, network share gone): the previous targets must still be there."""

    _points(tmp_path, 0, 3)
    _points(tmp_path, 1, 2)
    before = {f.name: f.read_text() for f in tmp_path.glob("*_points*.json")}

    def fail(*args, **kwargs):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(json, "dump", fail)

    with pytest.raises(OSError):
        _targets(tmp_path, [_area(4)]).exportTargets()

    assert {f.name: f.read_text() for f in tmp_path.glob("*_points*.json")} == before


def test_save_replaces_areas(tmp_path):
    _points(tmp_path, 0, 3)
    _points(tmp_path, 1, 2)
    _points(tmp_path, 2, 2)

    _targets(tmp_path, [_area(4), _area(1)]).exportTargets()

    assert sorted(f.name for f in tmp_path.glob("*_points*.json")) == ["G01_FP01_points0.json", "G01_FP01_points1.json"]
    assert len(_read(tmp_path / "G01_FP01_points0.json")["points"]) == 4
    assert not list(tmp_path.glob("*.tmp"))


def test_automatic_selection_removes_stale_areas(tmp_path):
    """Target selection run again on a map (e.g. by SPACEmonitor): areas of the previous run must not survive."""

    _points(tmp_path, 0, 3)
    _points(tmp_path, 1, 2)
    _points(tmp_path, 2, 2)

    lamella = ext.Lamella.__new__(ext.Lamella)
    lamella.map_dir, lamella.map_name = str(tmp_path), "G01_FP01"
    lamella.targets = [{"points": np.array([[5.0, 5.0]]), "scores": np.ones(1), "geo_points": np.empty([0, 2])}]
    lamella.exportPoints()

    assert sorted(f.name for f in tmp_path.glob("*_points*.json")) == ["G01_FP01_points0.json"]


def test_file_in_use_on_windows_is_retried(tmp_path, monkeypatch):
    """On Windows, replacing a file fails while another process (GUI, pipeline) has it open."""

    _points(tmp_path, 0, 3)
    real_replace = utils.os.replace
    calls = []

    def replace(src, dst):
        calls.append(dst)
        if len(calls) == 1:
            raise PermissionError(13, "The process cannot access the file because it is being used by another process")
        real_replace(src, dst)
    monkeypatch.setattr(utils.os, "replace", replace)
    monkeypatch.setattr(utils.time, "sleep", lambda s: None)

    _targets(tmp_path, [_area(4)]).exportTargets()

    assert len(_read(tmp_path / "G01_FP01_points0.json")["points"]) == 4


def test_unreadable_point_file_counted_as_empty(tmp_path):
    """The target GUI counts targets of all maps; a file being written by another process must not crash it."""

    _points(tmp_path, 0, 3)
    (tmp_path / "G01_FP01_points1.json").write_text('{"points": [[1.0, ')
    assert utils.countPoints(sorted(tmp_path.glob("*_points*.json"))) == 3


def test_loading_areas_skips_unreadable_file(tmp_path, monkeypatch):
    _points(tmp_path, 0, 3)
    (tmp_path / "G01_FP01_points1.json").write_text('{"points": [[1.0, ')
    targets = _targets(tmp_path, [])
    targets.loadAreas()
    assert len(targets.areas) == 1 and len(targets.areas[0]) == 3


def test_removing_old_area_retried_while_file_in_use(tmp_path, monkeypatch):
    """Windows: deleting a file another process has open fails; the old area must not survive next to the new ones."""

    _points(tmp_path, 0, 3)
    _points(tmp_path, 1, 2)
    real_unlink = utils.Path.unlink
    calls = []

    def unlink(self, missing_ok=False):
        calls.append(self.name)
        if len(calls) == 1:
            raise PermissionError(13, "The process cannot access the file because it is being used by another process")
        real_unlink(self, missing_ok=missing_ok)
    monkeypatch.setattr(utils.Path, "unlink", unlink)
    monkeypatch.setattr(utils.time, "sleep", lambda s: None)

    _targets(tmp_path, [_area(4)]).exportTargets()

    assert sorted(f.name for f in tmp_path.glob("*_points*.json")) == ["G01_FP01_points0.json"]


def test_skipped_file_not_removed_on_save(tmp_path, monkeypatch):
    """A point file the GUI could not read is not deleted when the user saves the remaining areas."""

    from SPACEtomo.modules import tgt
    monkeypatch.setattr(tgt.time, "sleep", lambda s: None)
    _points(tmp_path, 0, 3)
    (tmp_path / "G01_FP01_points1.json").write_text('{"points": [[1.0, ')
    targets = _targets(tmp_path, [])
    targets.loadAreas()

    targets.exportTargets()

    assert (tmp_path / "G01_FP01_points1.json").exists()
