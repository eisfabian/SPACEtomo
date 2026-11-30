"""Target GUI: marking maps as inspected (the pipeline sets up targets from the point files once a map is inspected)."""

from types import SimpleNamespace

import pytest

pytest.importorskip("dearpygui")
from SPACEtomo.modules.gui import tgt_sel                    # noqa: E402


@pytest.fixture
def target_gui(tmp_path, monkeypatch):
    shown = {"butsave"}             # unsaved changes on the current map
    monkeypatch.setattr(tgt_sel.dpg, "is_item_shown", lambda item: item in shown)
    monkeypatch.setattr(tgt_sel.dpg, "show_item", lambda item: shown.add(item))

    events = []
    gui = object.__new__(tgt_sel.TargetGUI)
    gui.__dict__.update(cur_dir=tmp_path, map_list=["G01_L01", "G01_L02"], map_list_tgtnum=[1, 0], map_name="G01_L01", inspected=False, auto_close=False,
                        menu_right=SimpleNamespace(all_elements={"butsave": "butsave"}, hide=lambda: events.append("locked")),
                        map_window=SimpleNamespace(update=lambda *args: None),
                        saveTargets=lambda: events.append("saved" if not list(tmp_path.glob("*_inspected.txt")) else "saved after inspected"))
    return gui, events, tmp_path


def test_confirm_all_saves_current_map_first(target_gui):
    """'Confirm all maps' with unsaved targets: they have to be saved before the maps count as inspected, like 'Confirm inspection'."""

    gui, events, cur_dir = target_gui

    gui.markAllInspected(None, None, None)

    assert events[0] == "saved"
    assert "locked" in events                                         # current map can no longer be edited after inspection
    assert all((cur_dir / f"{name}_inspected.txt").exists() for name in gui.map_list)
