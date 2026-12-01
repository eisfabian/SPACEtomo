"""Keyboard shortcuts must not fire while the user types into an input field (e.g. N loaded the next map)."""

import re
from pathlib import Path

import pytest

dpg = pytest.importorskip("dearpygui.dearpygui")
from SPACEtomo.modules.gui import gui                        # noqa: E402


@pytest.fixture
def focus(monkeypatch):
    """Focused item as DearPyGui reports it: (item type, being edited)."""

    state = {"type": "mvAppItemType::mvInputText", "active": False}
    monkeypatch.setattr(gui.dpg, "get_focused_item", lambda: 7)
    monkeypatch.setattr(gui.dpg, "does_item_exist", lambda item: True)
    monkeypatch.setattr(gui.dpg, "get_item_type", lambda item: state["type"])
    monkeypatch.setattr(gui.dpg, "is_item_active", lambda item: state["active"])
    return state


@pytest.mark.parametrize("item_type", ["mvAppItemType::mvInputText", "mvAppItemType::mvInputFloat", "mvAppItemType::mvInputInt"])
def test_shortcut_skipped_while_editing_input(focus, item_type):
    calls = []
    focus.update(type=item_type, active=True)

    gui.shortcutGuard(lambda: calls.append(1))("key", 78, None)

    assert calls == []


def test_shortcut_runs_when_not_editing(focus):
    """A focused but inactive input (DearPyGui reports the first input as focused before any click) or an active button."""

    calls = []
    gui.shortcutGuard(lambda: calls.append(1))("key", 78, None)
    focus.update(type="mvAppItemType::mvButton", active=True)
    gui.shortcutGuard(lambda: calls.append(2))("key", 78, None)

    assert calls == [1, 2]


def test_shortcut_receives_arguments_like_dearpygui(focus):
    """DearPyGui passes (sender, app_data, user_data) cut to the callback's positional parameters (at most 3)."""

    received = []
    class Target:
        def none(self): received.append(())
        def two(self, sender, app_data): received.append((sender, app_data))
        def many(self, sender, app_data, user_data, extra=None, other=None): received.append((sender, app_data, user_data, extra, other))

    target = Target()
    for callback in (target.none, target.two, target.many):
        gui.shortcutGuard(callback)("key", 78, "data")

    assert received == [(), ("key", 78), ("key", 78, "data", None, None)]


@pytest.mark.parametrize("module", ["lam_sel.py", "tgt_sel.py"])
def test_all_shortcuts_are_guarded(module):
    source = (Path(gui.__file__).parent / module).read_text()

    assert not re.search(r"dpg\.add_key_press_handler\(", source)
    assert "gui.addShortcut(" in source


def test_shortcuts_skipped_while_file_dialog_is_open():
    """The file name box of a file dialog is not a separate DearPyGui item: typing a file name (e.g. 'lamella_s2.mrc') must not
    load the next map (N), save (S) or start detection (D)."""

    dpg.create_context()
    try:
        gui.fileNav("test_file", lambda *args: None)
        assert not gui.isTyping()
        dpg.show_item("test_file")
        assert gui.isTyping()
        dpg.hide_item("test_file")
        assert not gui.isTyping()
    finally:
        dpg.destroy_context()
