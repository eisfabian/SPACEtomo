"""Lamella GUI plot coordinates: plot x is the map width (img.shape[1]), plot y the map height (img.shape[0])."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("dearpygui")
from SPACEtomo.modules.gui import lam_sel                    # noqa: E402

# Map twice as wide as tall: 100 rows x 200 columns at 1 µm/px -> plot 200 µm wide, 100 µm high
MAP = SimpleNamespace(img=np.zeros((100, 200)), pix_size=1000)


class FakeBox:
    def __init__(self, p1, parent=None, color=None):
        self.p1, self.p2 = np.array(p1), None
        self.id, self.label = 1, "L01"
    def updateP2(self, p2): self.p2 = np.array(p2)
    def addInfo(self, info): pass
    def updateColor(self, color): pass
    def drawLabel(self, label): pass


@pytest.fixture
def gui(monkeypatch):
    mouse = {"pos": (0, 0)}
    monkeypatch.setattr(lam_sel.dpg, "get_plot_mouse_pos", lambda: mouse["pos"])
    monkeypatch.setattr(lam_sel.dpg, "is_item_hovered", lambda item: True)
    monkeypatch.setattr(lam_sel.dpg, "is_mouse_button_down", lambda button: button == lam_sel.dpg.mvMouseButton_Left)
    monkeypatch.setattr(lam_sel.dpg, "is_key_down", lambda key: key == lam_sel.dpg.mvKey_LShift)
    monkeypatch.setattr(lam_sel.dpg, "show_item", lambda item: None)
    monkeypatch.setattr(lam_sel, "RegionBox", FakeBox)

    plot = SimpleNamespace(plot="plot", img=["map"], boxes=[], withinBounds=lambda coords: True, sortList=lambda *args: None)
    gui = _gridGUI(loaded_map=MAP, plot=plot, inspected=False, mouse_box=None, drag_start=None, menu=SimpleNamespace(all_elements={"btn_save": "btn"}),
                   scaleOutlines=lambda: None, plotGrid=lambda: None, makeROITable=lambda: None)
    return gui, mouse


def _gridGUI(**attributes):
    """GridGUI without DearPyGui window (attributes override methods that draw)."""

    gui = object.__new__(lam_sel.GridGUI)
    gui.__dict__.update(attributes)
    return gui


def test_new_box_can_start_in_right_part_of_wide_map(gui):
    """Shift-click at x = 150 µm on a 200 µm wide map must not be moved to x = 100 µm (the map height)."""

    gui, mouse = gui
    mouse["pos"] = (150.0, 50.0)
    gui.mouseClick(None, None)

    assert gui.mouse_box.p1 == pytest.approx([150.0, 50.0])


def test_new_box_is_clipped_to_map_top(gui):
    """Releasing above the map (y = 150 µm on a 100 µm high map) clips the box to the map top."""

    gui, mouse = gui
    gui.mouse_box = FakeBox((50.0, 50.0))
    mouse["pos"] = (250.0, 150.0)
    gui.mouseRelease(None, None)

    assert gui.plot.boxes[-1].p2 == pytest.approx([200.0, 100.0])


def test_yolo_label_uses_width_for_x(tmp_path):
    """YOLO labels are relative to (width, height), as loadBboxes_yolo reads them back."""

    box = SimpleNamespace(cat=0, coords=np.array([150.0, 25.0]), center=np.array([150.0, 25.0]), p1=np.array([140.0, 20.0]), p2=np.array([160.0, 30.0]))
    gui = _gridGUI(loaded_map=SimpleNamespace(img=MAP.img, pix_size=MAP.pix_size, file=tmp_path / "G01_wg.png"), plot=SimpleNamespace(boxes=[box]))

    gui.saveLabel()

    c, x, y, w, h = (float(v) for v in (tmp_path / "G01_wg.txt").read_text().split())
    assert (x, y, w, h) == pytest.approx((0.75, 0.75, 0.1, 0.1))


def test_yolo_label_of_moved_box(tmp_path):
    """A box dragged after it was drawn keeps its original coords attribute; the label must use its current position."""

    box = SimpleNamespace(cat=0, coords=np.array([50.0, 25.0]), p1=np.array([140.0, 20.0]), p2=np.array([160.0, 30.0]))
    box.center = (box.p1 + box.p2) / 2      # PlotBox.center
    gui = _gridGUI(loaded_map=SimpleNamespace(img=MAP.img, pix_size=MAP.pix_size, file=tmp_path / "G01_wg.png"), plot=SimpleNamespace(boxes=[box]))

    gui.saveLabel()

    c, x, y, w, h = (float(v) for v in (tmp_path / "G01_wg.txt").read_text().split())
    assert (x, y) == pytest.approx((0.75, 0.75))
