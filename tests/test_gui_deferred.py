"""Texture deletion on the render thread (deferred) and robustness of the deferred action queue."""

import numpy as np
import pytest

dpg = pytest.importorskip("dearpygui.dearpygui")
from SPACEtomo.modules.gui import gui                        # noqa: E402
from SPACEtomo.modules.gui.plot import Plot                  # noqa: E402


@pytest.fixture
def context(monkeypatch):
    dpg.create_context()
    gui._deferred_actions.clear()
    monkeypatch.setattr(dpg, "split_frame", lambda *args, **kwargs: None)     # no render loop in tests
    yield
    gui._deferred_actions.clear()
    dpg.destroy_context()


def _texture():
    with dpg.texture_registry():
        return dpg.add_static_texture(width=2, height=2, default_value=np.zeros(16))


def _plot():
    """Plot with one image and one overlay series, each with its own texture."""

    plot = object.__new__(Plot)
    with dpg.window():
        with dpg.plot():
            x_axis = dpg.add_plot_axis(dpg.mvXAxis)
            dpg.add_plot_axis(dpg.mvYAxis)
            img_tex, overlay_tex = _texture(), _texture()
            plot.img = [{"label": "map", "tex": img_tex, "plot": dpg.add_image_series(img_tex, (0, 0), (1, 1), parent=x_axis)}]
            plot.overlays = [{"label": "background", "tex": overlay_tex, "plot": dpg.add_image_series(overlay_tex, (0, 0), (1, 1), parent=x_axis)}]
    return plot


@pytest.mark.parametrize("change", ["updateImg", "updateOverlay", "clearOverlays"])
def test_old_texture_is_deleted_on_render_thread(context, change):
    """Textures freed on a callback thread while the main thread renders crash the GUI (segfault on map switch):
    the old texture must stay until the render loop flushes the deferred actions."""

    plot = _plot()
    old_tex = plot.img[0]["tex"] if change == "updateImg" else plot.overlays[0]["tex"]

    if change == "clearOverlays":
        plot.clearOverlays()
    else:
        getattr(plot, change)(0, texture=_texture())

    assert dpg.does_item_exist(old_tex)
    gui.flush_deferred()
    assert not dpg.does_item_exist(old_tex)


def test_failing_deferred_action_does_not_stop_render_loop(context, capsys):
    """flush_deferred runs inside the GUI render loop: an exception there would close the GUI."""

    done = []
    def fail():
        raise RuntimeError("broken action")
    gui.defer_to_main(fail)
    gui.defer_to_main(done.append, 1)

    gui.flush_deferred()

    assert done == [1]
    assert "ERROR" in capsys.readouterr().out


def test_queue_cleared_when_gui_closes(context):
    """Item IDs restart in a new DearPyGui context: deletes left from a closed GUI must not run in the next one."""

    gui.defer_to_main(lambda: pytest.fail("leftover action ran"))

    gui.clear_deferred()
    gui.flush_deferred()
