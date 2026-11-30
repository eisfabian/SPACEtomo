"""Texture handling of GUI plots (DearPyGui context without viewport)."""

import numpy as np
import pytest

dpg = pytest.importorskip("dearpygui.dearpygui")
from SPACEtomo.modules.gui import gui                        # noqa: E402
from SPACEtomo.modules.gui.plot import Plot                  # noqa: E402


@pytest.fixture
def context():
    dpg.create_context()
    gui._deferred_actions.clear()
    yield
    gui._deferred_actions.clear()
    dpg.destroy_context()


def _plot(images):
    plot = object.__new__(Plot)
    plot.img = images
    return plot


def test_texture_shared_by_two_plots_is_deleted_once(context):
    """The CLEM window shows a transformed LM map with one texture in its EM plot and in the main plot. Applying the
    transform again clears both: the second deferred delete must not fail on the render thread (GUI crash)."""

    with dpg.texture_registry():
        texture = dpg.add_static_texture(width=2, height=2, default_value=np.zeros(16))
    em_plot = _plot([{"label": "lm_map_0", "plot": None, "tex": texture}])
    main_plot = _plot([{"label": "lm_map_0", "plot": None, "tex": texture}])

    em_plot.clearImg(["lm_map_0"])
    main_plot.clearImg(["lm_map_0"])
    gui.flush_deferred()

    assert not dpg.does_item_exist(texture)
    assert em_plot.img == [] and main_plot.img == []
