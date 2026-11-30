"""Tests for SPACEtomo.modules.mod_wg bounding boxes."""

import numpy as np
import pytest

from SPACEtomo.modules.mod_wg import BBox


@pytest.mark.parametrize("factor", [1.5, 0.5, 2.0])
def test_bbox_scale_keeps_center(factor):
    """Padding a lamella box must keep its center and scale its size by the factor."""

    box = BBox([100.0, 200.0, 150.0, 290.0], cat=2, prob=0.9)
    center, size = box.center.copy(), box.size.copy()

    box.scale(factor)

    assert np.allclose(box.center, center)
    assert np.allclose(box.size, size * factor)


def test_sort_by_center_dist_on_non_square_image():
    """IM alignment keeps the lamella closest to the image centre (ima.findLamella). Box centres are (x, y) = (column, row),
    img_size is image.shape = (rows, cols): on a wide image the centre lamella must come first."""

    from SPACEtomo.modules.mod_wg import Boxes

    # 100 rows x 300 columns, image centre at (x, y) = (150, 50)
    centre = [140.0, 40.0, 160.0, 60.0, 2, 0.9]      # at the image centre
    corner = [50.0, 30.0, 70.0, 50.0, 2, 0.9]        # left part of the image
    boxes = Boxes(np.array([corner, centre]), pix_size=10, img_size=(100, 300))

    boxes.sortBy("center_dist")

    assert boxes.boxes[0].center == pytest.approx([150.0, 50.0])
