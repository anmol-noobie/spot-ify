import numpy as np
import pytest

from preprocessing.perspective import warp_perspective


def test_perspective_warp_returns_valid_output():
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    source = [(10, 10), (90, 20), (80, 90), (20, 80)]
    warped, matrix = warp_perspective(image, source, (64, 64))
    assert warped.shape == (64, 64, 3)
    assert matrix.shape == (3, 3)


def test_perspective_requires_four_points():
    image = np.zeros((50, 50, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        warp_perspective(image, [(0, 0)], (50, 50))
