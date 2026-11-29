import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QApplication

from cueforge.gui.wavegl import COLOR_MODES, band_colors, render_cpu


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def test_cpu_render_layout(qapp):
    h = np.zeros((10, 3), np.float32)
    h[5] = [1.0, 0, 0]
    img = render_cpu(h, 10, 100, "3band")
    assert img.width() == 10 and img.height() == 100
    assert QColor(img.pixel(5, 50)) != QColor(img.pixel(0, 50))      # column 5 has a bar at the centre
    assert QColor(img.pixel(5, 2)) == QColor(img.pixel(0, 2))        # full-scale low still leaves an edge margin


def test_cpu_render_layers_high_on_top(qapp):
    h = np.ones((4, 3), np.float32)
    img = render_cpu(h, 4, 100, "3band")
    lo, mid, hi = band_colors("3band")
    c = QColor(img.pixel(1, 50))
    assert (c.redF(), c.greenF(), c.blueF()) == pytest.approx(hi, abs=0.01)   # centre: high band drawn last
    c = QColor(img.pixel(1, 6))
    assert (c.redF(), c.greenF(), c.blueF()) == pytest.approx(lo, abs=0.01)   # outer edge: only low reaches


def test_band_colors_modes():
    assert COLOR_MODES == ("3band", "blue", "rgb")
    assert len(band_colors("3band")) == 3 and band_colors("blue") != band_colors("rgb")
    assert band_colors("nonsense") == band_colors("3band")
