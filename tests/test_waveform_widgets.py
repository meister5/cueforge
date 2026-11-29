import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QMouseEvent
from PySide6.QtWidgets import QApplication

from cueforge.features import WAVE_FPS
from cueforge.grid import Grid
from cueforge.gui import wavegl
from cueforge.gui.waveform import DetailWaveformCPU, OverviewWaveformCPU, make_detail, make_overview
from cueforge.library import Track
from cueforge.structure import Cue


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def analyzed_track(tmp_path):
    p = tmp_path / "a.mp3"
    p.write_bytes(b"0" * 1000)
    t = Track(path=p, size=1000, mtime=p.stat().st_mtime)
    t.duration, t.analyzed, t.grid = 120.0, True, Grid(bpm=120.0, anchor=0.0)
    n = int(120 * WAVE_FPS)
    rng = np.random.default_rng(0)
    t._wave = (rng.random((n, 3)) * 200 + 40).astype(np.uint8)
    t._struct = np.ones((n, 4), np.float32)
    t.cues = [Cue(30.0, "Mix In -8", "#28E214", "mixin", 0), Cue(46.0, "Drop", "#E62828", "drop", 1)]
    return t


def _non_background(img) -> int:
    arr = np.frombuffer(img.convertToFormat(img.Format.Format_RGBA8888).constBits(), np.uint8)
    arr = arr.reshape(img.height(), img.width(), 4)[..., :3].astype(int)
    return int((np.abs(arr - np.array([0x11, 0x13, 0x17])).sum(-1) > 30).sum())


def test_factory_falls_back_without_gl(qapp, monkeypatch):
    monkeypatch.setattr(wavegl, "gl_available", lambda: False)
    assert isinstance(make_detail(use_gpu=True), DetailWaveformCPU)
    assert isinstance(make_overview(use_gpu=True), OverviewWaveformCPU)
    assert isinstance(make_detail(use_gpu=False), DetailWaveformCPU)


def test_detail_paints_track(qapp, analyzed_track):
    w = make_detail(use_gpu=False)
    w.resize(800, 200)
    w.set_track(analyzed_track)
    w.set_position(30.0)
    img = w.grab().toImage()
    assert _non_background(img) > 0.2 * img.width() * img.height()


def test_overview_paints_track(qapp, analyzed_track):
    w = make_overview(use_gpu=False)
    w.resize(800, 70)
    w.set_track(analyzed_track)
    assert _non_background(w.grab().toImage()) > 0.2 * 800 * 70


def test_columns_follow_device_pixel_ratio(qapp, analyzed_track, monkeypatch):
    w = make_detail(use_gpu=False)
    w.resize(800, 200)
    monkeypatch.setattr(w, "devicePixelRatioF", lambda: 1.5)
    assert w._columns() == 1200


def test_cue_drag_still_moves_cue(qapp, analyzed_track):
    w = make_detail(use_gpu=False)
    w.resize(800, 200)
    w.set_track(analyzed_track)
    w.set_position(30.0)
    w.grab()                                   # paint once so flag rects exist
    rect, cue = next((r, c) for r, c in w._flags if c.name.startswith("Mix In"))
    moved, finished = [], []
    w.cueMoved.connect(lambda c, t: moved.append(t))
    w.cueMoveFinished.connect(finished.append)
    start = rect.center()
    end = QPointF(start.x() + 100, start.y())
    for typ, pos, btn in ((QMouseEvent.Type.MouseButtonPress, start, Qt.LeftButton),
                          (QMouseEvent.Type.MouseMove, end, Qt.LeftButton),
                          (QMouseEvent.Type.MouseButtonRelease, end, Qt.NoButton)):
        ev = QMouseEvent(typ, pos, w.mapToGlobal(pos), Qt.LeftButton,
                         btn if typ != QMouseEvent.Type.MouseButtonRelease else Qt.NoButton, Qt.NoModifier)
        QApplication.sendEvent(w, ev)
    assert moved and moved[-1] > 30.0 and finished == [cue]


def test_color_mode_changes_picture(qapp, analyzed_track):
    w = make_detail(use_gpu=False)
    w.resize(400, 150)
    w.set_track(analyzed_track)
    a = w.grab().toImage()
    w.set_color_mode("rgb")
    b = w.grab().toImage()
    assert a != b


def test_bar_label_never_shows_beat_5():
    from cueforge.gui.editor import bar_label
    g = Grid(bpm=132.0, anchor=0.0)
    bar = 240 / 132
    assert bar_label(g, 200.0, 67 * bar - 0.004) == "68.1"     # a hair before bar 68 is bar 68, not "67.5"
    assert bar_label(g, 200.0, 0.0) == "1.1"
    assert bar_label(g, 200.0, bar + 60 / 132 * 2) == "2.3"
