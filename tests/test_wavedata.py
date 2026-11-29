import time

import numpy as np

from cueforge.features import WAVE_FPS
from cueforge.gui.wavedata import DisplayWave, column_heights, display_wave


def _track_with_wave(tmp_path, rb_wave=None, name="a.mp3", offset=0.0, monkeypatch=None):
    from cueforge.library import Track
    p = tmp_path / name
    p.write_bytes(b"0" * 1000)
    t = Track(path=p, size=1000, mtime=p.stat().st_mtime)
    t.duration, t.analyzed = 10.0, True
    t._wave = np.full((int(10 * WAVE_FPS), 3), 128, np.uint8)
    t._struct = np.ones((int(10 * WAVE_FPS), 4), np.float32)
    if rb_wave is not None:
        t._rbwave = rb_wave
        t.rb = {"wave3_fps": 150.0}
        t.source = "rekordbox"
    return t


def test_mips_halve_and_keep_max():
    dw = DisplayWave.from_array(np.array([[0, 0, 0], [1, 0, 0], [0, .5, 0], [0, 0, .2]], np.float32), fps=4, t0=0)
    assert np.allclose(dw.mips[1], [[1, 0, 0], [0, .5, .2]])


def test_column_heights_out_of_range_are_zero():
    dw = DisplayWave.from_array(np.ones((400, 3), np.float32), fps=100, t0=0)   # 4 s
    h = column_heights(dw, -2.0, 6.0, 8)
    assert (h[:2] == 0).all() and (h[2:6] == 1).all() and (h[6:] == 0).all()


def test_column_heights_take_max_within_column():
    a = np.zeros((1000, 3), np.float32)
    a[503, 1] = 0.9
    dw = DisplayWave.from_array(a, fps=100, t0=0)
    h = column_heights(dw, 0.0, 10.0, 10)       # 1 s per column
    assert h[5, 1] == np.float32(0.9) and h[4, 1] == 0 and h[6, 1] == 0


def test_display_wave_falls_back_to_cueforge(tmp_path):
    dw = display_wave(_track_with_wave(tmp_path, rb_wave=None))
    assert dw is not None and dw.fps == WAVE_FPS and dw.t0 == 0


def test_display_wave_prefers_rekordbox_with_offset(tmp_path, monkeypatch):
    import cueforge.gui.wavedata as wd
    monkeypatch.setattr(wd, "rekordbox_time_offset", lambda p: 0.036)
    t = _track_with_wave(tmp_path, rb_wave=np.full((1500, 3), 100, np.uint8), name="a.m4a")
    dw = display_wave(t)
    assert dw.fps == 150.0 and abs(dw.t0 + 0.036) < 1e-9 and dw.mips[0].max() <= 1.0


def test_long_track_is_fast():
    a = np.random.rand(540_000, 3).astype(np.float32)
    s = time.perf_counter()
    dw = DisplayWave.from_array(a, fps=150, t0=0)
    assert time.perf_counter() - s < 0.5     # generous: shared CI runners
    s = time.perf_counter()
    for k in range(100):
        column_heights(dw, 1000 + k, 1010 + k, 2000)
    assert time.perf_counter() - s < 1.0


def test_zoomed_in_past_resolution_interpolates():
    a = np.array([[0, 0, 0], [1, 1, 1]], np.float32)          # entries centred at 0.5 s and 1.5 s
    dw = DisplayWave.from_array(a, fps=1, t0=0)
    h = column_heights(dw, 0.5, 1.5, 4)                        # column centres 0.625, 0.875, 1.125, 1.375
    assert np.allclose(h[:, 0], [0.125, 0.375, 0.625, 0.875])
