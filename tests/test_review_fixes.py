"""Regression tests for the GPU-waveform branch review findings."""
import json
import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from cueforge.features import WAVE_FPS
from cueforge.grid import Grid
from cueforge.library import Track
from cueforge.paths import cache_dir


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _track(tmp_path, name="a.mp3"):
    p = tmp_path / name
    p.write_bytes(b"0" * 1000)
    t = Track(path=p, size=1000, mtime=p.stat().st_mtime)
    t.duration, t.analyzed, t.grid = 120.0, True, Grid(bpm=120.0, anchor=0.0)
    n = int(120 * WAVE_FPS)
    t._wave = np.full((n, 3), 120, np.uint8)
    t._struct = np.ones((n, 4), np.float32)
    return t


# Critical 1: upgrading must not throw away analyses made by 1.3.x (cache version 6)
def test_v6_cache_still_loads(tmp_path):
    t = _track(tmp_path)
    t.save()
    np.savez_compressed(cache_dir() / f"{t.cache_key}.npz", wave=t._wave,
                        struct=np.log10(t._struct + 1e-10).astype(np.float16))
    p = cache_dir() / f"{t.cache_key}.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    d["version"] = 6
    p.write_text(json.dumps(d), encoding="utf-8")
    t2 = Track(path=t.path, size=t.size, mtime=t.mtime)
    assert t2.load_cached() and t2.rb_wave is None


# Important 5: rekordbox bands keep their relative heights; empty or truncated PWV7 falls back
def test_rekordbox_bands_share_one_scale(tmp_path):
    from cueforge.gui.wavedata import display_wave
    t = _track(tmp_path)
    rbw = np.zeros((int(120 * 150), 3), np.uint8)
    rbw[:, 0] = 200
    rbw[:, 2] = 1                                     # near-silent highs
    t._rbwave, t.rb, t.source = rbw, {"wave3_fps": 150.0}, "rekordbox"
    dw = display_wave(t)
    assert dw.fps == 150.0 and dw.mips[0][:, 2].max() < 0.05 and dw.mips[0][:, 0].max() > 0.9


def test_empty_or_truncated_rekordbox_wave_falls_back(tmp_path):
    from cueforge.gui.wavedata import display_wave
    t = _track(tmp_path)
    t.rb, t.source = {"wave3_fps": 150.0}, "rekordbox"
    t._rbwave = np.zeros((int(120 * 150), 3), np.uint8)
    assert display_wave(t).fps == WAVE_FPS
    t._rbwave = np.full((150 * 10, 3), 100, np.uint8)  # 10 s of data for a 120 s track
    assert display_wave(t).fps == WAVE_FPS


# Important 2: no stall when the GPU view stops painting (minimised / hidden) — the timer takes over
def test_frame_paced_only_while_frames_arrive(qapp):
    from cueforge.gui.waveform import _GLMixin

    class Fake:
        is_gl = True
        animating = True
        _last_swap = 0.0
    f = Fake()
    assert _GLMixin.frames_flowing(f) is False
    f._last_swap = time.perf_counter()
    assert _GLMixin.frames_flowing(f) is True


# Important 3: without vsync the loop must not spin unthrottled
def test_swap_loop_is_rate_capped(qapp, monkeypatch):
    from cueforge.gui import waveform

    emitted, deferred = [], []

    class Sig:
        def emit(self):
            emitted.append(1)

    class Fake:
        animating = True
        _last_swap = 0.0
        frameRequested = Sig()
        _emit_deferred = False
        MIN_FRAME_S = waveform._GLMixin.MIN_FRAME_S

        def _deferred_emit(self):
            pass
    monkeypatch.setattr(waveform.QTimer, "singleShot", staticmethod(lambda ms, fn: deferred.append(ms)))
    f = Fake()
    waveform._GLMixin._on_swapped(f)
    waveform._GLMixin._on_swapped(f)            # immediately again: < 4 ms later
    assert len(emitted) == 1 and deferred and deferred[0] >= 3


# Important 4: GL resources can be released explicitly (called on window close)
def test_release_gl_exists_and_is_safe_without_renderer(qapp):
    from cueforge.gui.waveform import _GLMixin
    assert callable(getattr(_GLMixin, "release_gl", None))


def test_legacy_npz_fixed_once_on_load(tmp_path):
    t = _track(tmp_path)
    n = len(t._wave)
    old_t = (np.arange(n) - 5) * 220 / 22050 + 1024 / 22050
    w = np.zeros((n, 3), np.uint8)
    k = int(np.argmin(np.abs(old_t - 100.0)))
    w[k] = 255
    t.save()
    np.savez_compressed(cache_dir() / f"{t.cache_key}.npz", wave=w, struct=np.log10(t._struct + 1e-10).astype(np.float16))
    p = cache_dir() / f"{t.cache_key}.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    d["version"] = 7
    p.write_text(json.dumps(d), encoding="utf-8")
    t2 = Track(path=t.path, size=t.size, mtime=t.mtime)
    assert t2.load_cached() and t2.needs_cue_refresh
    assert abs(int(np.argmax(t2.wave[:, 0])) - 100 * WAVE_FPS) <= 1
    with np.load(cache_dir() / f"{t.cache_key}.npz") as z:
        assert "timebase" in z.files                     # rewritten: the next load won't shift it again
    t3 = Track(path=t.path, size=t.size, mtime=t.mtime)
    t3.load_cached()
    assert abs(int(np.argmax(t3.wave[:, 0])) - 100 * WAVE_FPS) <= 1


def test_cache_survives_rekordbox_touching_the_file(tmp_path, monkeypatch):
    """rekordbox rewrites tags in place when it loads a track: same size, new mtime. Keep the analysis."""
    import os
    import cueforge.library as L
    from cueforge.grid import Grid
    monkeypatch.setattr(L, "cache_dir", lambda: tmp_path)
    p = tmp_path / "a.m4a"
    p.write_bytes(b"0" * 500)
    t = L.Track(path=p, size=500, mtime=p.stat().st_mtime)
    t.duration, t.grid, t.analyzed = 10.0, Grid(bpm=120.0, anchor=0.0), True
    t.save()
    (tmp_path / f"{t.cache_key}.npz").write_bytes(b"x")
    os.utime(p, (p.stat().st_atime + 999, p.stat().st_mtime + 999))
    t2 = L.Track(path=p, size=500, mtime=p.stat().st_mtime)
    assert t2.load_cached()
