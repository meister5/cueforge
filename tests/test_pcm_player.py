import numpy as np

from cueforge.gui.pcm import PCMSource


def _src(seconds=10, sr=1000):
    # each frame's value = its index, so continuity is easy to check
    a = np.arange(seconds * sr, dtype=np.int64)
    pcm = np.stack([a % 30000, a % 30000], 1).astype(np.int16)
    return PCMSource(pcm, sr)


def test_plain_read_is_contiguous():
    s = _src()
    s.seek(2.0)
    x = s.read(500)
    assert x[0, 0] == 2000 and x[-1, 0] == 2499 and len(x) == 500


def test_loop_wraps_sample_exact_with_no_gap():
    s = _src()
    s.set_loop(1.0, 1.5)                 # 500-frame loop
    s.seek(1.3)
    x = s.read(700)                      # crosses the loop end once
    v = x[:, 0].astype(int)
    assert v[0] == 1300
    assert v[199] == 1499 and v[200] == 1000      # 1499 -> 1000: the wrap, no gap, no repeat
    assert np.all(np.diff(v[:200]) == 1) and np.all(np.diff(v[200:]) == 1)
    assert len(x) == 700


def test_loop_read_bigger_than_loop():
    s = _src()
    s.set_loop(1.0, 1.1)                 # 100 frames
    s.seek(1.0)
    v = s.read(350)[:, 0].astype(int)
    assert list(v[[0, 99, 100, 199, 200, 349]]) == [1000, 1099, 1000, 1099, 1000, 1049]


def test_position_maps_played_frames_through_loop_wraps():
    s = _src()
    s.set_loop(1.0, 1.5)
    s.seek(1.3)
    s.read(700)                          # 200 frames to the loop end, then 500 more from 1.0
    assert abs(s.source_time_at(0) - 1.3) < 1e-9
    assert abs(s.source_time_at(199) - 1.499) < 1e-9
    assert abs(s.source_time_at(200) - 1.0) < 1e-9
    assert abs(s.source_time_at(650) - 1.45) < 1e-9


def test_end_of_track_returns_short_read_without_loop():
    s = _src(seconds=1)
    s.seek(0.9)
    x = s.read(500)
    assert len(x) == 100 and s.at_end


def test_clear_loop_lets_playback_run_on():
    s = _src()
    s.set_loop(1.0, 1.5)
    s.seek(1.4)
    s.read(50)
    s.clear_loop()
    v = s.read(200)[:, 0].astype(int)
    assert v[0] == 1450 and v[-1] == 1649
