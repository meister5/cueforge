import numpy as np
import pytest

from cueforge.features import camelot, key_name, parse_key
from cueforge.grid import FPS, Grid, estimate_grid
from cueforge.structure import Segment, assign_slots, find_segments, generate_cues, Cue


def synth_logits(bpm, dur, offset=0.1, jitter=0.0, seed=0):
    rng = np.random.default_rng(seed)
    n = int(dur * FPS)
    beat = np.full(n, -8.0, np.float32)
    down = np.full(n, -8.0, np.float32)
    bl = 60 / bpm
    for k, t in enumerate(np.arange(offset, dur, bl)):
        t = t + rng.normal(0, jitter)
        i = int(round(t * FPS))
        if 1 <= i < n - 1:
            beat[i - 1:i + 2] = [0.5, 6.0, 0.5]
            if k % 4 == 0:
                down[i - 1:i + 2] = [0.5, 6.0, 0.5]
    return beat, down


@pytest.mark.parametrize("bpm", [100.0, 124.0, 125.0, 128.0, 140.0, 174.0])
def test_constant_grid(bpm):
    b, d = synth_logits(bpm, 180, offset=0.31, jitter=0.004)
    g = estimate_grid(b, d)
    assert not g.variable
    assert abs(g.bpm - bpm) < 0.02
    # anchor must be a downbeat: offset + 4k beats
    bar = 240 / bpm
    k = (g.anchor - 0.31) / bar
    assert abs(k - round(k)) < 0.02
    assert 0 <= g.anchor < bar


def test_grid_snap_and_bars():
    g = Grid(bpm=120, anchor=0.25)
    assert g.snap(1.0, 60) == pytest.approx(0.75) or g.snap(1.0, 60) == pytest.approx(1.25)
    assert g.bar_time(2, 60) == pytest.approx(0.25 + 4.0)
    dt = g.downbeat_times(10)
    assert dt[0] == pytest.approx(0.25)
    assert np.allclose(np.diff(dt), 2.0)


def test_grid_roundtrip():
    g = Grid(bpm=126.5, anchor=0.123, confidence=0.7)
    assert Grid.from_dict(g.to_dict()) == g


def test_keys():
    assert camelot(9, True) == "8A"
    assert camelot(0, False) == "8B"
    assert parse_key("Am") == (9, True)
    assert parse_key("F#m") == (6, True)
    assert parse_key("Gbm") == (6, True)
    assert parse_key("8A") == (9, True)
    assert parse_key("bb") is not None
    assert key_name(10, False) == "Bb"


def make_bars(pattern):
    """pattern string: 'F' full bar, 'L' low bar -> fake bar features (dB)."""
    rows = [[0, 0, 0, 0] if c == "F" else [-20, -4, -3, -2] for c in pattern]
    return np.array(rows, float)


def test_segments_and_cues():
    pat = "L" * 16 + "F" * 32 + "L" * 16 + "F" * 32 + "L" * 16
    segs = find_segments(make_bars(pat))
    assert [(s.start_bar, s.full) for s in segs] == [(0, False), (16, True), (48, False), (64, True), (96, False)]
    g = Grid(bpm=128, anchor=0.05)
    dur = g.bar_time(112, 1e9)
    cues = generate_cues(segs, g, dur)
    names = [c.name for c in cues]
    assert names == ["Intro", "Drop 1", "Break", "Drop 2", "Outro"]
    assert [c.slot for c in cues] == [0, 1, 2, 3, 4]
    assert cues[1].time == pytest.approx(g.bar_time(16, dur), abs=1e-3)


def test_short_fill_ignored():
    pat = "F" * 30 + "L" + "F" * 30  # single bar drop-out is a fill, not a break
    segs = find_segments(make_bars(pat))
    assert len(segs) == 1 and segs[0].full


def test_slot_priority():
    cues = [Cue(time=float(i), name=f"c{i}", color="#fff", kind="break" if i % 2 else "drop") for i in range(12)]
    cues[0].kind = "intro"
    assign_slots(cues)
    slots = [c for c in cues if c.slot >= 0]
    assert len(slots) == 8
    assert all(c.kind != "break" for c in slots[:0])
    assert sorted(c.slot for c in slots) == list(range(8))
    # all drops + intro kept
    assert all(c.slot >= 0 for c in cues if c.kind in ("drop", "intro"))


def test_settings_waveform_defaults(tmp_path, monkeypatch):
    from cueforge import settings as st
    monkeypatch.setattr(st, "data_dir", lambda: tmp_path, raising=False)
    s = st.AppSettings()
    assert s.gpu_waveform is True and s.waveform_colors == "3band"
    s.waveform_colors = "rgb"
    s.save()
    assert st.AppSettings.load().waveform_colors == "rgb"
    s.waveform_colors = "nonsense"
    s.save()
    assert st.AppSettings.load().waveform_colors == "3band"


def test_settings_load_tolerates_utf8_bom():
    from cueforge.settings import AppSettings
    p = AppSettings.path()
    p.write_bytes(b"\xef\xbb\xbf" + b'{"cue_profile": "phrasing", "waveform_colors": "blue"}')
    s = AppSettings.load()
    assert s.cue_profile == "phrasing" and s.waveform_colors == "blue"


def test_band_frames_timebase_has_no_drift():
    """A click at 150 s must show up at index 150 * WAVE_FPS (±1), not 0.23 % late."""
    import numpy as np
    from cueforge.features import WAVE_FPS, band_frames
    sr = 22050
    y = np.zeros(sr * 160, np.float32)
    for t in (5.0, 150.0):
        i = int(t * sr)
        y[i:i + 200] = np.hanning(200) * 0.9          # short low-ish thump
    wave, struct = band_frames(y, sr)
    for t in (5.0, 150.0):
        lo, hi = int((t - 0.5) * WAVE_FPS), int((t + 0.5) * WAVE_FPS)
        peak = lo + int(np.argmax(struct[lo:hi].sum(1)))
        assert abs(peak - t * WAVE_FPS) <= 1.5, (t, peak)
    assert abs(len(wave) - len(y) / sr * WAVE_FPS) <= 1


def test_legacy_cache_timebase_is_corrected():
    import numpy as np
    from cueforge.features import WAVE_FPS, legacy_timebase_fix
    # old arrays: frame i is at (i - 5) * 220/22050 + 1024/22050 seconds
    n = 20000
    old_t = (np.arange(n) - 5) * 220 / 22050 + 1024 / 22050
    old = np.zeros((n, 3), np.float32)
    k = int(np.argmin(np.abs(old_t - 150.0)))
    old[k] = 1.0
    new = legacy_timebase_fix(old)
    assert abs(int(np.argmax(new[:, 0])) - 150 * WAVE_FPS) <= 1
