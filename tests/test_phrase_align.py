import numpy as np

from cueforge.features import WAVE_FPS
from cueforge.grid import Grid
from cueforge.library import Track, align_phrases, _rb_cues
from cueforge.structure import CueSettings


def _track(tmp_path, drop_bars, offset_beats):
    """120 BPM, bar 1 at 0 s. Bass is on for the bars in drop_bars (start, end). rekordbox's phrases are spaced
    correctly (32 beats) but sit `offset_beats` after the bar line, like the off-grid tech house tracks."""
    p = tmp_path / "a.mp3"
    p.write_bytes(b"0" * 1000)
    t = Track(path=p, size=1000, mtime=p.stat().st_mtime)
    bl = 0.5
    nb = 400
    t.duration, t.analyzed = nb * bl, True
    t.grid = Grid(bpm=120.0, anchor=0.0)
    n = int(t.duration * WAVE_FPS)
    tt = np.arange(n) / WAVE_FPS
    st = np.full((n, 4), 0.05, np.float32)
    for a, b in drop_bars:
        on = (tt >= a * 4 * bl) & (tt < b * 4 * bl)
        st[on, 0] = 2.0
        st[on, 1] = 1.0
    t._struct, t._wave = st, np.full((n, 3), 120, np.uint8)
    beats = list(np.arange(nb) * bl)
    nums = [(i % 4) + 1 for i in range(nb)]
    # phrases: Intro at beat 1, then Chorus/Down alternating every 32 beats, shifted by offset_beats
    ph = [(1, "Intro")] + [(1 + 32 * k + offset_beats, "Chorus" if k % 2 else "Down") for k in range(1, 12)]
    t.rb = {"beat_times": beats, "beat_numbers": nums, "bpms": [120.0], "phrases": ph, "mood": "high"}
    t.source = "rekordbox"
    return t


def test_phrases_shifted_late_snap_back_to_the_bar_where_the_bass_drops(tmp_path):
    # bass drops on bar 17 (beat 65) and bar 49 (beat 193); rekordbox says beat 68 / 196 (3 beats late)
    t = _track(tmp_path, [(16, 24), (48, 56)], offset_beats=3)
    ph = align_phrases(t)
    starts = [b for b, _ in ph]
    assert all((b - 1) % 4 == 0 for b in starts)          # every phrase on beat 1 of a bar
    assert 65 in starts and 193 in starts                  # and on the bar where the bass comes in


def test_phrases_shifted_early_snap_forward(tmp_path):
    # rekordbox says 1 beat early (beat 64 for a drop on beat 65)
    t = _track(tmp_path, [(16, 24), (48, 56)], offset_beats=-1)
    starts = [b for b, _ in align_phrases(t)]
    assert 65 in starts and 193 in starts and all((b - 1) % 4 == 0 for b in starts)


def test_phrases_already_on_the_bar_are_untouched(tmp_path):
    t = _track(tmp_path, [(16, 24)], offset_beats=0)
    assert align_phrases(t) == [tuple(p) for p in t.rb["phrases"]]


def test_cues_land_on_downbeats(tmp_path):
    t = _track(tmp_path, [(16, 24), (48, 56)], offset_beats=2)
    _, cues = _rb_cues(t, CueSettings())
    for c in cues:
        assert abs((c.time / 2.0) - round(c.time / 2.0)) < 1e-6, f"{c.name} at {c.time} is not on a bar line"


def test_drop_a_full_bar_late_moves_to_where_the_bass_hits(tmp_path):
    # phrases on the bar line, but rekordbox's drop phrases start one bar after the bass actually drops
    t = _track(tmp_path, [(16, 24), (48, 56)], offset_beats=4)     # drops at beats 65/193, phrases at 69/197
    t.rb["phrases"] = [(b, "Chorus" if b in (69, 197) else ("Intro" if b == 1 else "Down"))
                       for b, _ in t.rb["phrases"]]
    starts = [b for b, _ in align_phrases(t)]
    assert 65 in starts and 193 in starts
    assert 69 not in starts and 197 not in starts


def test_rolling_bass_drop_is_left_alone(tmp_path):
    # bass on everywhere (no clear jump): keep rekordbox's phrase positions
    t = _track(tmp_path, [(0, 100)], offset_beats=4)
    assert align_phrases(t) == [tuple(p) for p in t.rb["phrases"]]


def _phr_track(tmp_path, bass_bars, dur_bars=100):
    from cueforge.structure import Cue
    p = tmp_path / "b.mp3"
    p.write_bytes(b"0" * 1000)
    t = Track(path=p, size=1000, mtime=p.stat().st_mtime)
    t.duration, t.analyzed, t.grid = dur_bars * 2.0, True, Grid(bpm=120.0, anchor=0.0)   # bar = 2 s
    n = int(t.duration * WAVE_FPS)
    tt = np.arange(n) / WAVE_FPS
    st = np.full((n, 4), 0.05, np.float32)
    for a, b in bass_bars:
        on = (tt >= a * 2.0) & (tt < b * 2.0)
        st[on, 0], st[on, 1] = 2.0, 1.0
    t._struct, t._wave = st, np.full((n, 3), 120, np.uint8)
    return t, Cue


def test_out_point_snaps_to_phrase_grid_where_bass_leaves(tmp_path):
    from cueforge.library import place_out
    # last drop starts at bar 56 (112 s); bass leaves at bar 88 (176 s) = 32 bars later; track is 100 bars
    t, Cue = _phr_track(tmp_path, [(24, 40), (56, 88)])
    t.cues = [Cue(112.0, "Drop 2", "#f00", "drop", 6), Cue(112.0, "Drop 2", "#f00", "drop"),
              Cue(162.0, "Mix Out -8", "#ff0", "mixout", 2), Cue(178.0, "Out", "#f80", "out", 3)]  # off-grid fallback
    place_out(t)
    out = next(c for c in t.cues if c.kind == "out")
    mo = next(c for c in t.cues if c.kind == "mixout")
    assert out.time == 176.0 and mo.time == 160.0 and mo.name.startswith("Mix Out -8")


def test_out_point_without_bass_change_uses_last_8_bar_block_with_room(tmp_path):
    from cueforge.library import place_out
    t, Cue = _phr_track(tmp_path, [(0, 100)])          # bass all the way through
    t.cues = [Cue(112.0, "Drop 2", "#f00", "drop", 6), Cue(112.0, "Drop 2", "#f00", "drop"),
              Cue(162.0, "Mix Out -8", "#ff0", "mixout", 2), Cue(178.0, "Out", "#f80", "out", 3)]
    place_out(t)
    out = next(c for c in t.cues if c.kind == "out")
    # grid from 112 s in 16 s steps: 128, 144, 160, 176; must leave >= 16 bars (32 s) before 200 s -> 160
    assert out.time == 160.0
