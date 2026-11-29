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
    # no breakdown/late drop (so no drop swap): bass rolls from bar 25 and leaves at bar 88 (176 s); 100 bars
    t, Cue = _phr_track(tmp_path, [(24, 88)])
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


def test_in_point_follows_the_audio_not_rekordbox_labels(tmp_path):
    """rekordbox labelled the track like pop (Verse/Bridge/Chorus) and only called a late section 'Chorus'.
    The first real drop (bass slams in) is at bar 17 with 8+ bars of runway: that's the in point."""
    from cueforge.library import retarget_mix_in
    from cueforge.structure import Cue
    t = _track(tmp_path, [(16, 32), (48, 64), (80, 96)], offset_beats=0)
    t.rb["phrases"] = [(1, "Intro"), (33, "Verse 1"), (65, "Verse 2"), (97, "Bridge"), (129, "Verse 3"),
                       (193, "Bridge"), (225, "Verse 4"), (321, "Chorus")]
    t.rb["mood"] = "mid"
    t.cues = [Cue(150.0, "Mix In -8", "#0f0", "mixin", 0), Cue(160.0, "Chorus", "#f00", "chorus", 1)]
    retarget_mix_in(t)
    a = next(c for c in t.cues if c.kind == "mixin")
    b = next(c for c in t.cues if c.slot == 1)
    assert b.time == 32.0 and a.time == 16.0           # bar 17 (beat 65) and 8 bars before it
    assert b.name == "Drop" and a.name.startswith("Mix In -8")


def test_in_point_kept_when_it_already_is_the_first_drop(tmp_path):
    from cueforge.library import retarget_mix_in
    from cueforge.structure import Cue
    t = _track(tmp_path, [(16, 32)], offset_beats=0)
    t.rb["phrases"] = [(1, "Intro"), (65, "Chorus"), (129, "Down")]
    t.cues = [Cue(16.0, "Mix In -8", "#0f0", "mixin", 0), Cue(32.0, "Drop", "#f00", "drop", 1)]
    retarget_mix_in(t)
    assert next(c for c in t.cues if c.slot == 1).time == 32.0


def test_mix_out_keeps_the_full_8_bars_after_out_moves(tmp_path):
    from cueforge.library import place_out
    t, Cue = _phr_track(tmp_path, [(24, 40), (56, 88)])
    # Mix Out was squeezed to 2 bars before an off-grid Out; the mix-in lead is 8 bars
    t.cues = [Cue(32.0, "Mix In -8", "#0f0", "mixin", 0), Cue(48.0, "Drop", "#f00", "drop", 1),
              Cue(112.0, "Drop 2", "#f00", "drop"), Cue(174.0, "Mix Out -2", "#ff0", "mixout", 2),
              Cue(178.0, "Out", "#f80", "out", 3)]
    place_out(t)
    out = next(c for c in t.cues if c.kind == "out")
    mo = next(c for c in t.cues if c.kind == "mixout")
    assert out.time - mo.time == 16.0 and mo.name.startswith("Mix Out -8")


def test_short_radio_edit_mixes_in_over_the_short_intro(tmp_path):
    """2-minute edit: bass at bar 5 (only a 4-bar intro), breakdown, then a chorus at bar 45. The in point must be
    bar 5 with Mix In over the 4-bar intro, not the bar-45 chorus near the end."""
    from cueforge.library import retarget_mix_in
    from cueforge.structure import Cue
    t = _track(tmp_path, [(4, 36), (44, 60)], offset_beats=0)
    t.duration = 60 * 2.0
    t.rb["phrases"] = [(1, "Intro"), (17, "Verse 1"), (145, "Verse 2"), (177, "Chorus")]
    t.rb["mood"] = "mid"
    t.cues = [Cue(72.0, "Mix In -8", "#0f0", "mixin", 0), Cue(88.0, "Chorus", "#f00", "chorus", 1)]
    retarget_mix_in(t)
    a = next(c for c in t.cues if c.kind == "mixin")
    b = next(c for c in t.cues if c.slot == 1)
    # a 4-bar intro isn't a full mix: mix in on the bar-5 kick, in point 8 bars later (strict 8-bar mixes)
    assert b.time == 24.0 and a.time == 8.0 and a.name.startswith("Mix In -8")


def test_mix_out_never_before_or_on_the_in_point(tmp_path):
    from cueforge.library import place_out
    t, Cue = _phr_track(tmp_path, [(4, 60)], dur_bars=61)
    t.cues = [Cue(0.0, "Mix In -4", "#0f0", "mixin", 0), Cue(8.0, "Drop", "#f00", "drop", 1),
              Cue(8.0, "Verse 1", "#0ff", "verse"),
              Cue(90.0, "Mix Out -8", "#ff0", "mixout", 2), Cue(105.0, "Out", "#f80", "out", 3)]
    place_out(t)
    mo = next(c for c in t.cues if c.kind == "mixout")
    out = next(c for c in t.cues if c.kind == "out")
    assert mo.time >= 8.0 + 16.0 and out.time - mo.time == 16.0


def test_track_that_starts_full_on_mixes_in_over_the_first_8_bars(tmp_path):
    from cueforge.library import retarget_mix_in
    from cueforge.structure import Cue
    t = _track(tmp_path, [(0, 60)], offset_beats=0)           # bass from bar 1, no drop anywhere
    t.duration = 60 * 2.0
    t.rb["phrases"] = [(1, "Intro"), (9, "Intro"), (17, "Verse 1"), (37, "Verse 1"), (69, "Verse 1"), (145, "Bridge")]
    t.rb["mood"] = "mid"
    t.cues = [Cue(72.0, "Mix In -8", "#0f0", "mixin", 0), Cue(88.0, "Chorus", "#f00", "chorus", 1)]
    retarget_mix_in(t)
    a = next(c for c in t.cues if c.kind == "mixin")
    b = next(c for c in t.cues if c.slot == 1)
    assert a.time == 0.0 and b.time == 16.0 and a.name.startswith("Mix In -8")


def test_freed_pad_never_lands_on_a_loop_or_before_the_in_point():
    from pathlib import Path
    from cueforge.library import Track, dedupe_hot_cues
    from cueforge.structure import Cue
    t = Track(path=Path("x.mp3"), size=0, mtime=0)
    t.cues = [Cue(4.0, "Loop", "#0ff", "loop", 4, length=8.0),
              Cue(4.0, "Drop 1", "#f00", "drop"),                     # spare section on the loop's spot
              Cue(44.0, "Mix In -8", "#0f0", "mixin", 0), Cue(60.0, "Drop", "#f00", "drop", 1),
              Cue(150.0, "Mix Out -8", "#ff0", "mixout", 2), Cue(150.0, "Drop 3", "#f00", "drop", 6),
              Cue(166.0, "Out", "#f80", "out", 3), Cue(120.0, "Drop 2", "#f00", "drop")]
    dedupe_hot_cues(t)
    hot = {c.slot: c for c in t.cues if c.slot >= 0}
    assert hot[6].name == "Drop 2"                                     # not "Drop 1" on the loop / before the drop


def test_extra_drop_pads_come_after_the_in_point_and_are_numbered_in_order():
    from pathlib import Path
    from cueforge.library import Track, dedupe_hot_cues
    from cueforge.structure import Cue
    t = Track(path=Path("x.mp3"), size=0, mtime=0)
    t.cues = [Cue(42.0, "Drop 2", "#f00", "drop", 6),                 # before the in point: confusing
              Cue(56.0, "Mix In -8", "#0f0", "mixin", 0), Cue(70.0, "Drop", "#f00", "drop", 1),
              Cue(150.0, "Drop 3", "#f00", "drop", 7), Cue(110.0, "Drop 4", "#f00", "drop"),
              Cue(200.0, "Mix Out -8", "#ff0", "mixout", 2), Cue(214.0, "Out", "#f80", "out", 3)]
    dedupe_hot_cues(t)
    hot = sorted([c for c in t.cues if c.slot >= 0 and c.kind == "drop"], key=lambda c: c.time)
    assert [c.time for c in hot] == [70.0, 110.0, 150.0]
    assert [c.name for c in hot] == ["Drop", "Drop 2", "Drop 3"]
    assert any(c.time == 42.0 and c.slot < 0 for c in t.cues)          # still marked as a section (memory cue)


def test_drop_after_a_build_bar_moves_to_the_bar_the_bass_lands(tmp_path):
    """XTC: a bass stab bar (43), a thinner build bar (44), full bass from bar 45 on; rekordbox's Chorus phrase
    says bar 46. Over 2-bar windows bars 45 and 46 look alike; bar by bar it's obviously 45."""
    t = _track(tmp_path, [(42, 43), (44, 70)], offset_beats=0)
    n = t._struct.shape[0]
    tt = np.arange(n) / WAVE_FPS
    thin = (tt >= 43 * 2.0) & (tt < 44 * 2.0)
    t._struct[thin, 0], t._struct[thin, 1] = 0.15, 0.08
    t.rb["phrases"] = [(1, "Intro"), (21, "Up"), (53, "Chorus"), (117, "Up"), (181, "Chorus"), (245, "Down")]
    starts = [b for b, _ in align_phrases(t)]
    assert 177 in starts and 181 not in starts


def test_one_bar_intro_mixes_in_on_the_kick_and_goes_in_8_bars_later(tmp_path):
    """Don't Waste My Time / Sippin' Yak: the beat is in by bar 3. 'Mix In -2' is useless; mix in where the kick
    lands and call the in point 8 bars later."""
    from cueforge.library import retarget_mix_in
    from cueforge.structure import Cue
    t = _track(tmp_path, [(2, 30), (40, 60)], offset_beats=0)
    t.duration = 60 * 2.0
    t.rb["phrases"] = [(1, "Intro"), (9, "Chorus"), (113, "Up"), (157, "Chorus")]
    for b_at in (4.0, 80.0):                                      # in point already on the kick / somewhere late
        t.cues = [Cue(0.0, "Mix In -2", "#0f0", "mixin", 0), Cue(b_at, "Drop", "#f00", "drop", 1)]
        retarget_mix_in(t)
        a = next(c for c in t.cues if c.kind == "mixin")
        b = next(c for c in t.cues if c.slot == 1)
        assert (a.time, b.time) == (4.0, 20.0) and a.name.startswith("Mix In -8") and b.name == "In"
    # the real drop that pad B sat on (bar 41, 80 s) is kept, and gets a free pad as "Drop" (the In pad isn't one)
    assert any(c.kind == "drop" and c.time == 80.0 for c in t.cues)
    from cueforge.library import dedupe_hot_cues
    dedupe_hot_cues(t)
    assert next(c for c in t.cues if c.slot == 1).name == "In"
    assert any(c.slot >= 0 and c.time == 80.0 and c.name == "Drop" for c in t.cues)


def test_mix_windows_are_always_exactly_the_configured_length(tmp_path):
    from cueforge.library import enforce_mix_lengths
    from cueforge.structure import Cue
    for lb in (8, 16):
        t, _ = _phr_track(tmp_path, [(2, 90)], dur_bars=100)
        t.cues = [Cue(0.0, "Mix In -3", "#0f0", "mixin", 0), Cue(6.0, "Drop", "#f00", "drop", 1),
                  Cue(150.0, "Mix Out -16", "#ff0", "mixout", 2), Cue(170.0, "Out", "#f80", "out", 3)]
        enforce_mix_lengths(t, lb)
        a, b, mo, out = (next(c for c in t.cues if c.slot == s) for s in range(4))
        assert b.time - a.time == 2.0 * lb and a.name == f"Mix In -{lb}"
        assert out.time - mo.time == 2.0 * lb and mo.name == f"Mix Out -{lb}"


def test_out_is_the_last_big_drop_for_a_drop_swap(tmp_path):
    """Losing It: groove, long breakdown/build (bars 41-56), huge final drop at bar 57, outro. Out on the final
    drop's downbeat, Mix Out exactly lead bars before it (over the build) - not halfway through the drop."""
    from cueforge.library import place_out
    for lb in (8, 16):
        t, Cue = _phr_track(tmp_path, [(8, 40), (56, 76)], dur_bars=90)       # bar = 2 s
        t.cues = [Cue(0.0, "Mix In -8", "#0f0", "mixin", 0), Cue(16.0, "Drop", "#f00", "drop", 1),
                  Cue(80.0, "Break", "#00f", "break"), Cue(112.0, "Drop 2", "#f00", "drop", 6),
                  Cue(152.0, "Outro", "#fa0", "outro"),
                  Cue(130.0, "Mix Out -8", "#ff0", "mixout", 2), Cue(146.0, "Out", "#f80", "out", 3)]
        place_out(t, lb)
        out = next(c for c in t.cues if c.kind == "out")
        mo = next(c for c in t.cues if c.kind == "mixout")
        assert out.time == 112.0 and mo.time == 112.0 - 2.0 * lb and mo.name == f"Mix Out -{lb}"


def test_track_without_a_late_drop_still_mixes_out_over_the_outro(tmp_path):
    from cueforge.library import place_out
    t, Cue = _phr_track(tmp_path, [(8, 76)], dur_bars=90)                    # rolls on, bass leaves at bar 77
    t.cues = [Cue(0.0, "Mix In -8", "#0f0", "mixin", 0), Cue(16.0, "Drop", "#f00", "drop", 1),
              Cue(80.0, "Groove", "#00f", "verse"),
              Cue(130.0, "Mix Out -8", "#ff0", "mixout", 2), Cue(146.0, "Out", "#f80", "out", 3)]
    place_out(t, 8)
    out = next(c for c in t.cues if c.kind == "out")
    assert out.time == 144.0 + 8.0 or out.time >= 144.0          # where the bass leaves (bar 77), not mid-groove


def test_drop_after_a_slow_riser_is_still_the_out_point(tmp_path):
    """Ya Kidding: bass cut at bar 81, then creeping back up over 24 bars, full drop at bar 105."""
    from cueforge.library import place_out
    from cueforge.features import WAVE_FPS
    t, Cue = _phr_track(tmp_path, [(8, 80), (104, 120)], dur_bars=130)
    tt = np.arange(t._struct.shape[0]) / WAVE_FPS
    for k, lvl in enumerate((0.05, 0.08, 0.12, 0.18, 0.25, 0.35)):          # bars 81-104 in 4-bar steps
        on = (tt >= (80 + 4 * k) * 2.0) & (tt < (84 + 4 * k) * 2.0)
        t._struct[on, 0], t._struct[on, 1] = lvl, lvl / 2
    t.cues = [Cue(0.0, "Mix In -8", "#0f0", "mixin", 0), Cue(16.0, "Drop", "#f00", "drop", 1),
              Cue(160.0, "Break", "#00f", "break"),
              Cue(200.0, "Mix Out -8", "#ff0", "mixout", 2), Cue(224.0, "Out", "#f80", "out", 3)]
    place_out(t, 8)
    assert next(c for c in t.cues if c.kind == "out").time == 208.0


def test_12_bar_intro_with_16_bar_mixes_gets_an_8_bar_mix_in_on_the_drop(tmp_path):
    """LEFT TO RIGHT: drop at bar 13 after a 12-bar intro, breakdown at bar 29. Not 'Mix In on the drop, In point in
    the breakdown' - an 8-bar Mix In landing on the real drop."""
    from cueforge.library import retarget_mix_in, enforce_mix_lengths
    from cueforge.structure import Cue
    t = _track(tmp_path, [(12, 28), (44, 70)], offset_beats=0)
    t.duration = 72 * 2.0
    t.rb["phrases"] = [(1, "Intro"), (49, "Chorus"), (81, "Chorus"), (113, "Up"), (177, "Chorus"), (209, "Outro")]
    t.cues = [Cue(0.0, "Mix In -16", "#0f0", "mixin", 0), Cue(24.0, "Drop", "#f00", "drop", 1)]
    retarget_mix_in(t, 16)
    enforce_mix_lengths(t, 16)
    a = next(c for c in t.cues if c.kind == "mixin")
    b = next(c for c in t.cues if c.slot == 1)
    assert (a.time, b.time) == (8.0, 24.0) and a.name.startswith("Mix In -8") and b.name == "Drop"


def test_prefers_a_drop_with_a_full_runway_over_an_earlier_one_without(tmp_path):
    """Fancy Footwork: a bass hit at bar 8 (7-bar runway) and a proper drop at bar 25 (24 bars in)."""
    from cueforge.library import retarget_mix_in
    from cueforge.structure import Cue
    t = _track(tmp_path, [(7, 16), (24, 60)], offset_beats=0)
    t.duration = 120 * 2.0
    t.rb["phrases"] = [(1, "Intro"), (29, "Chorus"), (65, "Down"), (97, "Chorus"), (161, "Chorus")]
    t.cues = [Cue(0.0, "Mix In -8", "#0f0", "mixin", 0), Cue(14.0, "Drop", "#f00", "drop", 1)]
    retarget_mix_in(t, 8)
    b = next(c for c in t.cues if c.slot == 1)
    assert b.time == 48.0 and b.name == "Drop"


def test_drop_after_a_one_bar_gap_lands_where_the_bass_returns(tmp_path):
    """Lose My Breath: full groove, one silent bar (bar 16), bass back on bar 17; rekordbox's Chorus says bar 18."""
    t = _track(tmp_path, [(0, 15), (16, 70)], offset_beats=0)
    t.rb["phrases"] = [(1, "Intro"), (21, "Up"), (69, "Chorus"), (133, "Down"), (165, "Chorus")]
    starts = [b for b, _ in align_phrases(t)]
    assert 65 in starts and 69 not in starts


def test_in_point_is_the_real_drop_not_a_small_bump_before_it(tmp_path):
    """MBP One More: a small lift on the 'Up' phrase at bar 10, the real drop at bar 13."""
    from cueforge.library import retarget_mix_in
    from cueforge.structure import Cue
    from cueforge.features import WAVE_FPS
    t = _track(tmp_path, [(12, 60)], offset_beats=0)
    tt = np.arange(t._struct.shape[0]) / WAVE_FPS
    lift = (tt >= 9 * 2.0) & (tt < 12 * 2.0)
    t._struct[lift, 0], t._struct[lift, 1] = 0.14, 0.07
    t.duration = 120 * 2.0
    t.rb["phrases"] = [(1, "Intro"), (37, "Up"), (49, "Chorus"), (113, "Chorus"), (177, "Down")]
    t.cues = [Cue(0.0, "Mix In -8", "#0f0", "mixin", 0), Cue(18.0, "Drop", "#f00", "drop", 1)]
    retarget_mix_in(t, 8)
    assert next(c for c in t.cues if c.slot == 1).time == 24.0


def test_drop_right_after_a_gap_bar_is_not_pushed_a_bar_late(tmp_path):
    """Lose My Breath: rekordbox's Chorus IS on the drop (bar 17), right after a silent bar 16. The 2-bar window
    rule used to push it to bar 18."""
    t = _track(tmp_path, [(0, 15), (16, 70)], offset_beats=0)
    t.rb["phrases"] = [(1, "Intro"), (33, "Up"), (65, "Chorus"), (129, "Down"), (161, "Chorus")]
    starts = [b for b, _ in align_phrases(t)]
    assert 65 in starts and 69 not in starts


def test_missing_out_is_created(tmp_path):
    """Circus: the base layout had no room for Mix Out/Out; once the in point moves early, they must exist."""
    from cueforge.library import place_out
    t, Cue = _phr_track(tmp_path, [(8, 70)], dur_bars=90)
    t.cues = [Cue(0.0, "Mix In -8", "#0f0", "mixin", 0), Cue(16.0, "Drop", "#f00", "drop", 1)]
    place_out(t, 8)
    out = next(c for c in t.cues if c.kind == "out")
    mo = next(c for c in t.cues if c.kind == "mixout")
    assert out.slot == 3 and mo.slot == 2 and out.time - mo.time == 16.0 and out.time > 32.0


def test_pop_song_swaps_on_the_final_chorus(tmp_path):
    """Verse/chorus song with the bass on all the way: Out on the last chorus that follows the bridge, Mix Out over
    the bridge - not a block near the end."""
    from cueforge.library import place_out
    from cueforge.structure import Cue
    t = _track(tmp_path, [(0, 100)], offset_beats=0)               # bass everywhere (no drop to find)
    t.duration = 100 * 2.0
    t.rb["mood"] = "mid"
    t.rb["phrases"] = [(1, "Intro"), (33, "Verse 1"), (97, "Chorus"), (161, "Verse 2"), (225, "Chorus"),
                       (257, "Bridge"), (289, "Chorus"), (353, "Outro")]
    t.cues = [Cue(0.0, "Mix In -8", "#0f0", "mixin", 0), Cue(48.0, "Chorus", "#f00", "chorus", 1),
              Cue(160.0, "Mix Out -8", "#ff0", "mixout", 2), Cue(176.0, "Out", "#f80", "out", 3)]
    place_out(t, 8)
    out = next(c for c in t.cues if c.kind == "out")
    mo = next(c for c in t.cues if c.kind == "mixout")
    assert out.time == 144.0 and mo.time == 128.0                 # chorus at beat 289 (bar 73), bridge from bar 65
