import pytest
import numpy as np

from cueforge.structure import CueSettings, Cue, cues_from_phrases, phrasing_cues


def beats(n=600, bpm=120.0, t0=0.0):
    return list(t0 + np.arange(n) * 60.0 / bpm)


def pop_song(st):
    # rekordbox mid-mood phrases: Intro 1, Verse 17, Chorus 49, Verse 81, Chorus 113, Bridge 145, Chorus 177, Outro 241
    phr = [(1, "Intro"), (17, "Verse 1"), (49, "Chorus"), (81, "Verse 2"), (113, "Chorus"), (145, "Bridge"),
           (177, "Chorus"), (241, "Outro")]
    b = beats(300)
    return b, cues_from_phrases(phr, "mid", b, 0, b[-1] + 0.5, st)[1]


def test_phrasing_layout_pop():
    st = CueSettings(profile="phrasing")
    b, cues = pop_song(st)
    hot = {c.slot: c for c in cues if c.slot >= 0}
    # A Mix In = 8 bars (32 beats) before the first chorus (beat 49 -> index 48 -> mix in index 16)
    assert hot[0].kind == "mixin" and abs(hot[0].time - b[16]) < 1e-3
    assert hot[1].kind == "chorus" and abs(hot[1].time - b[48]) < 1e-3
    # C Mix Out = 8 bars before the outro (beat 241 -> idx 240 -> 208); D Out = outro
    assert hot[2].kind == "mixout" and abs(hot[2].time - b[208]) < 1e-3
    assert hot[3].kind == "out" and abs(hot[3].time - b[240]) < 1e-3
    # E loop starts in the mix-in window (at Mix In before refinement), 4 bars; F out loop at Out
    assert hot[4].is_loop and abs(hot[4].time - b[16]) < 1e-3 and abs(hot[4].length - 8.0) < 1e-3
    assert hot[5].is_loop and abs(hot[5].time - b[240]) < 1e-3
    # G, H later choruses
    assert hot[6].kind == "chorus" and abs(hot[6].time - b[112]) < 1e-3
    assert hot[7].kind == "chorus" and abs(hot[7].time - b[176]) < 1e-3
    # sections remain as memory cues, but not duplicated where a hot cue already sits
    mem = [c for c in cues if c.slot < 0]
    assert any(c.kind == "verse" for c in mem) and any(c.kind == "bridge" for c in mem)
    assert not any(abs(c.time - b[48]) < 1e-3 for c in mem)


def test_phrasing_lead_bars_and_no_loops():
    st = CueSettings(profile="phrasing", lead_bars=4, loop_bars=0)
    b, cues = pop_song(st)
    hot = {c.slot: c for c in cues if c.slot >= 0}
    assert abs(hot[0].time - b[48 - 16]) < 1e-3
    assert not any(c.is_loop for c in cues)


def test_phrasing_without_outro_uses_end_of_last_chorus():
    st = CueSettings(profile="phrasing", loop_bars=0)
    phr = [(1, "Intro"), (33, "Chorus"), (65, "Verse 1"), (97, "Chorus"), (161, "Bridge")]
    b = beats(240)
    cues = cues_from_phrases(phr, "mid", b, 0, b[-1] + 0.5, st)[1]
    out = next(c for c in cues if c.kind == "out")
    assert abs(out.time - b[160]) < 1e-3   # the bridge after the last chorus
    mo = next(c for c in cues if c.kind == "mixout")
    assert abs(mo.time - b[128]) < 1e-3


def test_phrasing_early_chorus_clamps_mix_in():
    st = CueSettings(profile="phrasing")
    secs = [Cue(0.0, "Intro", "#fff", "intro"), Cue(8.0, "Drop", "#f00", "drop"), Cue(120.0, "Outro", "#f80", "outro")]
    cues = phrasing_cues(secs, beats(400), 200.0, st)
    hot = sorted([c for c in cues if c.slot >= 0], key=lambda c: c.slot)
    assert hot[0].kind == "mixin" and hot[0].time == 0.0   # can't go 8 bars before 8 s
    assert hot[1].kind == "drop" and abs(hot[1].time - 8.0) < 1e-3


def test_standard_profile_unchanged():
    b, cues = pop_song(CueSettings())
    assert not any(c.kind in ("mixin", "mixout", "out", "loop") for c in cues)


def test_loop_exported_as_type4(tmp_path):
    from cueforge.grid import Grid
    from cueforge.library import Track
    from cueforge.rekordbox_xml import export, read_xml
    p = tmp_path / "a.mp3"
    p.write_bytes(b"0" * 1000)
    t = Track(path=p, size=1000, mtime=p.stat().st_mtime)
    t.duration, t.grid, t.analyzed = 200.0, Grid(bpm=125.0, anchor=0.0), True
    t.cues = [Cue(1.0, "Loop", "#19DAF0", "loop", slot=4, length=7.68), Cue(2.0, "Mix In", "#28E214", "mixin", slot=0)]
    out = export([t], tmp_path / "x.xml")
    marks = read_xml(out)[0]["marks"]
    loop = next(m for m in marks if m["Num"] == "4")
    assert loop["Type"] == "4" and abs(float(loop["End"]) - float(loop["Start"]) - 7.68) < 1e-3
    cue = next(m for m in marks if m["Num"] == "0")
    assert cue["Type"] == "0" and "End" not in cue


def test_cue_dict_roundtrip_keeps_loop():
    c = Cue(1.5, "Loop", "#fff", "loop", slot=4, length=8.0)
    assert Cue.from_dict(c.to_dict()).length == 8.0
    assert "length" not in Cue(1.5, "x", "#fff").to_dict()


def _pvdi_blob(levels, hop=1024, sr=22050):
    import struct
    body = bytes(levels)
    tag = b"PVDI" + struct.pack(">IIIHHI", 24, 24 + len(body), hop, sr, 1, len(body)) + body
    head = b"PMAI" + struct.pack(">II", 28, 28 + len(tag)) + b"\0" * 16
    return head + b"PPTH" + struct.pack(">II", 16, 16) + b"\0" * 4 + tag


def test_parse_pvdi():
    from cueforge.rbsource import parse_pvdi
    blob = _pvdi_blob([0, 0, 3, 4, 1, 0])
    # fix the PMAI header length so the walker starts at PPTH
    import struct
    blob = blob[:4] + struct.pack(">I", 28) + blob[8:]
    fps, lv = parse_pvdi(blob)
    assert abs(fps - 22050 / 1024) < 1e-9 and lv == "003410"


def test_mix_vocals_and_labels(tmp_path):
    from cueforge.grid import Grid
    from cueforge.library import Track, label_mix_vocals
    from cueforge.rekordbox_xml import _comment, ExportOptions
    p = tmp_path / "a.mp3"
    p.write_bytes(b"0" * 1000)
    t = Track(path=p, size=1000, mtime=p.stat().st_mtime)
    t.duration, t.grid, t.analyzed, t.energy, t.key = 200.0, Grid(bpm=120.0, anchor=0.0), True, 6, "Am"
    fps = 10.0
    lv = ["0"] * 2000
    for i in range(1500, 1800):       # vocals 150 s – 180 s (the mix-out window)
        lv[i] = "4"
    t.rb = {"vocals": "".join(lv), "vocal_fps": fps}
    t.cues = [Cue(10.0, "Mix In", "#0f0", "mixin", 0), Cue(26.0, "Chorus", "#f00", "chorus", 1),
              Cue(150.0, "Mix Out", "#ff0", "mixout", 2), Cue(166.0, "Out", "#f80", "out", 3)]
    assert t.mix_vocals() == (False, True)
    label_mix_vocals(t)
    assert [c.name for c in t.cues[:3]] == ["Mix In · Inst", "Chorus", "Mix Out · Vox"]
    label_mix_vocals(t)   # idempotent
    assert t.cues[0].name == "Mix In · Inst"
    assert _comment(t, ExportOptions()) == "Energy 6 | 8A | In Inst / Out Vox"


def test_place_loops_avoids_fade_and_vocals(tmp_path):
    from cueforge.features import WAVE_FPS
    from cueforge.grid import Grid
    from cueforge.library import Track, place_loops
    p = tmp_path / "a.mp3"
    p.write_bytes(b"0" * 1000)
    t = Track(path=p, size=1000, mtime=p.stat().st_mtime)
    t.duration, t.grid, t.analyzed = 240.0, Grid(bpm=120.0, anchor=0.0), True   # bar = 2 s
    n = int(240 * WAVE_FPS)
    wave = np.full((n, 3), 150, np.uint8)
    wave[: int(8 * WAVE_FPS)] = 20                 # fade-in: first 4 bars quiet
    wave[int(228 * WAVE_FPS):] = 10                # fade-out at the very end
    t._wave = wave
    lv = ["0"] * 2400                              # 10 fps vocal frames
    for i in range(80, 120):                       # vocals 8 s - 12 s (bars 5-6)
        lv[i] = "4"
    t.rb = {"vocals": "".join(lv), "vocal_fps": 10.0}
    # Mix In at bar 1 (clamped: early chorus at 24 s), Out at 200 s
    t.cues = [Cue(0.0, "Mix In", "#0f0", "mixin", 0), Cue(24.0, "Chorus", "#f00", "chorus", 1),
              Cue(184.0, "Mix Out", "#ff0", "mixout", 2), Cue(200.0, "Out", "#f80", "out", 3),
              Cue(0.0, "Loop", "#0ff", "loop", 4, length=8.0), Cue(200.0, "Out Loop", "#0ff", "loop", 5, length=8.0)]
    place_loops(t)
    lp, olp = t.cues[4], t.cues[5]
    # on the 4-bar phrase grid (0, 8, 16 s), not in the fade (0-8 s), not over the vocal (8-12 s): 16 s
    assert lp.time == 16.0 and abs(lp.length - 8.0) < 1e-6
    assert olp.time == 208.0                       # next phrase-grid spot after the Out cue (never on it)


def test_loop_prefers_repeating_groove_over_build(tmp_path):
    from cueforge.features import WAVE_FPS
    from cueforge.grid import Grid
    from cueforge.library import Track, place_loops
    p = tmp_path / "a.mp3"
    p.write_bytes(b"0" * 1000)
    t = Track(path=p, size=1000, mtime=p.stat().st_mtime)
    t.duration, t.grid, t.analyzed = 120.0, Grid(bpm=120.0, anchor=0.0), True    # beat 0.5 s, bar 2 s
    n = int(120 * WAVE_FPS)
    tt = np.arange(n) / WAVE_FPS
    ph = (tt % 0.5) / 0.5
    st = np.zeros((n, 4), np.float32)
    st[:, 0] = 1.0 * np.exp(-ph * 8)              # kick on every beat
    st[:, 2] = 0.3 * ((tt % 1.0) > 0.5)           # hat pattern
    st[:, 1] = 0.2
    build = (tt >= 16) & (tt < 24)                # bars 9-12: riser into the drop at 24 s
    st[build, 3] = 0.05 + 2.0 * (tt[build] - 16) / 8
    st[build, 0] *= np.clip(1 - (tt[build] - 16) / 6, 0, 1)
    st += 1e-3
    t._struct = st
    t._wave = np.full((n, 3), 150, np.uint8)
    t.cues = [Cue(8.0, "Mix In", "#0f0", "mixin", 0), Cue(24.0, "Drop", "#f00", "drop", 1),
              Cue(90.0, "Mix Out", "#ff0", "mixout", 2), Cue(106.0, "Out", "#f80", "out", 3),
              Cue(16.0, "Loop", "#0ff", "loop", 4, length=8.0)]
    place_loops(t)
    lp = t.cues[4]
    assert lp.end <= 16.0 + 1e-6, f"loop {lp.time}-{lp.end} runs into the build"
    assert 8.0 - 1e-6 <= lp.time    # and it's in the mix-in window (bars 5-8 repeat as well as bars 1-4)


def test_in_point_needs_a_full_8_bar_runway():
    # Intro (bars 1-2), Drop 1 at bar 3 (too early), Up at bar 11, Drop 2 at bar 19, Outro at bar 51
    st = CueSettings(profile="phrasing", loop_bars=0)
    phr = [(1, "Intro"), (9, "Chorus"), (41, "Up"), (73, "Chorus"), (201, "Outro")]
    b = beats(300)
    cues = cues_from_phrases(phr, "high", b, 0, b[-1] + 0.5, st)[1]
    hot = {c.slot: c for c in cues if c.slot >= 0}
    assert hot[1].kind == "drop" and abs(hot[1].time - b[72]) < 1e-3       # Drop 2, not the bar-3 drop
    assert hot[0].kind == "mixin" and abs(hot[0].time - b[40]) < 1e-3      # 8 bars before it, a phrase start
    assert hot[0].name.startswith("Mix In -8")


def test_loops_are_4_or_8_bars_on_the_phrase_grid(tmp_path):
    from cueforge.features import WAVE_FPS
    from cueforge.grid import Grid
    from cueforge.library import Track, place_loops
    p = tmp_path / "a.mp3"
    p.write_bytes(b"0" * 1000)
    t = Track(path=p, size=1000, mtime=p.stat().st_mtime)
    t.duration, t.grid, t.analyzed = 200.0, Grid(bpm=120.0, anchor=0.0), True    # bar = 2 s
    n = int(200 * WAVE_FPS)
    rng = np.random.default_rng(1)
    t._struct = (rng.random((n, 4)) + 0.5).astype(np.float32)
    t._wave = np.full((n, 3), 120, np.uint8)
    # sections start on bar 1 and bar 7 (a phrase that starts off the 4-bar grid from bar 1), drop at bar 23
    t.cues = [Cue(0.0, "Intro", "#0f0", "intro"), Cue(12.0, "Verse 1", "#0ff", "verse"),
              Cue(28.0, "Mix In -8", "#0f0", "mixin", 0), Cue(44.0, "Drop", "#f00", "drop", 1),
              Cue(140.0, "Mix Out -8", "#ff0", "mixout", 2), Cue(156.0, "Out", "#f80", "out", 3),
              Cue(156.0, "Outro", "#f80", "outro"),
              Cue(28.0, "Loop", "#0ff", "loop", 4, length=8.0), Cue(156.0, "Out Loop", "#0ff", "loop", 5, length=8.0)]
    place_loops(t)
    loops = sorted([c for c in t.cues if c.is_loop], key=lambda c: c.time)
    assert len(loops) == 2
    starts_ok = {0.0, 8.0, 16.0, 24.0, 32.0, 40.0, 12.0, 20.0, 28.0, 36.0}    # phrase starts + 4-bar steps
    for c in loops:
        bars = c.length / 2.0
        assert abs(bars - round(bars)) < 1e-6 and round(bars) in (4, 8)
    assert loops[0].time in starts_ok and loops[0].end <= 44.0 + 1e-6
    assert loops[1].time in {156.0, 164.0, 172.0, 180.0}


def _cycle_track(tmp_path, cycle_bars):
    """120 BPM (bar = 2 s). A chord/melody pattern that repeats every `cycle_bars` bars over a steady kick."""
    from cueforge.features import WAVE_FPS
    from cueforge.grid import Grid
    from cueforge.library import Track
    p = tmp_path / f"c{cycle_bars}.mp3"
    p.write_bytes(b"0" * 1000)
    t = Track(path=p, size=1000, mtime=p.stat().st_mtime)
    t.duration, t.grid, t.analyzed = 240.0, Grid(bpm=120.0, anchor=0.0), True
    n = int(240 * WAVE_FPS)
    tt = np.arange(n) / WAVE_FPS
    st = np.zeros((n, 4), np.float32)
    st[:, 0] = np.exp(-((tt % 0.5) / 0.5) * 8)                   # kick every beat
    bar = (tt // 2.0).astype(int) % cycle_bars
    st[:, 2] = 0.2 + 0.8 * (bar / max(1, cycle_bars - 1))         # mid band steps through the cycle, bar by bar
    st[:, 1] = 0.3
    st += 1e-3
    t._struct, t._wave = st, np.full((n, 3), 120, np.uint8)
    # intro bars 1-48, drop at bar 49 (96 s), outro at bar 97 (192 s)
    t.cues = [Cue(0.0, "Intro", "#0f0", "intro"), Cue(64.0, "Mix In -8", "#0f0", "mixin", 0),
              Cue(96.0, "Drop", "#f00", "drop", 1), Cue(176.0, "Mix Out -8", "#ff0", "mixout", 2),
              Cue(192.0, "Out", "#f80", "out", 3), Cue(192.0, "Outro", "#f80", "outro"),
              Cue(64.0, "Loop", "#0ff", "loop", 4, length=8.0), Cue(192.0, "Out Loop", "#0ff", "loop", 5, length=8.0)]
    return t


@pytest.mark.parametrize("cycle", [4, 8, 16])
def test_loop_length_follows_the_music(tmp_path, cycle):
    from cueforge.library import place_loops
    t = _cycle_track(tmp_path, cycle)
    place_loops(t)
    lp = min((c for c in t.cues if c.is_loop), key=lambda c: c.time)
    assert round(lp.length / 2.0) == cycle, f"{cycle}-bar pattern got a {lp.length / 2.0:.0f}-bar loop"


def test_no_two_hot_cues_on_the_same_spot():
    from cueforge.library import dedupe_hot_cues
    from cueforge.library import Track
    from pathlib import Path
    t = Track(path=Path("x.mp3"), size=0, mtime=0)
    t.cues = [Cue(15.0, "Mix In -8", "#0f0", "mixin", 0), Cue(30.0, "Drop", "#f00", "drop", 1),
              Cue(163.12, "Mix Out -8", "#ff0", "mixout", 2), Cue(178.1, "Out", "#f80", "out", 3),
              Cue(17.0, "Loop", "#0ff", "loop", 4, length=7.5), Cue(178.1, "Out Loop", "#0ff", "loop", 5, length=7.5),
              Cue(90.0, "Drop 2", "#f00", "drop", 6), Cue(163.12, "Drop 3", "#f00", "drop", 7),
              Cue(140.0, "Drop 2c", "#f00", "drop"),
              Cue(120.0, "Drop 2b", "#f00", "drop")]                     # memory-cue sections, not on a pad
    dedupe_hot_cues(t)
    hot = {c.slot: c for c in t.cues if c.slot >= 0}
    assert hot[2].name == "Mix Out -8"                                   # the mix cue stays
    assert not any(c.kind == "drop" and c.slot >= 0 and abs(c.time - 163.12) < 0.05 for c in t.cues)  # dup gone
    assert hot[7].time == 120.0 and hot[7].name == "Drop 3"              # freed pad -> uncovered drop, renumbered
    assert 5 in hot and hot[5].is_loop                                   # a loop on the Out point is not a duplicate


def test_loops_never_sit_on_a_hot_cue_except_mix_in(tmp_path):
    from cueforge.library import place_loops
    t = _cycle_track(tmp_path, 4)
    place_loops(t)
    hot_t = [c.time for c in t.cues if c.slot >= 0 and not c.is_loop and c.kind != "mixin"]
    for lp in (c for c in t.cues if c.is_loop):
        assert all(abs(lp.time - h) > 0.05 for h in hot_t), f"{lp.name} sits on a hot cue at {lp.time}"
    out_loop = max((c for c in t.cues if c.is_loop), key=lambda c: c.time)
    assert out_loop.time > 192.0                      # moved off the Out cue, onto the next phrase-grid spot


def _pop_track(tmp_path, vocal_ranges, mood="mid"):
    t = _cycle_track(tmp_path, 4)                       # loopable 4-bar groove everywhere; 2 s bars
    fps = 10.0
    lv = ["0"] * int(t.duration * fps)
    for a, b in vocal_ranges:
        for i in range(int(a * fps), int(b * fps)):
            lv[i] = "4"
    t.rb = {"vocals": "".join(lv), "vocal_fps": fps, "mood": mood}
    return t


def test_pop_loops_avoid_vocals(tmp_path):
    from cueforge.library import place_loops
    # mix-in window 64-96 s: vocals everywhere except 80-88 s (bars 41-44)
    t = _pop_track(tmp_path, [(0, 80), (88, 240)])
    place_loops(t)
    lp = min((c for c in t.cues if c.is_loop), key=lambda c: c.time)
    assert lp.time == 80.0 and abs(lp.length - 8.0) < 1e-6


def test_pop_loop_dropped_when_everything_is_vocal(tmp_path):
    from cueforge.library import place_loops
    t = _pop_track(tmp_path, [(0, 240)])
    place_loops(t)
    assert not any(c.is_loop for c in t.cues if c.time < 96)          # no in-loop rather than a lyric loop


def test_club_track_may_loop_a_vocal(tmp_path):
    from cueforge.library import place_loops
    t = _pop_track(tmp_path, [(40, 130)], mood="high")   # vocal hook over the mix-in, ~40 % of the track
    place_loops(t)
    assert any(c.is_loop and c.time < 96 for c in t.cues)


def test_mostly_sung_track_counts_as_a_song_even_if_rekordbox_says_high(tmp_path):
    from cueforge.library import place_loops
    # 'high' mood but sung 85% of the time (dance-pop / reggaeton): the instrumental gap at 80-88 s wins
    t = _pop_track(tmp_path, [(0, 80), (88, 240)], mood="high")
    place_loops(t)
    lp = min((c for c in t.cues if c.is_loop), key=lambda c: c.time)
    assert lp.time == 80.0


def test_vocal_heavy_club_track_still_gets_its_loop(tmp_path):
    from cueforge.library import place_loops
    t = _pop_track(tmp_path, [(0, 240)], mood="high")          # Sippin' Yak: sung over the whole groove
    place_loops(t)
    assert any(c.is_loop and c.time < 96 for c in t.cues)


def test_in_loop_stays_inside_the_mix_in_section(tmp_path):
    from cueforge.library import place_loops
    from cueforge.structure import Cue
    t = _pop_track(tmp_path, [(0, 240)], mood="high")
    t.rb["vocals"] = "0" * 80 + t.rb["vocals"][80:]              # only the first 8 s (bars 1-4) are instrumental
    mi = next(c for c in t.cues if c.kind == "mixin")
    t.cues = [c for c in t.cues if c.kind != "mixin"] + [Cue(32.0, mi.name, mi.color, "mixin", 0)]
    place_loops(t)
    lp = min((c for c in t.cues if c.is_loop), key=lambda c: c.time)
    assert lp.time >= 32.0


def test_pads_are_fixed_even_when_the_track_starts_on_a_chorus():
    """HUMBLE.: chorus from beat 1, nothing but choruses. A must still be Mix In, C/D Mix Out/Out - never 'Chorus'
    on A and Mix Out on B."""
    from cueforge.structure import Cue, CueSettings, phrasing_cues
    st = CueSettings(profile="phrasing", lead_bars=8)
    b = beats(500)
    secs = [Cue(time=b[0], name="Chorus", color="#f00", kind="chorus"), Cue(time=b[64], name="Chorus", color="#f00", kind="chorus"),
            Cue(time=b[256], name="Chorus", color="#f00", kind="chorus")]
    hot = {c.slot: c for c in phrasing_cues(secs, b, b[-1] + 0.5, st) if c.slot >= 0}
    assert hot[0].kind == "mixin" and hot[2].kind == "mixout" and hot[3].kind == "out"
    assert hot[1].kind in ("chorus", "drop")
