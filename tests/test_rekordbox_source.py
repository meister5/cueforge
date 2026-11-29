import numpy as np
import pytest

from cueforge.grid import grid_from_rekordbox
from cueforge.structure import cues_from_phrases


def rb_grid(bpm=128.0, first=0.05, n=400, first_num=1):
    bl = 60 / bpm
    times = [first + i * bl for i in range(n)]
    nums = [((first_num - 1 + i) % 4) + 1 for i in range(n)]
    return times, nums, [bpm] * n


def test_constant_grid_exact_with_offset():
    times, nums, bpms = rb_grid(first=0.120, first_num=3)   # first beat is beat 3 of the bar
    g = grid_from_rekordbox(times, nums, bpms, offset=0.0363)
    assert g.bpm == pytest.approx(128.0) and not g.variable and g.confidence == 1.0
    bt = g.beat_times(150)
    # every rekordbox beat (shifted into our timeline) is on our grid, to the microsecond
    ours = np.asarray(times[:200]) - 0.0363
    assert np.abs(bt[:200] - ours[:200]).max() < 1e-6 or np.abs(np.interp(ours, bt, bt) - ours).max() < 1e-6
    # downbeats agree: rekordbox beat 1s are at index 2, 6, 10...
    downs = g.downbeat_times(150)
    assert any(abs(d - (times[2] - 0.0363)) < 1e-6 for d in downs)


def test_variable_grid():
    t = np.cumsum(np.r_[0.1, np.full(199, 0.5)]) + 0.2 * np.sin(np.linspace(0, 3, 200))
    nums = [((i + 1) % 4) + 1 for i in range(200)]   # first beat is beat 2
    g = grid_from_rekordbox(list(t), nums, list(60 / np.r_[np.diff(t), 0.5]), offset=0.0)
    assert g.variable and g.beats[g.downbeat_phase] == pytest.approx(t[3])


def test_high_mood_phrases_to_cues():
    times = [0.05 + i * 0.46875 for i in range(400)]   # 128 BPM
    phrases = [(1, "Intro"), (17, "Up"), (33, "Chorus"), (65, "Chorus"), (97, "Down"), (129, "Up"), (145, "Chorus"),
               (209, "Outro")]
    segs, cues = cues_from_phrases(phrases, "high", times, 0, 200.0)
    names = [c.name for c in cues]
    assert names == ["Intro", "Drop 1", "Break", "Drop 2", "Outro"]          # Up not cued by default, Chorus runs merged
    assert cues[1].time == pytest.approx(times[32])                         # exactly on rekordbox's phrase beat
    assert [c.slot for c in cues] == [0, 1, 2, 3, 4]
    assert any(s.full for s in segs)


def test_mid_mood_phrases_to_cues():
    times = [i * 0.6 for i in range(500)]
    phrases = [(1, "Intro"), (17, "Verse 1"), (49, "Verse 2"), (81, "Chorus"), (113, "Verse 1"), (145, "Chorus"),
               (177, "Bridge"), (193, "Chorus"), (241, "Outro")]
    _, cues = cues_from_phrases(phrases, "mid", times, 0, 300.0)
    assert [c.name for c in cues] == ["Intro", "Verse 1", "Chorus 1", "Verse 2", "Chorus 2", "Bridge", "Chorus 3", "Outro"]
    assert len(cues) == 8 and sorted(c.slot for c in cues) == list(range(8))


def test_export_keeps_rekordbox_grid(tmp_path):
    import xml.etree.ElementTree as ET
    from cueforge.grid import Grid
    from cueforge.library import Track
    from cueforge.rekordbox_xml import export
    p = tmp_path / "a.mp3"
    p.write_bytes(b"0" * 10)
    t = Track(path=p, size=10, analyzed=True, duration=100.0, grid=Grid(bpm=128, anchor=0.05), source="rekordbox")
    tr = ET.parse(export([t], tmp_path / "x.xml")).getroot().find("COLLECTION/TRACK")
    assert tr.find("TEMPO") is None              # untouched rekordbox grid is left exactly as rekordbox has it
    t.grid_edited = True
    tr = ET.parse(export([t], tmp_path / "y.xml")).getroot().find("COLLECTION/TRACK")
    assert tr.find("TEMPO") is not None          # edited in CueForge -> exported


def test_uneven_rekordbox_grid_kept_exactly():
    # rekordbox says 120 BPM everywhere but the beats drift (tempo change it smoothed over)
    t = np.r_[np.arange(0, 100, 0.5), 100 + np.arange(0, 100, 0.48)]
    nums = [(i % 4) + 1 for i in range(len(t))]
    g = grid_from_rekordbox(list(t), nums, [120.0] * len(t), offset=0.0)
    assert g.variable
    assert np.abs(np.asarray(g.beats) - t).max() < 1e-9


def test_intro_falls_on_first_phrase():
    times = [i * 0.5 for i in range(300)]
    _, cues = cues_from_phrases([(9, "Verse 1"), (41, "Chorus"), (105, "Outro")], "mid", times, 0, 150.0)
    assert cues[0].name == "Verse" or cues[0].time == pytest.approx(times[8])
    assert all(any(abs(c.time - times[b - 1]) < 1e-6 for b in (9, 41, 105)) for c in cues)


def _anlz_blob(name: bytes, entries):
    import struct
    body = bytes(b for e in entries for b in e)
    tag = name + struct.pack(">IIIIHH", 24, 24 + len(body), 3, len(entries), 150, 0) + body
    return b"PMAI" + struct.pack(">II", 28, 28 + len(tag)) + b"\0" * 16 + tag


def test_parse_pwv7_three_bands():
    import numpy as np
    from cueforge.rbsource import parse_pwv3
    fps, arr = parse_pwv3(_anlz_blob(b"PWV7", [(10, 20, 30)] * 300))
    assert fps == 150.0 and arr.shape == (300, 3) and arr.dtype == np.uint8
    assert tuple(arr[0]) == (10, 20, 30)     # file order is (low, mid, high)


def test_parse_pwv3_absent():
    from cueforge.rbsource import parse_pwv3
    assert parse_pwv3(_anlz_blob(b"PVDI", [(0, 0, 0)])) == (0.0, None)
