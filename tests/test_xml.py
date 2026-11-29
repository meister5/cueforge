import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from cueforge.grid import Grid
from cueforge.library import Track
from cueforge.rekordbox_xml import ExportOptions, NotCueForgeXML, export, location_to_path, path_to_location, read_xml
from cueforge.structure import Cue


def make_track(tmp_path, name="Artist - Title ’ Ö.m4a", bpm=125.0):
    p = tmp_path / name
    p.write_bytes(b"0" * 1000)
    t = Track(path=p, size=1000, mtime=p.stat().st_mtime)
    t.tags.title, t.tags.artist = "Title & <Co>", "Artist"
    t.duration = 200.0
    t.grid = Grid(bpm=bpm, anchor=0.062)
    t.key, t.energy, t.analyzed = "Am", 7, True
    t.cues = [Cue(0.062, "Intro", "#28E214", "intro", 0), Cue(7.742, "Drop 1", "#E62828", "drop", 1),
              Cue(30.0, "Mem", "#305AFF", "custom", -1)]
    return t


def test_location_roundtrip(tmp_path):
    p = (tmp_path / "a b’Ö#%.mp3")
    loc = path_to_location(p)
    assert loc.startswith("file://localhost/")
    assert " " not in loc and "#" not in loc
    assert location_to_path(loc) == p.resolve()


def test_windows_location():
    from cueforge.rekordbox_xml import location_to_path
    assert str(location_to_path("file://localhost/C:/Users/Eren/Music/tech%20house/a.m4a")).replace("\\", "/") == "C:/Users/Eren/Music/tech house/a.m4a"


def test_export_structure(tmp_path):
    t = make_track(tmp_path)
    out = export([t], tmp_path / "x.xml", ExportOptions(playlist_name="tech house", write_key=True))
    root = ET.parse(out).getroot()
    assert root.tag == "DJ_PLAYLISTS"
    tr = root.find("COLLECTION/TRACK")
    assert tr.get("AverageBpm") == "125.00"
    assert tr.get("Tonality") == "Am"
    assert tr.get("Kind") == "M4A File"
    assert "Energy 7" in tr.get("Comments")
    tempo = tr.findall("TEMPO")
    assert len(tempo) == 1 and tempo[0].get("Inizio") == "0.062" and tempo[0].get("Battito") == "1"
    marks = tr.findall("POSITION_MARK")
    hot = [m for m in marks if m.get("Num") != "-1"]
    mem = [m for m in marks if m.get("Num") == "-1"]
    assert [m.get("Num") for m in hot] == ["0", "1"]
    assert len(mem) == 3
    assert hot[1].get("Start") == "7.742" and hot[1].get("Red") == "230"
    pl = root.find("PLAYLISTS/NODE/NODE")
    assert pl.get("Name") == "tech house" and pl.get("Entries") == "1"
    assert pl.find("TRACK").get("Key") == tr.get("TrackID")
    back = read_xml(out)
    assert back[0]["path"] == t.path.resolve()


def test_export_options(tmp_path):
    t = make_track(tmp_path)
    out = export([t], tmp_path / "x.xml", ExportOptions(memory_cues=False, write_key=False, energy_to_comments=False,
                                                        energy_to_rating=True))
    tr = ET.parse(out).getroot().find("COLLECTION/TRACK")
    assert tr.get("Tonality") is None and tr.get("Comments") is None
    assert tr.get("Rating") in ("153", "204")
    # fields rekordbox would overwrite are never sent
    for k in ("PlayCount", "DateAdded", "Remixer", "Label", "Grouping"):
        assert tr.get(k) is None
    assert all(m.get("Num") != "-1" for m in tr.findall("POSITION_MARK"))


def test_merge(tmp_path):
    a = make_track(tmp_path, "a.m4a")
    b = make_track(tmp_path, "b.mp3", bpm=128)
    out = tmp_path / "lib.xml"
    export([a], out, ExportOptions(playlist_name="one"), merge=True)
    export([b], out, ExportOptions(playlist_name="two"), merge=True)
    a.grid = Grid(bpm=126, anchor=0.1)
    export([a, b], out, ExportOptions(playlist_name="one"), merge=True)
    root = ET.parse(out).getroot()
    tracks = root.findall("COLLECTION/TRACK")
    assert len(tracks) == 2
    bpms = sorted(t.get("AverageBpm") for t in tracks)
    assert bpms == ["126.00", "128.00"]
    pls = {n.get("Name"): [x.get("Key") for x in n.findall("TRACK")] for n in root.iter("NODE") if n.get("Type") == "1"}
    assert set(pls) == {"one", "two"}
    assert len(pls["one"]) == 2 and len(pls["two"]) == 1
    ids = {t.get("TrackID") for t in tracks}
    assert all(k in ids for v in pls.values() for k in v)


def test_merge_refuses_foreign(tmp_path):
    out = tmp_path / "rb.xml"
    out.write_text('<?xml version="1.0"?><DJ_PLAYLISTS Version="1.0.0"><PRODUCT Name="rekordbox"/><COLLECTION/></DJ_PLAYLISTS>')
    with pytest.raises(NotCueForgeXML):
        export([make_track(tmp_path)], out, merge=True)


def test_variable_grid_export(tmp_path):
    t = make_track(tmp_path)
    import numpy as np
    beats = list(np.cumsum(np.full(64, 0.48)) + np.linspace(0, 0.2, 64))
    t.grid = Grid(bpm=125, anchor=beats[1], variable=True, beats=beats, downbeat_phase=1)
    out = export([t], tmp_path / "v.xml")
    tempos = ET.parse(out).getroot().findall("COLLECTION/TRACK/TEMPO")
    assert len(tempos) == 15
    assert float(tempos[0].get("Inizio")) == pytest.approx(beats[1], abs=1e-3)


def test_default_export_leaves_dj_fields_alone(tmp_path):
    t = make_track(tmp_path)
    tr = ET.parse(export([t], tmp_path / "x.xml")).getroot().find("COLLECTION/TRACK")
    assert tr.get("Tonality") is None and tr.get("Rating") is None and tr.get("PlayCount") is None


def _rb_collection(tmp_path, track, marks, comment=""):
    from cueforge.rekordbox_xml import path_to_location
    rb = tmp_path / "rb.xml"
    m = "".join(f'<POSITION_MARK {" ".join(f"{k}=\"{v}\"" for k, v in mk.items())}/>' for mk in marks)
    rb.write_text(f'<?xml version="1.0"?><DJ_PLAYLISTS Version="1.0.0"><PRODUCT Name="rekordbox"/>'
                  f'<COLLECTION Entries="1"><TRACK TrackID="9" Comments="{comment}" Location="{path_to_location(track.path)}">{m}</TRACK>'
                  f'</COLLECTION></DJ_PLAYLISTS>', encoding="utf-8")
    return rb


def test_protect_existing_rekordbox_cues(tmp_path):
    from cueforge.rekordbox_xml import read_rekordbox_collection
    t = make_track(tmp_path)  # ours: A Intro, B Drop 1, memory at 30.0
    rb = _rb_collection(tmp_path, t, [
        {"Name": "my drop", "Type": "0", "Start": "20.000", "Num": "1", "Red": "1", "Green": "2", "Blue": "3"},
        {"Name": "", "Type": "4", "Start": "60.000", "End": "62.000", "Num": "-1"},
        {"Name": "", "Type": "0", "Start": "30.010", "Num": "-1"},
    ], comment="banger")
    ex = read_rekordbox_collection(rb)
    out = export([t], tmp_path / "x.xml", ExportOptions(existing=ex))
    tr = ET.parse(out).getroot().find("COLLECTION/TRACK")
    marks = tr.findall("POSITION_MARK")
    hot = {m.get("Num"): m for m in marks if m.get("Num") != "-1"}
    assert hot["1"].get("Name") == "my drop" and hot["1"].get("Start") == "20.000"   # DJ's pad B kept exactly
    assert hot["0"].get("Name") == "Intro"                                          # our A still added
    assert hot["2"].get("Name") == "Drop 1"                                         # our B moved to free pad C
    assert any(m.get("Type") == "4" and m.get("End") == "62.000" for m in marks)    # loop kept
    mem_starts = [m.get("Start") for m in marks if m.get("Num") == "-1" and m.get("Type") == "0"]
    assert "30.010" in mem_starts and "30.000" not in mem_starts                    # no near-duplicate memory cue
    assert tr.get("Comments") == "banger [Energy 7 | 8A]"


def test_comment_tag_not_duplicated():
    from cueforge.rekordbox_xml import _comment, ExportOptions as EO
    class T:
        energy = 7
        camelot = "8A"
    assert _comment(T, EO(), "banger [Energy 5 | 3A]") == "banger [Energy 7 | 8A]"
    assert _comment(T, EO(), "Energy 6 | 7B") == "Energy 7 | 8A"


def test_reexport_updates_our_own_cues(tmp_path):
    """Cues CueForge exported earlier (now inside rekordbox) are replaced on re-export; the DJ's are kept."""
    from cueforge.rekordbox_xml import read_rekordbox_collection
    t = make_track(tmp_path)
    out = tmp_path / "cf.xml"
    export([t], out, ExportOptions())
    first = ET.parse(out).getroot().find("COLLECTION/TRACK")
    rb_marks = [dict(m.attrib) for m in first.findall("POSITION_MARK")]
    rb_marks.append({"Name": "mine", "Type": "0", "Start": "100.000", "Num": "7", "Red": "0", "Green": "0", "Blue": "0"})
    rb = _rb_collection(tmp_path, t, rb_marks)
    t.cues[1].time = 9.0          # user moved Drop 1 in CueForge
    export([t], out, ExportOptions(existing=read_rekordbox_collection(rb)), merge=True)
    tr = ET.parse(out).getroot().find("COLLECTION/TRACK")
    hot = {m.get("Num"): m for m in tr.findall("POSITION_MARK") if m.get("Num") != "-1"}
    assert hot["1"].get("Start") == "9.000" and hot["1"].get("Name") == "Drop 1"
    assert hot["7"].get("Name") == "mine"
    assert len([m for m in tr.findall("POSITION_MARK") if m.get("Num") == "1"]) == 1


def test_protected_pads_never_double_booked(tmp_path):
    from cueforge.rekordbox_xml import read_rekordbox_collection
    t = make_track(tmp_path)
    t.cues = [Cue(float(i * 10), f"c{i}", "#E62828", "drop" if i % 2 else "break", i) for i in range(8)]
    t.cues[0].kind = "intro"
    rb = _rb_collection(tmp_path, t, [{"Name": "a", "Type": "0", "Start": "1.000", "Num": "0"},
                                      {"Name": "b", "Type": "0", "Start": "2.000", "Num": "1"},
                                      {"Name": "loop", "Type": "4", "Start": "3.000", "End": "4.000", "Num": "5"}])
    out = export([t], tmp_path / "x.xml", ExportOptions(existing=read_rekordbox_collection(rb), memory_cues=False))
    nums = [m.get("Num") for m in ET.parse(out).getroot().find("COLLECTION/TRACK").findall("POSITION_MARK")]
    assert sorted(nums) == [str(i) for i in range(8)]          # every pad used exactly once
    names = {m.get("Num"): m.get("Name") for m in ET.parse(out).getroot().find("COLLECTION/TRACK").findall("POSITION_MARK")}
    assert names["0"] == "a" and names["1"] == "b" and names["5"] == "loop"
    ours = [names[k] for k in ("2", "3", "4", "6", "7")]
    assert names["3"] == "c3" and names["7"] == "c7"            # ours keep their own pad where the DJ left it free
    assert "c0" in ours                                         # intro kept by priority (bumps a less important cue)


def test_dj_cues_survive_repeated_protected_exports(tmp_path):
    """Kept DJ cues are written into our XML too; a later export must still treat them as the DJ's."""
    from cueforge.rekordbox_xml import read_rekordbox_collection
    t = make_track(tmp_path)
    out = tmp_path / "cf.xml"
    dj = {"Name": "", "Type": "0", "Start": "5.661", "Num": "0", "Red": "255", "Green": "55", "Blue": "111"}
    rb = _rb_collection(tmp_path, t, [dj])
    for _ in range(3):
        export([t], out, ExportOptions(existing=read_rekordbox_collection(rb)), merge=True)
        tr = ET.parse(out).getroot().find("COLLECTION/TRACK")
        hot = {m.get("Num"): m for m in tr.findall("POSITION_MARK") if m.get("Num") != "-1"}
        assert hot["0"].get("Start") == "5.661" and hot["0"].get("Name") == ""
        # simulate rekordbox after import: it now holds the DJ cue + our cues
        rb = _rb_collection(tmp_path, t, [dict(m.attrib) for m in tr.findall("POSITION_MARK")])


def test_no_duplicate_of_dj_cue(tmp_path):
    from cueforge.rekordbox_xml import read_rekordbox_collection
    t = make_track(tmp_path)  # our Drop 1 at 7.742
    rb = _rb_collection(tmp_path, t, [{"Name": "", "Type": "0", "Start": "7.745", "Num": "3"}])
    out = export([t], tmp_path / "x.xml", ExportOptions(existing=read_rekordbox_collection(rb), memory_cues=False))
    names = [m.get("Name") for m in ET.parse(out).getroot().find("COLLECTION/TRACK").findall("POSITION_MARK")]
    assert "Drop 1" not in names and "Intro" in names
