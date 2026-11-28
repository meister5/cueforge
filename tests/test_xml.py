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
    out = export([t], tmp_path / "x.xml", ExportOptions(playlist_name="tech house"))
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
    assert tr.get("Tonality") == "" and tr.get("Comments") == ""
    assert tr.get("Rating") in ("153", "204")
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
