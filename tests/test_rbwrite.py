"""Direct write into rekordbox's master.db (against an in-memory fake of the pyrekordbox API)."""
import json
from pathlib import Path

import pytest

pytest.importorskip("pyrekordbox")
from pyrekordbox.masterdb import models  # noqa: E402

from cueforge import rbwrite  # noqa: E402
from cueforge.grid import Grid  # noqa: E402
from cueforge.library import Track  # noqa: E402
from cueforge.rekordbox_xml import ExportOptions  # noqa: E402
from cueforge.structure import Cue  # noqa: E402


class _Q:
    def __init__(self, items):
        self.items = list(items)

    def all(self):
        return list(self.items)

    def first(self):
        return self.items[0] if self.items else None


class _Session:
    def __init__(self):
        self.commits = 0

    def commit(self):
        self.commits += 1

    def rollback(self):
        pass


class FakeDB:
    def __init__(self, tmp, contents):
        self.db_directory = tmp
        (tmp / "master.db").write_bytes(b"db")
        self.contents = contents          # {path str: content}
        self.cues, self.ccs = [], []
        self.session = _Session()
        self._id = 1000

    def get_content(self, FolderPath):
        return _Q([c for p, c in self.contents.items() if p == FolderPath])

    def get_cue(self, ContentID):
        return _Q([c for c in self.cues if c.ContentID == ContentID])

    def get_content_cue(self, ContentID):
        return _Q([c for c in self.ccs if c.ContentID == ContentID])

    def generate_unused_id(self, table):
        self._id += 1
        return self._id

    def add(self, obj):
        (self.cues if isinstance(obj, models.DjmdCue) else self.ccs).append(obj)

    def delete(self, obj):
        self.cues.remove(obj)

    def close(self):
        pass


def _content(cid, uid):
    c = models.DjmdContent()
    c.ID, c.UUID = cid, uid
    return c


def _track(tmp, name="a.mp3"):
    p = tmp / name
    p.write_bytes(b"0" * 100)
    t = Track(path=p, size=100, mtime=p.stat().st_mtime)
    t.duration, t.grid, t.analyzed = 200.0, Grid(bpm=120.0, anchor=0.0), True
    t.source = "rekordbox"
    t.cues = [Cue(8.0, "Mix In -16", "#28E214", "mixin", 0), Cue(40.0, "Drop", "#E62828", "drop", 1),
              Cue(16.0, "Loop", "#19DAF0", "loop", 4, length=8.0), Cue(24.0, "Break", "#305AFF", "break")]
    return t


@pytest.fixture(autouse=True)
def _data_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(rbwrite, "data_dir", lambda: tmp_path / "data")


def test_pad_kinds_and_colours_match_rekordbox():
    assert rbwrite.PAD_KIND == (1, 2, 3, 5, 6, 7, 8, 9)
    assert rbwrite.color_index(0x28, 0xE2, 0x14) == 22 and rbwrite.color_index(0xE6, 0x28, 0x28) == 42
    assert rbwrite.color_index(0xB4, 0xBE, 0x04) == 30 and rbwrite.color_index(0xFF, 0xA0, 0x00) == 34
    row = rbwrite.mark_to_row({"Name": "Mix In", "Start": "46.128", "Num": "0", "Red": "40", "Green": "226", "Blue": "20"})
    assert (row["Kind"], row["InMsec"], row["InFrame"], row["OutMsec"], row["ColorTableIndex"]) == (1, 46128, 6919, -1, 22)
    loop = rbwrite.mark_to_row({"Name": "Loop", "Start": "61.488", "End": "69.168", "Num": "4", "Red": "25", "Green": "218", "Blue": "240"})
    assert (loop["Kind"], loop["OutMsec"], loop["OutFrame"]) == (6, 69168, 10375)


def test_writes_both_cue_tables_and_backs_up(tmp_path):
    t = _track(tmp_path)
    db = FakeDB(tmp_path, {str(t.path): _content("77", "uuid-77")})
    rep = rbwrite.write_cues([t], ExportOptions(decoder_compensation=False), protect_existing=False, db=db,
                             check_running=False)
    assert rep.written == 1 and rep.backup is not None and rep.backup.exists()
    hot = sorted((c.Kind, c.InMsec, c.Comment) for c in db.cues if c.Kind > 0)
    assert hot == [(1, 8000, "Mix In -16"), (2, 40000, "Drop"), (6, 16000, "Loop")]
    loop = next(c for c in db.cues if c.Kind == 6)
    assert loop.OutMsec == 24000
    assert sum(c.Kind == 0 for c in db.cues) == 4                       # every cue is also a memory cue
    cc = db.ccs[0]
    assert cc.ID == "uuid-77" and cc.rb_cue_count == len(db.cues)
    js = json.loads(cc.Cues)
    assert {d["ID"] for d in js} == {c.ID for c in db.cues} and js[0]["created_at"].endswith("+00:00")
    assert db.session.commits == 1


def test_rewrite_replaces_our_old_cues_but_keeps_the_djs(tmp_path):
    t = _track(tmp_path)
    db = FakeDB(tmp_path, {str(t.path): _content("77", "uuid-77")})
    rbwrite.write_cues([t], ExportOptions(decoder_compensation=False), protect_existing=True, db=db, check_running=False)
    # the DJ adds their own hot cue on pad H in rekordbox
    mine = models.DjmdCue(ID="5", ContentID="77", InMsec=150000, OutMsec=-1, Kind=9, Comment="my vox chop")
    db.cues.append(mine)
    t.cues[1].time = 44.0                                                  # CueForge moves its drop
    rbwrite.write_cues([t], ExportOptions(decoder_compensation=False), protect_existing=True, db=db, check_running=False)
    hot = {c.Kind: (c.InMsec, c.Comment) for c in db.cues if c.Kind > 0}
    assert hot[2] == (44000, "Drop") and hot[9] == (150000, "my vox chop")
    assert sum(1 for c in db.cues if c.Kind == 2) == 1                     # old drop row gone, not duplicated


def test_tracks_not_in_rekordbox_are_reported(tmp_path):
    t = _track(tmp_path)
    db = FakeDB(tmp_path, {})
    rep = rbwrite.write_cues([t], ExportOptions(), db=db, check_running=False)
    assert rep.written == 0 and rep.not_in_rekordbox == ["a.mp3"] and db.session.commits == 0


def test_refuses_while_rekordbox_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(rbwrite, "_rekordbox_running", lambda: True)
    with pytest.raises(rbwrite.RekordboxRunning):
        rbwrite.write_cues([_track(tmp_path)], ExportOptions(), db=FakeDB(tmp_path, {}))


def test_old_backups_are_pruned(tmp_path):
    d = tmp_path / "bk"
    d.mkdir()
    for i in range(15):
        (d / f"master_20260101_0000{i:02d}.db").write_bytes(b"x")
    (tmp_path / "master.db").write_bytes(b"db")
    rbwrite.backup_master_db(tmp_path, d)
    assert len(list(d.glob("master_*.db"))) == rbwrite.KEEP_BACKUPS


def test_review_nudge_moves_a_cue_by_whole_bars(tmp_path):
    from cueforge.gui.review import nudge_bars
    t = _track(tmp_path)
    drop = next(c for c in t.cues if c.slot == 1)
    assert nudge_bars(t, drop, -1) and drop.time == 38.0 and t.edited          # 120 BPM: a bar is 2 s
    assert nudge_bars(t, drop, 2) and drop.time == 42.0
    assert not nudge_bars(t, drop, -1000)


def test_review_dialog_skips_and_nudges(tmp_path, qtbot=None):
    pytest.importorskip("PySide6")
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from cueforge.gui.review import ReviewDialog
    a, b = _track(tmp_path, "a.mp3"), _track(tmp_path, "b.mp3")
    dlg = ReviewDialog([a, b], None)
    dlg.table.selectRow(1)                                    # pad B (Drop)
    dlg._nudge(1)
    dlg.list.setCurrentRow(1)
    dlg.skip.setChecked(True)
    assert next(c for c in a.cues if c.slot == 1).time == 42.0
    assert dlg.accepted_tracks() == [a]
    app.processEvents()


def test_cues_from_an_earlier_xml_import_are_replaced_not_protected(tmp_path):
    """Before direct writing, CueForge's cues reached rekordbox through XML imports: no ledger knows them, but their
    names do. They're replaced; the DJ's unnamed pad stays."""
    t = _track(tmp_path)
    db = FakeDB(tmp_path, {str(t.path): _content("77", "uuid-77")})
    db.cues += [models.DjmdCue(ID="1", ContentID="77", InMsec=6000, OutMsec=-1, Kind=1, Comment="Mix In -16 · Vox"),
                models.DjmdCue(ID="2", ContentID="77", InMsec=90000, OutMsec=-1, Kind=3, Comment="Mix Out -16 · Inst"),
                models.DjmdCue(ID="3", ContentID="77", InMsec=120000, OutMsec=-1, Kind=8, Comment="")]
    rbwrite.write_cues([t], ExportOptions(decoder_compensation=False), protect_existing=True, db=db, check_running=False)
    hot = {c.Kind: (c.InMsec, c.Comment) for c in db.cues if c.Kind > 0}
    assert hot[1] == (8000, "Mix In -16") and 3 not in hot          # old CueForge pads gone, new ones in place
    assert hot[8] == (120000, "")                                    # the DJ's own unnamed pad G is untouched
    assert rbwrite.looks_like_cueforge("Drop 2") and rbwrite.looks_like_cueforge("Out Loop")
    assert not rbwrite.looks_like_cueforge("") and not rbwrite.looks_like_cueforge("vox chop")
