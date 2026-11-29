"""Write CueForge's cues straight into rekordbox's library (master.db) - no XML import step.

rekordbox 6/7 keeps every track's cues twice: one row per cue in ``djmdCue``, and a JSON copy of those rows in
``contentCue`` (one row per track). Both are written here, in the exact format rekordbox's own XML import
produces. Before anything is written:

* rekordbox must be closed (pyrekordbox refuses to commit otherwise, and so do we),
* master.db is copied to a timestamped backup (the last 10 are kept).

Cue positions come from the XML exporter (``rekordbox_xml.build_tree``), so a direct write and an XML import put
every cue in exactly the same place, with the same "keep the cues I made myself" rules.
"""
from __future__ import annotations

import datetime as _dt
import json
import shutil
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from .library import Track
from .paths import data_dir
from .rekordbox_xml import ExportOptions, _norm, build_tree

# rekordbox's hot cue colour table (ColorTableIndex -> RGB), from Deep Symmetry's beat-link
RB_PALETTE: dict[int, tuple[int, int, int]] = {
    0x01: (0x30, 0x5A, 0xFF), 0x02: (0x50, 0x73, 0xFF), 0x03: (0x50, 0x8C, 0xFF), 0x04: (0x50, 0xA0, 0xFF),
    0x05: (0x50, 0xB4, 0xFF), 0x06: (0x50, 0xB0, 0xF2), 0x07: (0x50, 0xAE, 0xE8), 0x08: (0x45, 0xAC, 0xDB),
    0x09: (0x00, 0xE0, 0xFF), 0x0A: (0x19, 0xDA, 0xF0), 0x0B: (0x32, 0xD2, 0xE6), 0x0C: (0x21, 0xB4, 0xB9),
    0x0D: (0x20, 0xAA, 0xA0), 0x0E: (0x1F, 0xA3, 0x92), 0x0F: (0x19, 0xA0, 0x8C), 0x10: (0x14, 0xA5, 0x84),
    0x11: (0x14, 0xAA, 0x7D), 0x12: (0x10, 0xB1, 0x76), 0x13: (0x30, 0xD2, 0x6E), 0x14: (0x37, 0xDE, 0x5A),
    0x15: (0x3C, 0xEB, 0x50), 0x16: (0x28, 0xE2, 0x14), 0x17: (0x7D, 0xC1, 0x3D), 0x18: (0x8C, 0xC8, 0x32),
    0x19: (0x9B, 0xD7, 0x23), 0x1A: (0xA5, 0xE1, 0x16), 0x1B: (0xA5, 0xDC, 0x0A), 0x1C: (0xAA, 0xD2, 0x08),
    0x1D: (0xB4, 0xC8, 0x05), 0x1E: (0xB4, 0xBE, 0x04), 0x1F: (0xBA, 0xB4, 0x04), 0x20: (0xC3, 0xAF, 0x04),
    0x21: (0xE1, 0xAA, 0x00), 0x22: (0xFF, 0xA0, 0x00), 0x23: (0xFF, 0x96, 0x00), 0x24: (0xFF, 0x8C, 0x00),
    0x25: (0xFF, 0x75, 0x00), 0x26: (0xE0, 0x64, 0x1B), 0x27: (0xE0, 0x46, 0x1E), 0x28: (0xE0, 0x30, 0x1E),
    0x29: (0xE0, 0x28, 0x23), 0x2A: (0xE6, 0x28, 0x28), 0x2B: (0xFF, 0x37, 0x6F), 0x2C: (0xFF, 0x2D, 0x6F),
    0x2D: (0xFF, 0x12, 0x7B), 0x2E: (0xF5, 0x1E, 0x8C), 0x2F: (0xEB, 0x2D, 0xA0), 0x30: (0xE6, 0x37, 0xB4),
    0x31: (0xDE, 0x44, 0xCF), 0x32: (0xDE, 0x44, 0x8D), 0x33: (0xE6, 0x30, 0xB4), 0x34: (0xE6, 0x19, 0xDC),
    0x35: (0xE6, 0x00, 0xFF), 0x36: (0xDC, 0x00, 0xFF), 0x37: (0xCC, 0x00, 0xFF), 0x38: (0xB4, 0x32, 0xFF),
    0x39: (0xB9, 0x3C, 0xFF), 0x3A: (0xC5, 0x42, 0xFF), 0x3B: (0xAA, 0x5A, 0xFF), 0x3C: (0xAA, 0x72, 0xFF),
    0x3D: (0x82, 0x72, 0xFF), 0x3E: (0x64, 0x73, 0xFF),
}
PAD_KIND = (1, 2, 3, 5, 6, 7, 8, 9)          # djmdCue.Kind of hot cue pads A-H (rekordbox skips 4); memory cue = 0
FRAMES_PER_S = 150                            # djmdCue.InFrame / OutFrame unit
KEEP_BACKUPS = 10


class RekordboxRunning(RuntimeError):
    pass


def color_index(r: int, g: int, b: int) -> int:
    """Nearest rekordbox hot cue colour."""
    return min(RB_PALETTE, key=lambda k: sum((x - y) ** 2 for x, y in zip(RB_PALETTE[k], (r, g, b))))


def kind_to_num(kind: int) -> int:
    return PAD_KIND.index(kind) if kind in PAD_KIND else -1


def mark_to_row(mark: dict) -> dict:
    """A POSITION_MARK dict (as the XML exporter makes it) -> djmdCue column values (no IDs/timestamps)."""
    num = int(mark.get("Num", "-1"))
    start = float(mark["Start"])
    end = float(mark["End"]) if mark.get("End") else None
    in_ms = int(round(start * 1000))
    out_ms = int(round(end * 1000)) if end is not None else -1
    if num >= 0:
        kind = PAD_KIND[num]
        cti = color_index(int(mark.get("Red", 0)), int(mark.get("Green", 0)), int(mark.get("Blue", 0)))
    else:
        kind, cti = 0, 0
    return {
        "InMsec": in_ms, "InFrame": in_ms * FRAMES_PER_S // 1000, "InMpegFrame": 0, "InMpegAbs": 0,
        "OutMsec": out_ms, "OutFrame": out_ms * FRAMES_PER_S // 1000 if out_ms >= 0 else 0,
        "OutMpegFrame": 0, "OutMpegAbs": 0,
        "Kind": kind, "Color": 255, "ColorTableIndex": cti, "ActiveLoop": 0, "Comment": mark.get("Name", ""),
        "BeatLoopSize": 0, "CueMicrosec": 0,
    }


def row_to_mark(row) -> dict:
    """An existing djmdCue row -> POSITION_MARK dict, so the exporter's keep-the-DJ's-cues rules apply."""
    m = {"Name": row.Comment or "", "Type": "0", "Start": f"{(row.InMsec or 0) / 1000:.3f}",
         "Num": str(kind_to_num(row.Kind or 0)) if (row.Kind or 0) > 0 else "-1"}
    if (row.OutMsec or -1) > 0:
        m["Type"] = "4"
        m["End"] = f"{row.OutMsec / 1000:.3f}"
    return m


def _iso_utc(t: _dt.datetime) -> str:
    return t.astimezone(_dt.timezone.utc).isoformat(timespec="milliseconds")


def content_cue_json(rows: list[dict]) -> str:
    """contentCue.Cues: the track's djmdCue rows as JSON, in rekordbox's key order."""
    keys = ("ID", "ContentID", "ContentUUID", "InMsec", "InFrame", "InMpegFrame", "InMpegAbs", "OutMsec",
            "OutFrame", "OutMpegFrame", "OutMpegAbs", "Kind", "Color", "ColorTableIndex", "ActiveLoop", "Comment",
            "BeatLoopSize", "CueMicrosec", "UUID", "created_at", "updated_at")
    out = []
    for r in rows:
        d = {k: r.get(k) for k in keys}
        for k in ("created_at", "updated_at"):
            if isinstance(d[k], _dt.datetime):
                d[k] = _iso_utc(d[k])
        out.append(d)
    return json.dumps(out, ensure_ascii=False, separators=(",", ":"))


_OURS = {"intro", "drop", "break", "build", "outro", "verse", "chorus", "bridge", "mix in", "mix out", "out",
         "loop", "out loop", "in", "breakdown", "up", "down"}


def looks_like_cueforge(name: str, labels: set[str] | None = None) -> bool:
    """A cue CueForge wrote earlier (e.g. through an XML import, before it kept a ledger): its names follow
    CueForge's scheme - "Mix In -16 · Vox", "Drop 2", "Out Loop". The DJ's own cues are usually unnamed or
    named in their own words, and those stay protected."""
    import re
    base = (name or "").split(" · ")[0].strip()
    base = re.sub(r"\s+-\d+$", "", base)          # "Mix In -16"
    base = re.sub(r"\s+\d+$", "", base).lower()    # "Drop 2", "Verse 1"
    return bool(base) and (base in _OURS or base in {x.lower() for x in (labels or set())})


def _ledger_path() -> Path:
    return data_dir() / "rekordbox_db_ledger.json"


def _load_ledger() -> dict:
    try:
        return json.loads(_ledger_path().read_text(encoding="utf-8"))
    except Exception:
        return {}


def backup_master_db(db_dir: Path, backup_dir: Path | None = None) -> Path:
    src = Path(db_dir) / "master.db"
    bdir = backup_dir or (data_dir() / "rekordbox_backups")
    bdir.mkdir(parents=True, exist_ok=True)
    dst = bdir / f"master_{_dt.datetime.now():%Y%m%d_%H%M%S}.db"
    shutil.copy2(src, dst)
    olds = sorted(bdir.glob("master_*.db"))
    for p in olds[:-KEEP_BACKUPS]:
        p.unlink(missing_ok=True)
    return dst


@dataclass
class WriteReport:
    written: int = 0
    cues: int = 0
    not_in_rekordbox: list[str] = field(default_factory=list)
    backup: Path | None = None


def _rekordbox_running() -> bool:
    try:
        from pyrekordbox.utils import get_rekordbox_pid
        return bool(get_rekordbox_pid())
    except Exception:
        return False


def write_cues(tracks: list[Track], opts: ExportOptions, protect_existing: bool = True, db=None,
               backup: bool = True, check_running: bool = True) -> WriteReport:
    """Replace the cues of `tracks` in rekordbox's library. Tracks rekordbox doesn't have are reported, not added."""
    if check_running and _rekordbox_running():
        raise RekordboxRunning("Close rekordbox first - it overwrites its library on exit.")
    own_db = db is None
    if own_db:
        from pyrekordbox.masterdb import MasterDatabase
        db = MasterDatabase()
    from pyrekordbox.masterdb import models

    rep = WriteReport()
    labels: set[str] = set()                       # extra CueForge label names (custom cue type labels)
    try:
        if backup:
            rep.backup = backup_master_db(Path(db.db_directory))
        found: list[tuple[Track, object, list]] = []
        existing: dict[str, dict] = {}
        for t in tracks:
            content = db.get_content(FolderPath=str(t.path)).first()
            if content is None:
                rep.not_in_rekordbox.append(t.path.name)
                continue
            rows = list(db.get_cue(ContentID=content.ID).all())
            found.append((t, content, rows))
            if protect_existing:
                existing[_norm(t.path)] = {"marks": [row_to_mark(r) for r in rows
                                                     if not looks_like_cueforge(r.Comment or "", labels)]}
        ledger = _load_ledger()
        written: dict[str, list[dict]] = {}
        o = ExportOptions(**{**opts.__dict__, "existing": existing if protect_existing else None})
        build_tree([t for t, _, _ in found], o, previous=ledger, written=written)
        now = _dt.datetime.now()
        for t, content, rows in found:
            mine = written.get(_norm(t.path), [])
            keep_marks = []
            if protect_existing:
                prev = ledger.get(_norm(t.path), [])
                from .rekordbox_xml import _same_mark
                keep_marks = [row_to_mark(r) for r in rows if not any(_same_mark(row_to_mark(r), p) for p in prev)
                              and not looks_like_cueforge(r.Comment or "", labels)]
            kept_rows = [r for r in rows if any(_same_mark_row(r, m) for m in keep_marks)]
            for r in rows:
                if r not in kept_rows:
                    db.delete(r)
            final: list[dict] = [_row_dict(r) for r in kept_rows]
            for m in mine:
                vals = mark_to_row(m)
                row = models.DjmdCue(ID=str(db.generate_unused_id(models.DjmdCue)), ContentID=content.ID,
                                     ContentUUID=content.UUID, UUID=str(uuid.uuid4()), rb_data_status=0,
                                     rb_local_data_status=0, rb_local_deleted=0, rb_local_synced=0,
                                     created_at=now, updated_at=now, **vals)
                db.add(row)
                final.append({**vals, "ID": row.ID, "ContentID": content.ID, "ContentUUID": content.UUID,
                              "UUID": row.UUID, "created_at": now, "updated_at": now})
                rep.cues += 1
            final.sort(key=lambda d: (d["Kind"] > 0, d["Kind"], d["InMsec"]))
            cc = db.get_content_cue(ContentID=content.ID).first()
            js = content_cue_json(final)
            if cc is None:
                db.add(models.ContentCue(ID=content.UUID, ContentID=content.ID, Cues=js, rb_cue_count=len(final),
                                         UUID=str(uuid.uuid4()), rb_data_status=0, rb_local_data_status=0,
                                         rb_local_deleted=0, rb_local_synced=0, created_at=now, updated_at=now))
            else:
                cc.Cues, cc.rb_cue_count, cc.updated_at = js, len(final), now
            rep.written += 1
        if found:
            if check_running:
                db.commit()
            else:
                db.session.commit()
            ledger.update(written)
            _ledger_path().parent.mkdir(parents=True, exist_ok=True)
            _ledger_path().write_text(json.dumps(ledger, ensure_ascii=False), encoding="utf-8")
    except Exception:
        try:
            db.session.rollback()
        except Exception:
            pass
        raise
    finally:
        if own_db:
            db.close()
    return rep


def _same_mark_row(row, mark: dict) -> bool:
    m = row_to_mark(row)
    return m.get("Num") == mark.get("Num") and m.get("Start") == mark.get("Start")


def _row_dict(r) -> dict:
    cols = ("ID", "ContentID", "ContentUUID", "InMsec", "InFrame", "InMpegFrame", "InMpegAbs", "OutMsec", "OutFrame",
            "OutMpegFrame", "OutMpegAbs", "Kind", "Color", "ColorTableIndex", "ActiveLoop", "Comment", "BeatLoopSize",
            "CueMicrosec", "UUID", "created_at", "updated_at")
    return {k: getattr(r, k, None) for k in cols}
