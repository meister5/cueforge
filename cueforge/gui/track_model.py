"""Table model for the track list."""
from __future__ import annotations

from PySide6.QtCore import QAbstractTableModel, QModelIndex, QSortFilterProxyModel, Qt
from PySide6.QtGui import QColor, QFont

from ..library import Track
from . import theme

COLUMNS = ["", "Title", "Artist", "BPM", "Key", "Energy", "Cues", "Vocals in/out", "Time", "Analysis", "Status"]
C_ICON, C_TITLE, C_ARTIST, C_BPM, C_KEY, C_ENERGY, C_CUES, C_VOX, C_TIME, C_SOURCE, C_STATUS = range(len(COLUMNS))


def vox_text(t) -> str:
    if not t.analyzed:
        return ""
    vin, vout = t.mix_vocals()
    if vin is None and vout is None:
        return ""
    w = lambda v: "—" if v is None else ("🎤 Vox" if v else "Inst")  # noqa: E731
    return f"{w(vin)} → {w(vout)}"

STATUS_COLORS = {
    "Reviewed": theme.OK, "Edited": theme.ACCENT2, "Analyzed": theme.TEXT, "Check grid": theme.WARN,
    "Not analyzed": theme.MUTED, "Error": theme.ERR, "Analyzing…": theme.ACCENT, "Queued": theme.MUTED,
}

# Camelot wheel colours (approximate Mixed In Key style)
CAMELOT_HUE = {i: (i - 1) * 30 for i in range(1, 13)}


def camelot_color(c: str) -> QColor | None:
    try:
        n = int(c[:-1])
    except ValueError:
        return None
    col = QColor.fromHsv((CAMELOT_HUE[n] + 140) % 360, 150 if c.endswith("A") else 110, 235)
    return col


class TrackModel(QAbstractTableModel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.tracks: list[Track] = []
        self.status_override: dict[int, str] = {}   # id(track) -> 'Analyzing…' / 'Queued'
        self._bold = QFont()
        self._bold.setBold(True)

    def set_tracks(self, tracks: list[Track]) -> None:
        self.beginResetModel()
        self.tracks = tracks
        self.status_override.clear()
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.tracks)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(COLUMNS)

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if orientation == Qt.Horizontal and role == Qt.DisplayRole:
            return COLUMNS[section]
        if orientation == Qt.Horizontal and role == Qt.TextAlignmentRole and section in (C_BPM, C_KEY, C_ENERGY, C_CUES, C_TIME):
            return int(Qt.AlignCenter)
        return None

    def status(self, t: Track) -> str:
        return self.status_override.get(id(t)) or t.status

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return None
        t = self.tracks[index.row()]
        c = index.column()
        if role == Qt.DisplayRole:
            if c == C_ICON:
                return "●"
            if c == C_TITLE:
                return t.title
            if c == C_ARTIST:
                return t.artist
            if c == C_BPM:
                return (f"{t.bpm:.2f}".rstrip("0").rstrip(".") + ("~" if t.grid and t.grid.variable else "")) if t.analyzed else ""
            if c == C_KEY:
                return f"{t.camelot}  {t.key}" if t.analyzed and t.key else ""
            if c == C_ENERGY:
                return str(t.energy) if t.analyzed and t.energy else ""
            if c == C_CUES:
                return f"{len(t.hot_cues())}" if t.analyzed else ""
            if c == C_VOX:
                return vox_text(t)
            if c == C_TIME:
                d = t.duration
                return f"{int(d // 60)}:{int(d % 60):02d}" if d else ""
            if c == C_STATUS:
                return self.status(t)
            if c == C_SOURCE:
                if not t.analyzed:
                    return ""
                return ("rekordbox" + (" ✎" if t.grid_edited else "")) if t.source == "rekordbox" else "CueForge"
        elif role == Qt.ToolTipRole:
            if c == C_SOURCE and t.analyzed:
                if t.source == "rekordbox":
                    ph = "phrases" if t.rb and t.rb.get("phrases") else "no phrase analysis (cues from CueForge)"
                    return f"Grid, BPM and key from rekordbox; cues from rekordbox {ph}" + (
                        "\nYou edited the grid — your grid will be exported." if t.grid_edited else "")
                return "Analyzed by CueForge (track not found in your rekordbox library)"
            if c == C_STATUS and t.error:
                return t.error
            if c == C_VOX:
                return ("Vocals (rekordbox vocal detection) while mixing in (Mix In → chorus/drop) and while mixing out\n"
                        "(Mix Out → Out). Pair a track that ends on vocals with one that starts instrumental.\n"
                        "Shown in the Phrasing cue style for tracks rekordbox has analyzed.")
            if c == C_TITLE:
                return str(t.path)
            if c == C_BPM and t.grid is not None:
                g = t.grid
                return f"Grid confidence {g.confidence:.0%}" + (" — variable tempo" if g.variable else "")
            if c == C_KEY and t.analyzed:
                return f"Key confidence {t.key_conf:.0%}"
        elif role == Qt.ForegroundRole:
            st = self.status(t)
            if c in (C_ICON, C_STATUS):
                return QColor(STATUS_COLORS.get(st, theme.TEXT))
            if c == C_KEY and t.camelot:
                return camelot_color(t.camelot)
            if c == C_ARTIST:
                return QColor(theme.MUTED)
            if c == C_SOURCE:
                return QColor(theme.ACCENT2 if t.source == "rekordbox" else theme.MUTED)
            if c == C_VOX:
                return QColor("#4da3ff")
        elif role == Qt.TextAlignmentRole:
            if c in (C_ICON, C_BPM, C_KEY, C_ENERGY, C_CUES, C_VOX, C_TIME, C_SOURCE):
                return int(Qt.AlignCenter)
            return int(Qt.AlignVCenter | Qt.AlignLeft)
        elif role == Qt.UserRole:  # sort key
            if c == C_BPM:
                return t.bpm
            if c == C_ENERGY:
                return t.energy
            if c == C_CUES:
                return len(t.hot_cues())
            if c == C_TIME:
                return t.duration
            if c == C_KEY:
                cm = t.camelot
                return (int(cm[:-1]) * 2 + (cm[-1] == "B")) if cm else 99
            if c == C_ICON:
                return self.status(t)
            v = self.data(index, Qt.DisplayRole)
            return (v or "").lower()
        return None

    def refresh_track(self, t: Track) -> None:
        try:
            r = self.tracks.index(t)
        except ValueError:
            return
        self.dataChanged.emit(self.index(r, 0), self.index(r, len(COLUMNS) - 1))

    def refresh_all(self) -> None:
        if self.tracks:
            self.dataChanged.emit(self.index(0, 0), self.index(len(self.tracks) - 1, len(COLUMNS) - 1))


class TrackFilter(QSortFilterProxyModel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.text = ""
        self.only = "all"   # all / review / unreviewed / errors
        self.setSortRole(Qt.UserRole)
        self.setDynamicSortFilter(False)

    def set_text(self, s: str) -> None:
        self.text = s.lower().strip()
        self.invalidateFilter()

    def set_only(self, mode: str) -> None:
        self.only = mode
        self.invalidateFilter()

    def filterAcceptsRow(self, row, parent):
        m: TrackModel = self.sourceModel()
        t = m.tracks[row]
        if self.only == "review" and not (t.analyzed and t.needs_review and not t.reviewed):
            return False
        if self.only == "unreviewed" and t.reviewed:
            return False
        if self.only == "errors" and not t.error:
            return False
        if self.only == "pending" and t.analyzed:
            return False
        if not self.text:
            return True
        hay = f"{t.title} {t.artist} {t.path.name} {t.key} {t.camelot} {t.bpm:.0f}".lower()
        return all(w in hay for w in self.text.split())
