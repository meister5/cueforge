"""Optional review screen before export: see every track's pads, nudge a cue by a bar, skip a track."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QDialog, QDialogButtonBox, QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
                               QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout, QAbstractItemView)

PADS = "ABCDEFGH"


def nudge_bars(track, cue, bars: int) -> bool:
    """Move a cue by whole bars on the track's beat grid (a loop keeps its length). False if it would leave the track."""
    g = track.grid
    if g is None:
        return False
    beats = np.asarray(g.beat_times(track.duration))
    if len(beats) < 8:
        return False
    i = int(np.argmin(np.abs(beats - cue.time))) + 4 * bars
    if i < 0 or i >= len(beats):
        return False
    cue.time = round(float(beats[i]), 4)
    track.edited = True
    return True


class ReviewDialog(QDialog):
    def __init__(self, tracks: list, settings, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Review cues before export")
        self.resize(900, 560)
        self.tracks = tracks
        self.skipped: set[int] = set()
        self.changed: set[int] = set()
        lay = QVBoxLayout(self)
        hint = QLabel("Check the pads, nudge a cue a bar either way, or skip a track. Tracks you don't touch export "
                      "as they are. (Turn this screen off in the export window.)")
        hint.setWordWrap(True)
        hint.setObjectName("muted")
        lay.addWidget(hint)
        row = QHBoxLayout()
        self.list = QListWidget()
        for t in tracks:
            QListWidgetItem(f"{t.artist} – {t.title}" if t.artist else t.title, self.list)
        self.list.currentRowChanged.connect(self._show)
        row.addWidget(self.list, 2)
        right = QVBoxLayout()
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Pad", "Name", "Time", "Bar"])
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setStretchLastSection(True)
        right.addWidget(self.table, 1)
        btns = QHBoxLayout()
        self.b_back = QPushButton("◀ 1 bar earlier")
        self.b_fwd = QPushButton("1 bar later ▶")
        self.b_back.clicked.connect(lambda: self._nudge(-1))
        self.b_fwd.clicked.connect(lambda: self._nudge(1))
        self.skip = QCheckBox("Skip this track")
        self.skip.toggled.connect(self._skip)
        btns.addWidget(self.b_back)
        btns.addWidget(self.b_fwd)
        btns.addStretch(1)
        btns.addWidget(self.skip)
        right.addLayout(btns)
        row.addLayout(right, 3)
        lay.addLayout(row, 1)
        bb = QDialogButtonBox()
        ok = bb.addButton("Export", QDialogButtonBox.AcceptRole)
        ok.setObjectName("primary")
        bb.addButton(QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        if tracks:
            self.list.setCurrentRow(0)

    def _cur(self):
        i = self.list.currentRow()
        return (i, self.tracks[i]) if 0 <= i < len(self.tracks) else (None, None)

    def _pads(self, t):
        return sorted([c for c in t.cues if c.slot >= 0], key=lambda c: c.slot)

    def _show(self, _row: int, keep: int | None = None):
        i, t = self._cur()
        if t is None:
            return
        self.skip.blockSignals(True)
        self.skip.setChecked(i in self.skipped)
        self.skip.blockSignals(False)
        pads = self._pads(t)
        bl = 4 * 60.0 / t.bpm if t.bpm else 0
        anchor = t.grid.anchor if t.grid else 0.0
        self.table.setRowCount(len(pads))
        for r, c in enumerate(pads):
            bar = f"{(c.time - anchor) / bl + 1:.1f}" if bl else ""
            name = c.name + (f"  (loop {round(c.length / bl)} bars)" if c.is_loop and bl else "")
            for col, v in enumerate((PADS[c.slot], name, f"{int(c.time // 60)}:{c.time % 60:05.2f}", bar)):
                it = QTableWidgetItem(v)
                if col == 0:
                    it.setTextAlignment(Qt.AlignCenter)
                self.table.setItem(r, col, it)
        if keep is not None and keep < len(pads):
            self.table.selectRow(keep)

    def _nudge(self, bars: int):
        i, t = self._cur()
        r = self.table.currentRow()
        pads = self._pads(t) if t is not None else []
        if t is None or not (0 <= r < len(pads)):
            return
        if nudge_bars(t, pads[r], bars):
            self.changed.add(i)
            self._show(i, keep=r)

    def _skip(self, on: bool):
        i, _ = self._cur()
        if i is None:
            return
        (self.skipped.add if on else self.skipped.discard)(i)
        item = self.list.item(i)
        f = item.font()
        f.setStrikeOut(on)
        item.setFont(f)

    def accepted_tracks(self) -> list:
        for i in self.changed:
            try:
                self.tracks[i].save()
            except Exception:
                pass
        return [t for i, t in enumerate(self.tracks) if i not in self.skipped]
