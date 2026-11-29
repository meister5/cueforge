"""Track editor: waveforms, transport, hot cue pads, grid/key/energy controls and cue list."""
from __future__ import annotations

import copy

import numpy as np
from PySide6.QtCore import QSize, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QColor
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QFrame, QHBoxLayout, QHeaderView, QLabel, QMenu,
                               QPushButton, QSizePolicy, QSlider, QSpinBox, QDoubleSpinBox, QTableWidget,
                               QTableWidgetItem, QToolButton, QVBoxLayout, QWidget)

from ..features import ALL_KEYS, camelot, parse_key
from ..grid import Grid
from ..library import Track
from ..settings import AppSettings
from ..structure import COLORS, SLOT_LETTERS, Cue, bar_features, find_segments
from . import theme
from .dialogs import CueEditDialog
from .player import Player
from .waveform import _fmt, make_detail, make_overview


def bar_label(grid, duration: float, time: float) -> str:
    """'bar.beat' of the beat nearest to `time` (bar 1 = the grid's first downbeat); beats are 1-4."""
    bt = grid.beat_times(duration)
    downs = grid.downbeat_times(duration)
    if not len(bt) or not len(downs):
        return ""
    i = int(np.argmin(np.abs(bt - time)))
    d0 = int(np.argmin(np.abs(bt - downs[0])))
    k = i - d0
    return f"{k // 4 + 1}.{k % 4 + 1}"


def _contrast(c: str) -> str:
    q = QColor(c)
    return "#000000" if (0.299 * q.red() + 0.587 * q.green() + 0.114 * q.blue()) > 140 else "#ffffff"


class PadButton(QPushButton):
    rightClicked = Signal(int)

    def __init__(self, slot: int, parent=None):
        super().__init__(parent)
        self.slot = slot
        self.setMinimumSize(QSize(92, 40))
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setCursor(Qt.PointingHandCursor)
        self.set_cue(None)

    def set_cue(self, cue: Cue | None) -> None:
        L = SLOT_LETTERS[self.slot]
        if cue is None:
            self.setText(f"{L}\n—")
            self.setToolTip(f"Pad {L} is empty — click to set a hot cue at the playhead (Shift+{self.slot + 1})")
            self.setStyleSheet(f"QPushButton {{ background: {theme.PANEL2}; color: {theme.MUTED}; border: 1px dashed #3b4252;"
                               f" border-radius: 7px; font-weight: 600; }} QPushButton:hover {{ border-color: {theme.MUTED}; }}")
        else:
            fg = _contrast(cue.color)
            nm = ("↻ " if cue.is_loop else "") + cue.name
            name = nm if len(nm) <= 14 else nm[:13] + "…"
            self.setText(f"{L}\n{name}")
            self.setToolTip(f"{L}: {cue.name} @ {_fmt(cue.time)} — click to play from here ({self.slot + 1}), right-click for options")
            self.setStyleSheet(f"QPushButton {{ background: {cue.color}; color: {fg}; border: 1px solid #000; border-radius: 7px;"
                               f" font-weight: 700; }} QPushButton:hover {{ border: 2px solid white; }}")

    def mousePressEvent(self, ev):
        if ev.button() == Qt.RightButton:
            self.rightClicked.emit(self.slot)
            return
        super().mousePressEvent(ev)


class TrackEditor(QWidget):
    edited = Signal(object)          # track changed (save + refresh)
    reviewedNext = Signal()
    message = Signal(str)

    def __init__(self, player: Player, settings: AppSettings, parent=None):
        super().__init__(parent)
        self.player = player
        self.settings = settings
        self.track: Track | None = None
        self.locked = False   # analysis running on this track
        self._drag_start_state = None
        self._updating = False

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 8, 10, 8)
        root.setSpacing(6)

        # ---- header ----
        head = QHBoxLayout()
        self.title = QLabel("No track selected")
        self.title.setObjectName("h1")
        self.title.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.artist = QLabel("")
        self.artist.setObjectName("muted")
        tv = QVBoxLayout()
        tv.setSpacing(0)
        tv.addWidget(self.title)
        tv.addWidget(self.artist)
        head.addLayout(tv, 1)
        self.src = QLabel("")
        self.src.setStyleSheet(f"color: {theme.ACCENT2};")
        head.addWidget(self.src)
        self.warn = QLabel("")
        self.warn.setStyleSheet(f"color: {theme.WARN}; font-weight: 600;")
        head.addWidget(self.warn)
        self.reviewed_btn = QPushButton("✓ Reviewed")
        self.reviewed_btn.setCheckable(True)
        self.reviewed_btn.setToolTip("Mark this track as checked (Ctrl+Enter = mark and go to next)")
        self.reviewed_btn.toggled.connect(self._on_reviewed)
        head.addWidget(self.reviewed_btn)
        nxt = QPushButton("Next ▶")
        nxt.setToolTip("Mark reviewed and go to the next track (Ctrl+Enter)")
        nxt.clicked.connect(self.reviewedNext)
        head.addWidget(nxt)
        root.addLayout(head)

        # ---- controls row ----
        ctl = QHBoxLayout()
        ctl.setSpacing(6)
        ctl.addWidget(self._lbl("BPM"))
        self.bpm = QDoubleSpinBox()
        self.bpm.setRange(40, 250)
        self.bpm.setDecimals(2)
        self.bpm.setSingleStep(0.01)
        self.bpm.setKeyboardTracking(False)
        self.bpm.setFixedWidth(86)
        self.bpm.valueChanged.connect(self._on_bpm)
        ctl.addWidget(self.bpm)
        self.half = self._tool("÷2", "Halve tempo", lambda: self._scale_bpm(0.5))
        self.dbl = self._tool("×2", "Double tempo", lambda: self._scale_bpm(2.0))
        ctl.addWidget(self.half)
        ctl.addWidget(self.dbl)
        ctl.addSpacing(10)
        ctl.addWidget(self._lbl("Grid"))
        self.nudge_l = self._tool("◀ 5ms", "Move the whole grid (and cues) 5 ms earlier", lambda: self._nudge(-0.005))
        self.nudge_r = self._tool("5ms ▶", "Move the whole grid (and cues) 5 ms later", lambda: self._nudge(0.005))
        self.bar_l = self._tool("◀ Beat 1", "Make the previous beat the first beat of the bar", lambda: self._shift_downbeat(-1))
        self.bar_r = self._tool("Beat 1 ▶", "Make the next beat the first beat of the bar", lambda: self._shift_downbeat(1))
        self.set_here = self._tool("Set Beat 1 here", "Put the downbeat exactly at the playhead (moves grid lines, cues snap to the new grid)",
                                   self._set_downbeat_here)
        self.make_const = self._tool("Make constant tempo", "Replace the variable grid with a constant-tempo grid", self._make_constant)
        for w in (self.nudge_l, self.nudge_r, self.bar_l, self.bar_r, self.set_here, self.make_const):
            ctl.addWidget(w)
        ctl.addSpacing(10)
        ctl.addWidget(self._lbl("Key"))
        self.key = QComboBox()
        self.key.addItem("—", "")
        for k in sorted(ALL_KEYS, key=lambda k: (int(camelot(*parse_key(k))[:-1]), camelot(*parse_key(k))[-1])):
            self.key.addItem(f"{camelot(*parse_key(k))}  ·  {k}", k)
        self.key.setFixedWidth(110)
        self.key.currentIndexChanged.connect(self._on_key)
        ctl.addWidget(self.key)
        ctl.addWidget(self._lbl("Energy"))
        self.energy = QSpinBox()
        self.energy.setRange(0, 10)
        self.energy.setSpecialValueText("—")
        self.energy.setFixedWidth(56)
        self.energy.valueChanged.connect(self._on_energy)
        ctl.addWidget(self.energy)
        ctl.addStretch(1)
        self.redetect = self._tool("↻ Re-detect cues", "Throw away this track's cues and place them automatically again", self._redetect)
        ctl.addWidget(self.redetect)
        root.addLayout(ctl)

        # ---- waveforms + cue list ----
        mid = QHBoxLayout()
        wcol = QVBoxLayout()
        wcol.setSpacing(4)
        gpu = getattr(self.settings, "gpu_waveform", True)
        self.overview = make_overview(gpu)
        self.detail = make_detail(gpu)
        mode = getattr(self.settings, "waveform_colors", "3band")
        self.overview.set_color_mode(mode)
        self.detail.set_color_mode(mode)
        # GPU views: one position update per display refresh while playing (vsync-paced)
        self.detail.frameRequested.connect(self.update_position)
        wcol.addWidget(self.overview)
        wcol.addWidget(self.detail, 1)

        # transport
        tr = QHBoxLayout()
        tr.setSpacing(6)
        self.btn_start = self._tool("⏮", "Back to start (Home)", lambda: self.seek(0.0))
        self.btn_play = QPushButton("▶  Play")
        self.btn_play.setObjectName("primary")
        self.btn_play.setFixedWidth(96)
        self.btn_play.setToolTip("Play / pause (Space)")
        self.btn_play.clicked.connect(self.toggle_play)
        self.time = QLabel("0:00.00")
        self.time.setFixedWidth(120)
        self.time.setStyleSheet("font-family: Consolas, Menlo, monospace; font-size: 11pt;")
        tr.addWidget(self.btn_start)
        tr.addWidget(self.btn_play)
        tr.addWidget(self.time)
        tr.addStretch(1)
        self.snap = QPushButton("Snap to beat")
        self.snap.setCheckable(True)
        self.snap.setChecked(settings.snap_to_beat)
        self.snap.setToolTip("New and dragged cues snap to the nearest beat (hold Alt while dragging to override)")
        self.snap.toggled.connect(self._on_snap)
        tr.addWidget(self.snap)
        tr.addWidget(self._tool("－", "Zoom out (-)", lambda: self.detail.zoom(1.25)))
        tr.addWidget(self._tool("＋", "Zoom in (+)", lambda: self.detail.zoom(0.8)))
        vol_lbl = QLabel("🔊")
        tr.addWidget(vol_lbl)
        self.vol = QSlider(Qt.Horizontal)
        self.vol.setRange(0, 100)
        self.vol.setValue(int(settings.volume * 100))
        self.vol.setFixedWidth(90)
        self.vol.valueChanged.connect(lambda v: (self.player.set_volume(v / 100), setattr(self.settings, "volume", v / 100)))
        self.player.set_volume(settings.volume)
        tr.addWidget(self.vol)
        wcol.addLayout(tr)

        pads = QHBoxLayout()
        pads.setSpacing(6)
        self.pads = []
        for i in range(8):
            b = PadButton(i)
            b.clicked.connect(lambda _=False, s=i: self.pad_clicked(s))
            b.rightClicked.connect(self._pad_menu)
            self.pads.append(b)
            pads.addWidget(b)
        wcol.addLayout(pads)
        mid.addLayout(wcol, 1)

        side = QVBoxLayout()
        side.setSpacing(4)
        sl = QLabel("Cues")
        sl.setStyleSheet("font-weight: 700;")
        side.addWidget(sl)
        self.cue_table = QTableWidget(0, 4)
        self.cue_table.setHorizontalHeaderLabels(["Pad", "Name", "Time", "Bar"])
        self.cue_table.verticalHeader().setVisible(False)
        self.cue_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.cue_table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.cue_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.cue_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        for c in (0, 2, 3):
            self.cue_table.horizontalHeader().setSectionResizeMode(c, QHeaderView.ResizeToContents)
        self.cue_table.setFixedWidth(290)
        self.cue_table.itemSelectionChanged.connect(self._on_cue_row)
        self.cue_table.cellDoubleClicked.connect(lambda r, c: self.edit_cue(self._row_cue(r)))
        self.cue_table.setContextMenuPolicy(Qt.CustomContextMenu)
        self.cue_table.customContextMenuRequested.connect(self._cue_table_menu)
        self.cue_table.setFocusPolicy(Qt.NoFocus)
        side.addWidget(self.cue_table, 1)
        brow = QHBoxLayout()
        self.add_mem = QPushButton("+ Memory cue")
        self.add_mem.setToolTip("Add a memory cue at the playhead (M)")
        self.add_mem.clicked.connect(lambda: self.add_cue_at(self.player.position(), slot=-1))
        self.del_cue = QPushButton("Delete")
        self.del_cue.setToolTip("Delete selected cue (Delete)")
        self.del_cue.clicked.connect(self.delete_selected)
        brow.addWidget(self.add_mem)
        brow.addWidget(self.del_cue)
        side.addLayout(brow)
        mid.addLayout(side)
        root.addLayout(mid, 1)

        # signals from waveforms
        self.overview.seekRequested.connect(self.seek)
        self.detail.seekRequested.connect(self.seek)
        self.detail.cueSelected.connect(self.select_cue)
        self.detail.cueMoveStarted.connect(self._cue_drag_start)
        self.detail.cueMoved.connect(self._cue_drag)
        self.detail.cueMoveFinished.connect(self._cue_drag_end)
        self.detail.cueRenameRequested.connect(self.edit_cue)
        self.detail.contextRequested.connect(self._wave_menu)
        self.detail.snap_enabled = settings.snap_to_beat
        self._was_playing_before_scrub = False
        self.detail.scrubStarted.connect(self._scrub_start)
        self.detail.scrubFinished.connect(self._scrub_end)
        self.player.stateChanged.connect(self._on_play_state)

        self.set_track(None)

    # ---- small helpers ----
    def _lbl(self, s):
        l = QLabel(s)
        l.setObjectName("muted")
        return l

    def _tool(self, text, tip, fn):
        b = QToolButton()
        b.setText(text)
        b.setToolTip(tip)
        b.clicked.connect(fn)
        b.setStyleSheet(f"QToolButton {{ background: {theme.PANEL2}; border: 1px solid {theme.BORDER}; border-radius: 5px; padding: 3px 8px; }}"
                        "QToolButton:hover { background: #2c3140; } QToolButton:disabled { color: #5b6172; }")
        return b

    # ---- track ----
    def set_track(self, t: Track | None, locked: bool = False) -> None:
        self._loop = None
        self.player.clear_loop()
        same = t is self.track
        self.track = t
        self.locked = locked
        if not same:
            self.player.load(t.path if t else None)
            self.detail.set_track(t)
            self.overview.set_track(t)
        else:
            self.detail.invalidate()
            self.overview.invalidate()
            if self.detail.selected_cue is not None and t is not None and self.detail.selected_cue not in t.cues:
                self.detail.selected_cue = None
        self.refresh()

    def refresh(self) -> None:
        t = self.track
        self._updating = True
        ready = t is not None and t.analyzed and not self.locked
        for w in (self.bpm, self.half, self.dbl, self.nudge_l, self.nudge_r, self.bar_l, self.bar_r, self.set_here,
                  self.key, self.energy, self.redetect, self.add_mem, self.del_cue, self.reviewed_btn, self.make_const,
                  self.cue_table, *self.pads):
            w.setEnabled(ready)
        self.btn_play.setEnabled(t is not None)
        self.btn_start.setEnabled(t is not None)
        if t is None:
            self.src.setText("")
            self.title.setText("No track selected")
            self.artist.setText("Open a folder, analyze it, then pick a track to review its cues.")
            self.warn.setText("")
            for p in self.pads:
                p.set_cue(None)
            self.cue_table.setRowCount(0)
            self._updating = False
            return
        self.title.setText(t.title)
        self.artist.setText(f"{t.artist}   ·   {t.path.name}")
        if t.analyzed and t.source == "rekordbox":
            self.src.setText("Grid · key · phrases from rekordbox" if t.rb and t.rb.get("phrases") else "Grid · key from rekordbox")
        elif t.analyzed:
            self.src.setText("")
        else:
            self.src.setText("")
        if self.locked:
            self.warn.setText("Analyzing…")
        elif t.error:
            self.warn.setText("⚠ " + t.error[:80])
        elif not t.analyzed:
            self.warn.setText("Not analyzed yet")
        elif t.grid and t.grid.variable:
            self.warn.setText("⚠ Variable tempo — check the grid")
        elif t.needs_review:
            self.warn.setText("⚠ Low confidence — check the grid")
        else:
            self.warn.setText("")
        if t.analyzed and t.grid:
            g = t.grid
            self.bpm.setValue(g.bpm)
            const_only = not g.variable
            for w in (self.bpm, self.half, self.dbl, self.nudge_l, self.nudge_r, self.bar_l, self.bar_r, self.set_here):
                w.setEnabled(ready and const_only)
            self.make_const.setVisible(g.variable)
            i = self.key.findData(t.key)
            self.key.setCurrentIndex(max(0, i))
            self.energy.setValue(t.energy)
            self.reviewed_btn.setChecked(t.reviewed)
        else:
            self.make_const.setVisible(False)
        for p in self.pads:
            p.set_cue(t.cue_in_slot(p.slot) if t.analyzed else None)
        self._fill_cue_table()
        self._updating = False
        self.detail.update()
        self.overview.update()

    def _fill_cue_table(self) -> None:
        t = self.track
        self.cue_table.blockSignals(True)
        cues = sorted(t.cues, key=lambda c: c.time) if t and t.analyzed else []
        self.cue_table.setRowCount(len(cues))
        bars = t.grid.downbeat_times(t.duration) if t and t.grid else np.array([])
        sel_row = -1
        for r, c in enumerate(cues):
            pad = QTableWidgetItem(SLOT_LETTERS[c.slot] if c.slot >= 0 else "mem")
            pad.setTextAlignment(Qt.AlignCenter)
            pad.setBackground(QColor(c.color))
            pad.setForeground(QColor(_contrast(c.color)))
            pad.setData(Qt.UserRole, id(c))
            name = QTableWidgetItem(c.name + (f"  (loop {c.length / (60.0 / t.bpm) / 4:.0f} bars)" if c.is_loop and t.bpm else ""))
            tm = QTableWidgetItem(_fmt(c.time))
            bar_s = bar_label(t.grid, t.duration, c.time) if len(bars) else ""
            br = QTableWidgetItem(bar_s)
            for it in (tm, br):
                it.setTextAlignment(Qt.AlignCenter)
            for col, it in enumerate((pad, name, tm, br)):
                self.cue_table.setItem(r, col, it)
            if c is self.detail.selected_cue:
                sel_row = r
        if sel_row >= 0:
            self.cue_table.selectRow(sel_row)
        else:
            self.cue_table.clearSelection()
        self.cue_table.blockSignals(False)

    def _row_cue(self, row: int) -> Cue | None:
        it = self.cue_table.item(row, 0)
        if it is None or self.track is None:
            return None
        cid = it.data(Qt.UserRole)
        return next((c for c in self.track.cues if id(c) == cid), None)

    def _on_cue_row(self):
        rows = self.cue_table.selectionModel().selectedRows()
        if rows:
            c = self._row_cue(rows[0].row())
            if c is not None:
                self.detail.selected_cue = c
                self.seek(c.time)
                self.detail.update()

    # ---- playback ----
    def toggle_play(self):
        if self.track is None:
            return
        self.player.toggle()

    def seek(self, t: float):
        if self.track is None:
            return
        d = self.track.duration or 0
        t = float(np.clip(t, 0, max(0.0, d - 0.01))) if d else max(0.0, t)
        self._loop = None
        self.player.clear_loop()
        self.player.seek(t)
        self.update_position(t)

    def update_position(self, pos: float | None = None):
        if pos is None:
            pos = self.player.position()
        if self.track and self.track.duration:
            pos = min(pos, self.track.duration)
        self.detail.set_position(pos)
        self.overview.set_position(pos)
        self.time.setText(_fmt(pos))

    def _on_play_state(self, playing: bool):
        self.btn_play.setText("⏸  Pause" if playing else "▶  Play")
        self.detail.animating = self.overview.animating = playing
        if playing:
            self.detail.update()     # starts the vsync loop on the GPU view

    @property
    def frame_paced(self) -> bool:
        """True while the GPU view drives position updates itself (the window timer can skip them)."""
        return self.detail.is_gl and self.detail.frames_flowing()

    def _scrub_start(self):
        self._was_playing_before_scrub = self.player.playing
        if self._was_playing_before_scrub:
            self.player.pause()

    def _scrub_end(self):
        if self._was_playing_before_scrub:
            self.player.play()

    def step(self, beats: float):
        t = self.track
        if t is None or not t.analyzed:
            return
        bt = t.grid.beat_times(t.duration)
        pos = self.player.position()
        i = int(np.searchsorted(bt, pos + (1e-3 if beats > 0 else -1e-3)))
        if beats > 0:
            j = min(len(bt) - 1, i + int(beats) - 1)
        else:
            j = max(0, i + int(beats))
        self.seek(float(bt[j]) if len(bt) else pos)

    # ---- editing core ----
    def _editable(self) -> bool:
        return self.track is not None and self.track.analyzed and not self.locked

    def _commit(self, msg: str = "") -> None:
        t = self.track
        t.edited = True
        t.save()
        self.refresh()
        self.edited.emit(t)
        if msg:
            self.message.emit(msg)

    def _snapped(self, time: float) -> float:
        t = self.track
        if self.snap.isChecked() and t.grid:
            return t.grid.snap(time, t.duration)
        return time

    def _cue_style(self, kind: str) -> tuple[str, str]:
        ct = self.settings.cue_settings().cue_types
        cfg = ct.get(kind, ct["custom"])
        return cfg["label"], cfg["color"]

    def pad_clicked(self, slot: int):
        if not self._editable():
            return
        c = self.track.cue_in_slot(slot)
        if c is None:
            self.set_hot_cue(slot)
        else:
            self.detail.selected_cue = c
            self._start_cue(c)
            self._fill_cue_table()

    def _start_cue(self, c: Cue):
        """Play from a cue; a loop pad toggles looping (press it again to let the track run on)."""
        if c.is_loop and getattr(self, "_loop", None) is c and self.player.playing:
            self._loop = None
            self.player.clear_loop()              # the track plays on from where the loop is
            self.message.emit("Loop off")
            return
        self.player.clear_loop()
        self.player.play_from(c.time)
        self._loop = c if c.is_loop else None
        if c.is_loop:
            self.player.set_loop(c.time, c.end)   # wraps sample-exact inside the audio stream: no gap
        self.update_position(c.time)
        if c.is_loop:
            self.message.emit(f"Looping {c.name} — press the pad again to exit the loop")

    def jump_to_slot(self, slot: int):
        if self.track is None or not self.track.analyzed:
            return
        c = self.track.cue_in_slot(slot)
        if c is not None:
            self.detail.selected_cue = c
            self._start_cue(c)
            self._fill_cue_table()

    def set_hot_cue(self, slot: int, time: float | None = None):
        if not self._editable():
            return
        t = self.track
        time = self._snapped(self.player.position() if time is None else time)
        t.checkpoint()
        old = t.cue_in_slot(slot)
        if old is not None:
            t.cues.remove(old)
        name, color = self._cue_style("custom")
        c = Cue(time=round(time, 4), name=name, color=color, kind="custom", slot=slot)
        t.cues.append(c)
        self.detail.selected_cue = c
        self._commit(f"Hot cue {SLOT_LETTERS[slot]} set at {_fmt(time)}")

    def add_cue_at(self, time: float, slot: int = -1, kind: str = "custom"):
        if not self._editable():
            return
        t = self.track
        time = self._snapped(time)
        t.checkpoint()
        name, color = self._cue_style(kind)
        if slot >= 0:
            old = t.cue_in_slot(slot)
            if old is not None:
                t.cues.remove(old)
        c = Cue(time=round(time, 4), name=name, color=color, kind=kind, slot=slot)
        t.cues.append(c)
        self.detail.selected_cue = c
        self._commit(("Memory cue" if slot < 0 else f"Hot cue {SLOT_LETTERS[slot]}") + f" added at {_fmt(time)}")

    def first_free_slot(self) -> int:
        used = {c.slot for c in self.track.cues}
        return next((i for i in range(8) if i not in used), -1)

    def delete_cue(self, c: Cue | None):
        if not self._editable() or c is None or c not in self.track.cues:
            return
        self.track.checkpoint()
        self.track.cues.remove(c)
        if self.detail.selected_cue is c:
            self.detail.selected_cue = None
        self._commit(f"Deleted cue {c.name}")

    def delete_selected(self):
        self.delete_cue(self.detail.selected_cue)

    def select_cue(self, c: Cue | None):
        self.detail.selected_cue = c
        self._fill_cue_table()
        self.detail.update()

    def edit_cue(self, c: Cue | None):
        if not self._editable() or c is None:
            return
        used = {x.slot for x in self.track.cues if x.slot >= 0}
        dlg = CueEditDialog(c.name, c.color, c.slot, used, self)
        if dlg.exec():
            name, color, slot = dlg.values()
            if (name, color, slot) == (c.name, c.color, c.slot):
                return
            self.track.checkpoint()
            if slot >= 0 and slot != c.slot:
                other = self.track.cue_in_slot(slot)
                if other is not None and other is not c:
                    self.track.cues.remove(other)
            c.name, c.color, c.slot = name, color, slot
            self._commit(f"Cue updated: {name}")

    def move_selected(self, beats: int):
        c = self.detail.selected_cue
        if not self._editable() or c is None:
            return
        t = self.track
        bt = t.grid.beat_times(t.duration)
        i = int(np.argmin(np.abs(bt - c.time)))
        base = bt[i] if abs(bt[i] - c.time) < 0.02 else c.time
        j = int(np.clip(i + beats, 0, len(bt) - 1)) if abs(bt[i] - c.time) < 0.02 else None
        new = float(bt[j]) if j is not None else base + beats * t.grid.beat_len
        if 0 <= new < t.duration:
            t.checkpoint()
            c.time = round(new, 4)
            self.seek(c.time)
            self._commit()

    def _cue_drag_start(self, c: Cue):
        if self._editable():
            self._drag_start_state = self.track._state()
            self._drag_t0 = c.time

    def _cue_drag(self, c: Cue, time: float):
        if not self._editable():
            return
        c.time = round(time, 4)
        self.detail.update()
        self.overview.update()

    def _cue_drag_end(self, c: Cue):
        if not self._editable() or self._drag_start_state is None:
            return
        st = self._drag_start_state
        self._drag_start_state = None
        if abs(c.time - getattr(self, "_drag_t0", c.time)) > 1e-4:  # moved
            if getattr(self, "_loop", None) is c and c.is_loop:
                self.player.set_loop(c.time, c.end)    # the live loop follows the dragged cue
            self.track.undo_stack.append(st)
            self.track.redo_stack.clear()
            self._commit(f"Moved {c.name} to {_fmt(c.time)}")
        else:
            self._fill_cue_table()

    # ---- grid editing ----
    def _grid_edit(self, fn, msg: str, move_cues: str = "keep", dt: float = 0.0):
        """move_cues: 'keep' (times unchanged), 'relative' (keep beat position), 'snap' (snap to new grid)."""
        if not self._editable() or self.track.grid is None or self.track.grid.variable:
            return
        t = self.track
        t.checkpoint()
        old = copy.deepcopy(t.grid)
        fn(t.grid)
        g = t.grid
        bar = 4 * g.beat_len
        g.anchor = float(g.anchor - np.floor(g.anchor / bar + 1e-9) * bar)
        if move_cues == "relative":
            t.shift_cues_with_grid(old, g)
        elif move_cues == "snap":
            for c in t.cues:
                c.time = round(g.snap(c.time, t.duration), 4)
        elif move_cues == "shift":
            for c in t.cues:
                c.time = round(float(np.clip(c.time + dt, 0, t.duration - 0.001)), 4)
        g.confidence = 1.0
        t.grid_edited = True
        if t.struct is not None:
            t.segments = find_segments(bar_features(t.struct, g, t.duration), self.settings.min_section_bars)
        self.detail.invalidate()
        self.overview.invalidate()
        self._commit(msg)

    def _on_bpm(self, v: float):
        if self._updating or not self._editable() or self.track.grid is None:
            return
        if abs(v - self.track.grid.bpm) < 1e-6:
            return
        self._grid_edit(lambda g: setattr(g, "bpm", round(v, 2)), f"BPM set to {v:.2f}", "relative")

    def _scale_bpm(self, f: float):
        if not self._editable():
            return
        nv = round(self.track.grid.bpm * f, 2)
        if 40 <= nv <= 250:
            self._grid_edit(lambda g: setattr(g, "bpm", nv), f"BPM set to {nv:.2f}", "keep")

    def _nudge(self, dt: float):
        def f(g: Grid):
            g.anchor += dt
        self._grid_edit(f, f"Grid moved {dt * 1000:+.0f} ms", "shift", dt)

    def _shift_downbeat(self, beats: int):
        self._grid_edit(lambda g: setattr(g, "anchor", g.anchor + beats * g.beat_len),
                        "Beat 1 moved " + ("later" if beats > 0 else "earlier"), "keep")

    def _set_downbeat_here(self):
        if not self._editable():
            return
        pos = self.player.position()
        self._grid_edit(lambda g: setattr(g, "anchor", pos), f"Beat 1 set at {_fmt(pos)}", "snap")

    def _make_constant(self):
        if not self._editable() or not self.track.grid.variable:
            return
        t = self.track
        t.checkpoint()
        g = t.grid
        beats = np.asarray(g.beats)
        idx = np.arange(len(beats))
        sl, ic = np.polyfit(idx, beats, 1)
        bpm = round(60.0 / sl, 2)
        anchor = float(ic + g.downbeat_phase * sl)
        t.grid = Grid(bpm=bpm, anchor=anchor, confidence=0.5)
        t.grid_edited = True
        bar = 4 * t.grid.beat_len
        t.grid.anchor = float(anchor - np.floor(anchor / bar + 1e-9) * bar)
        for c in t.cues:
            c.time = round(t.grid.snap(c.time, t.duration), 4)
        if t.struct is not None:
            t.segments = find_segments(bar_features(t.struct, t.grid, t.duration), self.settings.min_section_bars)
        self.detail.invalidate()
        self.overview.invalidate()
        self._commit(f"Converted to constant {bpm:.2f} BPM")

    # ---- meta ----
    def _on_key(self, i: int):
        if self._updating or not self._editable():
            return
        k = self.key.itemData(i)
        if k != self.track.key:
            self.track.checkpoint()
            self.track.key = k
            self._commit(f"Key set to {k or '—'}")

    def _on_energy(self, v: int):
        if self._updating or not self._editable():
            return
        if v != self.track.energy:
            self.track.checkpoint()
            self.track.energy = v
            self._commit(f"Energy set to {v}")

    def _on_reviewed(self, on: bool):
        if self._updating or not self._editable():
            return
        if on != self.track.reviewed:
            self.track.reviewed = on
            self.track.save()
            self.edited.emit(self.track)

    def mark_reviewed(self):
        if self._editable() and not self.track.reviewed:
            self.track.reviewed = True
            self.track.save()
            self.edited.emit(self.track)
            self.refresh()

    def _on_snap(self, on: bool):
        self.settings.snap_to_beat = on
        self.detail.snap_enabled = on

    def _redetect(self):
        if not self._editable():
            return
        t = self.track
        t.checkpoint()
        t.regenerate_cues(self.settings.cue_settings())
        self.detail.selected_cue = None
        self.detail.invalidate()
        self.overview.invalidate()
        self._commit("Cues re-detected")

    def undo(self):
        if self._editable() and self.track.undo():
            self.detail.selected_cue = None
            self.detail.invalidate()
            self.overview.invalidate()
            self.track.save()
            self.refresh()
            self.edited.emit(self.track)
            self.message.emit("Undo")

    def redo(self):
        if self._editable() and self.track.redo():
            self.detail.selected_cue = None
            self.detail.invalidate()
            self.overview.invalidate()
            self.track.save()
            self.refresh()
            self.edited.emit(self.track)
            self.message.emit("Redo")

    # ---- menus ----
    def _color_menu(self, menu: QMenu, c: Cue):
        cm = menu.addMenu("Colour")
        for name, col in COLORS.items():
            a = cm.addAction(name.capitalize())
            a.triggered.connect(lambda _=False, col=col: self._set_color(c, col))

    def _set_color(self, c: Cue, col: str):
        if self._editable() and c.color != col:
            self.track.checkpoint()
            c.color = col
            self._commit()

    def _pad_menu(self, slot: int):
        if not self._editable():
            return
        c = self.track.cue_in_slot(slot)
        m = QMenu(self)
        m.addAction(f"Set {SLOT_LETTERS[slot]} at playhead", lambda: self.set_hot_cue(slot))
        if c is not None:
            m.addAction("Rename / edit…", lambda: self.edit_cue(c))
            self._color_menu(m, c)
            m.addAction("Make memory cue only", lambda: self._to_memory(c))
            self._loop_menu(m, c)
            m.addSeparator()
            m.addAction("Delete", lambda: self.delete_cue(c))
        m.exec(self.pads[slot].mapToGlobal(self.pads[slot].rect().bottomLeft()))

    def _loop_menu(self, m: QMenu, c: Cue):
        t = self.track
        if not (t and t.grid):
            return
        sub = m.addMenu("Loop")
        for bars in (1, 2, 4, 8, 16):
            a = sub.addAction(f"{bars} bar{'s' if bars > 1 else ''}", lambda b=bars: self._set_loop(c, b))
            a.setCheckable(True)
            a.setChecked(c.is_loop and abs(c.length - self._bars_len(c.time, bars)) < 0.02)
        if c.is_loop:
            sub.addSeparator()
            sub.addAction("No loop (plain cue)", lambda: self._set_loop(c, 0))

    def _bars_len(self, start: float, bars: int) -> float:
        t = self.track
        bt = t.grid.beat_times(t.duration)
        i = int(np.argmin(np.abs(bt - start))) if len(bt) else 0
        j = i + bars * 4
        if len(bt) and j < len(bt) and abs(bt[i] - start) < 0.05:
            return float(bt[j] - bt[i])
        return bars * 4 * 60.0 / t.grid.bpm

    def _set_loop(self, c: Cue, bars: int):
        if not self._editable():
            return
        self.track.checkpoint()
        c.length = round(self._bars_len(c.time, bars), 4) if bars else 0.0
        if getattr(self, "_loop", None) is c:
            if c.is_loop:
                self.player.set_loop(c.time, c.end)
            else:
                self._loop = None
                self.player.clear_loop()
        self.detail.invalidate()
        self.overview.invalidate()
        self._commit(f"{c.name}: {bars}-bar loop" if bars else f"{c.name}: loop removed")

    def _to_memory(self, c: Cue):
        if self._editable():
            self.track.checkpoint()
            c.slot = -1
            self._commit()

    def _wave_menu(self, c: Cue | None, time: float, gpos):
        if not self._editable():
            return
        m = QMenu(self)
        if c is not None:
            self.select_cue(c)
            m.addAction(f"Edit “{c.name}”…", lambda: self.edit_cue(c))
            self._color_menu(m, c)
            if c.slot >= 0:
                m.addAction("Make memory cue only", lambda: self._to_memory(c))
            self._loop_menu(m, c)
            m.addAction("Delete cue", lambda: self.delete_cue(c))
            m.addSeparator()
        free = self.first_free_slot()
        a = QAction(f"Add hot cue {SLOT_LETTERS[free]} here" if free >= 0 else "All 8 pads used", m)
        a.setEnabled(free >= 0)
        a.triggered.connect(lambda: self.add_cue_at(time, slot=free))
        m.addAction(a)
        m.addAction("Add memory cue here", lambda: self.add_cue_at(time, slot=-1))
        if not self.track.grid.variable:
            m.addSeparator()
            m.addAction("Set Beat 1 here", lambda: (self.seek(time), self._set_downbeat_here()))
        m.exec(gpos)

    def _cue_table_menu(self, pos):
        r = self.cue_table.rowAt(pos.y())
        c = self._row_cue(r) if r >= 0 else None
        if c is None or not self._editable():
            return
        m = QMenu(self)
        m.addAction("Edit…", lambda: self.edit_cue(c))
        self._color_menu(m, c)
        m.addAction("Delete", lambda: self.delete_cue(c))
        m.exec(self.cue_table.viewport().mapToGlobal(pos))


__all__ = ["TrackEditor", "QFrame", "QTimer"]
