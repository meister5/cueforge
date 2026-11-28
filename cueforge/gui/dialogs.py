"""Dialogs: cue editing, export, settings, rekordbox import guide, about."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QColor, QDesktopServices, QGuiApplication
from PySide6.QtWidgets import (QCheckBox, QColorDialog, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
                               QFileDialog, QFormLayout, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
                               QPushButton, QRadioButton, QSpinBox, QTextBrowser, QVBoxLayout, QWidget)

from .. import __version__
from ..settings import AppSettings
from ..structure import COLORS, DEFAULT_CUE_TYPES, SLOT_LETTERS
from . import theme


class ColorButton(QPushButton):
    def __init__(self, color: str, parent=None):
        super().__init__(parent)
        self.setFixedSize(46, 24)
        self.set_color(color)
        self.clicked.connect(self._pick)

    def set_color(self, c: str) -> None:
        self.color = QColor(c).name().upper()
        self.setStyleSheet(f"QPushButton {{ background: {self.color}; border: 1px solid #000; border-radius: 4px; }}")

    def _pick(self):
        c = QColorDialog.getColor(QColor(self.color), self, "Cue colour")
        if c.isValid():
            self.set_color(c.name())


class PaletteRow(QWidget):
    """Quick colour swatches (rekordbox palette)."""

    def __init__(self, target: ColorButton, parent=None):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        for name, col in COLORS.items():
            b = QPushButton()
            b.setFixedSize(20, 20)
            b.setToolTip(name)
            b.setStyleSheet(f"QPushButton {{ background: {col}; border: 1px solid #000; border-radius: 10px; }}")
            b.clicked.connect(lambda _=False, c=col: target.set_color(c))
            lay.addWidget(b)
        lay.addStretch(1)


class CueEditDialog(QDialog):
    def __init__(self, name: str, color: str, slot: int, used_slots: set[int], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Edit cue")
        form = QFormLayout()
        self.name = QLineEdit(name)
        self.name.selectAll()
        self.color = ColorButton(color)
        crow = QHBoxLayout()
        crow.addWidget(self.color)
        crow.addWidget(PaletteRow(self.color))
        self.slot = QComboBox()
        self.slot.addItem("Memory cue (no pad)", -1)
        for i, L in enumerate(SLOT_LETTERS):
            taken = i in used_slots and i != slot
            self.slot.addItem(f"Hot cue {L}" + ("  (replaces existing)" if taken else ""), i)
        self.slot.setCurrentIndex(slot + 1)
        form.addRow("Name", self.name)
        form.addRow("Colour", crow)
        form.addRow("Pad", self.slot)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(bb)

    def values(self) -> tuple[str, str, int]:
        return self.name.text().strip() or "Cue", self.color.color, int(self.slot.currentData())


def default_export_path() -> str:
    docs = Path.home() / "Documents"
    base = docs if docs.exists() else Path.home()
    return str(base / "CueForge" / "cueforge_rekordbox.xml")


class ExportDialog(QDialog):
    def __init__(self, settings: AppSettings, playlist: str, n_all: int, n_reviewed: int, n_selected: int, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Export to Rekordbox")
        self.setMinimumWidth(560)
        self.settings = settings
        lay = QVBoxLayout(self)

        intro = QLabel("Writes a <b>rekordbox XML</b> file with your beat grids, hot cues, memory cues, key and energy. "
                       "Your music files are not modified.")
        intro.setWordWrap(True)
        lay.addWidget(intro)

        form = QFormLayout()
        self.playlist = QLineEdit(playlist)
        form.addRow("Playlist name", self.playlist)
        prow = QHBoxLayout()
        self.path = QLineEdit(settings.export_path or default_export_path())
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse)
        prow.addWidget(self.path, 1)
        prow.addWidget(browse)
        form.addRow("XML file", prow)
        lay.addLayout(form)
        self.merge = QCheckBox("Keep playlists already in this file (recommended — point rekordbox at one file once)")
        self.merge.setChecked(settings.export_merge)
        lay.addWidget(self.merge)

        g = QGroupBox("Tracks")
        gl = QVBoxLayout(g)
        self.r_all = QRadioButton(f"All analyzed tracks in the list ({n_all})")
        self.r_rev = QRadioButton(f"Only tracks marked reviewed ({n_reviewed})")
        self.r_sel = QRadioButton(f"Selected tracks ({n_selected})")
        self.r_all.setChecked(True)
        self.r_rev.setEnabled(n_reviewed > 0)
        self.r_sel.setEnabled(n_selected > 0)
        for r in (self.r_all, self.r_rev, self.r_sel):
            gl.addWidget(r)
        lay.addWidget(g)

        o = QGroupBox("Include")
        ol = QGridLayout(o)
        self.c_hot = QCheckBox("Hot cues (pads A–H)")
        self.c_mem = QCheckBox("Memory cues")
        self.c_grid = QCheckBox("Beat grid / BPM")
        self.c_key = QCheckBox("Key")
        self.c_ecom = QCheckBox("Energy + Camelot key in Comments")
        self.c_erat = QCheckBox("Energy as star rating")
        for w, v in ((self.c_hot, settings.export_hot_cues), (self.c_mem, settings.export_memory_cues),
                     (self.c_grid, settings.export_beat_grid), (self.c_key, settings.export_key),
                     (self.c_ecom, settings.export_energy_comments), (self.c_erat, settings.export_energy_rating)):
            w.setChecked(v)
        ol.addWidget(self.c_hot, 0, 0)
        ol.addWidget(self.c_mem, 0, 1)
        ol.addWidget(self.c_grid, 1, 0)
        ol.addWidget(self.c_key, 1, 1)
        ol.addWidget(self.c_ecom, 2, 0)
        ol.addWidget(self.c_erat, 2, 1)
        lay.addWidget(o)

        bb = QDialogButtonBox()
        ok = bb.addButton("Export", QDialogButtonBox.AcceptRole)
        ok.setObjectName("primary")
        bb.addButton(QDialogButtonBox.Cancel)
        bb.accepted.connect(self._accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

    def _browse(self):
        p, _ = QFileDialog.getSaveFileName(self, "Save rekordbox XML", self.path.text(), "rekordbox XML (*.xml)")
        if p:
            if not p.lower().endswith(".xml"):
                p += ".xml"
            self.path.setText(p)

    def _accept(self):
        if not self.path.text().strip():
            return
        s = self.settings
        s.export_path = self.path.text().strip()
        s.export_merge = self.merge.isChecked()
        s.export_hot_cues, s.export_memory_cues = self.c_hot.isChecked(), self.c_mem.isChecked()
        s.export_beat_grid, s.export_key = self.c_grid.isChecked(), self.c_key.isChecked()
        s.export_energy_comments, s.export_energy_rating = self.c_ecom.isChecked(), self.c_erat.isChecked()
        self.accept()

    @property
    def scope(self) -> str:
        return "reviewed" if self.r_rev.isChecked() else "selected" if self.r_sel.isChecked() else "all"


IMPORT_GUIDE = """
<h3>Import into rekordbox</h3>
<p><b>One-time setup</b></p>
<ol>
<li>Open rekordbox → <b>Preferences</b> (gear icon) → <b>Advanced</b> → <b>Database</b>.</li>
<li>Under <b>rekordbox xml → Imported Library</b>, click <b>Browse</b> and choose:<br><code>{path}</code></li>
<li>Go to <b>Preferences → View → Layout</b> and tick <b>rekordbox xml</b> so it shows in the left sidebar.</li>
</ol>
<p><b>Every time you export</b></p>
<ol>
<li>In the sidebar, click the <b>refresh</b> icon next to <b>rekordbox xml</b> (or restart rekordbox).</li>
<li>Expand <b>rekordbox xml → Playlists</b>, right-click <b>{playlist}</b> → <b>Import Playlist</b>.</li>
<li>The playlist appears under <b>Playlists</b> with your grids and cues.</li>
</ol>
<p><b>Tracks already in your collection:</b> rekordbox keeps existing hot cues and memory cues; CueForge's cues are
added only to empty pads, and its beat grid replaces rekordbox's. To fully replace cues, delete the old ones in rekordbox
first (select tracks → right-click → <i>Remove</i> hot cues) and import again.</p>
"""


class ExportDoneDialog(QDialog):
    def __init__(self, path: str, playlist: str, count: int, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Export complete")
        self.setMinimumSize(560, 470)
        self.path = path
        lay = QVBoxLayout(self)
        h = QLabel(f"✅  Exported <b>{count}</b> tracks to playlist <b>{playlist}</b>")
        h.setObjectName("h1")
        lay.addWidget(h)
        tb = QTextBrowser()
        tb.setOpenExternalLinks(True)
        tb.setHtml(IMPORT_GUIDE.format(path=path, playlist=playlist))
        lay.addWidget(tb, 1)
        row = QHBoxLayout()
        b1 = QPushButton("Copy file path")
        b1.clicked.connect(lambda: QGuiApplication.clipboard().setText(path))
        b2 = QPushButton("Show in folder")
        b2.clicked.connect(self._reveal)
        b3 = QPushButton("Done")
        b3.setObjectName("primary")
        b3.clicked.connect(self.accept)
        row.addWidget(b1)
        row.addWidget(b2)
        row.addStretch(1)
        row.addWidget(b3)
        lay.addLayout(row)

    def _reveal(self):
        p = Path(self.path)
        if sys.platform.startswith("win"):
            subprocess.Popen(["explorer", "/select,", str(p)])
        elif sys.platform == "darwin":
            subprocess.Popen(["open", "-R", str(p)])
        else:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(p.parent)))


class SettingsDialog(QDialog):
    def __init__(self, settings: AppSettings, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.setMinimumWidth(520)
        self.s = settings
        lay = QVBoxLayout(self)

        g1 = QGroupBox("Automatic cues")
        gl = QGridLayout(g1)
        gl.addWidget(QLabel("<b>Type</b>"), 0, 0)
        gl.addWidget(QLabel("<b>Label</b>"), 0, 1)
        gl.addWidget(QLabel("<b>Colour</b>"), 0, 2)
        self.rows = {}
        names = {"intro": "Intro (track start)", "drop": "Drop (beat comes in)", "break": "Breakdown",
                 "build": "Build-up (8 bars before drop)", "outro": "Outro / mix out", "custom": "Manual cue"}
        for r, k in enumerate(["intro", "drop", "break", "build", "outro", "custom"], start=1):
            cfg = {**DEFAULT_CUE_TYPES[k], **settings.cue_types.get(k, {})}
            le = QLineEdit(cfg["label"])
            cb = ColorButton(cfg["color"])
            gl.addWidget(QLabel(names[k]), r, 0)
            gl.addWidget(le, r, 1)
            gl.addWidget(cb, r, 2)
            self.rows[k] = (le, cb)
        self.build = QCheckBox("Add build-up cues")
        self.build.setChecked(settings.include_build)
        self.numbers = QCheckBox("Number repeated cues (Drop 1, Drop 2…)")
        self.numbers.setChecked(settings.number_repeats)
        self.minbars = QSpinBox()
        self.minbars.setRange(2, 32)
        self.minbars.setValue(settings.min_section_bars)
        self.minbars.setSuffix(" bars")
        gl.addWidget(self.build, 7, 0, 1, 3)
        gl.addWidget(self.numbers, 8, 0, 1, 3)
        h = QHBoxLayout()
        h.addWidget(QLabel("Shortest section that gets a cue"))
        h.addWidget(self.minbars)
        h.addStretch(1)
        gl.addLayout(h, 9, 0, 1, 3)
        lay.addWidget(g1)

        g2 = QGroupBox("Analysis")
        f = QFormLayout(g2)
        self.bmin = QDoubleSpinBox()
        self.bmax = QDoubleSpinBox()
        for w, v in ((self.bmin, settings.bpm_min), (self.bmax, settings.bpm_max)):
            w.setRange(50, 220)
            w.setDecimals(0)
            w.setValue(v)
        br = QHBoxLayout()
        br.addWidget(self.bmin)
        br.addWidget(QLabel("to"))
        br.addWidget(self.bmax)
        br.addWidget(QLabel("BPM"))
        br.addStretch(1)
        f.addRow("Tempo range", br)
        self.jobs = QSpinBox()
        self.jobs.setRange(1, max(1, (os.cpu_count() or 2)))
        self.jobs.setValue(settings.jobs)
        f.addRow("Tracks analyzed in parallel", self.jobs)
        self.recursive = QCheckBox("Include sub-folders when opening a folder")
        self.recursive.setChecked(settings.recursive)
        f.addRow(self.recursive)
        note = QLabel("Tempo/cue settings apply to newly analyzed tracks, or use <i>Re-detect cues</i> on a track.")
        note.setObjectName("muted")
        note.setWordWrap(True)
        f.addRow(note)
        lay.addWidget(g2)

        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel | QDialogButtonBox.RestoreDefaults)
        bb.accepted.connect(self._ok)
        bb.rejected.connect(self.reject)
        bb.button(QDialogButtonBox.RestoreDefaults).clicked.connect(self._defaults)
        lay.addWidget(bb)

    def _defaults(self):
        for k, (le, cb) in self.rows.items():
            le.setText(DEFAULT_CUE_TYPES[k]["label"])
            cb.set_color(DEFAULT_CUE_TYPES[k]["color"])
        self.build.setChecked(False)
        self.numbers.setChecked(True)
        self.minbars.setValue(4)
        self.bmin.setValue(85)
        self.bmax.setValue(175)

    def _ok(self):
        s = self.s
        s.cue_types = {k: {"label": le.text().strip() or DEFAULT_CUE_TYPES[k]["label"], "color": cb.color}
                       for k, (le, cb) in self.rows.items()}
        s.include_build = self.build.isChecked()
        s.number_repeats = self.numbers.isChecked()
        s.min_section_bars = self.minbars.value()
        lo, hi = sorted((self.bmin.value(), self.bmax.value()))
        if hi - lo < 20:
            hi = lo + 20
        s.bpm_min, s.bpm_max = lo, hi
        s.jobs = self.jobs.value()
        s.recursive = self.recursive.isChecked()
        self.accept()


SHORTCUTS = [
    ("Space", "Play / pause"),
    ("1 – 8", "Jump to hot cue A–H and play"),
    ("Shift + 1 – 8", "Set hot cue A–H at the playhead (snapped to the beat)"),
    ("M", "Add memory cue at the playhead"),
    ("Delete", "Delete selected cue"),
    ("← / →", "Move playhead one beat (Shift: one bar, Ctrl: 4 bars)"),
    ("Ctrl + ← / →", "Move selected cue one beat"),
    ("↑ / ↓", "Previous / next track"),
    ("Ctrl + Enter", "Mark reviewed and go to next track"),
    ("+ / −", "Zoom waveform"),
    ("Ctrl + Z / Ctrl + Y", "Undo / redo"),
    ("Home / End", "Jump to start / end"),
    ("Drag cue flag", "Move cue (snaps to beat, hold Alt for free)"),
    ("Drag waveform", "Scrub"),
]


class AboutDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("About CueForge")
        self.setMinimumWidth(520)
        lay = QVBoxLayout(self)
        t = QLabel(f"<span style='font-size:16pt;font-weight:700'>CueForge</span> &nbsp; v{__version__}")
        lay.addWidget(t)
        rows = "".join(f"<tr><td style='padding:2px 14px 2px 0'><b>{k}</b></td><td>{v}</td></tr>" for k, v in SHORTCUTS)
        tb = QTextBrowser()
        tb.setOpenExternalLinks(True)
        tb.setHtml(
            "<p>Automatic beat grids, hot cues, key and energy for DJs. Free and open source (MIT).</p>"
            "<p><a href='https://github.com/meister5/cueforge'>github.com/meister5/cueforge</a></p>"
            f"<h4>Keyboard shortcuts</h4><table>{rows}</table>"
            "<h4>Credits</h4><p>Beat &amp; downbeat tracking: <i>Beat This!</i> by Foscarin, Schlüter &amp; Widmer "
            "(ISMIR 2024), MIT license. Audio decoding by FFmpeg via PyAV. GUI: Qt for Python.</p>")
        lay.addWidget(tb)
        bb = QDialogButtonBox(QDialogButtonBox.Close)
        bb.rejected.connect(self.reject)
        bb.accepted.connect(self.accept)
        lay.addWidget(bb)
        _ = theme
        _ = Qt
