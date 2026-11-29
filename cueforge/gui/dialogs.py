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
                               QFrame, QMessageBox, QPushButton, QRadioButton, QScrollArea, QSpinBox, QTextBrowser,
                               QVBoxLayout, QWidget)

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
        self.setWindowTitle("Export to rekordbox")
        self.setMinimumWidth(660)
        self.settings = settings
        lay = QVBoxLayout(self)

        tg = QGroupBox("Where to")
        tl = QVBoxLayout(tg)
        self.t_db = QRadioButton("Straight into rekordbox (recommended) — no importing. rekordbox must be closed; "
                                 "your library is backed up first.")
        self.t_xml = QRadioButton("rekordbox XML file — import it in rekordbox afterwards")
        (self.t_xml if settings.export_target == "xml" else self.t_db).setChecked(True)
        tl.addWidget(self.t_db)
        tl.addWidget(self.t_xml)
        self.review = QCheckBox("Review the cues before exporting")
        self.review.setChecked(settings.review_before_export)
        tl.addWidget(self.review)
        lay.addWidget(tg)
        intro = QLabel("Hot cues, memory cues and loops go to the tracks already in your rekordbox collection; "
                       "rekordbox keeps its own beat grids. Your music files are not modified.")
        intro.setWordWrap(True)
        intro.setObjectName("muted")
        lay.addWidget(intro)
        self._xml_widgets: list = []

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
        self._xml_widgets += [self.playlist, self.path, browse, self.merge]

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

        pg = QGroupBox("Your existing rekordbox cues")
        pl = QVBoxLayout(pg)
        self.protect = QCheckBox("Keep hot cues, memory cues and loops I already set in rekordbox")
        self.protect.setChecked(settings.protect_existing)
        pl.addWidget(self.protect)
        self._xml_lines = []
        for line in ("XML only: rekordbox replaces a track's cues when it imports it. To keep yours, first export your",
                     "collection in rekordbox (<b>File → Export Collection in xml format</b>) and pick that file below.",
                     "CueForge then puts your cues back exactly and only fills your empty pads."):
            hl = QLabel(line)
            hl.setObjectName("muted")
            pl.addWidget(hl)
            self._xml_lines.append(hl)
        rrow = QHBoxLayout()
        self.rbxml = QLineEdit(settings.rekordbox_collection_xml)
        self.rbxml.setPlaceholderText("rekordbox collection XML (exported from rekordbox)")
        rb_browse = QPushButton("Browse…")
        rb_browse.clicked.connect(self._browse_rb)
        rrow.addWidget(self.rbxml, 1)
        rrow.addWidget(rb_browse)
        pl.addLayout(rrow)
        self._rb_browse = rb_browse
        self.protect.toggled.connect(lambda _on: self._sync_target())
        lay.addWidget(pg)
        self.t_db.toggled.connect(lambda _on: self._sync_target())

        o = QGroupBox("Include")
        ol = QGridLayout(o)
        self.c_hot = QCheckBox("Hot cues (pads A–H)")
        self.c_mem = QCheckBox("Memory cues")
        self.c_grid = QCheckBox("Beat grid / BPM")
        self.c_key = QCheckBox("Key (replaces rekordbox's key)")
        self.c_ecom = QCheckBox("Energy + Camelot key in Comments")
        self.c_ecom.setToolTip("Added after your own comment, e.g. 'banger [Energy 7 | 8A]'")
        self.c_erat = QCheckBox("Energy as star rating (replaces your stars)")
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
        self._sync_target()

    def _sync_target(self):
        xml = self.t_xml.isChecked()
        for w in self._xml_widgets:
            w.setEnabled(xml)
        for w in self._xml_lines:
            w.setVisible(xml)
        on = xml and self.protect.isChecked()
        self.rbxml.setVisible(xml)
        self._rb_browse.setVisible(xml)
        self.rbxml.setEnabled(on)
        self._rb_browse.setEnabled(on)
        self.c_grid.setEnabled(xml)
        self.c_key.setEnabled(xml)
        self.c_ecom.setEnabled(xml)
        self.c_erat.setEnabled(xml)

    def _browse(self):
        p, _ = QFileDialog.getSaveFileName(self, "Save rekordbox XML", self.path.text(), "rekordbox XML (*.xml)")
        if p:
            if not p.lower().endswith(".xml"):
                p += ".xml"
            self.path.setText(p)

    def _browse_rb(self):
        p, _ = QFileDialog.getOpenFileName(self, "rekordbox collection XML", self.rbxml.text() or str(Path.home()),
                                           "rekordbox XML (*.xml)")
        if p:
            self.rbxml.setText(p)

    def _accept(self):
        s = self.settings
        s.export_target = "xml" if self.t_xml.isChecked() else "rekordbox"
        s.review_before_export = self.review.isChecked()
        if s.export_target == "rekordbox":
            s.protect_existing = self.protect.isChecked()
            s.export_hot_cues, s.export_memory_cues = self.c_hot.isChecked(), self.c_mem.isChecked()
            self.accept()
            return
        if not self.path.text().strip():
            return
        if self.protect.isChecked():
            rb = self.rbxml.text().strip()
            if not rb or not Path(rb).is_file():
                QMessageBox.warning(self, "Export", "To keep your existing cues, choose the collection XML you exported from "
                                    "rekordbox (File → Export Collection in xml format) — or untick the option.")
                return
            if Path(rb).resolve() == Path(self.path.text().strip()).resolve():
                QMessageBox.warning(self, "Export", "The rekordbox collection XML must be a different file from CueForge's export.")
                return
        s = self.settings
        s.protect_existing = self.protect.isChecked()
        s.rekordbox_collection_xml = self.rbxml.text().strip()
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
<li>rekordbox → <b>Preferences</b> (gear icon) → <b>Advanced</b> → <b>Database</b> → <b>rekordbox xml</b> →
<b>Imported Library</b> → <b>Browse</b>, and choose:<br><code>{path}</code></li>
<li><b>Preferences → View → Layout</b> → tick <b>rekordbox xml</b> (under Media Browser).</li>
</ol>
<p><b>Every time you export</b></p>
<ol>
<li>In rekordbox's sidebar open <b>rekordbox xml</b> and click its <b>refresh</b> icon.</li>
<li>Expand <b>Playlists</b>, right-click <b>{playlist}</b> → <b>Import Playlist</b> (adds the playlist).</li>
<li>Click <b>{playlist}</b> there, press <b>Ctrl+A</b> to select all its tracks, right-click → <b>Import To Collection</b>.
This is what applies the grids and cues to tracks that are already in your collection.</li>
<li>rekordbox asks <i>“Do you want to load information in the tag of the library being imported?”</i> → tick
<b>Don't ask me again</b> and click <b>Yes</b>.</li>
</ol>
<p>{protect_note}</p>
<p>Just one track? Right-click it in <b>rekordbox xml</b> → <b>Import To Collection</b>.</p>
"""
PROTECTED = ("✅ Your existing rekordbox cues and loops were kept — CueForge only filled empty pads "
             "(from <code>{rbxml}</code>).")
UNPROTECTED = ("⚠ rekordbox <b>replaces</b> the cues of tracks it imports. You didn't use “Keep my existing rekordbox "
               "cues”, so any hot cues you set yourself on these tracks will be overwritten. If that matters, cancel now "
               "and export again with that option on.")



class ExportDoneDialog(QDialog):
    def __init__(self, path: str, playlist: str, count: int, protected_from: str = "", parent=None):
        super().__init__(parent)
        self.setWindowTitle("Export complete")
        self.setMinimumSize(620, 500)
        self.path = path
        lay = QVBoxLayout(self)
        h = QLabel(f"<span style='font-size:13pt;font-weight:700'>✅  Exported {count} tracks</span><br>"
                   f"<span style='color:{theme.MUTED}'>Playlist <b>{playlist}</b> in {Path(path).name}</span>")
        lay.addWidget(h)
        tb = QTextBrowser()
        tb.setOpenExternalLinks(True)
        note = PROTECTED.format(rbxml=protected_from) if protected_from else UNPROTECTED
        tb.setHtml(IMPORT_GUIDE.format(path=path, playlist=playlist, protect_note=note))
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
        outer = QVBoxLayout(self)
        inner = QWidget()
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidget(inner)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        outer.addWidget(scroll, 1)

        g1 = QGroupBox("Automatic cues")
        gl = QGridLayout(g1)
        gl.addWidget(QLabel("<b>Type</b>"), 0, 0)
        gl.addWidget(QLabel("<b>Label</b>"), 0, 1)
        gl.addWidget(QLabel("<b>Colour</b>"), 0, 2)
        self.rows = {}
        names = {"intro": "Intro (track start)", "drop": "Drop (beat comes in)", "break": "Breakdown",
                 "build": "Build-up / rekordbox “Up”", "outro": "Outro / mix out", "verse": "Verse (pop / hip-hop)",
                 "chorus": "Chorus (pop / hip-hop)", "bridge": "Bridge (pop / hip-hop)", "custom": "Manual cue",
                 "mixin": "Phrasing: start mixing in", "mixout": "Phrasing: start mixing out",
                 "out": "Phrasing: fully out", "loop": "Phrasing: loop"}
        order = ["intro", "drop", "break", "build", "outro", "verse", "chorus", "bridge", "custom",
                 "mixin", "mixout", "out", "loop"]
        for r, k in enumerate(order, start=1):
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
        gl.addWidget(self.build, 20, 0, 1, 3)
        gl.addWidget(self.numbers, 21, 0, 1, 3)
        h = QHBoxLayout()
        h.addWidget(QLabel("Shortest section that gets a cue"))
        h.addWidget(self.minbars)
        h.addStretch(1)
        gl.addLayout(h, 22, 0, 1, 3)
        self.lead = QSpinBox()
        self.lead.setRange(1, 32)
        self.lead.setValue(settings.lead_bars)
        self.lead.setSuffix(" bars")
        self.lead.setToolTip("Phrasing style: Mix In sits this far before the chorus/drop, Mix Out this far before Out")
        self.loopbars = QSpinBox()
        self.loopbars.setRange(0, 16)
        self.loopbars.setValue(settings.loop_bars)
        self.loopbars.setSpecialValueText("off")
        self.loopbars.setSuffix(" bars")
        self.loopbars.setToolTip("Phrasing style: length of the intro loop and the out loop (off = no loops)")
        h2 = QHBoxLayout()
        h2.addWidget(QLabel("Phrasing: mix over"))
        h2.addWidget(self.lead)
        h2.addSpacing(12)
        h2.addWidget(QLabel("loops"))
        h2.addWidget(self.loopbars)
        h2.addStretch(1)
        gl.addLayout(h2, 23, 0, 1, 3)
        lay.addWidget(g1)

        g2 = QGroupBox("Analysis")
        f = QFormLayout(g2)
        self.use_rb = QCheckBox("Use rekordbox's own analysis for tracks in my rekordbox library (recommended)")
        self.use_rb.setToolTip("Grid, BPM and key are copied exactly from rekordbox and cues are placed on rekordbox's\n"
                               "phrase analysis (Intro / Verse / Chorus / Up / Down / Outro). Tracks not in rekordbox\n"
                               "are analyzed by CueForge.")
        self.use_rb.setChecked(settings.use_rekordbox)
        f.addRow(self.use_rb)
        self.wcolors = QComboBox()
        for label, key in (("3Band", "3band"), ("Blue", "blue"), ("RGB", "rgb")):
            self.wcolors.addItem(label, key)
        self.wcolors.setCurrentIndex(max(0, self.wcolors.findData(settings.waveform_colors)))
        self.gpu = QCheckBox("Use GPU (turn off if the waveform looks broken)")
        self.gpu.setChecked(settings.gpu_waveform)
        self.gpu.setToolTip("Draws the waveforms with your graphics card for smooth 60 fps scrolling.\n"
                            "Takes effect after restarting CueForge.")
        wr = QHBoxLayout()
        wr.addWidget(self.wcolors)
        wr.addSpacing(12)
        wr.addWidget(self.gpu)
        wr.addStretch(1)
        f.addRow("Waveform colours", wr)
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
        outer.addWidget(bb)
        # fit short laptop screens: scroll instead of running off the bottom
        inner.adjustSize()
        want = inner.sizeHint().height() + bb.sizeHint().height() + 40
        scr = self.screen().availableGeometry() if self.screen() else None
        h = min(want, scr.height() - 60) if scr else want
        self.resize(max(self.minimumWidth(), inner.sizeHint().width() + 40), h)

    def _defaults(self):
        for k, (le, cb) in self.rows.items():
            le.setText(DEFAULT_CUE_TYPES[k]["label"])
            cb.set_color(DEFAULT_CUE_TYPES[k]["color"])
        self.build.setChecked(False)
        self.numbers.setChecked(True)
        self.minbars.setValue(4)
        self.bmin.setValue(85)
        self.bmax.setValue(175)
        self.use_rb.setChecked(True)
        self.wcolors.setCurrentIndex(0)
        self.gpu.setChecked(True)
        self.lead.setValue(8)
        self.loopbars.setValue(4)

    def _ok(self):
        s = self.s
        s.cue_types = {k: {"label": le.text().strip() or DEFAULT_CUE_TYPES[k]["label"], "color": cb.color}
                       for k, (le, cb) in self.rows.items()}
        s.include_build = self.build.isChecked()
        s.number_repeats = self.numbers.isChecked()
        s.min_section_bars = self.minbars.value()
        s.lead_bars = self.lead.value()
        s.loop_bars = self.loopbars.value()
        lo, hi = sorted((self.bmin.value(), self.bmax.value()))
        if hi - lo < 20:
            hi = lo + 20
        s.bpm_min, s.bpm_max = lo, hi
        s.jobs = self.jobs.value()
        s.recursive = self.recursive.isChecked()
        s.use_rekordbox = self.use_rb.isChecked()
        s.waveform_colors = self.wcolors.currentData()
        s.gpu_waveform = self.gpu.isChecked()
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
        self.setWindowTitle("Help & about CueForge")
        self.setMinimumSize(600, 640)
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
