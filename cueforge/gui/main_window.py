"""Main window."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QByteArray, QEvent, QItemSelectionModel, QObject, Qt, QTimer
from PySide6.QtGui import QAction, QIcon, QKeySequence
from PySide6.QtWidgets import (QAbstractItemView, QAbstractSpinBox, QApplication, QComboBox, QFileDialog, QHBoxLayout,
                               QHeaderView, QLabel, QLineEdit, QMainWindow, QMenu, QMessageBox, QProgressBar,
                               QProgressDialog, QPushButton, QSizePolicy, QSplitter, QTableView, QTextEdit,
                               QToolButton, QVBoxLayout, QWidget)

from .. import APP_NAME, __version__, beatmodel
from ..library import Track
from ..rekordbox_xml import NotCueForgeXML, export, read_rekordbox_collection
from ..settings import AppSettings
from . import theme
from .dialogs import AboutDialog, ExportDialog, ExportDoneDialog, SettingsDialog
from .editor import TrackEditor
from .player import Player
from .track_model import (C_ARTIST, C_BPM, C_CUES, C_VOX, C_ENERGY, C_ICON, C_KEY, C_SOURCE, C_STATUS, C_TIME, C_TITLE,
                          TrackFilter, TrackModel)
from .workers import AnalysisManager, FolderLoader, ModelDownloader


class MainWindow(QMainWindow):
    def __init__(self, icon: QIcon | None = None):
        super().__init__()
        self.settings = AppSettings.load()
        self.setWindowTitle(f"{APP_NAME}")
        if icon:
            self.setWindowIcon(icon)
        self.resize(1360, 880)
        self.folder: str = ""
        self.loader: FolderLoader | None = None
        self._refresh_queue: list = []
        self._refresh_total = 0
        self.downloader: ModelDownloader | None = None
        self._pending_analysis: list[Track] | None = None

        self.player = Player(self)
        self.player.error.connect(lambda s: self.statusBar().showMessage(f"Playback: {s}", 6000))
        self.analysis = AnalysisManager(self)
        self.analysis.trackStarted.connect(self._on_track_started)
        self.analysis.trackFinished.connect(self._on_track_finished)
        self.analysis.progress.connect(self._on_progress)
        self.analysis.allDone.connect(self._on_all_done)

        self._build_toolbar()

        # table
        self.model = TrackModel(self)
        self.proxy = TrackFilter(self)
        self.proxy.setSourceModel(self.model)
        self.table = QTableView()
        self.table.setModel(self.proxy)
        self.table.setSortingEnabled(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(False)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(26)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setWordWrap(False)
        hh = self.table.horizontalHeader()
        hh.setHighlightSections(False)
        hh.setSectionResizeMode(C_TITLE, QHeaderView.Stretch)
        hh.setSectionResizeMode(C_ARTIST, QHeaderView.Interactive)
        for c, w in ((C_ICON, 26), (C_BPM, 70), (C_KEY, 82), (C_ENERGY, 62), (C_CUES, 50), (C_VOX, 120), (C_TIME, 58), (C_SOURCE, 86),
                     (C_STATUS, 104)):
            hh.setSectionResizeMode(c, QHeaderView.Fixed)
            self.table.setColumnWidth(c, w)
        self.table.setColumnWidth(C_ARTIST, 260)
        self.table.selectionModel().currentRowChanged.connect(self._on_current_changed)
        self.table.setContextMenuPolicy(Qt.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._table_menu)
        self.table.doubleClicked.connect(lambda _: self.editor.toggle_play())

        self.empty = QWidget()
        el = QVBoxLayout(self.empty)
        el.addStretch(1)
        big = QLabel("Open a folder of music to get started")
        big.setObjectName("h1")
        big.setAlignment(Qt.AlignCenter)
        sub = QLabel("CueForge finds the beat grid, drops and breakdowns, sets hot cues, detects key and energy —\n"
                     "then you review everything and export straight to rekordbox.")
        sub.setObjectName("muted")
        sub.setAlignment(Qt.AlignCenter)
        btn = QPushButton("  Open folder…  ")
        btn.setObjectName("primary")
        btn.clicked.connect(self.open_folder)
        br = QHBoxLayout()
        br.addStretch(1)
        br.addWidget(btn)
        br.addStretch(1)
        el.addWidget(big)
        el.addWidget(sub)
        el.addSpacing(10)
        el.addLayout(br)
        el.addStretch(1)

        self.top = QWidget()
        tl = QVBoxLayout(self.top)
        tl.setContentsMargins(8, 8, 8, 0)
        tl.addWidget(self.table)
        tl.addWidget(self.empty)

        self.editor = TrackEditor(self.player, self.settings)
        self.editor.edited.connect(self._on_edited)
        self.editor.reviewedNext.connect(self.review_and_next)
        self.editor.message.connect(lambda m: self.statusBar().showMessage(m, 3000))

        self.split = QSplitter(Qt.Vertical)
        self.split.addWidget(self.top)
        self.split.addWidget(self.editor)
        self.split.setStretchFactor(0, 1)
        self.split.setStretchFactor(1, 1)
        self.split.setChildrenCollapsible(False)
        self.split.setSizes([330, 540])
        self.setCentralWidget(self.split)

        # status bar
        sb = self.statusBar()
        self.rb_label = QLabel("")
        self.rb_label.setObjectName("muted")
        sb.addPermanentWidget(self.rb_label)
        self.counts = QLabel("")
        self.counts.setObjectName("muted")
        sb.addPermanentWidget(self.counts)
        self.pbar = QProgressBar()
        self.pbar.setFixedWidth(260)
        self.pbar.setVisible(False)
        sb.addPermanentWidget(self.pbar)

        self.timer = QTimer(self)
        self.timer.setInterval(16)
        self.timer.timeout.connect(self._tick)
        self.timer.start()

        QApplication.instance().installEventFilter(self)
        self._restore_geometry()
        self._update_empty()
        self._update_actions()
        if self.settings.last_folder and Path(self.settings.last_folder).is_dir():
            QTimer.singleShot(50, lambda: self.load_folder(self.settings.last_folder))

    # ------------------------------------------------------------------ UI
    def _build_toolbar(self):
        tb = self.addToolBar("Main")
        tb.setMovable(False)
        tb.setToolButtonStyle(Qt.ToolButtonTextOnly)
        brand = QLabel(f"  <span style='font-size:13pt;font-weight:800;color:{theme.ACCENT}'>Cue</span>"
                       f"<span style='font-size:13pt;font-weight:800'>Forge</span>  ")
        tb.addWidget(brand)
        self.act_open = QAction("📂  Open folder", self)
        self.act_open.setShortcut(QKeySequence.Open)
        self.act_open.setToolTip("Open a folder of tracks (Ctrl+O)")
        self.act_open.triggered.connect(self.open_folder)
        tb.addAction(self.act_open)

        self.analyze_btn = QToolButton()
        self.analyze_btn.setObjectName("primary")
        self.analyze_btn.setText("⚡  Analyze")
        self.analyze_btn.setToolTip("Analyze all tracks that haven't been analyzed yet")
        self.analyze_btn.setPopupMode(QToolButton.MenuButtonPopup)
        m = QMenu(self.analyze_btn)
        m.addAction("Analyze new tracks", self.analyze_new)
        m.addAction("Analyze selected tracks", lambda: self.analyze_selected(force=False))
        m.addSeparator()
        m.addAction("Re-analyze selected (discards edits)…", lambda: self.analyze_selected(force=True))
        m.addAction("Re-analyze all (discards edits)…", self.reanalyze_all)
        m.addSeparator()
        m.addAction("Redo cues on all tracks (keeps grid/key, discards cue edits)…", self.redo_all_cues)
        self.analyze_btn.setMenu(m)
        self.analyze_btn.clicked.connect(self.analyze_new)
        tb.addWidget(self.analyze_btn)

        self.cancel_btn = QToolButton()
        self.cancel_btn.setText("✕  Stop")
        self.cancel_btn.setToolTip("Stop analysis (finished tracks are kept)")
        self.cancel_btn.clicked.connect(self.analysis.cancel)
        self.cancel_act = tb.addWidget(self.cancel_btn)
        self.cancel_act.setVisible(False)

        self.act_export = QAction("⤓  Export to rekordbox", self)
        self.act_export.setShortcut(QKeySequence("Ctrl+E"))
        self.act_export.setToolTip("Write a rekordbox XML with grids, cues, key and energy (Ctrl+E)")
        self.act_export.triggered.connect(self.export_dialog)
        tb.addAction(self.act_export)

        self.profile = QComboBox()
        self.profile.addItem("Cues: Standard", "standard")
        self.profile.addItem("Cues: Phrasing", "phrasing")
        self.profile.setToolTip("Standard: a hot cue on every section (Intro, Verse, Chorus, Drop, Outro)\n"
                                "Phrasing: A Mix In → B Chorus/Drop (8 bars later), C Mix Out → D Out (8 bars later),\n"
                                "E intro loop, F out loop, G–H later choruses/drops. Sections stay as memory cues.")
        self.profile.setCurrentIndex(max(0, self.profile.findData(self.settings.cue_profile)))
        self.profile.currentIndexChanged.connect(self._on_profile)
        tb.addWidget(self.profile)

        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        tb.addWidget(spacer)

        self.filter = QComboBox()
        for label, mode in (("All tracks", "all"), ("Needs a look", "review"), ("Not reviewed", "unreviewed"),
                            ("Not analyzed", "pending"), ("Errors", "errors")):
            self.filter.addItem(label, mode)
        self.filter.currentIndexChanged.connect(lambda i: (self.proxy.set_only(self.filter.itemData(i)), self._update_counts()))
        tb.addWidget(self.filter)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search title, artist, key, BPM…  (Ctrl+F)")
        self.search.setClearButtonEnabled(True)
        self.search.setFixedWidth(260)
        self.search.textChanged.connect(lambda s: (self.proxy.set_text(s), self._update_counts()))
        tb.addWidget(self.search)
        fa = QAction(self)
        fa.setShortcut(QKeySequence.Find)
        fa.triggered.connect(lambda: (self.search.setFocus(), self.search.selectAll()))
        self.addAction(fa)

        self.act_settings = QAction("⚙", self)
        self.act_settings.setToolTip("Settings")
        self.act_settings.triggered.connect(self.settings_dialog)
        tb.addAction(self.act_settings)
        self.act_about = QAction("?", self)
        self.act_about.setToolTip("Help, shortcuts and about")
        self.act_about.triggered.connect(lambda: AboutDialog(self).exec())
        tb.addAction(self.act_about)

    def _update_empty(self):
        has = bool(self.model.tracks)
        self.table.setVisible(has)
        self.empty.setVisible(not has)

    def _update_actions(self):
        busy = self.analysis.busy
        has = bool(self.model.tracks)
        self.analyze_btn.setEnabled(has)
        self.act_export.setEnabled(has and any(t.analyzed for t in self.model.tracks))
        self.cancel_act.setVisible(busy)
        self.act_open.setEnabled(True)

    def _update_counts(self):
        ts = self.model.tracks
        if not ts:
            self.counts.setText("")
            return
        n = len(ts)
        a = sum(t.analyzed for t in ts)
        r = sum(t.reviewed for t in ts)
        chk = sum(1 for t in ts if t.analyzed and t.needs_review and not t.reviewed)
        err = sum(1 for t in ts if t.error)
        shown = self.proxy.rowCount()
        parts = [f"{n} tracks", f"{a} analyzed", f"{r} reviewed"]
        if chk:
            parts.append(f"{chk} need a look")
        if err:
            parts.append(f"{err} errors")
        if shown != n:
            parts.append(f"showing {shown}")
        self.counts.setText("   ·   ".join(parts) + "  ")

    # ------------------------------------------------------------------ folder
    def open_folder(self):
        start = self.folder or self.settings.last_folder or str(Path.home() / "Music")
        d = QFileDialog.getExistingDirectory(self, "Choose a folder of tracks", start)
        if d:
            self.load_folder(d)

    def load_folder(self, folder: str):
        if self.analysis.busy:
            QMessageBox.information(self, APP_NAME, "Please wait for the analysis to finish (or stop it) before opening another folder.")
            return
        if self.loader is not None and self.loader.isRunning():
            self.loader.stop()
            self.loader.wait(2000)
        self.statusBar().showMessage(f"Loading {folder}…")
        self.loader = FolderLoader(folder, self.settings.recursive, self)
        self.loader.progress.connect(lambda i, n: self.statusBar().showMessage(f"Reading tags {i}/{n}…"))
        self.loader.loaded.connect(self._on_loaded)
        self.loader.failed.connect(lambda e: QMessageBox.warning(self, APP_NAME, f"Could not open folder:\n{e}"))
        self.loader.rekordbox.connect(self._on_rekordbox_info)
        self.loader.start()

    def _on_loaded(self, tracks: list, folder: str):
        self.folder = folder
        self.settings.last_folder = folder
        self.settings.save()
        self.editor.set_track(None)
        self.model.set_tracks(tracks)
        self.proxy.sort(-1)
        self.setWindowTitle(f"{APP_NAME} — {Path(folder).name}")
        self._update_empty()
        self._update_actions()
        self._update_counts()
        n_new = sum(1 for t in tracks if not t.analyzed)
        if not tracks:
            self.statusBar().showMessage("No audio files found in that folder", 6000)
        elif n_new:
            self.statusBar().showMessage(f"{len(tracks)} tracks — {n_new} not analyzed yet. Click Analyze.", 8000)
        else:
            self.statusBar().showMessage(f"{len(tracks)} tracks loaded (all analyzed)", 5000)
        if tracks:
            self.table.selectRow(0)
        self._refresh_queue = [t for t in tracks if t.needs_cue_refresh]
        if self._refresh_queue:
            self._refresh_total = len(self._refresh_queue)
            QTimer.singleShot(50, self._refresh_step)

    def _refresh_step(self):
        """Tracks analyzed before v1.4.2 had cues placed from slightly drifting waveform data. Re-place them (only
        tracks the DJ hasn't edited or reviewed), a few per tick so the window stays responsive."""
        cs = self.settings.cue_settings()
        for _ in range(4):
            if not self._refresh_queue:
                break
            t = self._refresh_queue.pop(0)
            if self.analysis.is_queued(t) or not t.needs_cue_refresh:
                continue
            try:
                if self.settings.use_rekordbox:
                    t.backfill_rb_wave()
                t.regenerate_cues(cs)
                t.cache_version = 8
                t.save()
                self.model.refresh_track(t)
                if t is self.editor.track:
                    self.editor.refresh()
            except Exception:
                pass
        done = self._refresh_total - len(self._refresh_queue)
        if self._refresh_queue:
            self.statusBar().showMessage(f"Updating cues to the corrected timing… {done}/{self._refresh_total}")
            QTimer.singleShot(1, self._refresh_step)
        else:
            self.statusBar().showMessage(f"Cues updated on {self._refresh_total} tracks (corrected waveform timing)", 6000)

    def _on_rekordbox_info(self, found: int, total: int, err: str):
        self.rb_found = found
        if not self.settings.use_rekordbox:
            self.rb_label.setText("Analysis: CueForge")
        elif found < 0:
            self.rb_label.setText("rekordbox library not found — using CueForge analysis")
            self.rb_label.setToolTip(err or "rekordbox isn't installed or its library couldn't be opened")
        else:
            self.rb_label.setText(f"rekordbox: {found}/{total} tracks found")
            self.rb_label.setToolTip("Tracks in your rekordbox library get rekordbox's exact grid, BPM, key and phrase-based cues.\n"
                                     "Others are analyzed by CueForge. Add the folder to rekordbox and let it analyze to switch them over.")

    # ------------------------------------------------------------------ analysis
    def _ensure_model(self, then, tracks=None) -> None:
        if tracks is not None and self.settings.use_rekordbox:
            try:
                from .. import rbsource
                if rbsource.available() and all(rbsource.has(t.path) for t in tracks):
                    then()   # everything comes from rekordbox: no beat model needed
                    return
            except Exception:
                pass
        if beatmodel.model_path() is not None:
            then()
            return
        ret = QMessageBox.question(self, "Download beat model",
                                   "CueForge needs to download its beat-tracking model once (about 85 MB).\n\nDownload now?",
                                   QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes)
        if ret != QMessageBox.Yes:
            return
        dlg = QProgressDialog("Downloading beat model…", "Cancel", 0, 100, self)
        dlg.setWindowTitle(APP_NAME)
        dlg.setWindowModality(Qt.WindowModal)
        dlg.setMinimumDuration(0)
        dlg.setValue(0)
        self.downloader = ModelDownloader(self)
        self.downloader.progress.connect(lambda d, t: dlg.setValue(int(d * 100 / t)) if t else None)
        dlg.canceled.connect(self.downloader.cancel)

        def done(ok: bool, err: str):
            dlg.close()
            if ok:
                then()
            elif "cancel" not in err.lower():
                QMessageBox.warning(self, APP_NAME, f"Model download failed:\n{err}\n\nCheck your internet connection and try again.")

        self.downloader.done.connect(done)
        self.downloader.start()

    def _start(self, tracks: list[Track]):
        tracks = [t for t in tracks if not self.analysis.is_queued(t)]
        if not tracks:
            return

        def go():
            for t in tracks:
                self.model.status_override[id(t)] = "Queued"
            self.model.refresh_all()
            self.analysis.start(tracks, self.settings.cue_settings(), (self.settings.bpm_min, self.settings.bpm_max),
                                self.settings.jobs, self.settings.use_rekordbox)
            self.pbar.setVisible(True)
            self._update_actions()
            if self.editor.track in tracks:
                self.editor.set_track(self.editor.track, locked=True)

        self._ensure_model(go, tracks)

    def analyze_new(self):
        todo = [t for t in self.model.tracks if not t.analyzed]
        if not todo:
            self.statusBar().showMessage("Everything is already analyzed. Use the ▾ menu to re-analyze.", 5000)
            return
        self._start(todo)

    def selected_tracks(self) -> list[Track]:
        rows = sorted({self.proxy.mapToSource(i).row() for i in self.table.selectionModel().selectedRows()})
        return [self.model.tracks[r] for r in rows]

    def analyze_selected(self, force: bool):
        sel = self.selected_tracks()
        if not sel:
            return
        if force:
            edited = sum(1 for t in sel if t.edited or t.reviewed)
            if edited and QMessageBox.question(self, APP_NAME, f"Re-analyze {len(sel)} track(s)?\n{edited} of them have edits that will be lost.") != QMessageBox.Yes:
                return
            self._start(sel)
        else:
            todo = [t for t in sel if not t.analyzed]
            if not todo:
                self.statusBar().showMessage("Selected tracks are already analyzed — use Re-analyze to start over.", 5000)
                return
            self._start(todo)

    def redo_all_cues(self):
        tracks = [t for t in self.model.tracks if t.analyzed and not self.analysis.is_queued(t)]
        if not tracks:
            return
        if QMessageBox.question(self, APP_NAME, f"Place cues again on all {len(tracks)} analyzed tracks with the "
                                f"current cue style? Cues you moved or added will be replaced (Ctrl+Z undoes it per "
                                f"track).") != QMessageBox.Yes:
            return
        cs = self.settings.cue_settings()
        for t in tracks:
            try:
                t.checkpoint()
                t.regenerate_cues(cs)
                t.edited = t.reviewed = False
                t.save()
                self.model.refresh_track(t)
            except Exception:
                pass
        self.editor.refresh()
        self._update_counts()
        self.statusBar().showMessage(f"Cues placed again on {len(tracks)} tracks", 6000)

    def reanalyze_all(self):
        if QMessageBox.question(self, APP_NAME, f"Re-analyze all {len(self.model.tracks)} tracks? All edits will be lost.") == QMessageBox.Yes:
            self._start(list(self.model.tracks))

    def _on_track_started(self, t: Track):
        self.model.status_override[id(t)] = "Analyzing…"
        self.model.refresh_track(t)

    def _on_track_finished(self, t: Track, err: str):
        self.model.status_override.pop(id(t), None)
        self.model.refresh_track(t)
        if t is self.editor.track:
            self.editor.set_track(t, locked=False)
        self._update_counts()

    def _on_progress(self, done: int, total: int):
        self.pbar.setMaximum(max(1, total))
        self.pbar.setValue(done)
        self.pbar.setFormat(f"Analyzing {done}/{total}")

    def _on_all_done(self, ok: int, failed: int, cancelled: bool):
        self.pbar.setVisible(False)
        for k in list(self.model.status_override):
            self.model.status_override.pop(k, None)
        self.model.refresh_all()
        self._update_actions()
        self._update_counts()
        if self.editor.track is not None:
            self.editor.set_track(self.editor.track, locked=False)
        msg = f"Analysis {'stopped' if cancelled else 'finished'}: {ok} done" + (f", {failed} failed" if failed else "")
        self.statusBar().showMessage(msg, 10000)

    # ------------------------------------------------------------------ selection / editing
    def _on_current_changed(self, cur, prev):
        if not cur.isValid():
            self.editor.set_track(None)
            return
        t = self.model.tracks[self.proxy.mapToSource(cur).row()]
        if t is not self.editor.track:
            self.editor.set_track(t, locked=self.analysis.is_queued(t))

    def _on_edited(self, t: Track):
        self.model.refresh_track(t)
        self._update_counts()

    def select_relative(self, d: int):
        n = self.proxy.rowCount()
        if n == 0:
            return
        cur = self.table.currentIndex()
        r = cur.row() if cur.isValid() else -1
        r = max(0, min(n - 1, r + d))
        idx = self.proxy.index(r, C_TITLE)
        self.table.selectionModel().setCurrentIndex(idx, QItemSelectionModel.ClearAndSelect | QItemSelectionModel.Rows)
        self.table.scrollTo(idx)

    def review_and_next(self):
        self.editor.mark_reviewed()
        self.select_relative(1)

    def _table_menu(self, pos):
        sel = self.selected_tracks()
        if not sel:
            return
        m = QMenu(self)
        m.addAction(f"Analyze ({len(sel)})", lambda: self.analyze_selected(force=False))
        m.addAction("Re-analyze (discard edits)…", lambda: self.analyze_selected(force=True))
        m.addSeparator()
        m.addAction("Mark reviewed", lambda: self._set_reviewed(sel, True))
        m.addAction("Mark not reviewed", lambda: self._set_reviewed(sel, False))
        m.addSeparator()
        m.addAction("Show in folder", lambda: self._reveal(sel[0]))
        m.exec(self.table.viewport().mapToGlobal(pos))

    def _set_reviewed(self, tracks, on):
        for t in tracks:
            if t.analyzed:
                t.reviewed = on
                t.save()
                self.model.refresh_track(t)
        self.editor.refresh()
        self._update_counts()

    def _reveal(self, t: Track):
        import subprocess
        import sys
        if sys.platform.startswith("win"):
            subprocess.Popen(["explorer", "/select,", str(t.path)])
        elif sys.platform == "darwin":
            subprocess.Popen(["open", "-R", str(t.path)])

    # ------------------------------------------------------------------ export
    def export_dialog(self):
        if self.analysis.busy:
            if QMessageBox.question(self, APP_NAME, "Analysis is still running. Export the tracks that are done so far?") != QMessageBox.Yes:
                return
        tracks = [self.model.tracks[self.proxy.mapToSource(self.proxy.index(r, 0)).row()] for r in range(self.proxy.rowCount())]
        analyzed = [t for t in tracks if t.analyzed and not self.analysis.is_queued(t)]
        reviewed = [t for t in analyzed if t.reviewed]
        selected = [t for t in self.selected_tracks() if t.analyzed and not self.analysis.is_queued(t)]
        playlist = f"{Path(self.folder).name} (CueForge)" if self.folder else "CueForge"
        dlg = ExportDialog(self.settings, playlist, len(analyzed), len(reviewed), len(selected), self)
        if not dlg.exec():
            return
        chosen = {"all": analyzed, "reviewed": reviewed, "selected": selected}[dlg.scope]
        if not chosen:
            QMessageBox.information(self, APP_NAME, "No analyzed tracks to export.")
            return
        name = dlg.playlist.text().strip() or playlist
        if self.settings.review_before_export:
            from .review import ReviewDialog
            rv = ReviewDialog(chosen, self.settings, self)
            if not rv.exec():
                return
            chosen = rv.accepted_tracks()
            for t in chosen:
                self.model.refresh_track(t)
            if self.editor.track in chosen:
                self.editor.refresh()
            if not chosen:
                return
        if self.settings.export_target == "rekordbox":
            self._write_to_rekordbox(chosen, name)
            return
        path = self.settings.export_path
        existing = None
        if self.settings.protect_existing:
            try:
                existing = read_rekordbox_collection(self.settings.rekordbox_collection_xml)
            except Exception as e:
                QMessageBox.warning(self, APP_NAME, f"Couldn't read the rekordbox collection XML:\n{e}")
                return
        try:
            export(chosen, path, self.settings.export_options(name, existing), merge=self.settings.export_merge)
        except NotCueForgeXML:
            QMessageBox.warning(self, APP_NAME, f"{path}\nwasn't written by CueForge, so it won't be overwritten.\n"
                                "Pick a different file name (or untick 'Keep playlists already in this file').")
            return
        except Exception as e:
            QMessageBox.critical(self, APP_NAME, f"Export failed:\n{e}")
            return
        self.settings.save()
        ExportDoneDialog(path, name, len(chosen), self.settings.rekordbox_collection_xml if existing is not None else "", self).exec()

    def _write_to_rekordbox(self, tracks: list, name: str):
        from ..rbwrite import RekordboxRunning, write_cues
        while True:
            try:
                QApplication.setOverrideCursor(Qt.WaitCursor)
                try:
                    rep = write_cues(tracks, self.settings.export_options(name, None),
                                     protect_existing=self.settings.protect_existing)
                finally:
                    QApplication.restoreOverrideCursor()
                break
            except RekordboxRunning:
                if QMessageBox.question(self, APP_NAME, "rekordbox is open. Close it (it rewrites its library when it "
                                        "quits), then click Retry.", QMessageBox.Retry | QMessageBox.Cancel) != QMessageBox.Retry:
                    return
            except Exception as e:
                QMessageBox.critical(self, APP_NAME, f"Couldn't write to rekordbox — nothing was changed.\n\n{e}")
                return
        self.settings.save()
        msg = f"Wrote {rep.cues} cues to {rep.written} track(s) in rekordbox.\nOpen rekordbox and they're there."
        if rep.backup:
            msg += f"\n\nYour library was backed up first:\n{rep.backup}"
        if rep.not_in_rekordbox:
            n = len(rep.not_in_rekordbox)
            msg += (f"\n\n{n} track(s) aren't in your rekordbox collection yet, so they got no cues "
                    f"(add them to rekordbox and export again, or use the XML option):\n  "
                    + "\n  ".join(rep.not_in_rekordbox[:8]) + ("\n  …" if n > 8 else ""))
        QMessageBox.information(self, APP_NAME, msg)

    def _on_profile(self, i: int):
        prof = self.profile.itemData(i)
        if prof == self.settings.cue_profile:
            return
        self.settings.cue_profile = prof
        self.settings.save()
        self.reapply_cue_style()

    def reapply_cue_style(self):
        """Re-place cues on every analyzed track the user hasn't edited by hand (undo still works per track)."""
        cs = self.settings.cue_settings()
        done = kept = 0
        for t in self.model.tracks:
            if not t.analyzed or self.analysis.is_queued(t):
                continue
            if t.edited or t.reviewed:
                kept += 1
                continue
            try:
                t.checkpoint()
                t.regenerate_cues(cs)
                t.save()
                self.model.refresh_track(t)
                done += 1
            except Exception:
                pass
        self.editor.refresh()
        self._update_counts()
        msg = f"Cues re-placed on {done} track{'s' if done != 1 else ''}"
        if kept:
            msg += f"; {kept} edited/reviewed track{'s' if kept != 1 else ''} kept their cues (use ↻ Re-detect cues on those)"
        self.statusBar().showMessage(msg, 8000)

    def settings_dialog(self):
        before = self.settings.use_rekordbox
        style_before = (self.settings.lead_bars, self.settings.loop_bars, self.settings.cue_types)
        gpu_before = self.settings.gpu_waveform
        if SettingsDialog(self.settings, self).exec():
            self.settings.save()
            self.editor.detail.set_color_mode(self.settings.waveform_colors)
            self.editor.overview.set_color_mode(self.settings.waveform_colors)
            if gpu_before != self.settings.gpu_waveform:
                QMessageBox.information(self, APP_NAME, "The GPU waveform setting applies after restarting CueForge.")
            self.statusBar().showMessage("Settings saved", 3000)
            if (self.settings.cue_profile == "phrasing"
                    and style_before != (self.settings.lead_bars, self.settings.loop_bars, self.settings.cue_types)):
                self.reapply_cue_style()
            if before != self.settings.use_rekordbox and self.model.tracks:
                QMessageBox.information(self, APP_NAME, "Analysis source changed. Use Analyze ▾ → Re-analyze to apply it "
                                        "to tracks that are already analyzed.")

    # ------------------------------------------------------------------ keys
    def eventFilter(self, obj: QObject, ev: QEvent) -> bool:
        if ev.type() != QEvent.KeyPress or not self.isActiveWindow():
            return False
        fw = QApplication.focusWidget()
        if isinstance(fw, (QLineEdit, QAbstractSpinBox, QTextEdit)) or (isinstance(fw, QComboBox) and fw.isEditable()):
            if ev.key() == Qt.Key_Escape and fw is not None:
                fw.clearFocus()
                self.table.setFocus()
                return True
            return False
        if QApplication.activeModalWidget() is not None or QApplication.activePopupWidget() is not None:
            return False
        return self._handle_key(ev)

    def _handle_key(self, ev) -> bool:
        k = ev.key()
        mods = ev.modifiers()
        ctrl = bool(mods & Qt.ControlModifier)
        shift = bool(mods & Qt.ShiftModifier)
        ed = self.editor
        digits = {Qt.Key_1: 0, Qt.Key_2: 1, Qt.Key_3: 2, Qt.Key_4: 3, Qt.Key_5: 4, Qt.Key_6: 5, Qt.Key_7: 6, Qt.Key_8: 7}
        shifted = {Qt.Key_Exclam: 0, Qt.Key_At: 1, Qt.Key_NumberSign: 2, Qt.Key_Dollar: 3, Qt.Key_Percent: 4,
                   Qt.Key_AsciiCircum: 5, Qt.Key_Ampersand: 6, Qt.Key_Asterisk: 7}
        if k == Qt.Key_Space and not ctrl:
            ed.toggle_play()
            return True
        if (k in digits or k in shifted) and not ctrl:
            if k in shifted or shift:
                ed.set_hot_cue(shifted.get(k, digits.get(k)))
            else:
                ed.jump_to_slot(digits[k])
            return True
        if k in (Qt.Key_Left, Qt.Key_Right):
            sign = 1 if k == Qt.Key_Right else -1
            if ctrl and ed.detail.selected_cue is not None and not shift:
                ed.move_selected(sign)
            else:
                ed.step(sign * (16 if ctrl else 4 if shift else 1))
            return True
        if k in (Qt.Key_Up, Qt.Key_Down) and not ctrl:
            self.select_relative(-1 if k == Qt.Key_Up else 1)
            return True
        if k in (Qt.Key_Return, Qt.Key_Enter) and ctrl:
            self.review_and_next()
            return True
        if k in (Qt.Key_Delete, Qt.Key_Backspace) and not ctrl:
            ed.delete_selected()
            return True
        if k == Qt.Key_M and not ctrl:
            ed.add_cue_at(self.player.position(), slot=-1)
            return True
        if k == Qt.Key_Z and ctrl and not shift:
            ed.undo()
            return True
        if (k == Qt.Key_Y and ctrl) or (k == Qt.Key_Z and ctrl and shift):
            ed.redo()
            return True
        if k in (Qt.Key_Plus, Qt.Key_Equal) and not ctrl:
            ed.detail.zoom(0.8)
            return True
        if k in (Qt.Key_Minus, Qt.Key_Underscore) and not ctrl:
            ed.detail.zoom(1.25)
            return True
        if k == Qt.Key_Home:
            ed.seek(0.0)
            return True
        if k == Qt.Key_End and ed.track is not None:
            ed.seek(max(0.0, ed.track.duration - 10))
            return True
        if k == Qt.Key_Escape:
            ed.select_cue(None)
            return True
        return False

    # ------------------------------------------------------------------ misc
    def _tick(self):
        if self.editor.track is not None and not self.editor.frame_paced:
            self.editor.update_position()

    def _restore_geometry(self):
        try:
            if self.settings.geometry:
                self.restoreGeometry(QByteArray.fromHex(self.settings.geometry.encode()))
            if self.settings.splitter:
                self.split.restoreState(QByteArray.fromHex(self.settings.splitter.encode()))
        except Exception:
            pass

    def closeEvent(self, ev):
        if self.analysis.busy:
            if QMessageBox.question(self, APP_NAME, "Analysis is running. Stop it and quit?") != QMessageBox.Yes:
                ev.ignore()
                return
            self.analysis.cancel()
            self.analysis.pool.waitForDone(5000)
        self.player.stop()
        self.settings.geometry = bytes(self.saveGeometry().toHex()).decode()
        self.settings.splitter = bytes(self.split.saveState().toHex()).decode()
        self.settings.save()
        for w in (self.editor.detail, self.editor.overview):
            w.release_gl()
        super().closeEvent(ev)


__all__ = ["MainWindow", "__version__"]
