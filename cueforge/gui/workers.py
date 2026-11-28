"""Background work: folder scanning, model download, analysis."""
from __future__ import annotations

import threading
import traceback
from pathlib import Path

from PySide6.QtCore import QObject, QRunnable, QThread, QThreadPool, Signal

from .. import beatmodel
from ..audio import scan_folder
from ..library import Track, analyze
from ..structure import CueSettings


class FolderLoader(QThread):
    progress = Signal(int, int)
    loaded = Signal(list, str)        # tracks, folder
    failed = Signal(str)
    rekordbox = Signal(int, int, str) # tracks found in rekordbox, total, error

    def __init__(self, folder: str, recursive: bool, parent=None):
        super().__init__(parent)
        self.folder, self.recursive = folder, recursive
        self._stop = False

    def stop(self):
        self._stop = True

    def run(self):
        try:
            files = scan_folder(self.folder, self.recursive)
            tracks = []
            for i, f in enumerate(files):
                if self._stop:
                    return
                try:
                    tracks.append(Track.from_path(f))
                except Exception as e:  # unreadable file: still list it with an error
                    t = Track(path=f)
                    t.error = f"Cannot read file: {e}"
                    tracks.append(t)
                if i % 10 == 0:
                    self.progress.emit(i + 1, len(files))
            self.loaded.emit(tracks, self.folder)
            try:
                from .. import rbsource
                if rbsource.available(refresh=True):
                    found = sum(1 for t in tracks if rbsource.has(t.path))
                    self.rekordbox.emit(found, len(tracks), "")
                else:
                    self.rekordbox.emit(-1, len(tracks), rbsource.last_error())
            except Exception as e:
                self.rekordbox.emit(-1, len(tracks), str(e))
        except Exception as e:
            self.failed.emit(str(e))


class ModelDownloader(QThread):
    progress = Signal(int, int)
    done = Signal(bool, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def run(self):
        try:
            beatmodel.download_model(lambda d, t: self.progress.emit(d, t), lambda: self._cancel)
            self.done.emit(True, "")
        except Exception as e:
            self.done.emit(False, str(e))


class _Bridge(QObject):
    started = Signal(object)
    finished = Signal(object, str)    # track, error ('' = ok, 'cancelled')


class _Job(QRunnable):
    def __init__(self, track: Track, bridge: _Bridge, cancel_event: threading.Event, settings: CueSettings,
                 bpm_range: tuple[float, float], use_rekordbox: bool = True):
        super().__init__()
        self.track, self.bridge, self.cancel_event = track, bridge, cancel_event
        self.settings, self.bpm_range, self.use_rekordbox = settings, bpm_range, use_rekordbox
        self.setAutoDelete(True)

    def run(self):
        if self.cancel_event.is_set():
            self.bridge.finished.emit(self.track, "cancelled")
            return
        self.bridge.started.emit(self.track)
        try:
            analyze(self.track, self.settings, self.bpm_range, cancelled=self.cancel_event.is_set,
                    use_rekordbox=self.use_rekordbox)
            self.bridge.finished.emit(self.track, "")
        except InterruptedError:
            self.bridge.finished.emit(self.track, "cancelled")
        except Exception as e:
            traceback.print_exc()
            self.track.error = str(e) or e.__class__.__name__
            self.bridge.finished.emit(self.track, self.track.error)


class AnalysisManager(QObject):
    trackStarted = Signal(object)
    trackFinished = Signal(object, str)
    progress = Signal(int, int)        # done, total
    allDone = Signal(int, int, bool)   # ok, failed, cancelled

    def __init__(self, parent=None):
        super().__init__(parent)
        self.pool = QThreadPool(self)
        self._bridge = _Bridge()
        self._bridge.started.connect(self.trackStarted)
        self._bridge.finished.connect(self._on_finished)
        self._cancel = threading.Event()
        self._total = self._done = self._ok = self._failed = 0
        self.running: set[int] = set()   # id(track) queued or running

    @property
    def busy(self) -> bool:
        return self._done < self._total

    def is_queued(self, track: Track) -> bool:
        return id(track) in self.running

    def start(self, tracks: list[Track], settings: CueSettings, bpm_range: tuple[float, float], jobs: int,
              use_rekordbox: bool = True) -> None:
        tracks = [t for t in tracks if id(t) not in self.running]
        if not tracks:
            return
        if not self.busy:
            self._cancel = threading.Event()
            self._total = self._done = self._ok = self._failed = 0
        self.pool.setMaxThreadCount(max(1, jobs))
        beatmodel.configure_threads(jobs)
        self._total += len(tracks)
        for t in tracks:
            t.error = ""
            self.running.add(id(t))
            self.pool.start(_Job(t, self._bridge, self._cancel, settings, bpm_range, use_rekordbox))
        self.progress.emit(self._done, self._total)

    def cancel(self) -> None:
        self._cancel.set()

    def _on_finished(self, track: Track, err: str) -> None:
        self.running.discard(id(track))
        self._done += 1
        if err == "":
            self._ok += 1
        elif err != "cancelled":
            self._failed += 1
        self.trackFinished.emit(track, err)
        self.progress.emit(self._done, self._total)
        if self._done >= self._total:
            self.allDone.emit(self._ok, self._failed, self._cancel.is_set())


__all__ = ["FolderLoader", "ModelDownloader", "AnalysisManager", "Path"]
