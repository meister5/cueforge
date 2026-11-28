"""Audio preview player with a smooth, interpolated position."""
from __future__ import annotations

import time
from pathlib import Path

from PySide6.QtCore import QObject, QUrl, Signal
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer


class Player(QObject):
    stateChanged = Signal(bool)   # playing?
    error = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._mp = QMediaPlayer(self)
        self._out = QAudioOutput(self)
        self._mp.setAudioOutput(self._out)
        self._out.setVolume(0.8)
        self._path: Path | None = None
        self._pos = 0.0           # seconds, last known
        self._stamp = time.monotonic()
        self._pending_seek: float | None = None
        self._loaded = False
        self._guard_until = 0.0
        self._guard_target = 0.0
        self._mp.positionChanged.connect(self._on_pos)
        self._mp.playbackStateChanged.connect(self._on_state)
        self._mp.mediaStatusChanged.connect(self._on_status)
        self._mp.errorOccurred.connect(lambda e, s: self.error.emit(s))

    # ---- api ----
    def load(self, path: Path | None) -> None:
        self.stop()
        self._path = path
        self._pos = 0.0
        self._loaded = False
        self._pending_seek = None
        self._mp.setSource(QUrl.fromLocalFile(str(path)) if path else QUrl())

    def set_volume(self, v: float) -> None:
        self._out.setVolume(max(0.0, min(1.0, v)))

    def volume(self) -> float:
        return self._out.volume()

    @property
    def playing(self) -> bool:
        return self._mp.playbackState() == QMediaPlayer.PlayingState

    def position(self) -> float:
        if self.playing and self._pending_seek is None:
            return self._pos + (time.monotonic() - self._stamp) * self._mp.playbackRate()
        return self._pos

    def seek(self, t: float) -> None:
        t = max(0.0, t)
        self._pos = t
        self._stamp = time.monotonic()
        self._guard_until = time.monotonic() + 0.35
        self._guard_target = t
        if self._loaded:
            self._mp.setPosition(int(round(t * 1000)))
        else:
            self._pending_seek = t

    def play(self) -> None:
        if self._path is None:
            return
        self._stamp = time.monotonic()
        self._mp.play()

    def pause(self) -> None:
        self._pos = self.position()
        self._mp.pause()

    def toggle(self) -> None:
        self.pause() if self.playing else self.play()

    def stop(self) -> None:
        self._mp.stop()

    def play_from(self, t: float) -> None:
        self.seek(t)
        self.play()

    # ---- internals ----
    def _on_pos(self, ms: int) -> None:
        if self._pending_seek is not None:
            return
        new = ms / 1000.0
        if time.monotonic() < self._guard_until and abs(new - self._guard_target) > 0.25:
            return  # stale report from before a seek
        # Only resync when the reported position is meaningfully different (avoids jitter)
        if not self.playing or abs(new - self.position()) > 0.04:
            self._pos = new
            self._stamp = time.monotonic()

    def _on_state(self, st) -> None:
        if st != QMediaPlayer.PlayingState:
            self._pos = self._mp.position() / 1000.0 if st == QMediaPlayer.StoppedState and self._pos == 0 else self._pos
        else:
            self._stamp = time.monotonic()
        self.stateChanged.emit(st == QMediaPlayer.PlayingState)

    def _on_status(self, status) -> None:
        if status in (QMediaPlayer.LoadedMedia, QMediaPlayer.BufferedMedia):
            self._loaded = True
            if self._pending_seek is not None:
                t = self._pending_seek
                self._pending_seek = None
                self._mp.setPosition(int(round(t * 1000)))
                self._pos = t
                self._stamp = time.monotonic()
        elif status == QMediaPlayer.EndOfMedia:
            self._pos = self._mp.duration() / 1000.0
        elif status == QMediaPlayer.InvalidMedia:
            self.error.emit("Cannot play this file")
