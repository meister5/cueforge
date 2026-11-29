"""Gapless audio preview: the track is decoded into memory and streamed to the sound card by CueForge itself.

Loops wrap on the exact sample inside the stream (no seeking, so no dropout each time round), and playback uses
the same decoder as the analysis, so the playhead, waveform and cues share one timeline."""
from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np
from PySide6.QtCore import QIODevice, QObject, Signal
from PySide6.QtMultimedia import QAudio, QAudioFormat, QAudioSink, QMediaDevices

from .pcm import PCMSource

SR = 44100
CH = 2
BYTES_PER_FRAME = 2 * CH


class _Feed(QIODevice):
    """Pull-mode device: the audio sink asks for bytes, we hand out frames from the PCM source."""

    def __init__(self, src: PCMSource, parent=None):
        super().__init__(parent)
        self.src = src

    def readData(self, maxlen: int) -> bytes:  # noqa: N802 (Qt API)
        frames = max(0, int(maxlen) // BYTES_PER_FRAME)
        return self.src.read(frames).tobytes() if frames else b""

    def writeData(self, data) -> int:  # noqa: N802
        return 0

    def bytesAvailable(self) -> int:  # noqa: N802
        return (0 if self.src.at_end else 1 << 20) + super().bytesAvailable()

    def isSequential(self) -> bool:  # noqa: N802
        return True


class Player(QObject):
    stateChanged = Signal(bool)   # playing?
    error = Signal(str)
    _decoded = Signal(object, object, object)    # token, pcm or None, error text

    def __init__(self, parent=None):
        super().__init__(parent)
        self._path: Path | None = None
        self._src: PCMSource | None = None
        self._feed: _Feed | None = None
        self._sink: QAudioSink | None = None
        self._volume = 0.8
        self._token = 0
        self._pos = 0.0               # position while not playing / before audio starts
        self._want_play = False
        self._want_loop: tuple[float, float] | None = None
        self._playing = False
        self._last_us = -1
        self._last_us_at = 0.0
        self._decoded.connect(self._on_decoded)

    # ---- loading (decoded on a background thread) ----
    def load(self, path: Path | None) -> None:
        self.stop()
        self._path = path
        self._src = None
        self._feed = None
        self._pos = 0.0
        self._want_play = False
        self._want_loop = None
        self._token += 1
        if path is None:
            return
        token = self._token

        def work():
            try:
                from ..audio import decode_stereo_s16
                pcm = decode_stereo_s16(path, SR)
                self._decoded.emit(token, pcm, None)
            except Exception as e:  # pragma: no cover - depends on file
                self._decoded.emit(token, None, str(e))
        threading.Thread(target=work, daemon=True).start()

    def _on_decoded(self, token, pcm, err) -> None:
        if token != self._token:
            return                      # a newer track was loaded meanwhile
        if pcm is None:
            self.error.emit(f"Cannot play this file: {err}")
            return
        self._src = PCMSource(pcm, SR)
        self._src.seek(self._pos)
        if self._want_loop:
            self._src.set_loop(*self._want_loop)
        if self._want_play:
            self._start_sink()

    @property
    def ready(self) -> bool:
        return self._src is not None

    @property
    def duration(self) -> float:
        return self._src.n / SR if self._src else 0.0

    # ---- api ----
    def set_volume(self, v: float) -> None:
        self._volume = max(0.0, min(1.0, v))
        if self._sink is not None:
            self._sink.setVolume(self._volume)

    def volume(self) -> float:
        return self._volume

    @property
    def playing(self) -> bool:
        return self._playing

    def position(self) -> float:
        if not self._playing or self._sink is None or self._src is None:
            return self._pos
        us = self._sink.processedUSecs()
        now = time.monotonic()
        if us != self._last_us:
            self._last_us, self._last_us_at = us, now
        # the sink reports in steps of its audio period: interpolate between reports (capped)
        us_now = us + min(now - self._last_us_at, 0.06) * 1e6
        frames = int(us_now * SR / 1e6)
        return self._src.source_time_at(min(frames, max(0, self._src.served - 1)))

    def seek(self, t: float) -> None:
        t = max(0.0, t)
        was = self._playing
        if was:
            self._stop_sink()
        self._pos = t
        if self._src is not None:
            self._src.seek(t)
        if was:
            self._start_sink()

    def set_loop(self, start: float, end: float) -> None:
        self._want_loop = (start, end)
        if self._src is not None:
            self._src.set_loop(start, end)

    def clear_loop(self) -> None:
        self._want_loop = None
        if self._src is not None:
            self._src.clear_loop()

    def play(self) -> None:
        if self._path is None:
            return
        self._want_play = True
        if self._src is not None and not self._playing:
            if self._src.at_end:
                self._src.seek(0.0)
                self._pos = 0.0
            self._start_sink()

    def pause(self) -> None:
        self._want_play = False
        if self._playing:
            self._pos = self.position()
            self._stop_sink()
            if self._src is not None:
                self._src.seek(self._pos)

    def toggle(self) -> None:
        self.pause() if self._playing else self.play()

    def stop(self) -> None:
        self._want_play = False
        if self._playing:
            self._pos = self.position()
        self._stop_sink()

    def play_from(self, t: float) -> None:
        self.seek(t)
        self.play()

    # ---- sink ----
    def _start_sink(self) -> None:
        dev = QMediaDevices.defaultAudioOutput()
        fmt = QAudioFormat()
        fmt.setSampleRate(SR)
        fmt.setChannelCount(CH)
        fmt.setSampleFormat(QAudioFormat.Int16)
        if dev.isNull():
            self.error.emit("No audio output device")
            return
        self._sink = QAudioSink(dev, fmt, self)
        self._sink.setBufferSize(int(SR * BYTES_PER_FRAME * 0.08))   # ~80 ms: low latency, no underruns
        self._sink.setVolume(self._volume)
        self._sink.stateChanged.connect(self._on_sink_state)
        self._feed = _Feed(self._src, self)
        self._feed.open(QIODevice.ReadOnly)
        self._last_us, self._last_us_at = -1, time.monotonic()
        self._sink.start(self._feed)
        if not self._playing:
            self._playing = True
            self.stateChanged.emit(True)

    def _stop_sink(self) -> None:
        sink, self._sink = self._sink, None
        if sink is not None:
            try:
                sink.stateChanged.disconnect(self._on_sink_state)
            except (RuntimeError, TypeError):
                pass
            sink.stop()
            sink.deleteLater()
        if self._feed is not None:
            self._feed.close()
            self._feed = None
        if self._playing:
            self._playing = False
            self.stateChanged.emit(False)

    def _on_sink_state(self, st) -> None:
        if st == QAudio.State.IdleState and self._src is not None and self._src.at_end:
            self._pos = self.duration
            self._want_play = False
            self._stop_sink()
        elif st == QAudio.State.StoppedState and self._sink is not None and self._sink.error() != QAudio.Error.NoError:
            self.error.emit(f"Audio output error: {self._sink.error()}")
            self._stop_sink()


__all__ = ["Player", "SR", "np"]
