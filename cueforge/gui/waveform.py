"""Overview + zoomed detail waveform widgets with beat grid, sections and cue markers."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QLineF, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import QWidget
import os
import time

from .wavedata import column_heights, display_wave
from . import wavegl

from ..features import WAVE_FPS
from ..library import Track
from ..structure import SLOT_LETTERS, Cue
from . import theme

LOW_C = QColor(32, 110, 255)
MID_C = QColor(255, 156, 40)
HIGH_C = QColor(240, 240, 255)


def _fmt(t: float) -> str:
    t = max(0.0, t)
    return f"{int(t // 60)}:{t % 60:05.2f}"



VOX_C = QColor("#4da3ff")


def vocal_runs(track, t0: float, t1: float) -> list[tuple[float, float]]:
    """Stretches in [t0, t1] where rekordbox detected vocals, as (start, end) seconds."""
    vc = track.vocal_curve() if hasattr(track, "vocal_curve") else None
    if vc is None:
        return []
    from ..library import VOCAL_LEVEL
    t, lv = vc
    on = lv >= VOCAL_LEVEL
    m = (t >= t0 - 1) & (t <= t1 + 1)
    if not m.any():
        return []
    idx = np.where(m)[0]
    seg = on[idx]
    d = np.diff(np.concatenate([[0], seg.astype(np.int8), [0]]))
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
    step = (t[1] - t[0]) if len(t) > 1 else 0.05
    return [(float(t[idx[a]]), float(t[idx[b - 1]] + step)) for a, b in zip(starts, ends)]


def mix_windows(track) -> list[tuple[float, float, str, QColor]]:
    """(start, end, label, colour) for the phrasing mix-in (Mix In -> in point) and mix-out (Mix Out -> Out) windows."""
    hot = sorted([c for c in track.cues if c.slot >= 0 and not c.is_loop], key=lambda c: c.time)
    out = []
    for kind_a, kind_b, label in (("mixin", None, "MIX IN"), ("mixout", "out", "MIX OUT")):
        a = next((c for c in hot if c.kind == kind_a), None)
        if a is None:
            continue
        b = next((c for c in hot if c.time > a.time + 0.05 and (kind_b is None or c.kind == kind_b)), None)
        if b is None:
            continue
        bars = ""
        if track.grid is not None and track.grid.bpm:
            n = round((b.time - a.time) / (240.0 / track.grid.bpm))
            bars = f"  ·  {n} bars → {b.name}"
        out.append((a.time, b.time, label + bars, QColor(a.color)))
    return out

SHOW_FPS = bool(os.environ.get("CUEFORGE_FPS"))
BG = QColor("#111317")


class _Base:
    """Shared logic for the CPU (QWidget) and GPU (QOpenGLWidget) versions of both waveform views."""

    is_gl = False

    def __init__(self, parent=None):
        super().__init__(parent)
        self.track: Track | None = None
        self.position = 0.0
        self.selected_cue: Cue | None = None
        self.color_mode = "3band"
        self.animating = False
        self._dw = None
        self._dw_track = None
        self._frames: list[float] = []
        self.setMouseTracking(True)

    def set_track(self, track: Track | None) -> None:
        self.track = track
        self.selected_cue = None
        self.position = 0.0
        self.invalidate()

    def invalidate(self) -> None:
        self._dw_track = None   # waveform data may have changed (re-analysis)
        self.update()

    def frames_flowing(self) -> bool:
        return False

    def release_gl(self) -> None:
        pass

    def set_color_mode(self, mode: str) -> None:
        self.color_mode = mode if mode in wavegl.COLOR_MODES else "3band"
        self.invalidate()

    # ---- band data ----
    def _display_wave(self):
        if self._dw_track is not self.track:
            self._dw = display_wave(self.track) if self.track is not None and self.track.analyzed else None
            self._dw_track = self.track
        return self._dw

    def _columns(self) -> int:
        return max(1, int(round(self.width() * self.devicePixelRatioF())))

    def _band_rect(self) -> QRectF:
        raise NotImplementedError

    def _band_span(self) -> tuple[float, float]:
        raise NotImplementedError

    def _heights(self, columns: int) -> np.ndarray | None:
        dw = self._display_wave()
        if dw is None:
            return None
        a, b = self._band_span()
        return column_heights(dw, a, b, columns)

    def _has_waveform(self) -> bool:
        return self.track is not None and self.track.analyzed

    # ---- painting (CPU path; the GL classes override paintGL) ----
    def paintEvent(self, ev):
        p = QPainter(self)
        p.fillRect(self.rect(), BG)
        if self._has_waveform():
            r = self._band_rect()
            dpr = self.devicePixelRatioF()
            hs = self._heights(self._columns())
            if hs is not None:
                img = self._cpu_band_image(hs, int(round(r.width() * dpr)), int(round(r.height() * dpr)))
                img.setDevicePixelRatio(dpr)
                p.drawImage(r.topLeft(), img)
        self._paint_overlays(p)
        self._paint_fps(p)
        p.end()

    def _cpu_band_image(self, hs, w, h):
        return wavegl.render_cpu(hs, w, h, self.color_mode)

    def _paint_fps(self, p: QPainter) -> None:
        if not SHOW_FPS:
            return
        now = time.perf_counter()
        self._frames = [t for t in self._frames if now - t < 1.0] + [now]
        p.setPen(QColor("#00ff88"))
        p.drawText(QPointF(6, 14), f"{len(self._frames)} fps {'GPU' if self.is_gl else 'CPU'}")

    def set_position(self, t: float) -> None:
        # while animating, always schedule a frame: the GPU view's vsync loop must keep running even if
        # the player clock stalls for a moment (otherwise nothing would request the next frame)
        if abs(t - self.position) > 1e-4 or self.animating:
            self.position = t
            self.update()

    @property
    def duration(self) -> float:
        return self.track.duration if self.track else 0.0


class _OverviewLogic(_Base):
    """Whole-track waveform; click/drag to seek."""
    STRIP = 6

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(64)
        self.setMaximumHeight(80)
        self._hcache = None
        self._icache = None
        self._dragging = False
        self.setCursor(Qt.PointingHandCursor)

    def invalidate(self) -> None:
        self._hcache = self._icache = None
        super().invalidate()

    def _band_rect(self) -> QRectF:
        return QRectF(0, 0, self.width(), self.height() - self.STRIP)

    def _band_span(self) -> tuple[float, float]:
        return 0.0, max(self.duration, 1e-6)

    def _heights(self, columns: int):
        key = (id(self.track), columns, self._dw_track is self.track)
        if self._hcache is None or self._hcache[0] != key:
            self._hcache = (key, super()._heights(columns))
        return self._hcache[1]

    def _cpu_band_image(self, hs, w, h):
        key = (id(hs), w, h, self.color_mode)
        if self._icache is None or self._icache[0] != key:
            self._icache = (key, super()._cpu_band_image(hs, w, h))
        return self._icache[1]

    def _paint_overlays(self, p: QPainter) -> None:
        w, h = self.width(), self.height()
        strip = self.STRIP
        wh = h - strip
        if self.track is None or not self.track.analyzed:
            p.fillRect(self.rect(), QColor(theme.PANEL))
            p.setPen(QColor(theme.MUTED))
            p.drawText(self.rect(), Qt.AlignCenter, "Select an analyzed track" if self.track is None else "Not analyzed yet")
            return
        dur = max(self.duration, 1e-6)
        # played region dim
        px = self.position / dur * w
        p.fillRect(QRectF(0, 0, px, wh), QColor(0, 0, 0, 90))
        # phrasing mix windows
        for a, b, _lbl, col in mix_windows(self.track):
            c2 = QColor(col)
            c2.setAlpha(60)
            p.fillRect(QRectF(a / dur * w, 0, max(1.0, (b - a) / dur * w), wh), c2)
        # vocals (rekordbox vocal detection): blue line along the bottom of the waveform
        for a, b in vocal_runs(self.track, 0, dur):
            p.fillRect(QRectF(a / dur * w, wh - 3, max(1.0, (b - a) / dur * w), 3), VOX_C)
        # sections strip
        g = self.track.grid
        for s in self.track.segments:
            x0 = g.bar_time(s.start_bar, dur) / dur * w
            x1 = g.bar_time(s.end_bar, dur) / dur * w
            p.fillRect(QRectF(x0, wh, max(1.0, x1 - x0), strip), QColor(230, 60, 60) if s.full else QColor(60, 100, 230))
        # cues
        f = QFont(self.font())
        f.setPointSizeF(7.5)
        f.setBold(True)
        p.setFont(f)
        for c in self.track.cues:
            x = c.time / dur * w
            col = QColor(c.color)
            if c.is_loop:
                lc = QColor(col)
                lc.setAlpha(70)
                p.fillRect(QRectF(x, 0, max(2.0, c.length / dur * w), wh), lc)
            p.setPen(QPen(col, 1))
            p.drawLine(QPointF(x, 0), QPointF(x, wh))
            if c.slot >= 0:
                p.fillRect(QRectF(x, 0, 11, 11), col)
                p.setPen(QColor("black"))
                p.drawText(QRectF(x, 0, 11, 11), Qt.AlignCenter, SLOT_LETTERS[c.slot])
        # playhead
        p.setPen(QPen(QColor(theme.ACCENT), 2))
        p.drawLine(QPointF(px, 0), QPointF(px, h))

    def _seek_x(self, x: float) -> None:
        if self.track and self.track.analyzed:
            self.seekRequested.emit(float(np.clip(x / max(1, self.width()), 0, 1) * self.duration))

    def mousePressEvent(self, ev):
        if ev.button() == Qt.LeftButton:
            self._dragging = True
            self._seek_x(ev.position().x())

    def mouseMoveEvent(self, ev):
        if self._dragging:
            self._seek_x(ev.position().x())

    def mouseReleaseEvent(self, ev):
        self._dragging = False

    def resizeEvent(self, ev):
        self._hcache = self._icache = None
        super().resizeEvent(ev)


class _DetailLogic(_Base):
    """Zoomed, scrolling waveform centred on the playhead.

    - drag the waveform to scrub, click to seek
    - drag a cue flag to move it (snaps to the beat grid; hold Alt for free placement)
    - mouse wheel zooms, double-click a cue to rename, right-click for options
    """

    FLAG_H = 16

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(150)
        self.window_s = 10.0
        self.snap_enabled = True
        self._drag_cue: Cue | None = None
        self._scrub_from: tuple[float, float] | None = None
        self._moved = False
        self._flags: list[tuple[QRectF, Cue]] = []
        self.setFocusPolicy(Qt.StrongFocus)
        self.setCursor(Qt.OpenHandCursor)

    # mapping
    def _t2x(self, t: float) -> float:
        return self.width() / 2 + (t - self.position) / self.window_s * self.width()

    def _x2t(self, x: float) -> float:
        return self.position + (x - self.width() / 2) / self.width() * self.window_s

    def zoom(self, factor: float) -> None:
        self.window_s = float(np.clip(self.window_s * factor, 2.0, 120.0))
        self.update()

    def _cue_at(self, x: float, y: float) -> Cue | None:
        if not self.track:
            return None
        # flags drawn last are on top
        for r, c in reversed(self._flags):
            if r.adjusted(-4, -4, 4, 4).contains(QPointF(x, y)) and c in self.track.cues:
                return c
        best, bd = None, 6.0
        for c in self.track.cues:
            d = abs(self._t2x(c.time) - x)
            if d < bd:
                best, bd = c, d
        return best

    def _band_rect(self) -> QRectF:
        top, bottom = self.FLAG_H + 2, self.height() - 12
        return QRectF(0, top, self.width(), max(1, bottom - top))

    def _band_span(self) -> tuple[float, float]:
        return self._x2t(0), self._x2t(self.width())

    def _paint_overlays(self, p: QPainter) -> None:
        w, h = self.width(), self.height()
        t = self.track
        if t is None or not t.analyzed:
            p.setPen(QColor(theme.MUTED))
            p.drawText(self.rect(), Qt.AlignCenter, "No waveform")
            return
        dur = t.duration
        top, bottom = self.FLAG_H + 2, h - 12
        mid = (top + bottom) / 2
        amp = (bottom - top) / 2 - 2
        t0, t1 = self._x2t(0), self._x2t(w)
        g = t.grid
        # section shading
        for s in t.segments:
            a, b = g.bar_time(s.start_bar, dur), g.bar_time(s.end_bar, dur)
            if b < t0 or a > t1:
                continue
            col = QColor(255, 60, 60, 16) if s.full else QColor(60, 110, 255, 22)
            p.fillRect(QRectF(self._t2x(a), top, self._t2x(b) - self._t2x(a), bottom - top), col)
        # beat grid
        bt = g.beat_times(dur)
        downs = set(np.round(g.downbeat_times(dur), 4))
        vis = bt[(bt >= t0 - 1) & (bt <= t1 + 1)]
        small = QFont(self.font())
        small.setPointSizeF(7.5)
        p.setFont(small)
        bar_times = g.downbeat_times(dur)
        for b in vis:
            x = self._t2x(b)
            is_down = round(b, 4) in downs
            if is_down:
                bar_idx = int(np.argmin(np.abs(bar_times - b)))
                phrase = bar_idx % 16 == 0
                p.setPen(QPen(QColor(255, 255, 255, 150 if phrase else 90), 1.6 if phrase else 1))
                p.drawLine(QPointF(x, top), QPointF(x, bottom))
                if self.window_s <= 40 or bar_idx % 4 == 0:
                    p.setPen(QColor(theme.MUTED))
                    p.drawText(QPointF(x + 3, bottom + 10), str(bar_idx + 1))
            elif self.window_s <= 30:
                p.setPen(QPen(QColor(255, 255, 255, 38), 1))
                p.drawLine(QPointF(x, top + 6), QPointF(x, bottom - 6))
        # phrasing mix windows: shaded band + label so the blend is obvious
        for a, b, lbl, col in mix_windows(t):
            if b < t0 or a > t1:
                continue
            xa, xb = self._t2x(a), self._t2x(b)
            c2 = QColor(col)
            c2.setAlpha(38)
            p.fillRect(QRectF(xa, top, xb - xa, bottom - top), c2)
            c3 = QColor(col)
            c3.setAlpha(200)
            p.fillRect(QRectF(xa, bottom - 18, xb - xa, 14), QColor(0, 0, 0, 120))
            p.setPen(c3)
            f2 = QFont(self.font())
            f2.setPointSizeF(8)
            f2.setBold(True)
            p.setFont(f2)
            p.drawText(QRectF(max(xa, 0) + 6, bottom - 18, max(10.0, xb - max(xa, 0) - 8), 14),
                       Qt.AlignVCenter | Qt.AlignLeft, lbl)
        # vocals: blue line along the bottom, like rekordbox
        for a, b in vocal_runs(t, t0, t1):
            xa, xb = self._t2x(a), self._t2x(b)
            p.fillRect(QRectF(xa, bottom - 4, max(1.0, xb - xa), 4), VOX_C)
        # outside track
        if t0 < 0:
            p.fillRect(QRectF(0, 0, self._t2x(0), h), QColor(0, 0, 0, 160))
        if t1 > dur:
            x = self._t2x(dur)
            p.fillRect(QRectF(x, 0, w - x, h), QColor(0, 0, 0, 160))
        # cues
        bold = QFont(self.font())
        bold.setPointSizeF(8)
        bold.setBold(True)
        p.setFont(bold)
        self._flags = []
        for c in sorted(t.cues, key=lambda c: c.time):
            x = self._t2x(c.time)
            if x < -150 or x > w + 10:
                continue
            col = QColor(c.color)
            sel = c is self.selected_cue
            if c.is_loop:
                x2 = self._t2x(c.end)
                lc = QColor(col)
                lc.setAlpha(55)
                p.fillRect(QRectF(x, top, max(1.0, x2 - x), bottom - top), lc)
                p.setPen(QPen(col, 1.2, Qt.DashLine))
                p.drawLine(QPointF(x2, top), QPointF(x2, bottom))
            p.setPen(QPen(col, 2 if sel else 1.2))
            p.drawLine(QPointF(x, top), QPointF(x, bottom))
            if c.slot >= 0:
                label = f"{SLOT_LETTERS[c.slot]}  {'↻ ' if c.is_loop else ''}{c.name}"
                tw = p.fontMetrics().horizontalAdvance(label) + 10
                r = QRectF(x, 0, tw, self.FLAG_H)
                self._flags.append((QRectF(r), c))
                path = QPainterPath()
                path.addRoundedRect(r, 3, 3)
                p.fillPath(path, col)
                if sel:
                    p.setPen(QPen(QColor("white"), 1.5))
                    p.drawPath(path)
                p.setPen(QColor("black"))
                p.drawText(r.adjusted(5, 0, 0, 0), Qt.AlignVCenter | Qt.AlignLeft, label)
            else:
                p.setPen(Qt.NoPen)
                p.setBrush(col)
                p.drawPolygon(QPolygonF([QPointF(x - 6, h), QPointF(x + 6, h), QPointF(x, h - 9)]))
                self._flags.append((QRectF(x - 7, h - 12, 14, 12), c))
                p.setPen(col)
                p.drawText(QPointF(x + 6, top + 12), c.name)
        # playhead
        cx = w / 2
        p.setPen(QPen(QColor(theme.ACCENT), 2))
        p.drawLine(QPointF(cx, 0), QPointF(cx, h))
        # time readout (top-right, under the cue flags)
        p.setFont(small)
        txt = f"{_fmt(self.position)} / {_fmt(dur)}   ·   {self.window_s:.0f}s view"
        tw = p.fontMetrics().horizontalAdvance(txt) + 12
        r = QRectF(w - tw - 4, top + 3, tw, 15)
        p.fillRect(r, QColor(0, 0, 0, 150))
        p.setPen(QColor(theme.TEXT))
        p.drawText(r, Qt.AlignCenter, txt)

    # ---- mouse ----
    def mousePressEvent(self, ev):
        if not self.track or not self.track.analyzed:
            return
        x, y = ev.position().x(), ev.position().y()
        if ev.button() == Qt.RightButton:
            c = self._cue_at(x, y)
            self.contextRequested.emit(c, self._x2t(x), ev.globalPosition().toPoint())
            return
        if ev.button() != Qt.LeftButton:
            return
        c = self._cue_at(x, y)
        self._moved = False
        if c is not None:
            self.selected_cue = c
            self._drag_cue = c
            self.cueSelected.emit(c)
            self.cueMoveStarted.emit(c)
            self.setCursor(Qt.SizeHorCursor)
        else:
            self._scrub_from = (x, self.position)
            self.setCursor(Qt.ClosedHandCursor)
            self.scrubStarted.emit()
        self.update()

    def mouseMoveEvent(self, ev):
        x = ev.position().x()
        if self._drag_cue is not None:
            t = float(np.clip(self._x2t(x), 0, self.duration - 0.01))
            if self.snap_enabled and not (ev.modifiers() & Qt.AltModifier):
                t = self.track.grid.snap(t, self.duration)
            if abs(t - self._drag_cue.time) > 1e-4:
                self._moved = True
                self.cueMoved.emit(self._drag_cue, t)
        elif self._scrub_from is not None:
            x0, p0 = self._scrub_from
            if abs(x - x0) > 3:
                self._moved = True
            t = p0 - (x - x0) / self.width() * self.window_s
            self.seekRequested.emit(float(np.clip(t, 0, self.duration)))
        else:
            c = self._cue_at(x, ev.position().y())
            self.setCursor(Qt.SizeHorCursor if c else Qt.OpenHandCursor)

    def mouseReleaseEvent(self, ev):
        if self._drag_cue is not None:
            self.cueMoveFinished.emit(self._drag_cue)
            self._drag_cue = None
        elif self._scrub_from is not None:
            if not self._moved:
                self.seekRequested.emit(float(np.clip(self._x2t(ev.position().x()), 0, self.duration)))
            self._scrub_from = None
            self.scrubFinished.emit()
        self.setCursor(Qt.OpenHandCursor)

    def mouseDoubleClickEvent(self, ev):
        c = self._cue_at(ev.position().x(), ev.position().y())
        if c is not None:
            self.cueRenameRequested.emit(c)

    def wheelEvent(self, ev):
        d = ev.angleDelta().y()
        if d:
            self.zoom(0.85 if d > 0 else 1 / 0.85)


# ------------------------------------------------------------------------------------------- concrete widgets
class _GLMixin:
    """GPU path: bands drawn by a shader, overlays by QPainter on top; repaints paced by the display (vsync)."""

    is_gl = True

    def __init__(self, parent=None):
        super().__init__(parent)
        self._renderer = None
        self._gl_failed = False
        self._last_swap = 0.0
        self._emit_deferred = False
        self.frameSwapped.connect(self._on_swapped)

    def paintEvent(self, ev):            # let QOpenGLWidget run paintGL (not the CPU paintEvent)
        QOpenGLWidget.paintEvent(self, ev)

    def initializeGL(self):
        self._renderer = wavegl.GLWaveRenderer()
        self._gl_failed = not self._renderer.initialize()

    def paintGL(self):
        from PySide6.QtGui import QOpenGLContext
        gl = QOpenGLContext.currentContext().functions()
        gl.glClearColor(BG.redF(), BG.greenF(), BG.blueF(), 1.0)
        gl.glClear(0x00004000)   # GL_COLOR_BUFFER_BIT
        dpr = self.devicePixelRatioF()
        r = self._band_rect()
        hs = self._heights(self._columns()) if self._has_waveform() else None
        if hs is not None and not self._gl_failed:
            try:
                self._renderer.draw(hs, int(round(r.width() * dpr)), int(round(r.height() * dpr)), self.color_mode,
                                    origin=(int(round(r.x() * dpr)), int(round((self.height() - r.bottom()) * dpr))))
            except Exception:
                import logging
                logging.getLogger(__name__).exception("GPU waveform draw failed; using the CPU renderer")
                self._gl_failed = True
        p = QPainter(self)
        if hs is not None and self._gl_failed:   # shader broke at runtime: same picture from the CPU
            img = self._cpu_band_image(hs, int(round(r.width() * dpr)), int(round(r.height() * dpr)))
            img.setDevicePixelRatio(dpr)
            p.drawImage(r.topLeft(), img)
        self._paint_overlays(p)
        self._paint_fps(p)
        p.end()

    MIN_FRAME_S = 0.004   # cap at ~250 fps when the driver ignores vsync (software GL, forced vsync-off)

    def _on_swapped(self):
        if not self.animating:
            return
        now = time.perf_counter()
        if now - self._last_swap < self.MIN_FRAME_S:
            if not self._emit_deferred:
                self._emit_deferred = True
                QTimer.singleShot(max(3, int((self.MIN_FRAME_S - (now - self._last_swap)) * 1000) + 1),
                                  self._deferred_emit)
            return
        self._last_swap = now
        self.frameRequested.emit()

    def _deferred_emit(self):
        self._emit_deferred = False
        self._last_swap = time.perf_counter()
        if self.animating:
            self.frameRequested.emit()

    def frames_flowing(self) -> bool:
        """True if the vsync loop delivered a frame recently. When the window is minimised or hidden Qt stops
        painting it, so the editor's timer must take over (loops must keep wrapping)."""
        return self.is_gl and self.animating and time.perf_counter() - self._last_swap < 0.1

    def release_gl(self):
        """Free GPU resources while the context still exists (called when the main window closes)."""
        if self._renderer is not None and self.context() is not None:
            self.makeCurrent()
            self._renderer.cleanup()
            self.doneCurrent()
        self._renderer = None


_OVERVIEW_SIGNALS = {"seekRequested": Signal(float), "frameRequested": Signal()}
_DETAIL_SIGNALS = {
    "seekRequested": Signal(float), "frameRequested": Signal(),
    "cueSelected": Signal(object), "cueMoveStarted": Signal(object),
    "cueMoved": Signal(object, float),                    # cue, new time (during drag)
    "cueMoveFinished": Signal(object), "cueRenameRequested": Signal(object),
    "contextRequested": Signal(object, float, object),    # cue or None, time, global QPoint
    "scrubStarted": Signal(), "scrubFinished": Signal(),
}

OverviewWaveformCPU = type("OverviewWaveformCPU", (_OverviewLogic, QWidget), dict(_OVERVIEW_SIGNALS))
DetailWaveformCPU = type("DetailWaveformCPU", (_DetailLogic, QWidget), dict(_DETAIL_SIGNALS))
OverviewWaveformGL = type("OverviewWaveformGL", (_GLMixin, _OverviewLogic, QOpenGLWidget), dict(_OVERVIEW_SIGNALS))
DetailWaveformGL = type("DetailWaveformGL", (_GLMixin, _DetailLogic, QOpenGLWidget), dict(_DETAIL_SIGNALS))

# names used elsewhere (and by tests) for the CPU versions
OverviewWaveform = OverviewWaveformCPU
DetailWaveform = DetailWaveformCPU


def make_overview(use_gpu: bool = True, parent=None):
    return OverviewWaveformGL(parent) if use_gpu and wavegl.gl_available() else OverviewWaveformCPU(parent)


def make_detail(use_gpu: bool = True, parent=None):
    return DetailWaveformGL(parent) if use_gpu and wavegl.gl_available() else DetailWaveformCPU(parent)
