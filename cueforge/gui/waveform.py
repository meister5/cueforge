"""Overview + zoomed detail waveform widgets with beat grid, sections and cue markers."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QLineF, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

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

class _Base(QWidget):
    seekRequested = Signal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.track: Track | None = None
        self.position = 0.0
        self.selected_cue: Cue | None = None
        self.setMouseTracking(True)

    def set_track(self, track: Track | None) -> None:
        self.track = track
        self.selected_cue = None
        self.position = 0.0
        self.invalidate()

    def invalidate(self) -> None:
        self.update()

    def set_position(self, t: float) -> None:
        if abs(t - self.position) > 1e-4:
            self.position = t
            self.update()

    @property
    def duration(self) -> float:
        return self.track.duration if self.track else 0.0


class OverviewWaveform(_Base):
    """Whole-track waveform; click/drag to seek."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(64)
        self.setMaximumHeight(80)
        self._img: QImage | None = None
        self._img_key = None
        self._dragging = False
        self.setCursor(Qt.PointingHandCursor)

    def invalidate(self) -> None:
        self._img = None
        self.update()

    def _render(self, w: int, h: int) -> QImage:
        img = QImage(w, h, QImage.Format_ARGB32_Premultiplied)
        img.fill(QColor(theme.PANEL))
        wave = self.track.wave if self.track else None
        if wave is None or len(wave) == 0:
            return img
        n = len(wave)
        edges = np.linspace(0, n, w + 1).astype(int)
        mx = np.maximum.reduceat(wave.astype(np.float32), np.minimum(edges[:-1], n - 1), axis=0) / 255.0
        p = QPainter(img)
        mid = h / 2
        for k, (col, scale) in enumerate(((LOW_C, 1.0), (MID_C, 0.75), (HIGH_C, 0.45))):
            hh = mx[:, k] * scale * (h / 2 - 2)
            p.setPen(col)
            p.drawLines([QLineF(float(x), mid - hh[x], float(x), mid + hh[x]) for x in np.where(hh > 0.5)[0]])
        p.end()
        return img

    def paintEvent(self, ev):
        p = QPainter(self)
        w, h = self.width(), self.height()
        strip = 6
        wh = h - strip
        if self.track is None or not self.track.analyzed:
            p.fillRect(self.rect(), QColor(theme.PANEL))
            p.setPen(QColor(theme.MUTED))
            p.drawText(self.rect(), Qt.AlignCenter, "Select an analyzed track" if self.track is None else "Not analyzed yet")
            return
        key = (id(self.track), w, wh)
        if self._img is None or self._img_key != key:
            self._img = self._render(w, wh)
            self._img_key = key
        p.drawImage(0, 0, self._img)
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
        self._img = None
        super().resizeEvent(ev)


class DetailWaveform(_Base):
    """Zoomed, scrolling waveform centred on the playhead.

    - drag the waveform to scrub, click to seek
    - drag a cue flag to move it (snaps to the beat grid; hold Alt for free placement)
    - mouse wheel zooms, double-click a cue to rename, right-click for options
    """

    cueSelected = Signal(object)
    cueMoveStarted = Signal(object)
    cueMoved = Signal(object, float)          # cue, new time (during drag)
    cueMoveFinished = Signal(object)
    cueRenameRequested = Signal(object)
    contextRequested = Signal(object, float, object)   # cue or None, time, global QPoint
    scrubStarted = Signal()
    scrubFinished = Signal()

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

    def paintEvent(self, ev):
        p = QPainter(self)
        w, h = self.width(), self.height()
        p.fillRect(self.rect(), QColor("#111317"))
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
        # waveform
        wave = t.wave
        if wave is not None and len(wave):
            n = len(wave)
            xs = np.arange(w)
            ts = self._x2t(xs) * WAVE_FPS
            i0 = np.floor(ts).astype(int)
            spp = self.window_s * WAVE_FPS / w  # samples per pixel
            valid = (i0 >= 0) & (i0 < n)
            vals = np.zeros((w, 3), np.float32)
            if valid.any():
                xv = np.where(valid)[0]
                if spp > 1.5:
                    starts = i0[xv]
                    end = int(min(n, starts[-1] + int(np.ceil(spp))))
                    seg = np.maximum.reduceat(wave[:end], starts, axis=0)
                    vals[xv] = seg
                else:
                    vals[xv] = wave[i0[xv]]
            vals /= 255.0
            for k, (col, scale) in enumerate(((LOW_C, 1.0), (MID_C, 0.72), (HIGH_C, 0.42))):
                p.setPen(col)
                hh = vals[:, k] * scale * amp
                xs_on = np.where(hh > 0.5)[0]
                p.drawLines([QLineF(float(x), mid - hh[x], float(x), mid + hh[x]) for x in xs_on])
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
