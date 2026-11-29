"""Waveform data for drawing: a max-pyramid ("mips") of 3-band amplitudes and per-screen-column reduction.

Drawing cost per frame is one height triple per pixel column, whatever the zoom, so the renderer stays fast."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..audio import rekordbox_time_offset
from ..features import WAVE_FPS


@dataclass
class DisplayWave:
    fps: float                 # entries per second at mip level 0
    t0: float                  # time of entry 0, in CueForge's timeline (seconds)
    mips: list[np.ndarray] = field(default_factory=list)   # level k: float32[ceil(N/2^k), 3], 0..1

    @classmethod
    def from_array(cls, arr: np.ndarray, fps: float, t0: float) -> "DisplayWave":
        lvl = np.ascontiguousarray(arr, np.float32)
        mips = [lvl]
        while len(lvl) > 1:
            if len(lvl) % 2:
                lvl = np.vstack([lvl, lvl[-1:]])
            lvl = np.maximum(lvl[0::2], lvl[1::2])
            mips.append(lvl)
        return cls(fps=float(fps), t0=float(t0), mips=mips)

    @property
    def duration(self) -> float:
        return len(self.mips[0]) / self.fps if self.mips else 0.0


def display_wave(track) -> DisplayWave | None:
    """rekordbox's own 3-band waveform when the track has it, else CueForge's (both as low/mid/high in 0..1)."""
    rbw = getattr(track, "rb_wave", None)
    fps = getattr(track, "rb_wave_fps", 0.0)
    dur = float(getattr(track, "duration", 0.0) or 0.0)
    if (rbw is not None and len(rbw) and fps > 0 and rbw.max() > 0
            and (dur <= 0 or len(rbw) / fps >= 0.9 * dur)):         # empty or truncated data -> CueForge's
        a = rbw.astype(np.float32)
        ref = max(float(np.percentile(a, 99.5)), 16.0)              # one scale for all bands: keeps their balance
        a = np.clip(a / ref, 0.0, 1.0)
        return DisplayWave.from_array(a, fps, -rekordbox_time_offset(track.path))
    w = track.wave
    if w is None or not len(w):
        return None
    return DisplayWave.from_array(w.astype(np.float32) / 255.0, WAVE_FPS, 0.0)


def column_heights(dw: DisplayWave, t_left: float, t_right: float, columns: int) -> np.ndarray:
    """float32[columns, 3]: the loudest low/mid/high value inside each column's time span (0 outside the data)."""
    out = np.zeros((max(0, columns), 3), np.float32)
    if columns <= 0 or not dw.mips or t_right <= t_left:
        return out
    span = (t_right - t_left) / columns * dw.fps          # level-0 entries per column
    if span < 1.0:
        # zoomed in past the data's resolution: blend between neighbouring entries (no blocky steps)
        L = dw.mips[0]
        n = len(L)
        centres = t_left + (np.arange(columns) + 0.5) * (t_right - t_left) / columns
        pos = (centres - dw.t0) * dw.fps - 0.5
        inside = (centres >= dw.t0) & (centres < dw.t0 + dw.duration)
        i0 = np.clip(np.floor(pos).astype(np.int64), 0, n - 1)
        i1 = np.clip(i0 + 1, 0, n - 1)
        fr = np.clip(pos - np.floor(pos), 0.0, 1.0)[:, None].astype(np.float32)
        out = (L[i0] * (1 - fr) + L[i1] * fr).astype(np.float32)
        out[~inside] = 0
        return out
    k = int(np.clip(np.floor(np.log2(max(span, 1.0))), 0, len(dw.mips) - 1))
    L = dw.mips[k]
    n = len(L)
    f = dw.fps / (2 ** k)
    edges = t_left + (t_right - t_left) * np.arange(columns + 1) / columns
    idx = np.floor((edges - dw.t0) * f).astype(np.int64)
    starts, ends = idx[:-1], np.maximum(idx[1:], idx[:-1] + 1)
    valid = (ends > 0) & (starts < n) & (edges[:-1] < dw.t0 + dw.duration) & (edges[1:] > dw.t0)
    if not valid.any():
        return out
    s = np.clip(starts, 0, n - 1)
    e_max = int(np.clip(ends[valid].max(), 1, n))
    s_v = s[valid]
    red = np.maximum.reduceat(L[:e_max], s_v, axis=0)
    # columns narrower than one entry share a start: reduceat already returns that single entry for them
    out[valid] = red
    return out
