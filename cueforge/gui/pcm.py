"""Gapless PCM playback source: the decoded track in memory, read in frames, with sample-exact looping.

The audio sink pulls frames from `read()`. A loop wraps inside `read()` on the exact sample, so loop playback has
no gap (seeking a media player to loop costs a short dropout every time round). `source_time_at()` maps the n-th
frame handed out since the last seek back to the track time it came from, which is how the playhead stays right
across loop wraps."""
from __future__ import annotations

import threading

import numpy as np


class PCMSource:
    def __init__(self, pcm: np.ndarray, sr: int):
        self.pcm = np.ascontiguousarray(pcm)          # int16 [frames, channels]
        self.sr = int(sr)
        self.n = len(self.pcm)
        self._lock = threading.Lock()
        self._cur = 0                                 # next frame to hand out
        self._loop: tuple[int, int] | None = None
        self._served = 0                              # frames handed out since the last seek
        self._segments: list[tuple[int, int]] = [(0, 0)]   # (served index where a run starts, source frame)
        self.at_end = False

    # ---- control ----
    def seek(self, t: float) -> None:
        with self._lock:
            self._cur = int(np.clip(round(t * self.sr), 0, self.n))
            self._served = 0
            self._segments = [(0, self._cur)]
            self.at_end = self._cur >= self.n

    def set_loop(self, start: float, end: float) -> None:
        a = int(np.clip(round(start * self.sr), 0, self.n))
        b = int(np.clip(round(end * self.sr), 0, self.n))
        with self._lock:
            self._loop = (a, b) if b - a >= 16 else None

    def clear_loop(self) -> None:
        with self._lock:
            self._loop = None

    @property
    def looping(self) -> bool:
        return self._loop is not None

    # ---- pulled by the audio sink ----
    def read(self, frames: int) -> np.ndarray:
        with self._lock:
            out = []
            need = max(0, int(frames))
            while need > 0:
                lp = self._loop
                if lp is not None and lp[0] <= self._cur < lp[1]:
                    stop = lp[1]
                else:
                    stop = self.n
                take = min(need, stop - self._cur)
                if take > 0:
                    out.append(self.pcm[self._cur:self._cur + take])
                    self._cur += take
                    self._served += take
                    need -= take
                if lp is not None and self._cur == lp[1] and lp[0] <= lp[1] - 1:
                    self._cur = lp[0]                 # sample-exact wrap
                    self._segments.append((self._served, self._cur))
                    if len(self._segments) > 4096:
                        self._segments = self._segments[-2048:]
                    continue
                if self._cur >= self.n:
                    self.at_end = True
                    break
            if not out:
                return self.pcm[:0]
            return out[0] if len(out) == 1 else np.concatenate(out)

    def source_time_at(self, served_frame: int) -> float:
        """Track time (s) of the `served_frame`-th frame handed out since the last seek."""
        with self._lock:
            segs = self._segments
        start_served, src = segs[0]
        for s_served, s_src in segs:
            if s_served <= served_frame:
                start_served, src = s_served, s_src
            else:
                break
        return (src + (served_frame - start_served)) / self.sr

    @property
    def served(self) -> int:
        return self._served
