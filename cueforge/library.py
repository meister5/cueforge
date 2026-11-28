"""Track model, analysis pipeline and on-disk cache."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from . import beatmodel
from .audio import Tags, decode_mono, read_tags
from .features import band_frames, camelot, detect_key, energy_rating, key_name, parse_key, WAVE_FPS
from .grid import Grid, estimate_grid
from .paths import cache_dir
from .structure import Cue, CueSettings, Segment, assign_slots, bar_features, find_segments, generate_cues

ANALYSIS_VERSION = 3
SR = beatmodel.SR


@dataclass
class Track:
    path: Path
    size: int = 0
    mtime: float = 0.0
    tags: Tags = field(default_factory=Tags)
    duration: float = 0.0
    analyzed: bool = False
    error: str = ""
    grid: Grid | None = None
    key: str = ""               # e.g. "Am", "Db"
    key_conf: float = 0.0
    energy: int = 0
    segments: list[Segment] = field(default_factory=list)
    cues: list[Cue] = field(default_factory=list)
    reviewed: bool = False
    edited: bool = False
    # heavy arrays (lazy loaded from cache)
    _wave: np.ndarray | None = None
    _struct: np.ndarray | None = None
    undo_stack: list = field(default_factory=list)
    redo_stack: list = field(default_factory=list)

    # ---- derived ----
    @property
    def cache_key(self) -> str:
        return hashlib.sha1(str(self.path.resolve()).lower().encode("utf-8")).hexdigest()[:20]

    @property
    def title(self) -> str:
        return self.tags.title or self.path.stem

    @property
    def artist(self) -> str:
        return self.tags.artist

    @property
    def camelot(self) -> str:
        k = parse_key(self.key) if self.key else None
        return camelot(*k) if k else ""

    @property
    def bpm(self) -> float:
        return self.grid.bpm if self.grid else 0.0

    @property
    def needs_review(self) -> bool:
        return bool(self.grid and (self.grid.confidence < 0.45 or self.grid.variable))

    @property
    def status(self) -> str:
        if self.error:
            return "Error"
        if not self.analyzed:
            return "Not analyzed"
        if self.reviewed:
            return "Reviewed"
        if self.edited:
            return "Edited"
        if self.needs_review:
            return "Check grid"
        return "Analyzed"

    @property
    def wave(self) -> np.ndarray | None:
        if self._wave is None and self.analyzed:
            self._load_arrays()
        return self._wave

    @property
    def struct(self) -> np.ndarray | None:
        if self._struct is None and self.analyzed:
            self._load_arrays()
        return self._struct

    def _load_arrays(self) -> None:
        p = cache_dir() / f"{self.cache_key}.npz"
        if p.exists():
            with np.load(p) as z:
                self._wave = z["wave"]
                self._struct = (10.0 ** z["struct"].astype(np.float32)).astype(np.float32)

    def hot_cues(self) -> list[Cue]:
        return sorted([c for c in self.cues if 0 <= c.slot <= 7], key=lambda c: c.slot)

    def cue_in_slot(self, slot: int) -> Cue | None:
        for c in self.cues:
            if c.slot == slot:
                return c
        return None

    # ---- undo ----
    def _state(self) -> dict:
        return {"grid": self.grid.to_dict() if self.grid else None, "cues": [c.to_dict() for c in self.cues],
                "key": self.key, "energy": self.energy, "reviewed": self.reviewed, "edited": self.edited}

    def _restore(self, s: dict) -> None:
        self.grid = Grid.from_dict(s["grid"]) if s["grid"] else None
        self.cues = [Cue.from_dict(c) for c in s["cues"]]
        self.key, self.energy, self.reviewed, self.edited = s["key"], s["energy"], s["reviewed"], s["edited"]

    def checkpoint(self) -> None:
        """Call before every user edit."""
        self.undo_stack.append(self._state())
        if len(self.undo_stack) > 200:
            self.undo_stack.pop(0)
        self.redo_stack.clear()

    def undo(self) -> bool:
        if not self.undo_stack:
            return False
        self.redo_stack.append(self._state())
        self._restore(self.undo_stack.pop())
        return True

    def redo(self) -> bool:
        if not self.redo_stack:
            return False
        self.undo_stack.append(self._state())
        self._restore(self.redo_stack.pop())
        return True

    # ---- editing helpers ----
    def regenerate_cues(self, settings: CueSettings | None = None) -> None:
        if self.grid is None or self.struct is None:
            return
        F = bar_features(self.struct, self.grid, self.duration)
        self.segments = find_segments(F, (settings or CueSettings()).min_section_bars)
        self.cues = generate_cues(self.segments, self.grid, self.duration, settings)

    def shift_cues_with_grid(self, old: Grid, new: Grid) -> None:
        """Keep cues on the same bar/beat position when the grid changes."""
        if old.variable or new.variable:
            return
        for c in self.cues:
            beats_from_anchor = (c.time - old.anchor) / old.beat_len
            c.time = round(new.anchor + beats_from_anchor * new.beat_len, 4)
        self.cues = [c for c in self.cues if 0 <= c.time < self.duration]

    # ---- persistence ----
    def to_json(self) -> dict:
        return {
            "version": ANALYSIS_VERSION, "path": str(self.path), "size": self.size, "mtime": self.mtime,
            "duration": self.duration, "grid": self.grid.to_dict() if self.grid else None,
            "key": self.key, "key_conf": self.key_conf, "energy": self.energy,
            "segments": [s.to_list() for s in self.segments], "cues": [c.to_dict() for c in self.cues],
            "reviewed": self.reviewed, "edited": self.edited, "error": self.error,
        }

    def save(self) -> None:
        d = cache_dir()
        tmp = d / f"{self.cache_key}.json.tmp"
        tmp.write_text(json.dumps(self.to_json(), indent=1), encoding="utf-8")
        os.replace(tmp, d / f"{self.cache_key}.json")

    def load_cached(self) -> bool:
        p = cache_dir() / f"{self.cache_key}.json"
        if not p.exists():
            return False
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return False
        if d.get("version") != ANALYSIS_VERSION or d.get("size") != self.size or abs(d.get("mtime", 0) - self.mtime) > 2:
            return False
        if not (cache_dir() / f"{self.cache_key}.npz").exists():
            return False
        self.duration = float(d["duration"])
        self.grid = Grid.from_dict(d["grid"]) if d.get("grid") else None
        self.key, self.key_conf, self.energy = d.get("key", ""), float(d.get("key_conf", 0)), int(d.get("energy", 0))
        self.segments = [Segment(int(a), int(b), c == "full") for a, b, c in d.get("segments", [])]
        self.cues = [Cue.from_dict(c) for c in d.get("cues", [])]
        self.reviewed, self.edited = bool(d.get("reviewed")), bool(d.get("edited"))
        self.analyzed = self.grid is not None
        self.error = ""
        return self.analyzed

    @classmethod
    def from_path(cls, path: Path) -> "Track":
        st = path.stat()
        t = cls(path=path, size=st.st_size, mtime=st.st_mtime, tags=read_tags(path))
        t.duration = t.tags.duration
        t.load_cached()
        return t


def analyze(track: Track, settings: CueSettings | None = None, bpm_range: tuple[float, float] = (85, 175),
            cancelled: Callable[[], bool] | None = None, progress: Callable[[str], None] | None = None) -> Track:
    """Full analysis of one track. Overwrites previous analysis (and any edits)."""
    t0 = time.time()
    if progress:
        progress("Decoding")
    y = decode_mono(track.path, SR)
    duration = len(y) / SR
    if cancelled and cancelled():
        raise InterruptedError
    if progress:
        progress("Beats")
    b, d = beatmodel.beat_logits(y, cancelled)
    grid = estimate_grid(b, d, *bpm_range)
    if progress:
        progress("Structure")
    wave, struct = band_frames(y, SR)
    F = bar_features(struct, grid, duration)
    segments = find_segments(F, (settings or CueSettings()).min_section_bars)
    cues = generate_cues(segments, grid, duration, settings)
    if progress:
        progress("Key")
    tonic, minor, kconf = detect_key(y, SR)
    full_mask = np.zeros(len(struct), bool)
    for s in segments:
        if s.full:
            a = int(grid.bar_time(s.start_bar, duration) * WAVE_FPS)
            e = int(grid.bar_time(s.end_bar, duration) * WAVE_FPS)
            full_mask[a:e] = True
    energy = energy_rating(y, SR, struct, full_mask, grid.bpm)

    np.savez_compressed(cache_dir() / f"{track.cache_key}.npz", wave=wave, struct=np.log10(struct + 1e-10).astype(np.float16))
    track.duration = duration
    track.grid = grid
    track.key = key_name(tonic, minor)
    track.key_conf = round(kconf, 3)
    track.energy = energy
    track.segments = segments
    track.cues = cues
    track._wave, track._struct = wave, struct
    track.analyzed, track.error, track.reviewed, track.edited = True, "", False, False
    track.undo_stack.clear()
    track.redo_stack.clear()
    track.save()
    _ = t0
    return track


def clone_cues(cues: list[Cue]) -> list[Cue]:
    return copy.deepcopy(cues)


__all__ = ["Track", "analyze", "assign_slots", "clone_cues"]
