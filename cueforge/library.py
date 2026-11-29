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
from .grid import Grid, estimate_grid, grid_from_rekordbox
from .paths import cache_dir
from .structure import (Cue, CueSettings, Segment, assign_slots, bar_features, cues_from_phrases, find_segments,
                        generate_cues)

ANALYSIS_VERSION = 8
# cache versions that still load: v6 lacks rekordbox's 3-band waveform (falls back to CueForge's own);
# v6/v7 waveform arrays use the old, slightly slow timebase and are corrected on load (see _load_arrays)
COMPATIBLE_VERSIONS = {6, 7, 8}
VOCAL_LEVEL = 1            # rekordbox vocal level (0-4) counted as "vocals"
VOCAL_WINDOW_SHARE = 0.25  # a mix window "has vocals" when at least this share of it does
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
    source: str = ""            # "rekordbox" (grid/key/phrases from rekordbox) or "cueforge"
    grid_edited: bool = False   # user changed the grid in CueForge (then the export writes it)
    rb: dict | None = None      # rekordbox analysis (RBAnalysis.to_dict), when source == "rekordbox"
    # heavy arrays (lazy loaded from cache)
    _wave: np.ndarray | None = None
    _struct: np.ndarray | None = None
    _vox: tuple | None = None
    _rbwave: np.ndarray | None = None
    cache_version: int = 0      # analysis version the cached results were made with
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
        if not self.grid:
            return 0.0
        if self.source == "rekordbox" and not self.grid_edited and self.rb and self.rb.get("bpms"):
            return round(float(self.rb["bpms"][0]), 2)  # show exactly what rekordbox shows
        return self.grid.bpm

    # ---- vocals (rekordbox vocal detection) ----
    def vocal_curve(self) -> tuple[np.ndarray, np.ndarray] | None:
        """(frame times in CueForge's timeline, levels 0-4), or None when there's no vocal data."""
        rb = self.rb or {}
        if not rb.get("vocals") or not rb.get("vocal_fps"):
            return None
        key = (len(rb["vocals"]), rb["vocal_fps"])
        if self._vox is None or self._vox[0] != key:
            from .audio import rekordbox_time_offset
            lv = np.frombuffer(rb["vocals"].encode("ascii"), np.uint8) - 48
            t = np.arange(len(lv)) / float(rb["vocal_fps"]) - rekordbox_time_offset(self.path)
            self._vox = (key, t, lv)
        return self._vox[1], self._vox[2]

    def vocal_share(self) -> float | None:
        """Share of the whole track where rekordbox hears vocals (None = unknown)."""
        vc = self.vocal_curve()
        return None if vc is None else float((vc[1] >= VOCAL_LEVEL).mean())

    def vocal_fraction(self, t0: float, t1: float) -> float | None:
        """Share of [t0, t1) where rekordbox hears vocals (None = unknown)."""
        vc = self.vocal_curve()
        if vc is None or t1 <= t0:
            return None
        t, lv = vc
        m = (t >= t0) & (t < t1)
        return float((lv[m] >= VOCAL_LEVEL).mean()) if m.any() else None

    def mix_vocals(self) -> tuple[bool | None, bool | None]:
        """Vocals in the mix-in window (Mix In -> in point) and the mix-out window (Mix Out -> Out)."""
        def win(kind_a: str, kind_b: str | None):
            hot = sorted([c for c in self.cues if c.slot >= 0 and not c.is_loop], key=lambda c: c.time)
            a = next((c for c in hot if c.kind == kind_a), None)
            if a is None:
                return None
            b = next((c for c in hot if c.time > a.time + 0.05 and (kind_b is None or c.kind == kind_b)), None)
            if b is None:
                return None
            f = self.vocal_fraction(a.time, b.time)
            return None if f is None else f >= VOCAL_WINDOW_SHARE
        return win("mixin", None), win("mixout", "out")

    @property
    def needs_review(self) -> bool:
        if self.source == "rekordbox" and not self.grid_edited:
            return False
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
                self._rbwave = z["rbwave"] if "rbwave" in z.files else None
                exact = "timebase" in z.files
            if not exact:
                # cached before v1.4.2: frames were 0.23 % slow (drifting ~140 ms per minute) -> fix and rewrite
                from .features import legacy_timebase_fix
                self._wave = legacy_timebase_fix(self._wave)
                self._struct = legacy_timebase_fix(self._struct)
                self._write_arrays()

    def _write_arrays(self) -> None:
        arrays = {"wave": self._wave, "struct": np.log10(self._struct + 1e-10).astype(np.float16),
                  "timebase": np.array([1], np.uint8)}
        if self._rbwave is not None:
            arrays["rbwave"] = self._rbwave
        try:
            np.savez_compressed(cache_dir() / f"{self.cache_key}.npz", **arrays)
        except OSError:
            pass

    def backfill_rb_wave(self) -> bool:
        """Tracks analyzed before v1.4.0 have no copy of rekordbox's 3-band waveform: fetch it now."""
        if self.source != "rekordbox" or self.rb is None or self.rb_wave is not None:
            return False
        try:
            from . import rbsource
            a = rbsource.analysis(self.path)
        except Exception:
            return False
        if a is None or a.wave3 is None:
            return False
        self._rbwave = a.wave3
        self.rb["wave3_fps"] = a.wave3_fps
        self._write_arrays()
        return True

    @property
    def needs_cue_refresh(self) -> bool:
        """Cues were placed from the old, drifting timebase and the DJ hasn't touched them."""
        return self.analyzed and 0 < self.cache_version < 8 and not self.edited and not self.reviewed

    @property
    def rb_wave(self) -> np.ndarray | None:
        """rekordbox's own 3-band waveform (uint8[N,3] low/mid/high, rekordbox timeline), if any."""
        if self._wave is None and self.analyzed:
            self._load_arrays()
        return self._rbwave

    @property
    def rb_wave_fps(self) -> float:
        return float((self.rb or {}).get("wave3_fps", 0.0))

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
                "key": self.key, "energy": self.energy, "reviewed": self.reviewed, "edited": self.edited,
                "grid_edited": self.grid_edited}

    def _restore(self, s: dict) -> None:
        self.grid = Grid.from_dict(s["grid"]) if s["grid"] else None
        self.cues = [Cue.from_dict(c) for c in s["cues"]]
        self.key, self.energy, self.reviewed, self.edited = s["key"], s["energy"], s["reviewed"], s["edited"]
        self.grid_edited = s.get("grid_edited", False)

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
        if self.grid is None:
            return
        if self.source == "rekordbox" and self.rb and self.rb.get("phrases"):
            self.segments, self.cues = _rb_cues(self, settings)
        else:
            if self.struct is None:
                return
            F = bar_features(self.struct, self.grid, self.duration)
            self.segments = find_segments(F, (settings or CueSettings()).min_section_bars)
            self.cues = generate_cues(self.segments, self.grid, self.duration, settings)
        lb = (settings or CueSettings()).lead_bars
        retarget_mix_in(self, lb)
        place_out(self, lb)
        enforce_mix_lengths(self, lb)
        place_loops(self)
        dedupe_hot_cues(self)
        label_mix_vocals(self)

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
            "source": self.source, "grid_edited": self.grid_edited, "rb": self.rb,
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
        # same size = same audio: rekordbox rewrites tags in place (new mtime, same size) when it loads a track, and
        # that must not throw the analysis away
        if d.get("version") not in COMPATIBLE_VERSIONS or d.get("size") != self.size:
            return False
        if not (cache_dir() / f"{self.cache_key}.npz").exists():
            return False
        self.cache_version = int(d.get("version", 0))
        self.duration = float(d["duration"])
        self.grid = Grid.from_dict(d["grid"]) if d.get("grid") else None
        self.key, self.key_conf, self.energy = d.get("key", ""), float(d.get("key_conf", 0)), int(d.get("energy", 0))
        self.segments = [Segment(int(a), int(b), c == "full") for a, b, c in d.get("segments", [])]
        self.cues = [Cue.from_dict(c) for c in d.get("cues", [])]
        self.reviewed, self.edited = bool(d.get("reviewed")), bool(d.get("edited"))
        self.source, self.grid_edited, self.rb = d.get("source", ""), bool(d.get("grid_edited")), d.get("rb")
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


def _rb_cues(track: Track, settings: CueSettings | None):
    from .audio import rekordbox_time_offset
    rb = track.rb
    off = rekordbox_time_offset(track.path)
    times = [t - off for t in rb["beat_times"]]
    first_down = next((i for i, n in enumerate(rb["beat_numbers"]) if n == 1), 0)
    segs, cues = cues_from_phrases(align_phrases(track), rb["mood"], times, first_down, track.duration, settings)
    return segs, cues


def align_phrases(track: Track) -> list[tuple[int, str]]:
    """rekordbox's phrases, moved onto bar lines and onto the drops.

    1. On some tracks (a third of a tech house test set) rekordbox's phrase markers sit 1-3 beats off the bar while
       its beat grid is right: every phrase is shifted, so a cue lands after the drop. Each phrase moves to the bar
       line before or after it, whichever way the low end changes hardest at the new boundaries (one direction for
       the whole track).
    2. Drop/chorus phrases that still start a bar after (or before) the bass actually comes in move onto that bar,
       but only when the jump there is clearly bigger: tracks whose bass is already rolling are left alone."""
    from .structure import _phrase_kind
    rb = track.rb or {}
    ph = [(int(b), str(l)) for b, l in rb.get("phrases") or []]
    bn = rb.get("beat_numbers") or []
    nb = len(bn)
    if not ph or not nb:
        return ph
    mood = rb.get("mood", "")
    pos = {b: int(bn[b - 1]) for b, _ in ph if 0 < b <= nb}

    from .audio import rekordbox_time_offset
    off = rekordbox_time_offset(track.path)
    beats = np.asarray(rb["beat_times"], float) - off
    F = _beat_features(track, beats)
    bass = F[:, [0, 1, 4, 5]].mean(1) if F is not None and len(F) > 16 else None

    def rise(b: int) -> float | None:          # b: 1-based beat; low-end change across it, 2 bars each side
        i = b - 1
        if bass is None or i < 8 or i + 8 > len(bass):
            return None
        return float(bass[i:i + 8].mean() - bass[i - 8:i].mean())

    def rise1(b: int) -> float | None:         # the same, one bar each side
        i = b - 1
        if bass is None or i < 4 or i + 4 > len(bass):
            return None
        return float(bass[i:i + 4].mean() - bass[i - 4:i].mean())

    def contrast(b: int) -> float:
        r = rise(b)
        return abs(r) if r is not None else 0.0

    out = ph
    if not all(v == 1 for v in pos.values()):
        def moved(b: int, direction: str) -> int:
            k = pos.get(b, 1)
            if k == 1:
                return b
            return b - (k - 1) if direction == "back" else b + (5 - k)

        scores = {d: sum(contrast(moved(b, d)) for b, _ in ph[1:]) for d in ("back", "fwd")}
        if bass is None or scores["back"] == scores["fwd"]:
            k = max(set(v for v in pos.values() if v != 1), key=list(pos.values()).count)
            direction = "back" if k <= 3 else "fwd"      # no audio evidence: nearest bar line
        else:
            direction = max(scores, key=scores.get)
        out = []
        for b, label in ph:
            nbeat = min(max(1, moved(b, direction)), nb)
            if out and nbeat <= out[-1][0]:
                continue
            out.append((nbeat, label))

    if bass is None:
        return out
    # 2. drops/choruses onto the bar where the bass actually hits (±1 bar, clear jumps only)
    # "clear" is relative to the track's own biggest low-end jumps (bass in/out), with an absolute floor
    # (0.5 = ~3x energy) so a rolling groove never moves a cue
    all_r = np.array([abs(rise(b)) for b in range(9, len(bass) - 8, 4) if rise(b) is not None] or [0.0])
    CLEAR = max(0.5, 0.35 * float(np.percentile(all_r, 98)))
    fixed: list[tuple[int, str]] = []
    for idx, (b, label) in enumerate(out):
        if idx > 0 and _phrase_kind(label, mood) in ("drop", "chorus"):
            here = rise(b)
            best_b, best_r = b, here if here is not None else -1e9
            for cand in (b - 4, b + 4):
                r = rise(cand)
                if r is not None and r > best_r:
                    best_b, best_r = cand, r
            prev_b = fixed[-1][0] if fixed else 0
            nxt_b = out[idx + 1][0] if idx + 1 < len(out) else nb + 1
            here1 = rise1(b)
            kept_by_bar = (here1 is not None and here1 >= CLEAR
                           and here1 >= max((rise1(c) or -1e9) for c in (b - 4, b + 4)))
            # (a 1-bar gap right before a drop makes the 2-bar window after it look bigger: if bar by bar this IS the
            # jump, it stays)
            if (best_b != b and best_r >= CLEAR and (here is None or best_r - here >= 0.5 * CLEAR)
                    and prev_b < best_b < nxt_b and not kept_by_bar):
                b = best_b
            elif here is not None:
                # a build bar right before the drop makes 2-bar windows on either side of it look alike: bar by
                # bar, the drop is the bar where the low end jumps, and the bar after it barely changes
                r1 = {c: rise1(c) for c in (b - 4, b, b + 4)}
                cand = max((c for c in r1 if r1[c] is not None and c != b), key=lambda c: r1[c], default=None)
                if (cand is not None and r1[b] is not None and r1[cand] >= CLEAR
                        and r1[cand] - r1[b] >= CLEAR and (rise(cand) or 0) >= 0.5 * CLEAR and prev_b < cand < nxt_b):
                    b = cand
        fixed.append((b, label))
    return fixed


def _loudness(track: Track) -> tuple[np.ndarray, float] | None:
    w = track.wave
    if w is None or not len(w):
        return None
    lv = w.astype(np.float32).sum(1)
    k = max(1, int(WAVE_FPS * 0.5))
    lv = np.convolve(lv, np.ones(k) / k, mode="same")
    body = lv[lv > 0]
    return lv, float(np.median(body)) if len(body) else 1.0


def _beat_features(track: Track, beats: np.ndarray) -> np.ndarray | None:
    """Per beat: log band energies (4 bands) in each half of the beat -> [n_beats-1, 8]."""
    st = track.struct
    if st is None or not len(st) or len(beats) < 3:
        return None
    L = np.log10(np.maximum(st, 1e-10))
    out = np.zeros((len(beats) - 1, 8), np.float32)
    for i in range(len(beats) - 1):
        a, b = beats[i] * WAVE_FPS, beats[i + 1] * WAVE_FPS
        m = (a + b) / 2
        for h, (x, y) in enumerate(((a, m), (m, b))):
            i0, i1 = int(max(0, x)), int(max(0, y))
            seg = L[i0:max(i0 + 1, i1)]
            if len(seg):
                out[i, h * 4:(h + 1) * 4] = seg.mean(0)
    return out


def retarget_mix_in(track: Track, lead_bars: int = 8) -> None:
    """Phrasing: the in point is the first real drop by ear, not by rekordbox's label.

    rekordbox's "mid"/"low" mood labels (Intro/Verse/Bridge/Chorus) often call the drops of a club track "Verse" or
    "Bridge" and only name a late section "Chorus", which put Mix In two thirds into the track. Candidates are the
    phrase starts; the in point is the first one where the low end clearly jumps up and that has a full mix-in
    runway after the track's first phrase."""
    import re
    g = track.grid
    a = next((c for c in track.cues if c.kind == "mixin" and c.slot >= 0), None)
    if g is None or a is None:
        return
    b = min((c for c in track.cues if c.slot >= 0 and not c.is_loop and c.time > a.time + 0.05
             and c.kind not in ("mixout", "out")), key=lambda c: c.time, default=None)
    dur = track.duration
    beats = g.beat_times(dur)
    F = _beat_features(track, beats)
    if F is None or len(F) < 32:
        return
    bass = F[:, [0, 1, 4, 5]].mean(1)
    nb_ = lambda t: int(np.argmin(np.abs(beats - t)))  # noqa: E731

    def rise(i: int) -> float | None:
        return float(bass[i:i + 8].mean() - bass[i - 8:i].mean()) if 8 <= i <= len(bass) - 8 else None

    all_r = np.array([abs(r) for r in (rise(i) for i in range(8, len(bass) - 8, 4)) if r is not None] or [0.0])
    clear = max(0.5, 0.35 * float(np.percentile(all_r, 98)))
    lead = 4 * max(1, int(lead_bars))
    _ = re
    # candidate positions: rekordbox's (aligned) phrase starts, or the detected sections
    if track.source == "rekordbox" and track.rb and track.rb.get("phrases"):
        from .audio import rekordbox_time_offset
        off = rekordbox_time_offset(track.path)
        rbt = track.rb["beat_times"]
        cand_t = [rbt[pb - 1] - off for pb, _ in align_phrases(track) if 0 < pb <= len(rbt)]
    else:
        cand_t = [c.time for c in track.cues if c.kind not in ("mixin", "mixout", "out", "loop", "custom")]
    cand = sorted({nb_(t) for t in cand_t})
    if not cand:
        return
    first = cand[0]
    # the in point belongs in the first part of the track: a radio edit that drops on bar 5 is mixed in over its
    # short intro, not at a chorus two thirds in
    latest = beats[0] + 0.35 * (dur - beats[0])
    early = [i for i in cand if beats[i] <= latest]
    drops = [i for i in early if i > first and (rise(i) or 0) >= clear]
    # a small bump on a build phrase isn't the drop when the real one hits within the next 8 bars
    drops = [i for i in drops if not any(i < j <= i + 32 and (rise(j) or 0) * 0.6 > (rise(i) or 0) for j in early)]
    drop_i = next((i for i in drops if i - first >= lead), None)
    if drop_i is None and drops:
        drop_i = drops[0]                       # short intro: mix in over what there is
    cur_i = nb_(b.time) if b is not None else None
    if drop_i is None:
        if cur_i is None or beats[cur_i] <= latest:
            return
        # no clear drop early on (the track starts full-on): mix in over the first 8-bar block, in point after it
        drop_i = first + lead
        if drop_i >= len(beats) - 8 or beats[drop_i] > latest:
            return
    elif (cur_i is not None and cur_i <= drop_i and (rise(cur_i) or 0) >= clear and beats[cur_i] <= latest
          and not any(cur_i < j <= cur_i + 32 and (rise(j) or 0) * 0.6 > (rise(cur_i) or 0) for j in early)
          and (cur_i - first >= lead or drop_i - first < lead)):
        drop_i = cur_i              # the current in point is an earlier real drop with as good a runway: keep it
    b_name = "Drop"
    mix = lead
    if drop_i - first < lead and lead > 32 and drop_i - first >= 32:
        mix = 32        # 16-bar mixes, but the intro is only 8-15 bars: an 8-bar mix in (still on the drop)
    elif drop_i - first < min(lead, 32) and drop_i + lead < len(beats) - 8:
        # under 8 bars of intro: nothing to mix over before the beat, so mix in on the kick and call the in point a
        # full mix length later (still on the phrase grid, counted from the kick)
        first, drop_i, b_name = drop_i, drop_i + lead, "In"
    lead = mix
    if b_name == "Drop" and (rise(drop_i) or 0) < clear:
        b_name = "In"           # full-on track, no real drop here: it's a phrase swap, don't promise a drop
    # strict: the mix is always exactly 8 or 16 bars, never "-3" or "-7"
    t_drop = round(float(beats[drop_i]), 4)
    from .structure import COLORS
    if b is None:
        b = Cue(time=t_drop, name="Drop", color=COLORS["red"], kind="drop", slot=1)
        track.cues.append(b)
    elif abs(b.time - t_drop) > 0.05 and b.kind in ("drop", "chorus") and not any(
            abs(c.time - b.time) < 0.05 for c in track.cues if c is not b and not c.is_loop):
        # the pad sat on a real drop (often the track's big one after the breakdown): keep it as a memory cue so a
        # free pad can pick it up, instead of losing it
        track.cues.append(Cue(time=b.time, name="Drop", color=COLORS["red"], kind="drop", slot=-1))
    b.time, b.name, b.kind, b.color = t_drop, b_name, "drop", COLORS["red"]
    a.time = round(float(beats[max(0, drop_i - lead)]), 4)
    a.name = f"{a.name.split(' -')[0].split(' · ')[0]} -{(drop_i - max(0, drop_i - lead)) // 4}"
    # a later hot cue that now duplicates the in point is dropped
    track.cues = [c for c in track.cues if c is b or c.slot < 0 or c.is_loop or abs(c.time - b.time) > 0.05]


def _phrase_points(track: Track, beats: np.ndarray, secs: list[float]) -> list[int]:
    """Beat indices of every phrase start and every 8-bar step inside a phrase (counted from that phrase's own
    start). rekordbox's phrases when available (they carry phrases CueForge doesn't keep a cue for), else the
    section cues."""
    nb_ = lambda t: int(np.argmin(np.abs(beats - t)))  # noqa: E731
    starts: list[int] = []
    if track.source == "rekordbox" and track.rb and track.rb.get("phrases"):
        from .audio import rekordbox_time_offset
        off = rekordbox_time_offset(track.path)
        rbt = track.rb["beat_times"]
        starts = [nb_(rbt[pb - 1] - off) for pb, _ in align_phrases(track) if 0 < pb <= len(rbt)]
    if not starts:
        starts = [nb_(x) for x in secs]
    starts = sorted(set(starts))
    pts: list[int] = []
    for k, st in enumerate(starts):
        end = starts[k + 1] if k + 1 < len(starts) else len(beats)
        pts += list(range(st, end, 32))          # phrase start, then every 8 bars inside the phrase
    return pts


def place_out(track: Track, lead_bars: int = 8) -> None:
    """Put the phrasing Out point (and Mix Out before it) where the next track can take over.

    Drop swap first: if the track has a big drop in its second half (the bass slams back after a breakdown/build),
    Out is that drop's downbeat and Mix Out sits lead_bars before it, over the build. The next track's own build
    (its Mix In → Drop) plays over this one's, and on the downbeat the NEW track drops instead of this one. That is
    the mix that works with "hit A when the other track hits C": nothing collides with this track's big drop.

    Otherwise (no late drop: the track just rolls out): Out on the phrase grid where the bass leaves for the outro,
    else the last 8-bar block that still leaves 16 bars to mix out over."""
    g = track.grid
    if g is None:
        return
    dur = track.duration
    beats = g.beat_times(dur)
    if len(beats) < 64:
        return
    out = next((c for c in track.cues if c.kind == "out" and c.slot >= 0), None)
    if out is None:
        if not any(c.kind == "mixin" and c.slot >= 0 for c in track.cues):
            return
        # the base layout found no room for an Out (odd phrase layout) - make one; it's placed properly below
        from .structure import COLORS
        used = {c.slot for c in track.cues if c.slot >= 0}
        if 3 in used or 2 in used:
            return
        i = len(beats) - 1 - 4 * max(1, int(lead_bars))
        out = Cue(time=round(float(beats[i]), 4), name="Out", color=COLORS["orange"], kind="out", slot=3)
        track.cues.append(out)
        track.cues.append(Cue(time=round(float(beats[max(0, i - 4 * int(lead_bars))]), 4), name="Mix Out",
                              color=COLORS["yellow"] if "yellow" in COLORS else "#B4BE04", kind="mixout", slot=2))
    secs = sorted({c.time for c in track.cues if c.kind not in ("mixin", "mixout", "out", "loop", "custom")
                   and not c.is_loop})
    nb_ = lambda t: int(np.argmin(np.abs(beats - t)))  # noqa: E731
    lead = 4 * max(1, int(lead_bars))           # the configured mix length (8 bars by default)
    mo = next((c for c in track.cues if c.kind == "mixout" and c.slot >= 0), None)
    mi = next((c for c in track.cues if c.kind == "mixin" and c.slot >= 0), None)
    inp = min((c for c in track.cues if mi is not None and c.slot >= 0 and not c.is_loop
               and c.time > mi.time + 0.05 and c.kind not in ("mixout", "out")), key=lambda c: c.time, default=None)
    floor_i = nb_(inp.time) + 32 if inp is not None else 0      # mix out starts >= 8 bars after the in point
    F = _beat_features(track, beats)
    bass = F[:, [0, 1, 4, 5]].mean(1) if F is not None and len(F) > 16 else None

    def rise(i):   # bass after vs before, 2 bars each side
        return float(bass[i:i + 8].mean() - bass[i - 8:i].mean()) if bass is not None and 8 <= i <= len(bass) - 8 else -1e9

    def fall(i):
        return -rise(i)

    clear = None
    if bass is not None:
        all_r = np.array([abs(rise(i)) for i in range(8, len(bass) - 8, 4)] or [0.0])
        clear = max(0.5, 0.35 * float(np.percentile(all_r, 98)))

    pts = _phrase_points(track, beats, secs)
    pick = None
    # 1. drop swap: the last big drop in the second half, after a real breakdown (bass low over the build)
    if bass is not None:
        typical = float(np.median(bass))
        # every 4-bar line of the phrase grid (anchored on the in point / first section), not just marked sections:
        # the big final drop often has no section marker of its own
        jumps = {}
        for i in pts:
            if i >= len(beats) - 16 or beats[i] < 0.5 * dur or i - lead < floor_i or i < 16:
                continue
            before, after = float(bass[i - 16:i].mean()), float(bass[i:i + 16].mean())
            if after >= typical - 0.25 * clear and after - before >= 0.6 * clear:   # full bass lands here
                jumps[i] = after - before
        if jumps:
            # the latest drop that hits (nearly) as hard as the biggest one in the back half: the final drop,
            # never the bar after it
            top = max(jumps.values())
            pick = max(i for i, j in jumps.items() if j >= 0.8 * top)
    # 2. songs (rekordbox's verse/chorus moods): the same swap on the FINAL chorus - the last chorus that follows a
    # verse/bridge, in the second half; Mix Out over the bridge before it
    if pick is None and track.rb and str(track.rb.get("mood", "")) in ("mid", "low") and track.rb.get("phrases"):
        from .audio import rekordbox_time_offset
        off = rekordbox_time_offset(track.path)
        rbt = track.rb["beat_times"]
        ph = [(nb_(rbt[pb - 1] - off), lab) for pb, lab in align_phrases(track) if 0 < pb <= len(rbt)]
        for k in range(len(ph) - 1, 0, -1):
            i, lab = ph[k]
            if (lab.startswith("Chorus") and not ph[k - 1][1].startswith("Chorus") and beats[i] >= 0.5 * dur
                    and i - lead >= floor_i and i <= len(beats) - 16):
                pick = i
                break
    if pick is None:
        on_phrase = any(abs(out.time - x) < 0.05 for x in secs)   # rekordbox outro / section end: keep Out
        base = max([x for x in secs if x < out.time], default=None)
        if not on_phrase and base is None:
            return
        # phrase-grid points after the last section, leaving >= 8 bars after
        cands = [] if on_phrase else [i for i in pts if nb_(base) + 32 <= i <= len(beats) - 32]
        roomy = [c for c in cands if c <= len(beats) - 64]                # >= 16 bars: the no-evidence choice
        if not on_phrase and not cands:
            return
        pick = nb_(out.time) if on_phrase else (roomy or cands)[-1]
        if not on_phrase and bass is not None:
            best = max(cands, key=fall)
            if fall(best) >= clear:
                pick = best
    out.time = round(float(beats[pick]), 4)
    if mo is not None:
        j = max(0, pick - lead)
        if j < floor_i:
            # too close: push Out later on the phrase grid if the track has room, else keep the full lead anyway
            later = [c for c in pts if pick <= c <= len(beats) - 32 and c - lead >= floor_i]
            if later:
                pick = later[0]
                out.time = round(float(beats[pick]), 4)
                j = pick - lead
        mo.time = round(float(beats[max(0, j)]), 4)
        label = mo.name.split(" -")[0].split(" · ")[0]
        mo.name = f"{label} -{(pick - max(0, j)) // 4}"


def enforce_mix_lengths(track: Track, lead_bars: int = 8) -> None:
    """Strict phrasing: Mix In → in point and Mix Out → Out are always exactly lead_bars, never "-3" or "-16".
    If there isn't a full runway before the in point, mix in where it is and go in lead_bars later."""
    g = track.grid
    if g is None:
        return
    beats = g.beat_times(track.duration)
    if len(beats) < 16:
        return
    lead = 4 * max(1, int(lead_bars))
    nb_ = lambda t: int(np.argmin(np.abs(beats - t)))  # noqa: E731
    from .structure import COLORS
    a = next((c for c in track.cues if c.kind == "mixin" and c.slot >= 0), None)
    b = next((c for c in track.cues if c.slot == 1 and not c.is_loop), None)
    if a is not None and b is not None:
        ia, ib = nb_(a.time), nb_(b.time)
        if ib - ia == 32 and lead > 32:
            lead = 32                     # an 8-bar mix in on a short intro (16-bar setting) is deliberate
        elif ib - ia != lead:
            if ib - lead >= 0:
                ia = ib - lead
            elif ib + lead < len(beats) - 8:
                if b.kind in ("drop", "chorus") and not any(abs(c.time - b.time) < 0.05 for c in track.cues
                                                           if c is not b and not c.is_loop):
                    track.cues.append(Cue(time=b.time, name="Drop", color=COLORS["red"], kind="drop", slot=-1))
                ia, ib = ib, ib + lead
                b.name, b.kind, b.color = "In", "drop", COLORS["red"]
            a.time, b.time = round(float(beats[ia]), 4), round(float(beats[ib]), 4)
        a.name = f"{a.name.split(' -')[0].split(' · ')[0]} -{lead // 4}"
        # honest label: "Drop" only where the bass actually slams in; a full-on track's in point is a phrase swap
        F = _beat_features(track, beats)
        if b.name == "Drop" and F is not None and len(F) > 16:
            bass = F[:, [0, 1, 4, 5]].mean(1)
            rs = [abs(float(bass[i:i + 8].mean() - bass[i - 8:i].mean())) for i in range(8, len(bass) - 8, 4)]
            clear = max(0.5, 0.35 * float(np.percentile(rs, 98))) if rs else 0.5
            r = float(bass[ib:ib + 8].mean() - bass[max(0, ib - 8):ib].mean()) if 8 <= ib <= len(bass) - 8 else 0.0
            if r < 0.6 * clear:
                b.name = "In"
    lead = 4 * max(1, int(lead_bars))
    mo = next((c for c in track.cues if c.kind == "mixout" and c.slot >= 0), None)
    out = next((c for c in track.cues if c.kind == "out" and c.slot >= 0), None)
    if mo is not None and out is not None:
        io = nb_(out.time)
        if io - lead >= 0:
            mo.time = round(float(beats[io - lead]), 4)
        mo.name = f"{mo.name.split(' -')[0].split(' · ')[0]} -{lead // 4}"


def place_loops(track: Track) -> None:
    """Put the phrasing loops where they loop seamlessly.

    A loop of n beats starting at beat i sounds seamless when the music repeats: the n beats after it (or before it)
    sound like it, so jumping from its end back to its start is like playing on. Builds/risers, fades and vocals
    are avoided. In loop: anywhere from the start of the track up to the chorus/drop, slightly preferring the
    mix-in window. Out loop: from the Out point on, before the fade-out."""
    g = track.grid
    loops = sorted([c for c in track.cues if c.is_loop and c.kind == "loop" and c.slot >= 0], key=lambda c: c.time)
    if g is None or not loops:
        return
    dur = track.duration
    beats = g.beat_times(dur)
    downs = g.downbeat_times(dur)
    if len(beats) < 16 or len(downs) < 4:
        return
    hot = sorted([c for c in track.cues if c.slot >= 0 and not c.is_loop], key=lambda c: c.time)
    F = _beat_features(track, beats)
    loud = _loudness(track)
    bl = float(np.median(np.diff(beats)))

    def nb(t):
        return int(np.argmin(np.abs(beats - t)))

    def chunk_dist(i: int, j: int, n: int) -> float:
        if F is None or i < 0 or j < 0 or j + n > len(F) or i + n > len(F):
            return np.inf
        return float(np.abs(F[i:i + n] - F[j:j + n]).mean())

    scale_cache: dict[int, float] = {}

    def scale(n: int) -> float:   # typical distance between chunks n beats apart in this track
        if n not in scale_cache:
            ds = [chunk_dist(k, k + n, n) for k in range(0, max(1, len(beats) - 2 * n - 1), 4)]
            ds = [d for d in ds if np.isfinite(d)]
            scale_cache[n] = float(np.median(ds)) if ds else 1.0
        return max(scale_cache[n], 1e-6)

    dbg = os.environ.get("CUEFORGE_DEBUG_LOOPS")
    # rekordbox's "mid"/"low" phrase moods are verse/chorus songs (pop, hip-hop); "high" is club music
    # ... and a track that's sung most of the way through is a song whatever rekordbox's mood says (dance-pop,
    # reggaeton): club tracks are sung < 75 % of the time (tech house test set median 44 %), songs > 75 % (85 %)
    song = str((track.rb or {}).get("mood", "")) in ("mid", "low")
    pop = song or (track.vocal_share() or 0.0) >= 0.75     # vocal-heavy club tracks: prefer instrumental loops,
    #                                                         but still loop the vocal if that's all there is
    # section starts (rekordbox phrases / detected sections), used to keep loops phrase-aligned
    bounds = sorted({round(c.time, 3) for c in track.cues
                     if c.kind not in ("mixin", "mixout", "loop", "custom") and not c.is_loop})
    bar_len = 4 * bl

    def fill_score(i: int, n: int) -> float:
        """How much the loop's LAST bar differs from the same bar in the neighbouring repeat (a fill / transition
        that won't come round again), relative to how much bars normally differ. ~1 = typical, 0 = repeats."""
        if F is None or n < 8 or n % 4 or i + n > len(F):
            return 0.0
        last = F[i + n - 4:i + n].mean(0)
        ds = []
        for j in (i + 2 * n - 4, i - 4):        # last bar of the next repeat / of the previous one
            if 0 <= j and j + 4 <= len(F):
                ds.append(float(np.abs(last - F[j:j + 4].mean(0)).mean()))
        if not ds:
            return 0.0
        return min(ds) / max(scale(4) * 0.5, 1e-6)

    def score(i: int, n: int, a_pref: float, b_pref: float) -> float:
        t0, t1 = beats[i], beats[min(len(beats) - 1, i + n)]
        seam = min(chunk_dist(i, i + n, n), chunk_dist(i - n, i, n)) / scale(n)   # < 1: repeats better than usual
        sc = 2.0 * (seam if np.isfinite(seam) else 3.0)
        parts = [f"seam {seam:.2f}"]
        if F is not None and i + n <= len(F):
            e = F[i:i + n, :4].mean(1) + F[i:i + n, 4:].mean(1)
            half = n // 2
            rise = min(1.0, abs(float(e[half:].mean() - e[:half].mean())))
            # risers / drops inside the loop; an energy shape that comes round again every repeat is just the groove
            sc += 1.5 * rise * min(1.0, seam if np.isfinite(seam) else 1.0)
            parts.append(f"rise {rise:.2f}")
        f = track.vocal_fraction(t0, t1)
        if f is not None:
            sc += (3.0 if pop else 1.0) * f       # a looped pop lyric is obvious; a looped club vocal chop isn't
            parts.append(f"vox {f:.2f}")
        if loud is not None:   # near-silence only: a quiet intro is fine, ramps are caught by the riser term
            lv, med = loud
            seg = lv[int(max(0, t0) * WAVE_FPS):int(max(0, t1) * WAVE_FPS)]
            if len(seg):
                r = float(seg.mean()) / max(med, 1e-6)
                # no near-silent bar anywhere in a loop (fade-in / gap), whatever the loop length
                per_bar = [float(x.mean()) / max(med, 1e-6) for x in np.array_split(seg, max(1, n // 4)) if len(x)]
                quietest = min(per_bar) if per_bar else r
                sc += 6.0 * max(0.0, 0.3 - r) + 8.0 * max(0.0, 0.3 - quietest)
        fl = fill_score(i, n)
        if fl > 1.3:
            sc += 0.5 * min(3.0, fl - 1.3)
            parts.append(f"fill {fl:.1f}")
        # phrasing: the bars that lead into the next section carry fills/transitions -> don't end a loop there;
        # loops that start on a phrase (or 4 bars into one) are what a DJ would pick
        if any(abs(t1 - b) < 0.06 for b in bounds):
            sc += 0.35     # mild: fills/builds are measured directly by the fill and rise terms
            parts.append("ends-at-section")
        prev = [b for b in bounds if b <= t0 + 0.06]
        if prev:
            off = (t0 - prev[-1]) / bar_len
            if abs(off - round(off)) < 0.1 and int(round(off)) % 4 == 0:
                sc -= 0.25 if int(round(off)) == 0 else 0.1
            else:
                sc += 0.4
                parts.append("off-phrase")
        if not (a_pref - 0.05 <= t0 and t1 <= b_pref + 0.05):
            sc += 0.6      # a loop is for blending: outside the mix window only if nothing in it loops cleanly
        if dbg:
            print(f"    loop @ {t0:7.2f}-{t1:7.2f}: score {sc:.2f}  " + " ".join(parts))
        return sc

    def phrase_grid() -> list[float]:
        """Where a DJ would start a loop: a section (phrase) start, or 4/8/12… bars into one."""
        starts = set()
        sec = sorted(set(bounds) | {round(float(downs[0]), 3)})      # bar 1 always starts a phrase
        for k, b0 in enumerate(sec):
            b1 = sec[k + 1] if k + 1 < len(sec) else dur
            i0 = nb(b0)
            j = i0
            while j < len(beats) and beats[j] < b1 - 0.05:
                starts.add(round(float(beats[j]), 4))
                j += 16
        return sorted(starts)

    grid_starts = phrase_grid()

    # a loop never sits on another pad's spot (a cue and a loop on one bar is a wasted pad), except Mix In / the
    # very start of the track, where "jump here, loop if you need more time" is exactly what you want
    taken = [h.time for h in hot if h.kind != "mixin"]
    ok_on = [float(downs[0])] + [h.time for h in hot if h.kind == "mixin"]

    def free_spot(d: float) -> bool:
        return any(abs(d - x) < 0.05 for x in ok_on) or all(abs(d - x) >= 0.05 for x in taken)

    def scored(a: float, b: float, n: int, a_pref: float, b_pref: float) -> tuple[float, float] | None:
        cands = []
        for d in grid_starts:
            i = nb(d)
            if i + n >= len(beats):
                break
            if not free_spot(d):
                continue
            if song:
                fv = track.vocal_fraction(float(d), float(beats[min(len(beats) - 1, i + n)]))
                if fv is not None and fv > 0.4:
                    continue                    # verse/chorus songs: never loop a sung line
            if d >= a - 0.05 and beats[i + n] <= b + 0.05:
                cands.append((score(i, n, a_pref, b_pref), d))
        return min(cands) if cands else None

    def best(a: float, b: float, n: int, a_pref: float, b_pref: float, fallback: float) -> float | None:
        r = scored(a, b, n, a_pref, b_pref)
        return r[1] if r else fallback

    LENGTHS = (16, 32, 64)        # 4, 8 or 16 bars: whichever the music actually repeats over

    def best_any_length(a: float, b: float, a_pref: float, b_pref: float) -> tuple[float, int] | None:
        """(start, beats) of the cleanest loop over all lengths. Equal-sounding options prefer the shorter loop."""
        opts = []
        for k, m in enumerate(LENGTHS):
            r = scored(a, b, m, a_pref, b_pref)
            if r is not None:
                opts.append((r[0] + 0.05 * k, r[1], m))
        if not opts:
            return None
        _, at, m = min(opts)
        return at, m

    def set_loop(c: Cue, t: float, n: int):
        i = nb(t)
        j = min(len(beats) - 1, i + n)
        c.time, c.length = round(float(beats[i]), 4), round(float(beats[j] - beats[i]), 4)

    for k, c in enumerate(loops):
        n = max(4, 4 * int(round(c.length / bl / 4))) if bl > 0 else 16   # whole bars
        if k == 0:
            mi = next((h for h in hot if h.kind == "mixin"), None)
            start = mi.time if mi else (hot[0].time if hot else 0.0)
            inp = next((h for h in hot if h.time > start + 0.05 and h.kind != "mixin"), None)
            end = inp.time if inp else start + 2 * n * bl
            lo_t = start              # inside the mix-in section only: never a loop on an intro/fade before it
            # loops are whole phrases (4, 8 or 16 bars, as the music repeats), on the phrase grid, before the in point
            r = best_any_length(lo_t, end, start, end)
            if r is None:
                track.cues = [x for x in track.cues if x is not c]   # no 4-bar phrase fits before the in point
                continue
            set_loop(c, r[0], r[1])
        else:
            out = next((h for h in hot if h.kind == "out"), None)
            if out is None:
                continue
            r = best_any_length(out.time, dur - 1.0, out.time, out.time + 8 * 4 * bl + 16 * 4 * bl)
            if r is None:
                track.cues = [x for x in track.cues if x is not c]    # no free 4-bar phrase in the outro
            else:
                set_loop(c, r[0], r[1])


def dedupe_hot_cues(track: Track) -> None:
    """No two pads on the same spot: a 'Drop 3' pad on the Mix Out point is useless. The mix cues (Mix In, Mix Out,
    Out, the in point) win; a freed pad goes to the next drop/chorus that isn't on a pad yet. Loops don't count as
    duplicates of a cue on the same spot (a loop and a cue do different jobs)."""
    PRIO = {"mixin": 0, "mixout": 0, "out": 0}
    hot = sorted([c for c in track.cues if c.slot >= 0 and not c.is_loop],
                 key=lambda c: (PRIO.get(c.kind, 1 if c.slot == 1 else 2), c.slot))
    kept: list[Cue] = []
    freed: list[int] = []
    in_pt0 = next((c.time for c in hot if c.slot == 1), None)
    is_mix = any(c.kind == "mixin" for c in hot)
    for c in hot:
        extra = c.slot >= 4 and c.kind in ("drop", "chorus")
        before_in = is_mix and extra and in_pt0 is not None and c.time < in_pt0 - 0.05
        if before_in or any(abs(c.time - k.time) < 0.05 for k in kept):
            freed.append(c.slot)
            c.slot = -1                         # stays as a memory cue: still marks the section
        else:
            kept.append(c)
    if is_mix:
        # phrasing layout: G and H are drop pads; an empty one takes the next drop that has no pad
        used = {c.slot for c in track.cues if c.slot >= 0}
        freed += [s_ for s_ in (6, 7) if s_ not in used and s_ not in freed]
    if not freed:
        _renumber_drops(track)
        return
    # drop any memory cue that now duplicates another memory cue at the same spot
    seen: list[float] = []
    out = []
    for c in sorted(track.cues, key=lambda c: (c.slot < 0, c.time)):
        if c.slot < 0 and not c.is_loop and any(abs(c.time - x) < 0.05 for x in seen):
            continue
        out.append(c)
        if not c.is_loop:
            seen.append(c.time)
    track.cues = out
    loops = [c.time for c in track.cues if c.is_loop and c.slot >= 0]
    in_pt = next((k.time for k in kept if k.slot == 1), None)
    spare = [c for c in track.cues if c.slot < 0 and not c.is_loop and c.kind in ("drop", "chorus")
             and all(abs(c.time - k.time) > 0.05 for k in kept)
             and all(abs(c.time - x) > 0.05 for x in loops)
             and (in_pt is None or c.time > in_pt + 0.05)]
    for slot, c in zip(sorted(freed), sorted(spare, key=lambda c: c.time)):
        c.slot = slot
    if is_mix:   # G before H in time order
        gh = sorted([c for c in track.cues if c.slot in (6, 7) and not c.is_loop], key=lambda c: c.time)
        for slot, c in zip(sorted(c.slot for c in gh), gh):
            c.slot = slot
    _renumber_drops(track)


def _renumber_drops(track: Track) -> None:
    """Phrasing pads: the in point is "Drop"/"Chorus", later drop pads "Drop 2", "Drop 3"… in time order."""
    if not any(c.kind == "mixin" and c.slot >= 0 for c in track.cues):
        return
    for kind, label in (("drop", "Drop"), ("chorus", "Chorus")):
        pads = sorted([c for c in track.cues if c.slot >= 0 and not c.is_loop and c.kind == kind and c.name != "In"],
                      key=lambda c: c.time)
        for k, c in enumerate(pads):
            c.name = label if k == 0 else f"{label} {k + 1}"


def label_mix_vocals(track: Track) -> None:
    """Phrasing cues say whether their mix window has vocals: "Mix In · Vox" / "Mix Out · Inst"."""
    vin, vout = track.mix_vocals()
    for c in track.cues:
        base = c.name.split(" · ")[0]
        if c.kind == "mixin" and vin is not None:
            c.name = f"{base} · {'Vox' if vin else 'Inst'}"
        elif c.kind == "mixout" and vout is not None:
            c.name = f"{base} · {'Vox' if vout else 'Inst'}"


def analyze(track: Track, settings: CueSettings | None = None, bpm_range: tuple[float, float] = (85, 175),
            cancelled: Callable[[], bool] | None = None, progress: Callable[[str], None] | None = None,
            use_rekordbox: bool = True) -> Track:
    """Full analysis of one track. Overwrites previous analysis (and any edits).

    With use_rekordbox and the track analyzed in the local rekordbox library, the grid, BPM, key and
    phrase-based cues come straight from rekordbox; CueForge only adds the waveform and energy."""
    from .audio import rekordbox_time_offset

    rb = None
    rbwave = None
    if use_rekordbox:
        try:
            from . import rbsource
            a = rbsource.analysis(track.path)
            rb = a.to_dict() if a is not None else None
            rbwave = a.wave3 if a is not None else None
        except Exception:
            rb = None
    if progress:
        progress("Decoding")
    y = decode_mono(track.path, SR)
    duration = len(y) / SR
    if cancelled and cancelled():
        raise InterruptedError
    wave, struct = band_frames(y, SR)
    track.duration = duration
    track._wave, track._struct = wave, struct
    if rb is not None:
        off = rekordbox_time_offset(track.path)
        grid = grid_from_rekordbox(rb["beat_times"], rb["beat_numbers"], rb["bpms"], off)
        track.source, track.rb, track.grid = "rekordbox", rb, grid
        if rb["phrases"]:
            segments, cues = _rb_cues(track, settings)
        else:
            segments = find_segments(bar_features(struct, grid, duration), (settings or CueSettings()).min_section_bars)
            cues = generate_cues(segments, grid, duration, settings)
        from .features import parse_key
        pk = parse_key(rb["key"]) if rb["key"] else None
        key, kconf = (key_name(*pk), 1.0) if pk else ("", 0.0)
        if not pk:
            tonic, minor, kconf = detect_key(y, SR)
            key = key_name(tonic, minor)
    else:
        if progress:
            progress("Beats")
        b, d = beatmodel.beat_logits(y, cancelled)
        grid = estimate_grid(b, d, *bpm_range)
        track.source, track.rb, track.grid = "cueforge", None, grid
        segments = find_segments(bar_features(struct, grid, duration), (settings or CueSettings()).min_section_bars)
        cues = generate_cues(segments, grid, duration, settings)
        tonic, minor, kconf = detect_key(y, SR)
        key = key_name(tonic, minor)
    full_mask = np.zeros(len(struct), bool)
    for sgm in segments:
        if sgm.full:
            a = int(grid.bar_time(sgm.start_bar, duration) * WAVE_FPS)
            e = int(grid.bar_time(sgm.end_bar, duration) * WAVE_FPS)
            full_mask[max(0, a):max(0, e)] = True
    energy = energy_rating(y, SR, struct, full_mask, grid.bpm)

    arrays = {"wave": wave, "struct": np.log10(struct + 1e-10).astype(np.float16), "timebase": np.array([1], np.uint8)}
    if track.source == "rekordbox" and rbwave is not None:
        arrays["rbwave"] = rbwave
    np.savez_compressed(cache_dir() / f"{track.cache_key}.npz", **arrays)
    track._rbwave = rbwave if track.source == "rekordbox" else None
    track.key = key
    track.key_conf = round(kconf, 3)
    track.energy = energy
    track.segments = segments
    track.cues = cues
    track.cache_version = ANALYSIS_VERSION
    lb = (settings or CueSettings()).lead_bars
    retarget_mix_in(track, lb)
    place_out(track, lb)
    enforce_mix_lengths(track, lb)
    place_loops(track)
    dedupe_hot_cues(track)
    label_mix_vocals(track)
    track.analyzed, track.error, track.reviewed, track.edited, track.grid_edited = True, "", False, False, False
    track.undo_stack.clear()
    track.redo_stack.clear()
    track.save()
    return track


def clone_cues(cues: list[Cue]) -> list[Cue]:
    return copy.deepcopy(cues)


__all__ = ["Track", "analyze", "assign_slots", "clone_cues"]
