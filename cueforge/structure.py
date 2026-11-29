"""Song structure (drops / breakdowns) and automatic cue placement."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .features import WAVE_FPS
from .grid import Grid

# Rekordbox hot-cue palette colours (rekordbox maps any RGB to its nearest palette entry anyway)
COLORS = {
    "green": "#28E214", "red": "#E62828", "blue": "#305AFF", "orange": "#FFA000",
    "yellow": "#B4BE04", "pink": "#E637B4", "purple": "#AA72FF", "aqua": "#19DAF0",
}

DEFAULT_CUE_TYPES = {
    "intro": {"label": "Intro", "color": COLORS["green"]},
    "build": {"label": "Build", "color": COLORS["yellow"]},
    "drop": {"label": "Drop", "color": COLORS["red"]},
    "break": {"label": "Break", "color": COLORS["blue"]},
    "outro": {"label": "Outro", "color": COLORS["orange"]},
    "verse": {"label": "Verse", "color": COLORS["aqua"]},
    "chorus": {"label": "Chorus", "color": COLORS["red"]},
    "bridge": {"label": "Bridge", "color": COLORS["purple"]},
    "custom": {"label": "Cue", "color": COLORS["pink"]},
    # Phrasing profile
    "mixin": {"label": "Mix In", "color": COLORS["green"]},
    "mixout": {"label": "Mix Out", "color": COLORS["yellow"]},
    "out": {"label": "Out", "color": COLORS["orange"]},
    "loop": {"label": "Loop", "color": COLORS["aqua"]},
}

PROFILES = {
    "standard": "Standard: a hot cue on every section (Intro, Verse, Chorus, Drop, Outro …)",
    "phrasing": "Phrasing: Mix In → (8 bars) → Chorus/Drop, Mix Out → (8 bars) → Out, plus loops",
}

SLOT_LETTERS = "ABCDEFGH"


@dataclass
class Cue:
    time: float
    name: str
    color: str
    kind: str = "custom"
    slot: int = -1          # 0..7 = hot cue A..H, -1 = memory cue only
    length: float = 0.0     # > 0: a loop of this many seconds starting at `time`

    @property
    def is_loop(self) -> bool:
        return self.length > 0

    @property
    def end(self) -> float:
        return self.time + self.length

    def to_dict(self) -> dict:
        d = {"time": round(self.time, 4), "name": self.name, "color": self.color, "kind": self.kind, "slot": self.slot}
        if self.length > 0:
            d["length"] = round(self.length, 4)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Cue":
        return cls(time=float(d["time"]), name=str(d.get("name", "")), color=str(d.get("color", COLORS["pink"])),
                   kind=str(d.get("kind", "custom")), slot=int(d.get("slot", -1)), length=float(d.get("length", 0.0)))


@dataclass
class Segment:
    start_bar: int
    end_bar: int
    full: bool

    def to_list(self):
        return [self.start_bar, self.end_bar, "full" if self.full else "low"]


@dataclass
class CueSettings:
    cue_types: dict = field(default_factory=lambda: {k: dict(v) for k, v in DEFAULT_CUE_TYPES.items()})
    include_build: bool = False
    number_repeats: bool = True      # "Drop 2", "Break 2"
    min_section_bars: int = 4
    outro_fallback_bars: int = 16
    profile: str = "standard"        # see PROFILES
    lead_bars: int = 8               # phrasing: how far before the in/out point the mix starts
    loop_bars: int = 4               # phrasing: length of the auto loops (0 = no loops)


def bar_features(struct: np.ndarray, grid: Grid, duration: float) -> np.ndarray:
    """Mean band energy per bar in dB relative to the loudest bar (bars x 4)."""
    downs = grid.downbeat_times(duration)
    if len(downs) < 2:
        return np.zeros((0, struct.shape[1]))
    edges = list(downs) + [downs[-1] + (downs[-1] - downs[-2])]
    rows = []
    for a, b in zip(edges[:-1], edges[1:]):
        if b > duration + 0.05:
            break
        i0, i1 = int(a * WAVE_FPS), max(int(a * WAVE_FPS) + 1, int(b * WAVE_FPS))
        seg = struct[i0:i1]
        rows.append(seg.mean(0) if len(seg) else np.zeros(struct.shape[1]))
    if not rows:
        return np.zeros((0, struct.shape[1]))
    db = 10 * np.log10(np.array(rows) + 1e-10)
    return db - db.max(0)


def find_segments(F: np.ndarray, min_bars: int = 4) -> list[Segment]:
    n = len(F)
    if n == 0:
        return []
    sub = F[:, 0]
    total = 10 * np.log10(np.mean(10 ** (F / 10), axis=1) + 1e-12)
    ref = np.percentile(sub, 85)
    on = (sub > ref - 5.0) & (total > np.percentile(total, 90) - 18)
    # 3-bar majority smoothing (removes single-bar fills / drops of the kick)
    sm = on.copy()
    for i in range(n):
        w = on[max(0, i - 1): i + 2]
        sm[i] = w.sum() * 2 > len(w)
    runs = []
    s = 0
    for i in range(1, n + 1):
        if i == n or sm[i] != sm[s]:
            runs.append([s, i, bool(sm[s])])
            s = i
    # merge short runs into their neighbours (except at the very start)
    changed = True
    while changed and len(runs) > 1:
        changed = False
        for k, r in enumerate(runs):
            if r[1] - r[0] < min_bars and not (k == 0 and r[1] - r[0] >= 2):
                if k > 0:
                    runs[k - 1][1] = r[1]
                else:
                    runs[k + 1][0] = r[0]
                runs.pop(k)
                changed = True
                break
        # join adjacent runs of the same type
        k = 1
        while k < len(runs):
            if runs[k][2] == runs[k - 1][2]:
                runs[k - 1][1] = runs[k][1]
                runs.pop(k)
                changed = True
            else:
                k += 1
    # phrase alignment: find offset (mod 4) most boundaries agree with, snap boundaries within 1 bar
    bounds = [r[0] for r in runs[1:]]
    if bounds:
        votes = np.zeros(4)
        for b in bounds:
            for o in range(4):
                d = min((b - o) % 4, (o - b) % 4)
                votes[o] += 1.0 if d == 0 else (0.3 if d == 1 else 0)
        o = int(np.argmax(votes))
        for r in runs[1:]:
            b = r[0]
            cand = o + 4 * round((b - o) / 4)
            if abs(cand - b) <= 1 and 0 < cand < n:
                r[0] = cand
        for k in range(len(runs) - 1):
            runs[k][1] = runs[k + 1][0]
        runs = [r for r in runs if r[1] > r[0]]
    return [Segment(int(a), int(b), bool(c)) for a, b, c in runs]


def generate_cues(segments: list[Segment], grid: Grid, duration: float, settings: CueSettings | None = None) -> list[Cue]:
    st = settings or CueSettings()
    T = st.cue_types
    n_bars = segments[-1].end_bar if segments else 0
    events: list[tuple[int, str]] = [(0, "intro")]
    for k, seg in enumerate(segments):
        if seg.start_bar == 0:
            continue
        prev = segments[k - 1]
        if seg.full and not prev.full:
            if st.include_build and prev.end_bar - prev.start_bar >= 12:
                events.append((seg.start_bar - 8, "build"))
            events.append((seg.start_bar, "drop"))
        elif not seg.full and prev.full:
            is_tail = seg.end_bar >= n_bars - 1 and seg.start_bar >= 0.7 * n_bars
            events.append((seg.start_bar, "outro" if is_tail else "break"))
    if not any(k == "outro" for _, k in events) and n_bars > 0:
        b = n_bars - st.outro_fallback_bars
        b = b - (b % 4) if b > 0 else b
        last = max(bb for bb, _ in events)
        if b > last + 4:
            events.append((b, "outro"))
    events.sort()
    # names with repeat numbering
    counts: dict[str, int] = {}
    totals = {k: sum(1 for _, kk in events if kk == k) for _, k in events}
    cues = []
    seen_bars = set()
    for bar, kind in events:
        if bar in seen_bars:
            continue
        seen_bars.add(bar)
        counts[kind] = counts.get(kind, 0) + 1
        label = T.get(kind, T["custom"])["label"]
        if st.number_repeats and totals[kind] > 1 and kind in ("drop", "break", "build"):
            label = f"{label} {counts[kind]}"
        t = grid.bar_time(bar, duration)
        if 0 <= t < duration:
            cues.append(Cue(time=round(t, 4), name=label, color=T.get(kind, T["custom"])["color"], kind=kind))
    assign_slots(cues)
    if st.profile == "phrasing":
        cues = phrasing_cues(cues, list(grid.beat_times(duration)), duration, st)
    return cues


def assign_slots(cues: list[Cue]) -> None:
    """Give up to 8 cues hot-cue slots A..H in time order, prioritising intro/drops/outro if > 8."""
    for c in cues:
        c.slot = -1
    order = sorted(cues, key=lambda c: c.time)
    if len(order) > 8:
        prio = {"intro": 0, "drop": 1, "chorus": 1, "outro": 2, "break": 3, "bridge": 3, "verse": 4, "build": 5,
                "custom": 6}
        keep = sorted(order, key=lambda c: (prio.get(c.kind, 9), c.time))[:8]
        order = sorted(keep, key=lambda c: c.time)
    for i, c in enumerate(order):
        c.slot = i


def _phrase_kind(label: str, mood: str) -> str:
    if label == "Intro":
        return "intro"
    if label == "Outro":
        return "outro"
    if mood == "high":
        return {"Up": "build", "Down": "break", "Chorus": "drop"}.get(label, "custom")
    if label.startswith("Verse"):
        return "verse"
    return {"Chorus": "chorus", "Bridge": "bridge"}.get(label, "custom")


def cues_from_phrases(phrases: list[tuple[int, str]], mood: str, beat_times: list[float], first_down_idx: int,
                      duration: float, settings: CueSettings | None = None) -> tuple[list[Segment], list[Cue]]:
    """Segments + cues placed exactly on rekordbox's phrase starts.

    `phrases` are (1-based beat index into `beat_times`, rekordbox label); `beat_times` in CueForge's timeline."""
    st = settings or CueSettings()
    T = st.cue_types
    n = len(beat_times)
    runs: list[tuple[int, str]] = []
    for beat, label in sorted(phrases):
        kind = _phrase_kind(label, mood)
        if runs and _phrase_kind(runs[-1][1], mood) == kind:
            continue  # same section continues (e.g. Chorus, Chorus / Verse 1, Verse 2)
        runs.append((beat, label))
    # segments (bar indices relative to the first downbeat) for the waveform shading
    segs: list[Segment] = []
    for i, (beat, label) in enumerate(runs):
        end_beat = runs[i + 1][0] if i + 1 < len(runs) else n + 1
        kind = _phrase_kind(label, mood)
        b0 = max(0, (beat - 1 - first_down_idx) // 4)
        b1 = max(b0 + 1, (end_beat - 1 - first_down_idx) // 4)
        segs.append(Segment(int(b0), int(b1), kind in ("drop", "chorus") or (mood == "high" and kind == "build")))
    events = []
    for beat, label in runs:
        kind = _phrase_kind(label, mood)
        if kind == "build" and not st.include_build and mood == "high":
            # "Up" sections are only cued when they lead straight into a drop and the user wants builds
            continue
        idx = min(max(beat - 1, 0), n - 1)
        t = beat_times[idx]
        # rekordbox's first beat can sit a few ms before our t=0 (decoder priming); keep it exact
        if -0.1 <= t < duration:
            events.append((t, kind))
    if not any(k == "intro" for _, k in events) and n and runs:
        # no Intro phrase: the track's first phrase is where it "starts" for mixing
        first_t = beat_times[min(max(runs[0][0] - 1, 0), n - 1)]
        if not any(abs(t - first_t) < 1e-3 for t, _ in events):
            events.insert(0, (max(-0.1, first_t), "intro"))
    totals: dict[str, int] = {}
    for _, k in events:
        totals[k] = totals.get(k, 0) + 1
    counts: dict[str, int] = {}
    cues = []
    for t, kind in sorted(events):
        counts[kind] = counts.get(kind, 0) + 1
        cfg = T.get(kind, T["custom"])
        label = cfg["label"]
        if st.number_repeats and totals[kind] > 1 and kind not in ("intro", "outro"):
            label = f"{label} {counts[kind]}"
        cues.append(Cue(time=round(t, 4), name=label, color=cfg["color"], kind=kind))
    assign_slots(cues)
    if st.profile == "phrasing":
        cues = phrasing_cues(cues, list(beat_times), duration, st)
    return segs, cues


MAIN_KINDS = ("chorus", "drop")


def _nearest_beat(beats: list[float], t: float) -> int:
    i = int(np.searchsorted(beats, t))
    if i <= 0:
        return 0
    if i >= len(beats):
        return len(beats) - 1
    return i if abs(beats[i] - t) < abs(beats[i - 1] - t) else i - 1


def phrasing_cues(sections: list[Cue], beats: list[float], duration: float, settings: CueSettings) -> list[Cue]:
    """Turn section cues into a mixing layout (the "8 bars before" method).

    Hot cues:  A Mix In   – start bringing the track in (lead_bars before the in point)
               B Chorus/Drop – the in point: the track should be fully in here
               C Mix Out  – start bringing the next track in (lead_bars before the out point)
               D Out      – the track should be fully out here
               E Loop     – loop_bars loop in the mix-in window (moved off fades/vocals by library.place_loops)
               F Out Loop – loop_bars loop in the outro (same)
               G, H       – the next choruses/drops, for jumping around
    Every section stays as a memory cue, so the structure is still visible."""
    T = settings.cue_types
    beats = [b for b in beats if b < duration]
    secs = sorted(sections, key=lambda c: c.time)
    if len(beats) < 16 or not secs:
        return sections
    lead = max(1, int(settings.lead_bars)) * 4

    def at(i: int) -> float:
        return round(beats[max(0, min(i, len(beats) - 1))], 4)

    def mk(kind: str, i: int, name: str | None = None, color: str | None = None, loop_beats: int = 0) -> Cue:
        cfg = T.get(kind, T["custom"])
        t = at(i)
        length = 0.0
        if loop_beats and i + loop_beats < len(beats):
            length = round(beats[i + loop_beats] - beats[i], 4)
        return Cue(time=t, name=name or cfg["label"], color=color or cfg["color"], kind=kind, length=length)

    first = _nearest_beat(beats, secs[0].time)
    mains = [c for c in secs if c.kind in MAIN_KINDS]
    # in point: the first chorus/drop with a full mix-in runway (lead_bars) after the track's first phrase; if the
    # track drops too early for that (e.g. drop on bar 3), the next one; otherwise the first section after the intro
    runway = [c for c in mains if _nearest_beat(beats, c.time) - first >= lead]
    target = (runway[0] if runway else mains[0]) if mains else \
        next((c for c in secs if c.kind not in ("intro", "outro")), None)
    hot: list[Cue] = []
    in_i = None
    if target is not None:
        in_i = _nearest_beat(beats, target.time)
        in_name = T.get(target.kind, T["custom"])["label"]
        mix_in = max(first, in_i - lead)
        # always a Mix In pad (even with no runway: library.enforce_mix_lengths then mixes in on the kick)
        hot.append(mk("mixin", mix_in, name=f"{T['mixin']['label']} -{max(0, in_i - mix_in) // 4}"))
        hot.append(mk(target.kind, in_i, name=in_name, color=target.color))
    # out point: where the outro starts; else the end of the last chorus/drop; else lead bars before the end
    outro = next((c for c in secs if c.kind == "outro" and (in_i is None or c.time > beats[in_i])), None)
    if outro is not None:
        out_i = _nearest_beat(beats, outro.time)
    else:
        after = [c for c in secs if mains and c.time > mains[-1].time]
        out_i = _nearest_beat(beats, after[0].time) if after else len(beats) - 1 - lead
        out_i -= (out_i - first) % 4   # on a downbeat
    earliest = (in_i + 16) if in_i is not None else first + lead   # mix out at least 4 bars after the in point
    if out_i <= earliest and len(beats) - 1 - lead > earliest:
        out_i = len(beats) - 1 - lead            # odd phrase layout: a provisional Out that place_out then moves
        out_i -= (out_i - first) % 4
    if out_i > earliest:
        mix_out = max(earliest, out_i - lead)
        if mix_out < out_i:
            hot.append(mk("mixout", mix_out, name=f"{T['mixout']['label']} -{(out_i - mix_out) // 4}"))
        hot.append(mk("out", out_i))
    else:
        out_i = None
    lb = max(0, int(settings.loop_bars)) * 4
    if lb:
        hot.append(mk("loop", mix_in if target is not None else first, loop_beats=lb))
        if out_i is not None and out_i + lb < len(beats):
            hot.append(mk("loop", out_i, name=f"{T['out']['label']} Loop", loop_beats=lb))
    # remaining pads: later choruses/drops
    used = {c.time for c in hot if not c.is_loop}
    for c in mains[1:]:
        if len(hot) >= 8:
            break
        if round(c.time, 4) not in used and all(abs(c.time - u) > 0.05 for u in used):
            hot.append(Cue(time=c.time, name=c.name, color=c.color, kind=c.kind))
            used.add(c.time)
    # fixed pads, whatever is missing: A Mix In, B in point, C Mix Out, D Out, E Loop, F Out Loop, G/H drops
    slots: dict[int, Cue] = {}
    extras: list[Cue] = []
    for c in hot:
        if c.kind == "mixin":
            want = 0
        elif c.kind == "mixout":
            want = 2
        elif c.kind == "out":
            want = 3
        elif c.is_loop:
            want = 5 if c.name.startswith(T["out"]["label"]) else 4
        elif in_i is not None and abs(c.time - at(in_i)) < 1e-6 and 1 not in slots:
            want = 1
        else:
            extras.append(c)
            continue
        if want in slots:
            extras.append(c)
        else:
            c.slot = want
            slots[want] = c
    free = [k for k in (6, 7, 1) if k not in slots]
    for c, k in zip(extras, free):
        c.slot = k
        slots[k] = c
    hot = sorted(slots.values(), key=lambda c: c.slot)
    # sections as memory cues (skip ones a hot cue already marks)
    mem = []
    for c in secs:
        if any(abs(c.time - h.time) < 0.05 and not h.is_loop for h in hot):
            continue
        mem.append(Cue(time=c.time, name=c.name, color=c.color, kind=c.kind))
    return hot + mem
