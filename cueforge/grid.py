"""Beat grid estimation from frame-wise beat/downbeat activations."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

FPS = 50
# The neural tracker marks beats ~16 ms after where rekordbox (and most DJ software) puts grid lines,
# measured on 125 tracks after aligning both decoders. Shift so grids match DJ conventions.
GRID_LATENCY = 0.016


def _sig(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


@dataclass
class Grid:
    bpm: float                    # tempo shown / exported (constant grids)
    anchor: float                 # time (s) of a downbeat (bar 1, beat 1); first one >= 0
    variable: bool = False        # True when tempo drifts; then `beats` holds every beat
    beats: list[float] = field(default_factory=list)   # only for variable grids
    downbeat_phase: int = 0       # for variable grids: index into beats of the first downbeat
    confidence: float = 1.0       # 0..1 how sure we are (used to flag tracks for review)

    @property
    def beat_len(self) -> float:
        return 60.0 / self.bpm

    def beat_times(self, duration: float) -> np.ndarray:
        if self.variable and self.beats:
            return np.asarray(self.beats, float)
        bl = self.beat_len
        start = self.anchor - np.floor(self.anchor / bl + 1e-9) * bl
        return np.arange(start, duration, bl)

    def downbeat_times(self, duration: float) -> np.ndarray:
        bt = self.beat_times(duration)
        if self.variable and self.beats:
            return bt[self.downbeat_phase::4]
        bar = 4 * self.beat_len
        start = self.anchor - np.floor(self.anchor / bar + 1e-9) * bar
        return np.arange(start, duration, bar)

    def bar_time(self, bar: float, duration: float) -> float:
        """Time of (possibly fractional) bar index counted from the first downbeat >= 0."""
        if self.variable and self.beats:
            bt = self.beat_times(duration)
            b = self.downbeat_phase + bar * 4
            i = int(np.floor(b))
            if i < 0:
                return float(max(0.0, bt[0] + b * (bt[1] - bt[0])))
            if i >= len(bt) - 1:
                return float(bt[-1] + (b - (len(bt) - 1)) * (bt[-1] - bt[-2]))
            return float(bt[i] + (b - i) * (bt[i + 1] - bt[i]))
        bar_len = 4 * self.beat_len
        first = self.anchor - np.floor(self.anchor / bar_len + 1e-9) * bar_len
        return float(first + bar * bar_len)

    def snap(self, t: float, duration: float, division: int = 1) -> float:
        """Snap a time to the nearest beat (division=1), half beat (2) etc."""
        bt = self.beat_times(duration)
        if len(bt) < 2:
            return t
        if division > 1:
            sub = []
            for k in range(division):
                sub.append(bt[:-1] + (bt[1:] - bt[:-1]) * k / division)
            bt = np.sort(np.concatenate(sub + [bt[-1:]]))
        i = int(np.argmin(np.abs(bt - t)))
        return float(bt[i])

    def to_dict(self) -> dict:
        return {"bpm": self.bpm, "anchor": self.anchor, "variable": self.variable,
                "beats": [round(b, 5) for b in self.beats], "downbeat_phase": self.downbeat_phase,
                "confidence": self.confidence}

    @classmethod
    def from_dict(cls, d: dict) -> "Grid":
        return cls(bpm=float(d["bpm"]), anchor=float(d["anchor"]), variable=bool(d.get("variable", False)),
                   beats=list(d.get("beats", [])), downbeat_phase=int(d.get("downbeat_phase", 0)),
                   confidence=float(d.get("confidence", 1.0)))


def _peaks(logit: np.ndarray, thr: float = 0.0) -> np.ndarray:
    x = logit
    m = (x > thr) & (x >= np.roll(x, 1)) & (x > np.roll(x, -1))
    m[0] = m[-1] = False
    i = np.where(m)[0]
    if len(i) == 0:
        return np.zeros(0)
    a, b, c = x[i - 1], x[i], x[i + 1]
    den = a - 2 * b + c
    off = np.where(np.abs(den) > 1e-9, 0.5 * (a - c) / np.where(np.abs(den) > 1e-9, den, 1), 0.0)
    return (i + np.clip(off, -0.5, 0.5)) / FPS


def _comb(act: np.ndarray, period: float, n_phase: int = 40) -> tuple[float, float]:
    T = len(act) / FPS
    frames = np.arange(len(act))
    best = (-1.0, 0.0)
    for ph in np.linspace(0, period, n_phase, endpoint=False):
        t = np.arange(ph, T, period)
        v = float(np.interp(t * FPS, frames, act).mean())
        if v > best[0]:
            best = (v, float(ph))
    return best


def _downbeat_phase(beat_times: np.ndarray, down_act: np.ndarray) -> tuple[int, float]:
    v = np.interp(beat_times * FPS, np.arange(len(down_act)), down_act)
    score = np.array([v[p::4].sum() for p in range(4)])
    p = int(np.argmax(score))
    return p, float(score[p] / (score.sum() + 1e-9))


def _dp_beats(act: np.ndarray, period_frames: float, tightness: float = 400.0) -> np.ndarray:
    """Ellis-style dynamic programming beat tracker allowing slow tempo drift."""
    n = len(act)
    lo, hi = int(round(period_frames * 0.8)), int(round(period_frames * 1.25)) + 1
    taus = np.arange(lo, hi)
    pen = -tightness * np.log(taus / period_frames) ** 2
    score = act.astype(float).copy()
    back = np.full(n, -1, int)
    for t in range(lo, n):
        prev = t - taus
        ok = prev >= 0
        cand = score[prev[ok]] + pen[ok]
        j = int(np.argmax(cand))
        if cand[j] > 0:
            score[t] = act[t] + cand[j]
            back[t] = prev[ok][j]
    # start from best score in the last period
    t = int(np.argmax(score[max(0, n - hi):])) + max(0, n - hi)
    path = []
    while t >= 0:
        path.append(t)
        t = back[t]
    path = np.array(path[::-1], float)
    # sub-frame refinement
    out = []
    for i in path.astype(int):
        if 0 < i < n - 1:
            a, b, c = act[i - 1], act[i], act[i + 1]
            den = a - 2 * b + c
            off = 0.5 * (a - c) / den if abs(den) > 1e-9 else 0.0
            out.append((i + float(np.clip(off, -0.5, 0.5))) / FPS)
        else:
            out.append(i / FPS)
    return np.array(out)


def estimate_grid(beat_logit: np.ndarray, down_logit: np.ndarray, bpm_min: float = 85.0,
                  bpm_max: float = 175.0) -> Grid:
    g = _estimate_grid(beat_logit, down_logit, bpm_min, bpm_max)
    if g.confidence == 0.0 and g.anchor == 0.0:
        return g
    if g.variable:
        g.beats = [b - GRID_LATENCY for b in g.beats]
        if g.beats and g.beats[0] < 0:
            drop = 1
            while drop < len(g.beats) and g.beats[drop] < 0:
                drop += 1
            g.beats = g.beats[drop:]
            g.downbeat_phase = (g.downbeat_phase - drop) % 4
        g.anchor = g.beats[g.downbeat_phase] if len(g.beats) > g.downbeat_phase else max(0.0, g.anchor - GRID_LATENCY)
    else:
        bar = 4 * g.beat_len
        a = g.anchor - GRID_LATENCY
        g.anchor = float(a - np.floor(a / bar + 1e-9) * bar)
    return g


def _estimate_grid(beat_logit: np.ndarray, down_logit: np.ndarray, bpm_min: float = 85.0,
                   bpm_max: float = 175.0) -> Grid:
    act = _sig(beat_logit)
    dact = _sig(down_logit)
    dur = len(act) / FPS
    if act.max() < 0.2 or dur < 4:
        return Grid(bpm=120.0, anchor=0.0, confidence=0.0)

    # 1. coarse tempo via autocorrelation of the beat activation
    kern = np.exp(-0.5 * (np.arange(-6, 7) / 2.0) ** 2)
    a = np.convolve(act, kern / kern.sum(), mode="same")
    a = a - a.mean()
    nlag = min(len(a) - 1, int(FPS * 60 / bpm_min) + 2)
    ac = np.array([np.dot(a[:-k], a[k:]) for k in range(1, nlag)])
    lags = np.arange(1, nlag)
    bpms = 60.0 * FPS / lags
    ok = (bpms >= bpm_min) & (bpms <= bpm_max)
    if not ok.any():
        return Grid(bpm=120.0, anchor=0.0, confidence=0.0)
    # weight by a broad tempo prior centred on 125 BPM (resolves half/double-time ambiguity)
    prior = np.exp(-0.5 * (np.log2(bpms / 125.0) / 0.9) ** 2)
    acw = np.where(ac > 0, ac, 0) * prior
    lag = lags[ok][int(np.argmax(acw[ok]))]

    # 2. refine period with a comb filter on a fine grid
    cands = np.linspace(60 * FPS / (lag + 1), 60 * FPS / max(lag - 1, 1), 81)
    bpm0 = max((_comb(act, 60.0 / b)[0], b) for b in cands)[1]

    # 3. robust regression of detected beats onto the grid
    bt = _peaks(beat_logit, thr=-1.0)
    sl = 60.0 / bpm0
    _, ph = _comb(act, sl, 80)
    keep = np.zeros(len(bt), bool)
    idx = np.zeros(len(bt), int)
    for _ in range(3):
        idx = np.round((bt - ph) / sl).astype(int)
        keep = np.abs(bt - (ph + idx * sl)) < 0.05
        if keep.sum() < 8:
            break
        sl, ph = np.polyfit(idx[keep], bt[keep], 1)
    if keep.sum() < 8:
        sl, ph = 60.0 / bpm0, ph

    def fit_for(s: float) -> tuple[float, float]:
        i0 = float(np.median(bt[keep] - s * idx[keep]))
        r = float(np.sqrt(np.mean((bt[keep] - (i0 + s * idx[keep])) ** 2)))
        return r, i0

    bpm = 60.0 / sl
    r_free = float(np.sqrt(np.mean((bt[keep] - (ph + sl * idx[keep])) ** 2))) if keep.any() else 1.0
    rint = round(bpm)
    r_int, i_int = fit_for(60.0 / rint) if keep.any() else (1.0, ph)
    if abs(bpm - rint) < 0.06 and r_int < max(r_free * 1.6, r_free + 0.008):
        bpm, ph = float(rint), i_int
    else:
        bpm = round(float(bpm), 2)
        _, ph = fit_for(60.0 / bpm) if keep.any() else (0, ph)
    sl = 60.0 / bpm

    # 4. drift check: offsets of the nearest detected beat per 20 s window
    strong = _peaks(beat_logit, thr=0.0)
    grid = np.arange(ph - np.floor(ph / sl) * sl, dur, sl)
    drift_windows, matched_total = 0, 0
    if len(strong) > 4:
        j = np.searchsorted(strong, grid).clip(1, len(strong) - 1)
        near = np.where(np.abs(strong[j] - grid) < np.abs(strong[j - 1] - grid), strong[j], strong[j - 1])
        off = near - grid
        m = np.abs(off) < 0.08
        matched_total = m.mean()
        for w in np.arange(0, dur, 20.0):
            sel = m & (grid >= w) & (grid < w + 20)
            if sel.sum() >= 12 and abs(np.median(off[sel])) > 0.035:
                drift_windows += 1

    if drift_windows >= 2:
        beats = _dp_beats(act, FPS * sl)
        phase, dconf = _downbeat_phase(beats, dact)
        bpm_avg = round(60.0 / float(np.median(np.diff(beats))), 2)
        return Grid(bpm=bpm_avg, anchor=float(beats[phase]), variable=True, beats=[float(b) for b in beats],
                    downbeat_phase=phase, confidence=min(1.0, dconf * 1.2) * 0.6)

    # 5. downbeat phase
    first = ph - np.floor(ph / sl + 1e-9) * sl
    times = np.arange(first, dur, sl)
    p, dconf = _downbeat_phase(times, dact)
    anchor = float(times[p]) if len(times) > p else float(first)
    conf = float(np.clip((dconf - 0.25) / 0.5, 0, 1)) * float(np.clip(matched_total / 0.8, 0, 1) if matched_total else 0.5)
    return Grid(bpm=bpm, anchor=anchor, confidence=round(conf, 3))


def grid_from_rekordbox(beat_times: list[float], beat_numbers: list[int], bpms: list[float], offset: float) -> Grid:
    """rekordbox's beat grid (rekordbox timeline) as a CueForge Grid (FFmpeg timeline = rekordbox - offset)."""
    times = np.asarray(beat_times, float) - offset
    first_down = next((i for i, n in enumerate(beat_numbers) if n == 1), 0)
    # Constant only if rekordbox's beats really are evenly spaced (its grid can have tempo changes even when
    # the stored BPM values look identical). Otherwise keep rekordbox's exact beat list.
    if len(times) > 2:
        idx = np.arange(len(times))
        sl, ic = np.polyfit(idx, times, 1)
        resid = float(np.abs(times - (ic + sl * idx)).max())
    else:
        resid = 1.0
    if resid < 0.0015:
        bpm = round(60.0 / sl, 2)
        if abs(bpm - round(float(bpms[0]), 2)) < 0.02:
            bpm = round(float(bpms[0]), 2)
        bar = 240.0 / bpm
        a = float(times[first_down])
        return Grid(bpm=bpm, anchor=float(a - np.floor(a / bar + 1e-9) * bar), confidence=1.0)
    drop = int(np.searchsorted(times, 0.0))
    t2 = times[drop:]
    nums = beat_numbers[drop:]
    ph = next((i for i, n in enumerate(nums) if n == 1), 0)
    med = round(60.0 / float(np.median(np.diff(t2))), 2) if len(t2) > 1 else round(float(bpms[0]), 2)
    return Grid(bpm=med, anchor=float(t2[ph]), variable=True, beats=[float(x) for x in t2], downbeat_phase=ph,
                confidence=1.0)
