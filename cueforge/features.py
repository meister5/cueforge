"""Spectral features: 3-band waveform for display, band energies, key, energy rating."""
from __future__ import annotations

import numpy as np

WAVE_FPS = 100  # waveform columns per second
BANDS = [(20, 150), (150, 2500), (2500, 11025)]          # display: low / mid / high
STRUCT_BANDS = [(30, 120), (120, 500), (500, 4000), (4000, 11025)]  # sub / low-mid / mid / high

PITCHES = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]
SHARP_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
CAMELOT_MAJOR = {0: "8B", 7: "9B", 2: "10B", 9: "11B", 4: "12B", 11: "1B", 6: "2B", 1: "3B", 8: "4B", 3: "5B", 10: "6B", 5: "7B"}
CAMELOT_MINOR = {9: "8A", 4: "9A", 11: "10A", 6: "11A", 1: "12A", 8: "1A", 3: "2A", 10: "3A", 5: "4A", 0: "5A", 7: "6A", 2: "7A"}

# Key profiles: Temperley/Kostka-Payne style weights work well on electronic music.
_MAJOR = np.array([5.0, 2.0, 3.5, 2.0, 4.5, 4.0, 2.0, 4.5, 2.0, 3.5, 1.5, 4.0])
_MINOR = np.array([5.0, 2.0, 3.5, 4.5, 2.0, 4.0, 2.0, 4.5, 3.5, 2.0, 1.5, 4.0])


def key_name(tonic: int, minor: bool) -> str:
    return PITCHES[tonic] + ("m" if minor else "")


def camelot(tonic: int, minor: bool) -> str:
    return (CAMELOT_MINOR if minor else CAMELOT_MAJOR)[tonic]


ALL_KEYS = [key_name(i, m) for m in (False, True) for i in range(12)]


def parse_key(name: str) -> tuple[int, bool] | None:
    name = name.strip()
    if not name:
        return None
    for cm, table in ((False, CAMELOT_MAJOR), (True, CAMELOT_MINOR)):
        for t, c in table.items():
            if c.lower() == name.lower():
                return t, cm
    minor = name.endswith("m") and not name.endswith("maj")
    root = name[:-1] if minor else name
    root = root.replace("♯", "#").replace("♭", "b")
    root = root[0].upper() + root[1:] if root else root
    for table in (PITCHES, SHARP_NAMES):
        if root in table:
            return table.index(root), minor
    return None


def _stft_power(y: np.ndarray, n_fft: int, hop: int, sr: int, block: int = 4096):
    win = np.hanning(n_fft).astype(np.float32)
    if len(y) < n_fft:
        y = np.pad(y, (0, n_fft - len(y)))
    nfr = 1 + (len(y) - n_fft) // hop
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    for s in range(0, nfr, block):
        e = min(nfr, s + block)
        idx = np.arange(n_fft)[None, :] + hop * np.arange(s, e)[:, None]
        yield s, e, nfr, freqs, (np.abs(np.fft.rfft(y[idx] * win, axis=1)) ** 2).astype(np.float32)


def band_frames(y: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (display_wave uint8 [N,3] at WAVE_FPS, struct band energies float32 [N,4])."""
    hop = sr // WAVE_FPS
    n_fft = 2048
    wave = None
    struct = None
    for s, e, nfr, freqs, P in _stft_power(y, n_fft, hop, sr):
        if wave is None:
            wave = np.zeros((nfr, 3), np.float32)
            struct = np.zeros((nfr, 4), np.float32)
        for k, (a, b) in enumerate(BANDS):
            wave[s:e, k] = P[:, (freqs >= a) & (freqs < b)].sum(1)
        for k, (a, b) in enumerate(STRUCT_BANDS):
            struct[s:e, k] = P[:, (freqs >= a) & (freqs < b)].sum(1)
    # waveform amplitude: sqrt energy, normalised to the loudest 0.5% per band, light gamma
    amp = np.sqrt(wave)
    ref = np.percentile(amp, 99.5, axis=0) + 1e-9
    amp = np.clip(amp / ref, 0, 1) ** 0.8
    # Center frames: frame i covers t = i*hop/sr + n_fft/2/sr; shift so index ~ time*WAVE_FPS
    shift = int(round((n_fft / 2) / hop))
    amp = np.vstack([np.zeros((shift, 3), np.float32), amp])
    struct = np.vstack([np.zeros((shift, 4), np.float32), struct])
    return (amp * 255).astype(np.uint8), struct


def detect_key(y: np.ndarray, sr: int) -> tuple[int, bool, float]:
    """Return (tonic pitch class, is_minor, confidence 0..1)."""
    n_fft, hop = 8192, 4096
    chroma_sum = np.zeros(12)
    freqs = None
    pcs = None
    weights_total = 0.0
    for s, e, nfr, f, P in _stft_power(y, n_fft, hop, sr, block=256):
        if pcs is None:
            freqs = f
            sel = (freqs >= 55) & (freqs <= 2000)
            midi = 69 + 12 * np.log2(np.maximum(freqs, 1e-6) / 440.0)
            pcs = np.where(sel, np.round(midi).astype(int) % 12, -1)
            # de-emphasise the low end where bass/kick dominate tuning-less energy
            fw = np.where(freqs < 110, 0.5, 1.0)
        M = np.sqrt(P) * fw
        frame_energy = M.sum(1, keepdims=True) + 1e-9
        C = np.zeros((len(M), 12))
        for pc in range(12):
            C[:, pc] = M[:, pcs == pc].sum(1)
        C = C / frame_energy
        # weight frames by loudness so silence/intros count less
        w = np.log1p(frame_energy[:, 0])
        chroma_sum += (C * w[:, None]).sum(0)
        weights_total += w.sum()
    if weights_total <= 0:
        return 0, True, 0.0
    chroma = chroma_sum / weights_total
    chroma = (chroma - chroma.mean()) / (chroma.std() + 1e-9)
    scores = []
    for minor, prof in ((False, _MAJOR), (True, _MINOR)):
        pz = (prof - prof.mean()) / prof.std()
        for t in range(12):
            scores.append((float(np.dot(chroma, np.roll(pz, t)) / 12), t, minor))
    scores.sort(reverse=True)
    best, second = scores[0], scores[1]
    conf = float(np.clip((best[0] - second[0]) * 4 + best[0] * 0.5, 0, 1))
    return best[1], best[2], conf


def energy_rating(y: np.ndarray, sr: int, struct: np.ndarray, full_mask_frames: np.ndarray, bpm: float) -> int:
    """1..10 energy estimate from the main (full) sections: loudness, percussive busy-ness, brightness,
    low-end weight, tempo and how much of the track is 'full'. Calibrated so club tracks land ~4-8 and
    harder/faster styles reach 9-10."""
    if len(struct) == 0 or len(y) == 0:
        return 5
    n = len(struct)
    sel = full_mask_frames[:n] if full_mask_frames is not None and full_mask_frames[:n].any() else np.ones(n, bool)
    tot = struct.sum(1) + 1e-12
    hop = sr // WAVE_FPS
    fr = np.add.reduceat(y.astype(np.float64) ** 2, np.arange(0, len(y), hop)) / hop
    m = min(len(fr), n)
    full_db = 10 * np.log10(fr[:m][sel[:m]].mean() + 1e-12) if sel[:m].any() else 10 * np.log10(fr.mean() + 1e-12)
    high_ratio = float(np.median(struct[sel, 3] / tot[sel]))
    sub_ratio = float(np.median(struct[sel, 0] / tot[sel]))
    h = np.log1p(struct[:, 3] / (np.median(struct[:, 3]) + 1e-9))
    flux = np.maximum(0, np.diff(h))
    busy = float(np.mean(flux[sel[1:]])) if sel[1:].any() else float(np.mean(flux))
    frac = float(sel.mean())
    c = lambda v: float(np.clip(v, 0, 1))
    score = (0.35 * c((full_db + 14) / 11)
             + 0.20 * c((busy - 0.02) / 0.13)
             + 0.10 * c((np.log(max(high_ratio, 1e-4)) - np.log(0.002)) / (np.log(0.05) - np.log(0.002)))
             + 0.10 * c((sub_ratio - 0.3) / 0.6)
             + 0.15 * c((bpm - 90) / 60)
             + 0.10 * c((frac - 0.2) / 0.65))
    return int(np.clip(round(1 + 9 * c((score - 0.25) / 0.7)), 1, 10))
