"""Neural beat/downbeat tracker.

Uses the "Beat This!" model (Foscarin, Schlüter & Widmer, ISMIR 2024, MIT license),
exported to ONNX so it runs with onnxruntime — no PyTorch needed.
"""
from __future__ import annotations

import hashlib
import os
import threading
import urllib.request
from pathlib import Path
from typing import Callable

import numpy as np

from .paths import bundled_dir, models_dir

SR = 22050
FPS = 50  # 22050 / 441
MODEL_FILE = "beat_this_final0.onnx"
MODEL_URL = "https://github.com/meister5/cueforge/releases/download/model-v1/beat_this_final0.onnx"
MODEL_SHA256 = "43dc0b125fefc2a2235af446806c886b6763887d2f167ec1deb95a384f55a391"
CHUNK, BORDER = 1500, 6

_local = threading.local()
_session_lock = threading.Lock()
_threads_per_session = max(1, (os.cpu_count() or 2) // 2)


def configure_threads(parallel_jobs: int) -> None:
    """Split CPU threads between parallel analysis jobs (one ONNX session per worker thread)."""
    global _threads_per_session
    _threads_per_session = max(1, (os.cpu_count() or 2) // max(1, parallel_jobs))


class ModelMissing(RuntimeError):
    pass


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def model_path() -> Path | None:
    """Return a usable model file if present (bundled, env override, or downloaded)."""
    env = os.environ.get("CUEFORGE_MODEL")
    if env and Path(env).is_file():
        return Path(env)
    for cand in (bundled_dir() / "models" / MODEL_FILE, bundled_dir() / MODEL_FILE, models_dir() / MODEL_FILE):
        if cand.is_file() and cand.stat().st_size > 1_000_000:
            return cand
    return None


def download_model(progress: Callable[[int, int], None] | None = None,
                   cancelled: Callable[[], bool] | None = None) -> Path:
    """Download the model to the user data dir (about 85 MB, once)."""
    dest = models_dir() / MODEL_FILE
    tmp = dest.with_suffix(".part")
    req = urllib.request.Request(MODEL_URL, headers={"User-Agent": "CueForge"})
    with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while True:
            if cancelled and cancelled():
                f.close()
                tmp.unlink(missing_ok=True)
                raise RuntimeError("Download cancelled")
            buf = r.read(1 << 16)
            if not buf:
                break
            f.write(buf)
            done += len(buf)
            if progress:
                progress(done, total)
    if _sha256(tmp) != MODEL_SHA256:
        tmp.unlink(missing_ok=True)
        raise RuntimeError("Downloaded model is corrupt (checksum mismatch). Please try again.")
    os.replace(tmp, dest)
    return dest


def get_session():
    sess = getattr(_local, "session", None)
    if sess is not None and getattr(_local, "threads", None) == _threads_per_session:
        return sess
    p = model_path()
    if p is None:
        raise ModelMissing("Beat model not downloaded yet")
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = _threads_per_session
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    with _session_lock:
        sess = ort.InferenceSession(str(p), opts, providers=["CPUExecutionProvider"])
    _local.session, _local.threads = sess, _threads_per_session
    return sess


# ---- log-mel frontend (identical to beat_this' torchaudio MelSpectrogram config) ----

def _slaney_filterbank(n_mels=128, sr=SR, n_fft=1024, fmin=30.0, fmax=11000.0) -> np.ndarray:
    f_sp, min_log_hz = 200.0 / 3, 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0

    def hz2mel(f):
        f = np.asarray(f, dtype=float)
        return np.where(f >= min_log_hz, min_log_mel + np.log(np.maximum(f, 1e-10) / min_log_hz) / logstep, f / f_sp)

    def mel2hz(m):
        m = np.asarray(m, dtype=float)
        return np.where(m >= min_log_mel, min_log_hz * np.exp(logstep * (m - min_log_mel)), m * f_sp)

    fft_f = np.linspace(0, sr / 2, n_fft // 2 + 1)
    pts = mel2hz(np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2))
    fdiff = np.diff(pts)
    slopes = pts[None, :] - fft_f[:, None]
    down = -slopes[:, :-2] / fdiff[:-1]
    up = slopes[:, 2:] / fdiff[1:]
    return np.maximum(0, np.minimum(down, up)).astype(np.float32)


_FB = _slaney_filterbank()
_WIN = np.hanning(1025)[:-1].astype(np.float32)  # periodic Hann


def log_mel(y: np.ndarray) -> np.ndarray:
    n_fft, hop = 1024, 441
    if len(y) < n_fft:
        y = np.pad(y, (0, n_fft - len(y)))
    y = np.pad(y.astype(np.float32), n_fft // 2, mode="reflect")
    nfr = 1 + (len(y) - n_fft) // hop
    out = np.empty((nfr, _FB.shape[1]), np.float32)
    step = 2048  # frames per block, keeps memory low
    for s in range(0, nfr, step):
        e = min(nfr, s + step)
        idx = np.arange(n_fft)[None, :] + hop * np.arange(s, e)[:, None]
        mag = np.abs(np.fft.rfft(y[idx] * _WIN, axis=1)).astype(np.float32) / np.float32(np.sqrt(n_fft))
        out[s:e] = np.log1p(1000.0 * (mag @ _FB))
    return out


def beat_logits(y: np.ndarray, cancelled: Callable[[], bool] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Frame-wise (50 fps) beat and downbeat logits for mono audio at 22.05 kHz."""
    sess = get_session()
    spect = log_mel(y)
    T = len(spect)
    starts = np.arange(-BORDER, T - BORDER, CHUNK - 2 * BORDER)
    if T > CHUNK - 2 * BORDER:
        starts[-1] = T - (CHUNK - BORDER)
    beat = np.full(T, -1000.0, np.float32)
    down = np.full(T, -1000.0, np.float32)
    for st in starts[::-1]:  # earlier chunks overwrite later ones ("keep_first")
        if cancelled and cancelled():
            raise InterruptedError
        lo_src, hi_src = max(st, 0), min(st + CHUNK, T)
        chunk = spect[lo_src:hi_src]
        pad_l = max(0, -st)
        chunk = np.pad(chunk, ((pad_l, CHUNK - len(chunk) - pad_l), (0, 0)))
        b, d = sess.run(None, {"spect": chunk[None]})
        lo, hi = st + BORDER, min(st + CHUNK - BORDER, T)
        beat[lo:hi] = b[0][BORDER:BORDER + hi - lo]
        down[lo:hi] = d[0][BORDER:BORDER + hi - lo]
    return beat, down
