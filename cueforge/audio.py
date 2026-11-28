"""Audio decoding (PyAV / FFmpeg) and tag reading (mutagen)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

AUDIO_EXTS = {".mp3", ".m4a", ".mp4", ".aac", ".flac", ".wav", ".aif", ".aiff", ".alac"}

# Rekordbox "Kind" strings
KIND = {
    ".mp3": "MP3 File", ".m4a": "M4A File", ".mp4": "M4A File", ".aac": "AAC File",
    ".flac": "FLAC File", ".wav": "WAV File", ".aif": "AIFF File", ".aiff": "AIFF File",
    ".alac": "M4A File",
}


class DecodeError(RuntimeError):
    pass


def decode_mono(path: str | Path, sr: int = 22050) -> np.ndarray:
    """Decode any audio file to mono float32 at ``sr``.

    Time zero is the first audible sample as FFmpeg presents it (encoder delay /
    edit lists are honoured), which is what DJ software uses as well.
    """
    import av

    try:
        container = av.open(str(path))
    except Exception as e:  # pragma: no cover - depends on file
        raise DecodeError(f"Cannot open {path}: {e}") from e
    try:
        streams = [s for s in container.streams if s.type == "audio"]
        if not streams:
            raise DecodeError(f"No audio stream in {path}")
        stream = streams[0]
        stream.thread_type = "AUTO"
        resampler = av.AudioResampler(format="flt", layout="mono", rate=sr)
        chunks: list[np.ndarray] = []
        for frame in container.decode(stream):
            frame.pts = None  # let the resampler run on sample count, avoids pts gaps warnings
            for out in resampler.resample(frame):
                chunks.append(out.to_ndarray().reshape(-1))
        for out in resampler.resample(None):
            chunks.append(out.to_ndarray().reshape(-1))
    except DecodeError:
        raise
    except Exception as e:
        raise DecodeError(f"Failed to decode {path}: {e}") from e
    finally:
        container.close()
    if not chunks:
        raise DecodeError(f"No audio decoded from {path}")
    y = np.concatenate(chunks).astype(np.float32, copy=False)
    if not np.isfinite(y).all():
        y = np.nan_to_num(y)
    return y


@dataclass
class Tags:
    title: str = ""
    artist: str = ""
    album: str = ""
    genre: str = ""
    year: str = ""
    bitrate: int = 0  # kbps
    samplerate: int = 0
    duration: float = 0.0


def _first(v) -> str:
    if v is None:
        return ""
    if isinstance(v, (list, tuple)):
        v = v[0] if v else ""
    return str(v).strip()


def read_tags(path: str | Path) -> Tags:
    """Read basic tags; falls back to parsing 'Artist - Title' from the filename."""
    p = Path(path)
    t = Tags()
    try:
        import mutagen

        f = mutagen.File(str(p), easy=True)
        if f is not None:
            t.title = _first(f.get("title"))
            t.artist = _first(f.get("artist")) or _first(f.get("albumartist"))
            t.album = _first(f.get("album"))
            t.genre = _first(f.get("genre"))
            t.year = _first(f.get("date"))[:4]
            info = getattr(f, "info", None)
            if info is not None:
                t.duration = float(getattr(info, "length", 0.0) or 0.0)
                t.bitrate = int((getattr(info, "bitrate", 0) or 0) // 1000)
                t.samplerate = int(getattr(info, "sample_rate", 0) or 0)
    except Exception:
        pass
    if not t.title:
        stem = p.stem
        if " - " in stem:
            a, b = stem.split(" - ", 1)
            t.artist = t.artist or a.strip()
            t.title = b.strip()
        else:
            t.title = stem
    return t


def scan_folder(folder: str | Path, recursive: bool = True) -> list[Path]:
    root = Path(folder)
    it = root.rglob("*") if recursive else root.glob("*")
    files = [p for p in it if p.is_file() and p.suffix.lower() in AUDIO_EXTS and not p.name.startswith("._")]
    return sorted(files, key=lambda p: str(p).lower())
