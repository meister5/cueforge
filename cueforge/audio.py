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


def decode_stereo_s16(path: str | Path, sr: int = 44100) -> np.ndarray:
    """Decode to interleaved stereo int16 [frames, 2] at ``sr`` for playback. Same decoder (and so the same time
    zero) as the analysis, so playback, waveform and cues share one timeline."""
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
        resampler = av.AudioResampler(format="s16", layout="stereo", rate=sr)
        chunks: list[np.ndarray] = []
        for frame in container.decode(stream):
            frame.pts = None
            for out in resampler.resample(frame):
                chunks.append(out.to_ndarray().reshape(-1, 2))
        for out in resampler.resample(None):
            chunks.append(out.to_ndarray().reshape(-1, 2))
    finally:
        container.close()
    if not chunks:
        raise DecodeError(f"No audio decoded from {path}")
    return np.ascontiguousarray(np.concatenate(chunks).astype(np.int16))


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


def _mp4_edit_offset(path: Path) -> float:
    """Seconds of encoder priming that FFmpeg trims via the MP4 edit list (elst media_time) but
    rekordbox does not. rekordbox's timeline is therefore later by this amount."""
    import struct

    containers = {b"moov", b"trak", b"edts", b"mdia"}
    found: dict = {}

    def walk(f, end, depth=0):
        while f.tell() + 8 <= end and depth < 8:
            start = f.tell()
            hdr = f.read(8)
            size, typ = struct.unpack(">I4s", hdr)
            if size == 1:
                size = struct.unpack(">Q", f.read(8))[0]
            elif size == 0:
                size = end - start
            if size < 8:
                return
            if typ == b"trak":
                found["cur"] = {}
            if typ in containers:
                walk(f, start + size, depth + 1)
                if typ == b"trak":
                    cur = found.pop("cur", {})
                    if cur.get("audio") and "media_time" in cur and "timescale" in cur and "audio_trak" not in found:
                        found["audio_trak"] = cur
            elif typ == b"elst" and "cur" in found:
                ver = f.read(1)[0]
                f.read(3)
                n = struct.unpack(">I", f.read(4))[0]
                for _ in range(n):
                    if ver == 1:
                        _dur, mt = struct.unpack(">Qq", f.read(16))
                    else:
                        _dur, mt = struct.unpack(">Ii", f.read(8))
                    f.read(4)
                    if mt >= 0:  # first non-empty edit
                        found["cur"]["media_time"] = mt
                        break
            elif typ == b"mdhd" and "cur" in found:
                ver = f.read(1)[0]
                f.read(3)
                f.read(16 if ver == 1 else 8)
                found["cur"]["timescale"] = struct.unpack(">I", f.read(4))[0]
            elif typ == b"hdlr" and "cur" in found:
                f.read(8)
                found["cur"]["audio"] = f.read(4) == b"soun"
            f.seek(start + size)

    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            end = f.tell()
            f.seek(0)
            walk(f, end)
    except Exception:
        return 0.0
    tr = found.get("audio_trak")
    if not tr or tr["timescale"] <= 0:
        return 0.0
    off = tr["media_time"] / tr["timescale"]
    return off if 0 <= off < 0.5 else 0.0


def rekordbox_time_offset(path: str | Path) -> float:
    """Seconds to ADD to CueForge (FFmpeg) times so they land on the same audio in rekordbox."""
    p = Path(path)
    if p.suffix.lower() in (".m4a", ".mp4", ".aac", ".alac"):
        return _mp4_edit_offset(p)
    return 0.0


def scan_folder(folder: str | Path, recursive: bool = True) -> list[Path]:
    root = Path(folder)
    it = root.rglob("*") if recursive else root.glob("*")
    files = [p for p in it if p.is_file() and p.suffix.lower() in AUDIO_EXTS and not p.name.startswith("._")]
    return sorted(files, key=lambda p: str(p).lower())
