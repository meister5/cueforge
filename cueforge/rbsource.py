"""Read rekordbox's own analysis (beat grid, key, phrases) straight from the local rekordbox library.

With this, CueForge's grids, BPM and key are rekordbox's exact values and cues sit on rekordbox's own
phrase boundaries. Read-only: CueForge never writes to rekordbox's database (changes go through the XML).
Requires `pyrekordbox` (installed with CueForge on Windows/macOS)."""
from __future__ import annotations

import logging
import threading

from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger(__name__)

# rekordbox phrase kinds (PSSI), per mood. See Deep Symmetry's rekordbox analysis docs.
PHRASES_HIGH = {1: "Intro", 2: "Up", 3: "Down", 5: "Chorus", 6: "Outro"}
PHRASES_MID = {1: "Intro", 2: "Verse 1", 3: "Verse 2", 4: "Verse 3", 5: "Verse 4", 6: "Verse 5", 7: "Verse 6",
               8: "Bridge", 9: "Chorus", 10: "Outro"}
PHRASES_LOW = {1: "Intro", 2: "Verse 1", 3: "Verse 1", 4: "Verse 1", 5: "Verse 2", 6: "Verse 2", 7: "Verse 2",
               8: "Bridge", 9: "Chorus", 10: "Outro"}
MOODS = {1: ("high", PHRASES_HIGH), 2: ("mid", PHRASES_MID), 3: ("low", PHRASES_LOW)}


@dataclass
class RBAnalysis:
    """rekordbox's analysis of one track, in rekordbox's timeline (seconds)."""
    beat_times: list[float]                 # every grid beat
    beat_numbers: list[int]                 # 1..4 position in bar
    bpms: list[float]
    key: str = ""                           # as rekordbox names it ("4A", "Fm", ...)
    mood: str = ""                          # high / mid / low ("" = no phrase analysis)
    phrases: list[tuple[int, str]] = field(default_factory=list)   # (1-based beat index, label)
    end_beat: int = 0
    content_id: str = ""
    vocals: str = ""                        # rekordbox vocal detection (PVDI): one digit 0-4 per frame
    vocal_fps: float = 0.0
    wave3_fps: float = 0.0                  # rekordbox 3-band waveform (PWV7) entries per second
    wave3: object = None                    # uint8[N,3] (low, mid, high); kept out of to_dict (goes to the npz cache)

    @property
    def constant_tempo(self) -> bool:
        return len(set(round(b, 2) for b in self.bpms)) <= 1

    def to_dict(self) -> dict:
        return {"beat_times": [round(t, 4) for t in self.beat_times], "beat_numbers": self.beat_numbers,
                "bpms": [round(b, 3) for b in self.bpms], "key": self.key, "mood": self.mood,
                "phrases": [list(p) for p in self.phrases], "end_beat": self.end_beat, "content_id": self.content_id,
                "vocals": self.vocals, "vocal_fps": self.vocal_fps, "wave3_fps": self.wave3_fps}

    @classmethod
    def from_dict(cls, d: dict) -> "RBAnalysis":
        return cls(beat_times=list(d["beat_times"]), beat_numbers=list(d["beat_numbers"]), bpms=list(d["bpms"]),
                   key=d.get("key", ""), mood=d.get("mood", ""), phrases=[tuple(p) for p in d.get("phrases", [])],
                   end_beat=int(d.get("end_beat", 0)), content_id=str(d.get("content_id", "")),
                   vocals=str(d.get("vocals", "")), vocal_fps=float(d.get("vocal_fps", 0.0)),
                   wave3_fps=float(d.get("wave3_fps", 0.0)))


def _find_tag(data: bytes, name: bytes) -> tuple[int, int, int]:
    """(tag start, header length, tag length) of the first `name` tag in an ANLZ file, or (-1, 0, 0)."""
    import struct
    if len(data) < 8:
        return -1, 0, 0
    pos = struct.unpack(">I", data[4:8])[0]
    while pos + 12 <= len(data):
        hl, ln = struct.unpack(">II", data[pos + 4:pos + 12])
        if data[pos:pos + 4] == name:
            return pos, hl, ln
        if ln <= 0:
            break
        pos += ln
    return -1, 0, 0


def parse_pwv3(data: bytes, tag: bytes = b"PWV7"):
    """rekordbox's 3-band waveform detail (ANLZ*.2EX, PWV7) -> (entries per second, uint8[N,3] low/mid/high).

    Tag header: u32 bytes per entry (3), u32 entry count, u16 entries per second (150), u16 0.
    Byte order (low, mid, high) was checked against CueForge's own band energies on 12 real tracks."""
    import struct

    import numpy as np
    pos, hl, ln = _find_tag(data, tag)
    if pos < 0 or hl < 24:
        return 0.0, None
    size, n, fps = struct.unpack(">IIH", data[pos + 12:pos + 22])
    body = np.frombuffer(data[pos + hl:pos + ln], np.uint8)
    if size != 3 or n <= 0 or fps <= 0 or len(body) < n * 3:
        return 0.0, None
    return float(fps), body[: n * 3].reshape(n, 3).copy()


def parse_pvdi(data: bytes) -> tuple[float, str]:
    """Find rekordbox's vocal detection tag (PVDI, in ANLZ*.2EX) and return (frames per second, levels).

    Layout (big endian): 'PVDI', u32 header length, u32 tag length, u32 hop, u16 sample rate, u16 ?, u32 count,
    then `count` bytes, each 0 (no vocal) … 4 (clear vocal)."""
    import struct
    if len(data) < 8:
        return 0.0, ""
    pos = struct.unpack(">I", data[4:8])[0]
    while pos + 12 <= len(data):
        tag = data[pos:pos + 4]
        hl, ln = struct.unpack(">II", data[pos + 4:pos + 12])
        if ln <= 0:
            break
        if tag == b"PVDI" and hl >= 24:
            hop, sr = struct.unpack(">IH", data[pos + 12:pos + 18])
            n = struct.unpack(">I", data[pos + 20:pos + 24])[0]
            body = data[pos + hl:pos + hl + n]
            if hop <= 0 or sr <= 0 or not body:
                return 0.0, ""
            return sr / hop, "".join(str(min(9, b)) for b in body)
        pos += ln
    return 0.0, ""


def _norm(p: str | Path) -> str:
    return str(p).replace("\\", "/").lower()


class RekordboxLibrary:
    """Thin, thread-safe, read-only view of the local rekordbox library."""

    def __init__(self):
        import warnings
        warnings.filterwarnings("ignore", module="pyrekordbox")
        for name in ("pyrekordbox", "pyrekordbox.masterdb", "pyrekordbox.masterdb.database", "pyrekordbox.config"):
            logging.getLogger(name).setLevel(logging.ERROR)
        try:
            from pyrekordbox.masterdb import MasterDatabase as DB
        except ImportError:  # older pyrekordbox
            from pyrekordbox import Rekordbox6Database as DB
        self._lock = threading.Lock()
        self.db = DB()
        self._index: dict[str, object] = {}
        for c in self.db.get_content():
            fp = getattr(c, "FolderPath", None)
            if fp and len(fp) > 3:
                self._index[_norm(fp)] = c

    def __len__(self) -> int:
        return len(self._index)

    def has(self, path: str | Path) -> bool:
        return _norm(Path(path)) in self._index

    def analysis(self, path: str | Path) -> RBAnalysis | None:
        c = self._index.get(_norm(Path(path)))
        if c is None:
            return None
        with self._lock:
            try:
                files = self.db.read_anlz_files(c)
            except Exception as e:  # missing/unanalyzed
                log.info("no rekordbox analysis for %s: %s", path, e)
                return None
            grid = None
            mood, phrases, end_beat = "", [], 0
            vocals, vfps, w3fps, w3 = "", 0.0, 0.0, None
            for p, f in files.items():
                if not vocals:
                    try:
                        ex2 = Path(str(p)).with_suffix(".2EX")
                        if ex2.exists():
                            raw2 = ex2.read_bytes()
                            vfps, vocals = parse_pvdi(raw2)
                            w3fps, w3 = parse_pwv3(raw2)
                    except Exception as e:
                        log.info("no vocal data for %s: %s", path, e)
                types = [t.type for t in f.tags]
                if str(p).upper().endswith(".DAT") and "PQTZ" in types and grid is None:
                    t = f.get_tag("PQTZ")
                    grid = ([float(x) for x in t.get_times()], [int(x) for x in t.get_beats()],
                            [float(x) for x in t.get_bpms()])
                if str(p).upper().endswith(".EXT") and "PSSI" in types:
                    ps = f.get_tag("PSSI").content
                    mood, table = MOODS.get(int(ps.mood), ("high", PHRASES_HIGH))
                    phrases = [(int(e.beat), table.get(int(e.kind), f"Phrase {e.kind}")) for e in ps.entries]
                    end_beat = int(ps.end_beat)
            key = ""
            try:
                key = c.Key.ScaleName if c.Key is not None else ""
            except Exception:
                pass
            cid = str(getattr(c, "ID", ""))
        if grid is None or len(grid[0]) < 8:
            return None
        return RBAnalysis(beat_times=grid[0], beat_numbers=grid[1], bpms=grid[2], key=key or "", mood=mood,
                          phrases=phrases, end_beat=end_beat, content_id=cid, vocals=vocals, vocal_fps=vfps,
                          wave3_fps=w3fps, wave3=w3)


_lib: RekordboxLibrary | None = None
_lib_error: str = ""
_lib_tried = False
# SQLite connections must stay on the thread that opened them: all rekordbox access runs here.
_executor = None


def _run(fn, *a):
    global _executor
    if _executor is None:
        from concurrent.futures import ThreadPoolExecutor
        _executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rekordbox-db")
    return _executor.submit(fn, *a).result()


def _open(refresh: bool):
    global _lib, _lib_error, _lib_tried
    if _lib is None and (refresh or not _lib_tried):
        _lib_tried = True
        try:
            _lib = RekordboxLibrary()
            _lib_error = ""
        except Exception as e:
            _lib = None
            _lib_error = f"{e.__class__.__name__}: {e}"
            log.info("rekordbox library unavailable: %s", _lib_error)
    elif refresh and _lib is not None:
        try:
            _lib = RekordboxLibrary()
        except Exception as e:
            _lib_error = f"{e.__class__.__name__}: {e}"
    return _lib


def available(refresh: bool = False) -> bool:
    return _run(_open, refresh) is not None


def count() -> int:
    return _run(lambda: len(_lib) if _lib else 0)


def has(path) -> bool:
    return _run(lambda: bool(_open(False) and _lib.has(path)))


def analysis(path) -> RBAnalysis | None:
    return _run(lambda: _open(False).analysis(path) if _open(False) else None)


def last_error() -> str:
    return _lib_error
