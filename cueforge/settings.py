"""Persistent user settings (JSON in the CueForge data folder)."""
from __future__ import annotations

import copy
import json
import os
from dataclasses import asdict, dataclass, field, fields

from .paths import data_dir
from .rekordbox_xml import ExportOptions
from .structure import DEFAULT_CUE_TYPES, CueSettings


def _default_jobs() -> int:
    n = os.cpu_count() or 2
    return max(1, min(4, n // 4))


@dataclass
class AppSettings:
    last_folder: str = ""
    recursive: bool = True
    jobs: int = field(default_factory=_default_jobs)
    bpm_min: float = 85.0
    bpm_max: float = 175.0
    cue_types: dict = field(default_factory=lambda: copy.deepcopy(DEFAULT_CUE_TYPES))
    include_build: bool = False
    number_repeats: bool = True
    min_section_bars: int = 4
    cue_profile: str = "standard"    # "standard" | "phrasing"
    lead_bars: int = 8
    loop_bars: int = 4
    gpu_waveform: bool = True        # draw waveforms with OpenGL (falls back to CPU automatically if unavailable)
    waveform_colors: str = "3band"   # "3band" | "blue" | "rgb"
    snap_to_beat: bool = True
    use_rekordbox: bool = True       # take grid/BPM/key/phrases from the local rekordbox library when available
    export_path: str = ""
    export_target: str = "rekordbox"      # "rekordbox" = straight into rekordbox's library, "xml" = XML file
    review_before_export: bool = False    # show the cue review screen before exporting
    export_merge: bool = True
    export_hot_cues: bool = True
    export_memory_cues: bool = True
    export_beat_grid: bool = True
    export_key: bool = False
    protect_existing: bool = True
    rekordbox_collection_xml: str = ""
    export_energy_comments: bool = True
    export_energy_rating: bool = False
    volume: float = 0.8
    geometry: str = ""
    splitter: str = ""
    seen_welcome: bool = False

    def cue_settings(self) -> CueSettings:
        types = copy.deepcopy(DEFAULT_CUE_TYPES)
        for k, v in (self.cue_types or {}).items():
            if k in types and isinstance(v, dict):
                types[k].update({kk: vv for kk, vv in v.items() if kk in ("label", "color")})
        return CueSettings(cue_types=types, include_build=self.include_build, number_repeats=self.number_repeats,
                           min_section_bars=max(2, int(self.min_section_bars)),
                           profile=self.cue_profile if self.cue_profile in ("standard", "phrasing") else "standard",
                           lead_bars=max(1, min(32, int(self.lead_bars))), loop_bars=max(0, min(16, int(self.loop_bars))))

    def export_options(self, playlist_name: str, existing: dict | None = None) -> ExportOptions:
        return ExportOptions(playlist_name=playlist_name, existing=existing, hot_cues=self.export_hot_cues,
                             memory_cues=self.export_memory_cues, beat_grid=self.export_beat_grid,
                             write_key=self.export_key, energy_to_comments=self.export_energy_comments,
                             energy_to_rating=self.export_energy_rating)

    @classmethod
    def path(cls):
        return data_dir() / "settings.json"

    @classmethod
    def load(cls) -> "AppSettings":
        s = cls()
        try:
            d = json.loads(cls.path().read_text(encoding="utf-8-sig"))   # tolerate a BOM (Notepad / PowerShell edits)
            names = {f.name for f in fields(cls)}
            for k, v in d.items():
                if k in names:
                    setattr(s, k, v)
        except Exception:
            pass
        if s.waveform_colors not in ("3band", "blue", "rgb"):
            s.waveform_colors = "3band"
        s.gpu_waveform = bool(s.gpu_waveform)
        return s

    def save(self) -> None:
        p = self.path()
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(self), indent=1), encoding="utf-8")
        os.replace(tmp, p)
