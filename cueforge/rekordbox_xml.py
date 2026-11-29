"""Rekordbox XML export (rekordbox 5/6/7 "Imported Library" format)."""
from __future__ import annotations

import datetime as _dt
import os
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote, unquote, urlparse

from . import __version__
from .audio import KIND, rekordbox_time_offset
from .library import Track


@dataclass
class ExportOptions:
    playlist_name: str = "CueForge"
    hot_cues: bool = True
    memory_cues: bool = True
    beat_grid: bool = True
    write_key: bool = False
    energy_to_comments: bool = True
    energy_to_rating: bool = False
    decoder_compensation: bool = True   # shift M4A/AAC times by the encoder delay rekordbox doesn't trim
    existing: "dict | None" = None      # from read_rekordbox_collection(): cues already in rekordbox to keep


def path_to_location(path: Path) -> str:
    """Absolute file path -> rekordbox Location URL (file://localhost/C:/Music/a%20b.mp3)."""
    p = Path(path).resolve()
    s = p.as_posix()
    if not s.startswith("/"):
        s = "/" + s  # Windows drive path: C:/... -> /C:/...
    return "file://localhost" + quote(s, safe="/:")


def location_to_path(loc: str) -> Path:
    u = urlparse(loc)
    p = unquote(u.path)
    if len(p) > 2 and p[0] == "/" and p[2] == ":":
        p = p[1:]
    return Path(p)


def energy_to_rating(energy: int) -> int:
    """Energy 1..10 -> rekordbox rating value (0, 51, 102, 153, 204, 255 = 0..5 stars)."""
    if energy <= 0:
        return 0
    stars = max(1, min(5, round(energy / 2)))
    return stars * 51


def _norm(path: Path | str) -> str:
    return str(Path(path)).replace("\\", "/").lower()


def read_rekordbox_collection(path: str | Path) -> dict[str, dict]:
    """Read a collection XML exported from rekordbox (File > Export Collection in xml format).

    Returns {normalised file path: {"marks": [POSITION_MARK attribute dicts], "key": Tonality}} for tracks
    that already have hot cues, memory cues or loops — CueForge keeps these when exporting."""
    root = ET.parse(path).getroot()
    if root.tag != "DJ_PLAYLISTS":
        raise ValueError("Not a rekordbox XML file")
    out: dict[str, dict] = {}
    coll = root.find("COLLECTION")
    if coll is None:
        return out
    for tr in coll.findall("TRACK"):
        loc = tr.get("Location")
        if not loc:
            continue
        marks = [dict(m.attrib) for m in tr.findall("POSITION_MARK")]
        out[_norm(location_to_path(loc))] = {"marks": marks, "key": tr.get("Tonality", ""),
                                             "comment": tr.get("Comments", "")}
    return out


def _rgb(hexcolor: str) -> tuple[int, int, int]:
    h = hexcolor.lstrip("#")
    if len(h) != 6:
        return (230, 40, 40)
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


_TAG_RE = re.compile(r"\s*\[?Energy \d+(?: \| (?:\d{1,2}[AB]|In \w+ / Out \w+|In \w+|Out \w+))*\]?\s*")


def _vox_word(v) -> str:
    return "" if v is None else ("Vox" if v else "Inst")


def _comment(track: Track, opts: ExportOptions, existing: str = "") -> str:
    """Energy (+ Camelot key) tag, appended to the DJ's own comment if there is one."""
    if not (opts.energy_to_comments and track.energy):
        return ""
    tag = f"Energy {track.energy}" + (f" | {track.camelot}" if track.camelot else "")
    vin, vout = track.mix_vocals() if hasattr(track, "mix_vocals") else (None, None)
    parts = [p for p in (f"In {_vox_word(vin)}" if vin is not None else "",
                         f"Out {_vox_word(vout)}" if vout is not None else "") if p]
    if parts:
        tag += " | " + " / ".join(parts)
    own = _TAG_RE.sub(" ", existing or "").strip()
    return f"{own} [{tag}]" if own else tag


def _ledger_path(xml_path: Path) -> Path:
    """Where we remember which cues CueForge itself wrote into a given export (never the DJ's own)."""
    import hashlib

    from .paths import data_dir
    key = hashlib.sha1(str(Path(xml_path).resolve()).lower().encode("utf-8")).hexdigest()[:16]
    d = data_dir() / "exports"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{key}.json"


def _previous_marks(path: Path) -> dict[str, list[dict]]:
    import json
    try:
        return json.loads(_ledger_path(path).read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_ledger(path: Path, written: dict[str, list[dict]]) -> None:
    import json
    led = _previous_marks(path)
    led.update(written)
    tmp = _ledger_path(path).with_suffix(".tmp")
    tmp.write_text(json.dumps(led), encoding="utf-8")
    os.replace(tmp, _ledger_path(path))


def _same_mark(a: dict, b: dict) -> bool:
    try:
        return (a.get("Num", "-1") == b.get("Num", "-1") and a.get("Name", "") == b.get("Name", "")
                and abs(float(a.get("Start", 0)) - float(b.get("Start", 0))) < 0.003)
    except ValueError:
        return False


def build_tree(tracks: list[Track], opts: ExportOptions, previous: dict[str, list[dict]] | None = None,
               written: dict[str, list[dict]] | None = None) -> ET.ElementTree:
    root = ET.Element("DJ_PLAYLISTS", Version="1.0.0")
    ET.SubElement(root, "PRODUCT", Name="CueForge", Version=__version__, Company="CueForge")
    coll = ET.SubElement(root, "COLLECTION", Entries=str(len(tracks)))
    for i, t in enumerate(tracks, start=1):
        attrs = {
            "TrackID": str(i),
            "Name": t.title,
            "Artist": t.artist,
            "Kind": KIND.get(t.path.suffix.lower(), "MP3 File"),
            "Size": str(t.size),
            "TotalTime": str(int(round(t.duration))),
            "AverageBpm": f"{t.bpm:.2f}" if t.grid else "0.00",
            "BitRate": str(t.tags.bitrate or 0),
            "SampleRate": str(t.tags.samplerate or 44100),
            "Location": path_to_location(t.path),
        }
        # Only fields CueForge owns are written: rekordbox overwrites whatever an import contains,
        # so empty/default values (play count, rating, date added…) would wipe the DJ's data.
        for k, v in (("Album", t.tags.album), ("Genre", t.tags.genre), ("Year", t.tags.year)):
            if v:
                attrs[k] = v
        prev = (opts.existing or {}).get(_norm(t.path), {}) if opts.existing else {}
        com = _comment(t, opts, prev.get("comment", ""))
        if com:
            attrs["Comments"] = com
        if opts.write_key and t.key:
            attrs["Tonality"] = t.key
        if opts.energy_to_rating and t.energy:
            attrs["Rating"] = str(energy_to_rating(t.energy))
        el = ET.SubElement(coll, "TRACK", attrs)
        off = rekordbox_time_offset(t.path) if opts.decoder_compensation else 0.0
        g = t.grid
        keep_rb_grid = t.source == "rekordbox" and not t.grid_edited   # rekordbox already has this exact grid
        if opts.beat_grid and g is not None and g.bpm > 0 and not keep_rb_grid:
            if g.variable and len(g.beats) > 8:
                beats = g.beats
                ph = g.downbeat_phase
                # one TEMPO marker per bar (on each downbeat), tempo of that bar
                for k in range(ph, len(beats) - 4, 4):
                    bpm = 240.0 / (beats[k + 4] - beats[k])
                    ET.SubElement(el, "TEMPO", Inizio=f"{beats[k] + off:.3f}", Bpm=f"{bpm:.2f}", Metro="4/4", Battito="1")
            else:
                ET.SubElement(el, "TEMPO", Inizio=f"{g.anchor + off:.3f}", Bpm=f"{g.bpm:.2f}", Metro="4/4", Battito="1")
        cues = sorted(t.cues, key=lambda c: c.time)
        keep = (opts.existing or {}).get(_norm(t.path), {}).get("marks", []) if opts.existing else []
        mine_before = (previous or {}).get(_norm(t.path), [])
        keep = [m for m in keep if not any(_same_mark(m, p) for p in mine_before)]  # our old cues get replaced
        kept_slots = {int(m.get("Num", "-1")) for m in keep if m.get("Num", "-1") not in ("-1", "")}
        kept_mem = [float(m.get("Start", 0)) for m in keep if m.get("Num", "-1") == "-1"]
        for m in keep:  # the DJ's own cues/loops go back exactly as they were
            ET.SubElement(el, "POSITION_MARK", m)
        mine: list[dict] = []
        if opts.memory_cues:
            for c in cues:
                st = c.time + off
                if any(abs(st - k) < 0.05 for k in kept_mem):
                    continue
                r, gg, b = _rgb(c.color)
                mine.append(dict(Name=c.name, Type="0", Start=f"{st:.3f}", Num="-1", Red=str(r), Green=str(gg), Blue=str(b)))
                _loopify(mine[-1], c, off)
                ET.SubElement(el, "POSITION_MARK", mine[-1])
        if opts.hot_cues:
            ours = [c for c in cues if 0 <= c.slot <= 7]
            kept_hot_t = [float(m.get("Start", 0)) for m in keep if m.get("Num", "-1") not in ("-1", "")]
            ours = [c for c in ours if not any(abs(c.time + off - k) < 0.05 for k in kept_hot_t)]  # DJ already has it
            if kept_slots:
                # DJ already uses some pads: ours keep their own pad wherever it's free (the layout stays fixed);
                # only the ones whose pad the DJ took move to a free pad, most important first
                prio = {"intro": 0, "mixin": 0, "drop": 1, "chorus": 1, "mixout": 2, "out": 2, "outro": 2,
                        "loop": 3, "break": 3, "build": 4, "custom": 1}
                placed = [(c.slot, c) for c in ours if c.slot not in kept_slots]
                taken = kept_slots | {s for s, _ in placed}
                free = [i for i in range(8) if i not in taken]
                bumped = sorted((c for c in ours if c.slot in kept_slots), key=lambda c: (prio.get(c.kind, 5), c.time))
                placed += list(zip(free, bumped))
                for c in bumped[len(free):]:
                    # no free pad left: an important cue (Mix In, Drop...) takes the pad of a less important one of ours
                    worst = max(placed, key=lambda sc: (prio.get(sc[1].kind, 5), sc[1].time), default=None)
                    if worst is not None and prio.get(worst[1].kind, 5) > prio.get(c.kind, 5):
                        placed[placed.index(worst)] = (worst[0], c)
            else:
                placed = [(c.slot, c) for c in ours]
            for slot, c in sorted(placed, key=lambda x: x[0]):
                r, gg, b = _rgb(c.color)
                mine.append(dict(Name=c.name, Type="0", Start=f"{c.time + off:.3f}", Num=str(slot),
                                 Red=str(r), Green=str(gg), Blue=str(b)))
                _loopify(mine[-1], c, off)
                ET.SubElement(el, "POSITION_MARK", mine[-1])
        if written is not None:
            written[_norm(t.path)] = mine
    pls = ET.SubElement(root, "PLAYLISTS")
    rootnode = ET.SubElement(pls, "NODE", Type="0", Name="ROOT", Count="1")
    pl = ET.SubElement(rootnode, "NODE", Name=opts.playlist_name or "CueForge", Type="1", KeyType="0", Entries=str(len(tracks)))
    for i in range(1, len(tracks) + 1):
        ET.SubElement(pl, "TRACK", Key=str(i))
    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    return tree


def _loopify(mark: dict, c, off: float) -> None:
    """Rekordbox XML: Type 4 = loop, with End (seconds)."""
    if getattr(c, "length", 0) > 0:
        mark["Type"] = "4"
        mark["End"] = f"{c.time + c.length + off:.3f}"


class NotCueForgeXML(RuntimeError):
    pass


def _merge(new_tree: ET.ElementTree, old_path: Path, playlist_name: str) -> ET.ElementTree:
    """Merge a freshly built tree into an existing CueForge XML: other playlists are kept,
    tracks are replaced by Location, the playlist with the same name is replaced."""
    old_root = ET.parse(old_path).getroot()
    prod = old_root.find("PRODUCT")
    if old_root.tag != "DJ_PLAYLISTS" or prod is None or prod.get("Name") != "CueForge":
        raise NotCueForgeXML(f"{old_path} was not written by CueForge")
    new_root = new_tree.getroot()
    new_coll = new_root.find("COLLECTION")
    new_tracks = list(new_coll)
    old_coll = old_root.find("COLLECTION")
    old_tracks = list(old_coll) if old_coll is not None else []
    old_id_to_loc = {t.get("TrackID"): t.get("Location") for t in old_tracks}
    new_id_to_loc = {t.get("TrackID"): t.get("Location") for t in new_tracks}
    by_loc: dict[str, ET.Element] = {}
    for t in old_tracks:
        by_loc[t.get("Location")] = t
    for t in new_tracks:
        by_loc[t.get("Location")] = t  # new wins
    # playlists: old ones (except same name) + new one
    playlists: list[tuple[str, list[str]]] = []
    old_pls = old_root.find("PLAYLISTS")
    if old_pls is not None:
        for node in old_pls.iter("NODE"):
            if node.get("Type") == "1" and node.get("Name") != playlist_name:
                locs = [old_id_to_loc.get(tr.get("Key")) for tr in node.findall("TRACK")]
                playlists.append((node.get("Name"), [l for l in locs if l]))
    new_pl = next(n for n in new_root.find("PLAYLISTS").iter("NODE") if n.get("Type") == "1")
    playlists.append((playlist_name, [new_id_to_loc[tr.get("Key")] for tr in new_pl.findall("TRACK")]))
    # rebuild
    root = ET.Element("DJ_PLAYLISTS", Version="1.0.0")
    root.append(new_root.find("PRODUCT"))
    coll = ET.SubElement(root, "COLLECTION", Entries=str(len(by_loc)))
    loc_to_id = {}
    for i, (loc, el) in enumerate(by_loc.items(), start=1):
        el.set("TrackID", str(i))
        loc_to_id[loc] = str(i)
        coll.append(el)
    pls = ET.SubElement(root, "PLAYLISTS")
    rootnode = ET.SubElement(pls, "NODE", Type="0", Name="ROOT", Count=str(len(playlists)))
    for name, locs in sorted(playlists, key=lambda p: p[0].lower()):
        node = ET.SubElement(rootnode, "NODE", Name=name, Type="1", KeyType="0", Entries=str(len(locs)))
        for loc in locs:
            ET.SubElement(node, "TRACK", Key=loc_to_id[loc])
    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    return tree


def export(tracks: list[Track], out_path: str | Path, opts: ExportOptions | None = None, merge: bool = False) -> Path:
    """Write tracks to a rekordbox XML. With merge=True an existing CueForge XML at out_path keeps its
    other playlists/tracks (handy: point rekordbox at one file and keep adding playlists)."""
    opts = opts or ExportOptions()
    tracks = [t for t in tracks if t.analyzed]
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    previous = _previous_marks(out)
    written: dict[str, list[dict]] = {}
    tree = build_tree(tracks, opts, previous, written)
    if merge and out.exists():
        try:
            tree = _merge(tree, out, opts.playlist_name)
        except NotCueForgeXML:
            raise
        except ET.ParseError:
            pass  # corrupt old file: overwrite
    tmp = out.with_name(out.name + ".tmp")
    tree.write(tmp, encoding="UTF-8", xml_declaration=True)
    os.replace(tmp, out)
    _save_ledger(out, written)
    return out


def read_xml(path: str | Path) -> list[dict]:
    """Parse a rekordbox XML collection (used by tests and for verification)."""
    tree = ET.parse(path)
    out = []
    for tr in tree.getroot().iter("TRACK"):
        if "Location" not in tr.attrib:
            continue
        out.append({
            "attrs": dict(tr.attrib),
            "path": location_to_path(tr.attrib["Location"]),
            "tempo": [dict(e.attrib) for e in tr.findall("TEMPO")],
            "marks": [dict(e.attrib) for e in tr.findall("POSITION_MARK")],
        })
    return out
