"""Rekordbox XML export (rekordbox 5/6/7 "Imported Library" format)."""
from __future__ import annotations

import datetime as _dt
import os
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
    write_key: bool = True
    energy_to_comments: bool = True
    energy_to_rating: bool = False
    decoder_compensation: bool = True   # shift M4A/AAC times by the encoder delay rekordbox doesn't trim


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


def _rgb(hexcolor: str) -> tuple[int, int, int]:
    h = hexcolor.lstrip("#")
    if len(h) != 6:
        return (230, 40, 40)
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _comment(track: Track, opts: ExportOptions) -> str:
    parts = []
    if opts.energy_to_comments and track.energy:
        parts.append(f"Energy {track.energy}")
        if track.camelot:
            parts.append(track.camelot)
    return " | ".join(parts)


def build_tree(tracks: list[Track], opts: ExportOptions) -> ET.ElementTree:
    root = ET.Element("DJ_PLAYLISTS", Version="1.0.0")
    ET.SubElement(root, "PRODUCT", Name="CueForge", Version=__version__, Company="CueForge")
    coll = ET.SubElement(root, "COLLECTION", Entries=str(len(tracks)))
    today = _dt.date.today().isoformat()
    for i, t in enumerate(tracks, start=1):
        attrs = {
            "TrackID": str(i),
            "Name": t.title,
            "Artist": t.artist,
            "Composer": "",
            "Album": t.tags.album,
            "Grouping": "",
            "Genre": t.tags.genre,
            "Kind": KIND.get(t.path.suffix.lower(), "MP3 File"),
            "Size": str(t.size),
            "TotalTime": str(int(round(t.duration))),
            "DiscNumber": "0",
            "TrackNumber": "0",
            "Year": t.tags.year or "0",
            "AverageBpm": f"{t.bpm:.2f}" if t.grid else "0.00",
            "DateAdded": today,
            "BitRate": str(t.tags.bitrate or 0),
            "SampleRate": str(t.tags.samplerate or 44100),
            "Comments": _comment(t, opts),
            "PlayCount": "0",
            "Rating": str(energy_to_rating(t.energy)) if opts.energy_to_rating else "0",
            "Location": path_to_location(t.path),
            "Remixer": "",
            "Tonality": t.key if (opts.write_key and t.key) else "",
            "Label": "",
            "Mix": "",
        }
        el = ET.SubElement(coll, "TRACK", attrs)
        off = rekordbox_time_offset(t.path) if opts.decoder_compensation else 0.0
        g = t.grid
        if opts.beat_grid and g is not None and g.bpm > 0:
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
        if opts.memory_cues:
            for c in cues:
                r, gg, b = _rgb(c.color)
                ET.SubElement(el, "POSITION_MARK", Name=c.name, Type="0", Start=f"{c.time + off:.3f}", Num="-1",
                              Red=str(r), Green=str(gg), Blue=str(b))
        if opts.hot_cues:
            for c in cues:
                if 0 <= c.slot <= 7:
                    r, gg, b = _rgb(c.color)
                    ET.SubElement(el, "POSITION_MARK", Name=c.name, Type="0", Start=f"{c.time + off:.3f}", Num=str(c.slot),
                                  Red=str(r), Green=str(gg), Blue=str(b))
    pls = ET.SubElement(root, "PLAYLISTS")
    rootnode = ET.SubElement(pls, "NODE", Type="0", Name="ROOT", Count="1")
    pl = ET.SubElement(rootnode, "NODE", Name=opts.playlist_name or "CueForge", Type="1", KeyType="0", Entries=str(len(tracks)))
    for i in range(1, len(tracks) + 1):
        ET.SubElement(pl, "TRACK", Key=str(i))
    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    return tree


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
    tree = build_tree(tracks, opts)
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
