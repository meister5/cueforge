"""Command line interface: cueforge-cli analyze <folder> [--export out.xml]"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import sys
import time
from pathlib import Path

from . import __version__, beatmodel
from .audio import scan_folder
from .library import Track, analyze
from .rekordbox_xml import ExportOptions, export, read_rekordbox_collection


def _ensure_model() -> None:
    if beatmodel.model_path() is None:
        print("Downloading beat model (~85 MB, one time)...", flush=True)
        last = [0.0]

        def prog(done, total):
            if time.time() - last[0] > 1 and total:
                print(f"  {done * 100 // total}%", flush=True)
                last[0] = time.time()

        beatmodel.download_model(prog)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="cueforge-cli", description="Auto hot cues + beat grids for Rekordbox")
    ap.add_argument("--version", action="version", version=f"CueForge {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("analyze", help="analyze a folder (results are cached)")
    a.add_argument("folder")
    a.add_argument("--force", action="store_true", help="re-analyze even if cached (discards edits)")
    a.add_argument("--no-recursive", action="store_true")
    a.add_argument("--jobs", type=int, default=2)
    a.add_argument("--no-rekordbox", action="store_true", help="ignore rekordbox's analysis, use CueForge's own")
    a.add_argument("--cues", choices=("standard", "phrasing"), default=None,
                   help="cue style (default: the one set in the app). Re-places cues on analyzed, unedited tracks too")
    a.add_argument("--lead-bars", type=int, default=None, help="phrasing: bars between Mix In and the chorus/drop")
    a.add_argument("--loop-bars", type=int, default=None, help="phrasing: loop length in bars (0 = no loops)")
    a.add_argument("--export", metavar="XML", help="write a rekordbox XML when done")
    a.add_argument("--playlist", default=None)
    a.add_argument("--keep-cues-from", metavar="RB_XML", help="collection XML exported from rekordbox: keep the cues already there")
    i = sub.add_parser("info", help="print analysis results for a folder")
    i.add_argument("folder")
    args = ap.parse_args(argv)

    files = scan_folder(args.folder, recursive=not getattr(args, "no_recursive", False))
    tracks = [Track.from_path(p) for p in files]
    if args.cmd == "info":
        for t in tracks:
            cues = ", ".join(f"{'ABCDEFGH'[c.slot] if c.slot >= 0 else 'M'}:{c.name}@{c.time:.2f}" for c in sorted(t.cues, key=lambda c: c.time))
            g = t.grid
            print(f"{t.path.name}\n  {t.status} | {t.bpm:.2f} BPM {'(variable) ' if g and g.variable else ''}| anchor {g.anchor if g else 0:.3f} "
                  f"| conf {g.confidence if g else 0:.2f} | {t.key} {t.camelot} | energy {t.energy}\n  {cues}")
        return 0

    from .settings import AppSettings
    app = AppSettings.load()
    if args.cues:
        app.cue_profile = args.cues
    if args.lead_bars is not None:
        app.lead_bars = args.lead_bars
    if args.loop_bars is not None:
        app.loop_bars = args.loop_bars
    cs = app.cue_settings()
    todo = [t for t in tracks if args.force or not t.analyzed]
    if args.cues or args.lead_bars is not None or args.loop_bars is not None:
        n = 0
        for t in tracks:
            if t.analyzed and t not in todo and not t.edited and not t.reviewed:
                t.regenerate_cues(cs)
                t.save()
                n += 1
        print(f"cue style '{cs.profile}' applied to {n} already-analyzed tracks", flush=True)
    use_rb = not args.no_rekordbox
    need_model = True
    if use_rb:
        from . import rbsource
        if rbsource.available():
            found = sum(1 for t in todo if rbsource.has(t.path))
            print(f"rekordbox library: {found}/{len(todo)} tracks found (grid/key/phrases taken from rekordbox)", flush=True)
            need_model = found < len(todo)
        else:
            print(f"rekordbox library not available ({rbsource.last_error()}) — using CueForge analysis", flush=True)
    if need_model:
        _ensure_model()
    beatmodel.configure_threads(args.jobs)
    print(f"{len(tracks)} tracks, {len(todo)} to analyze", flush=True)
    t0 = time.time()

    def run(t: Track):
        s = time.time()
        try:
            analyze(t, cs, use_rekordbox=use_rb)
            return t, None, time.time() - s
        except Exception as e:  # keep going on bad files
            t.error = str(e)
            return t, e, time.time() - s

    with cf.ThreadPoolExecutor(max_workers=max(1, args.jobs)) as ex:
        for n, (t, err, dt) in enumerate(ex.map(run, todo), 1):
            if err:
                print(f"[{n}/{len(todo)}] FAIL {t.path.name}: {err}", flush=True)
            else:
                print(f"[{n}/{len(todo)}] {dt:4.1f}s {'RB' if t.source == 'rekordbox' else 'CF'} {t.bpm:6.2f} {t.key:4s} E{t.energy} "
                      f"{' '.join(_pad(c) for c in sorted(t.cues, key=lambda c: c.slot) if c.slot >= 0)} | {t.path.name}", flush=True)
    print(f"done in {time.time() - t0:.0f}s", flush=True)
    if args.export:
        existing = read_rekordbox_collection(args.keep_cues_from) if args.keep_cues_from else None
        opts = ExportOptions(playlist_name=args.playlist or f"{Path(args.folder).name} (CueForge)", existing=existing)
        out = export(tracks, args.export, opts)
        print(f"wrote {out}")
    return 0


def _pad(c) -> str:
    return f"{'ABCDEFGH'[c.slot]}:{c.name}{'(loop)' if c.is_loop else ''}"


if __name__ == "__main__":
    sys.exit(main())
