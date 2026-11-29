"""Self-test for packaged builds: CueForge.exe --selftest [audio file] [report.json]

Checks that everything a frozen build needs is present and working: decoding, the beat model,
analysis, rekordbox export, and Qt multimedia playback. Exit code 0 = all good."""
from __future__ import annotations

import json
import sys
import tempfile
import time
import traceback
from pathlib import Path


def _make_test_audio(path: Path) -> None:
    import av
    import numpy as np

    sr = 44100
    t = np.arange(sr * 20) / sr
    y = np.zeros_like(t)
    for k in range(int(20 / 0.5)):  # 120 BPM kick + hat
        i = int(k * 0.5 * sr)
        n = np.arange(min(4000, len(y) - i))
        y[i:i + len(n)] += np.sin(2 * np.pi * (60 + 80 * np.exp(-n / 400)) * n / sr) * np.exp(-n / 2500)
    y = (0.5 * y).astype(np.float32)
    c = av.open(str(path), "w")
    s = c.add_stream("pcm_s16le", rate=sr)
    s.layout = "mono"
    fr = av.AudioFrame.from_ndarray(y[None, :], format="flt", layout="mono")
    fr.sample_rate = sr
    for p in s.encode(fr):
        c.mux(p)
    for p in s.encode(None):
        c.mux(p)
    c.close()


def run(argv: list[str]) -> int:
    report: dict = {"ok": False, "steps": {}}
    tmp = Path(tempfile.mkdtemp(prefix="cueforge-selftest-"))
    audio = Path(argv[0]) if argv and not argv[0].endswith(".json") else None
    out = Path(next((a for a in argv if a.endswith(".json")), str(tmp / "selftest.json")))

    def step(name, fn):
        t0 = time.time()
        try:
            r = fn()
            report["steps"][name] = {"ok": True, "seconds": round(time.time() - t0, 2), "result": r}
            return r
        except Exception as e:
            report["steps"][name] = {"ok": False, "error": f"{e.__class__.__name__}: {e}", "trace": traceback.format_exc()}
            raise

    try:
        from . import __version__, beatmodel
        report["version"] = __version__
        if audio is None:
            audio = tmp / "test.wav"
            step("make_audio", lambda: _make_test_audio(audio) or str(audio))
        step("model_present", lambda: str(beatmodel.model_path() or beatmodel.download_model()))

        from .library import Track, analyze
        t = Track.from_path(audio)
        step("analyze", lambda: (lambda tr: {"bpm": tr.bpm, "key": tr.key, "energy": tr.energy,
                                             "cues": [c.name for c in tr.cues]})(analyze(t)))

        from .rekordbox_xml import export, read_xml
        def rekordbox():
            from . import rbsource
            ok = rbsource.available()
            # a machine without rekordbox is fine; a reader that can't load at all is not
            err = rbsource.last_error() or ""
            if not ok and ("sqlcipher" in err.lower() or "No module" in err):
                raise RuntimeError(err)
            return {"library_found": ok, "tracks": rbsource.count() if ok else 0, "note": err[:120]}
        step("rekordbox", rekordbox)

        def gpu():
            from PySide6.QtWidgets import QApplication

            from .gui import wavegl
            QApplication.instance() or QApplication([])
            return {"opengl": wavegl.gl_available(), "renderer": "GPU" if wavegl.gl_available() else "CPU fallback"}
        step("gpu", gpu)
        step("export", lambda: len(read_xml(export([t], tmp / "x.xml"))))

        def player():
            from PySide6.QtCore import QEventLoop, QTimer
            from PySide6.QtWidgets import QApplication

            from .gui.player import Player
            app = QApplication.instance() or QApplication([])
            pl = Player()
            errs: list[str] = []
            pl.error.connect(errs.append)
            pl.load(audio)
            loop = QEventLoop()
            t = QTimer()
            t.timeout.connect(lambda: loop.quit() if pl.ready or errs else None)
            t.start(20)
            QTimer.singleShot(15000, loop.quit)
            loop.exec()
            t.stop()
            _ = app
            if not pl.ready:
                raise RuntimeError(errs[0] if errs else "audio did not decode in time")
            # gapless loop check on the decoded audio itself (no sound device needed)
            from .gui.pcm import PCMSource
            src = PCMSource(pl._src.pcm, pl._src.sr)
            src.set_loop(1.0, 2.0)
            src.seek(1.5)
            got = len(src.read(pl._src.sr * 2))
            return {"duration_s": round(pl.duration, 2), "gapless_loop_frames": got}

        step("playback", player)
        report["ok"] = True
    except Exception:
        pass
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(run(sys.argv[1:]))
