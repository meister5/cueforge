# PyInstaller spec — build with:  pyinstaller packaging/cueforge.spec --noconfirm
# Expects the beat model at models/beat_this_final0.onnx (CI downloads it from the model-v1 release).
import os
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_all

ROOT = Path(SPECPATH).parent
model = ROOT / "models" / "beat_this_final0.onnx"
datas = [(str(ROOT / "cueforge" / "assets"), "cueforge/assets")]
if model.exists():
    datas.append((str(model), "models"))

binaries, hidden = [], ["PySide6.QtMultimedia"]
for pkg in ("pyrekordbox", "sqlcipher3"):
    try:
        d, b, h = collect_all(pkg)
        datas += d
        binaries += b
        hidden += h
    except Exception:
        pass

a = Analysis(
    [str(ROOT / "packaging" / "entry.py")],
    pathex=[str(ROOT)],
    datas=datas,
    binaries=binaries,
    hiddenimports=hidden,
    excludes=["tkinter", "matplotlib", "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.Qt3DCore",
              "PySide6.QtQuick", "PySide6.QtQml", "PySide6.QtPdf", "PySide6.QtCharts", "PySide6.QtDataVisualization",
              "PySide6.QtBluetooth", "PySide6.QtSql", "PySide6.QtTest", "PySide6.QtDesigner"],
    noarchive=False,
)
pyz = PYZ(a.pure)
MAC = sys.platform == "darwin"
ICON = ROOT / "cueforge" / "assets" / ("cueforge.icns" if MAC else "cueforge.ico")

exe = EXE(
    pyz, a.scripts, [],
    exclude_binaries=True,
    name="CueForge",
    icon=str(ICON),
    console=False,
    upx=False,
    argv_emulation=False,
)
coll = COLLECT(exe, a.binaries, a.datas, name="CueForge", upx=False)

if MAC:
    from cueforge import __version__
    app = BUNDLE(
        coll,
        name="CueForge.app",
        icon=str(ICON),
        bundle_identifier="io.github.meister5.cueforge",
        version=__version__,
        info_plist={
            "CFBundleName": "CueForge",
            "CFBundleDisplayName": "CueForge",
            "CFBundleShortVersionString": __version__,
            "NSHighResolutionCapable": True,
            "LSMinimumSystemVersion": "12.0",
            "NSMicrophoneUsageDescription": "CueForge does not record audio.",
        },
    )
