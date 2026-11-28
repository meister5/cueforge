# PyInstaller spec — build with:  pyinstaller packaging/cueforge.spec --noconfirm
# Expects the beat model at models/beat_this_final0.onnx (CI downloads it from the model-v1 release).
import os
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
exe = EXE(
    pyz, a.scripts, [],
    exclude_binaries=True,
    name="CueForge",
    icon=str(ROOT / "cueforge" / "assets" / "cueforge.ico"),
    console=False,
    upx=False,
)
coll = COLLECT(exe, a.binaries, a.datas, name="CueForge", upx=False)
