"""GUI entry point."""
from __future__ import annotations

import os
import sys
import traceback


def _excepthook(exc_type, exc, tb):
    msg = "".join(traceback.format_exception(exc_type, exc, tb))
    sys.stderr.write(msg)
    try:
        from ..paths import data_dir
        (data_dir() / "crash.log").open("a", encoding="utf-8").write(msg + "\n")
        from PySide6.QtWidgets import QApplication, QMessageBox
        if QApplication.instance() is not None:
            QMessageBox.critical(None, "CueForge — unexpected error",
                                 f"{exc_type.__name__}: {exc}\n\nDetails were saved to {data_dir() / 'crash.log'}.\n"
                                 "Your edits are saved automatically.")
    except Exception:
        pass


def main() -> int:
    if "--selftest" in sys.argv:
        from ..selftest import run
        args = sys.argv[sys.argv.index("--selftest") + 1:]
        return run(args)
    if sys.platform.startswith("win"):
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("CueForge.App")
        except Exception:
            pass
    os.environ.setdefault("QT_MEDIA_BACKEND", "ffmpeg")
    from PySide6.QtGui import QIcon
    from PySide6.QtWidgets import QApplication

    from .. import APP_NAME
    from ..paths import assets_dir
    from . import theme
    from .main_window import MainWindow

    sys.excepthook = _excepthook
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setOrganizationName(APP_NAME)
    theme.apply(app)
    icon_path = assets_dir() / "cueforge.png"
    icon = QIcon(str(icon_path)) if icon_path.exists() else None
    if icon:
        app.setWindowIcon(icon)
    w = MainWindow(icon)
    w.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
