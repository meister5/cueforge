"""Dark theme."""
from PySide6.QtGui import QColor, QPalette

BG = "#16181d"
PANEL = "#1d2027"
PANEL2 = "#242833"
BORDER = "#2f3440"
TEXT = "#e6e8ee"
MUTED = "#8a91a3"
ACCENT = "#ff5a36"
ACCENT2 = "#36c2ff"
OK = "#3ad07a"
WARN = "#ffb020"
ERR = "#ff4d5e"


def apply(app) -> None:
    app.setStyle("Fusion")
    p = QPalette()
    p.setColor(QPalette.Window, QColor(BG))
    p.setColor(QPalette.WindowText, QColor(TEXT))
    p.setColor(QPalette.Base, QColor(PANEL))
    p.setColor(QPalette.AlternateBase, QColor("#20232b"))
    p.setColor(QPalette.ToolTipBase, QColor(PANEL2))
    p.setColor(QPalette.ToolTipText, QColor(TEXT))
    p.setColor(QPalette.Text, QColor(TEXT))
    p.setColor(QPalette.Button, QColor(PANEL2))
    p.setColor(QPalette.ButtonText, QColor(TEXT))
    p.setColor(QPalette.BrightText, QColor("#ffffff"))
    p.setColor(QPalette.Highlight, QColor("#3a4560"))
    p.setColor(QPalette.HighlightedText, QColor("#ffffff"))
    p.setColor(QPalette.Link, QColor(ACCENT2))
    p.setColor(QPalette.PlaceholderText, QColor(MUTED))
    for role in (QPalette.Text, QPalette.ButtonText, QPalette.WindowText):
        p.setColor(QPalette.Disabled, role, QColor("#5b6172"))
    app.setPalette(p)
    app.setStyleSheet(QSS)


QSS = f"""
QWidget {{ font-size: 10pt; }}
QToolTip {{ background: {PANEL2}; color: {TEXT}; border: 1px solid {BORDER}; padding: 4px; }}
QMainWindow::separator {{ background: {BORDER}; width: 1px; height: 1px; }}
QToolBar {{ background: {PANEL}; border: none; border-bottom: 1px solid {BORDER}; spacing: 6px; padding: 6px 8px; }}
QToolBar QToolButton {{ background: {PANEL2}; border: 1px solid {BORDER}; border-radius: 6px; padding: 6px 12px; color: {TEXT}; }}
QToolBar QToolButton:hover {{ background: #2c3140; border-color: #3b4252; }}
QToolBar QToolButton:pressed {{ background: #20242e; }}
QToolBar QToolButton:disabled {{ color: #5b6172; }}
QToolBar QToolButton#primary {{ background: {ACCENT}; border-color: {ACCENT}; color: white; font-weight: 600; }}
QToolBar QToolButton#primary:hover {{ background: #ff704f; }}
QToolBar QToolButton#primary:disabled {{ background: #5a2b22; border-color: #5a2b22; color: #b99; }}
QToolBar QToolButton::menu-indicator {{ subcontrol-position: right center; right: 4px; }}
QPushButton {{ background: {PANEL2}; border: 1px solid {BORDER}; border-radius: 6px; padding: 5px 10px; }}
QPushButton:hover {{ background: #2c3140; }}
QPushButton:pressed {{ background: #20242e; }}
QPushButton:checked {{ background: #2d3a2f; border-color: {OK}; }}
QPushButton:disabled {{ color: #5b6172; }}
QPushButton#primary {{ background: {ACCENT}; border-color: {ACCENT}; color: white; font-weight: 600; }}
QPushButton#primary:hover {{ background: #ff704f; }}
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 5px; padding: 3px 6px; selection-background-color: #3a4560; }}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{ border-color: {ACCENT2}; }}
QComboBox QAbstractItemView {{ background: {PANEL}; border: 1px solid {BORDER}; selection-background-color: #3a4560; }}
QTableView {{ background: {PANEL}; alternate-background-color: #20232b; border: 1px solid {BORDER}; gridline-color: transparent; selection-background-color: #34405a; }}
QTableView::item {{ padding: 2px 6px; }}
QHeaderView::section {{ background: {PANEL2}; color: {MUTED}; border: none; border-right: 1px solid {BORDER}; border-bottom: 1px solid {BORDER}; padding: 5px 6px; font-weight: 600; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 0; }}
QScrollBar::handle:vertical {{ background: #394052; border-radius: 4px; min-height: 30px; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 0; }}
QScrollBar::handle:horizontal {{ background: #394052; border-radius: 4px; min-width: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QStatusBar {{ background: {PANEL}; border-top: 1px solid {BORDER}; color: {MUTED}; }}
QProgressBar {{ background: {PANEL2}; border: 1px solid {BORDER}; border-radius: 5px; text-align: center; color: {TEXT}; height: 16px; }}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 4px; }}
QGroupBox {{ border: 1px solid {BORDER}; border-radius: 8px; margin-top: 12px; padding-top: 8px; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 10px; padding: 0 4px; color: {MUTED}; }}
QCheckBox::indicator {{ width: 15px; height: 15px; }}
QMenu {{ background: {PANEL}; border: 1px solid {BORDER}; padding: 4px; }}
QMenu::item {{ padding: 5px 22px 5px 14px; border-radius: 4px; }}
QMenu::item:selected {{ background: #34405a; }}
QMenu::separator {{ height: 1px; background: {BORDER}; margin: 4px 6px; }}
QLabel#h1 {{ font-size: 15pt; font-weight: 700; }}
QLabel#muted {{ color: {MUTED}; }}
QFrame#panel {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 8px; }}
QSplitter::handle {{ background: {BG}; }}
"""
