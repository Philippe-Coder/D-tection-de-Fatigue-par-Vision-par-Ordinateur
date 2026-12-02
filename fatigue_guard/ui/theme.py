"""Thème visuel : palette, feuille de style Qt, icônes."""
from __future__ import annotations

from PySide6 import QtCore, QtGui
from PySide6.QtCore import Qt

from ..analyzer import ABSENT, ATTENTIF, CALIBRATION, DISTRAIT, FATIGUE, SOMNOLENT

# ------------------------------------------------------------------ palette
BG = "#0B0F17"
SIDEBAR = "#0D121C"
CARD = "#121926"
CARD_2 = "#182131"
HOVER = "#1D2738"
BORDER = "#222D40"
TEXT = "#E8EEF8"
MUTED = "#8B98AD"
FAINT = "#5B677B"
ACCENT = "#5B8DEF"
ACCENT_HOVER = "#7BA5F5"
OK = "#34D399"
WARN = "#FBBF24"
DANGER = "#FB5C74"
VIOLET = "#A78BFA"

STATE_COLORS = {
    CALIBRATION: ACCENT,
    ATTENTIF: OK,
    DISTRAIT: WARN,
    FATIGUE: WARN,
    SOMNOLENT: DANGER,
    ABSENT: MUTED,
}
LEVEL_COLORS = {"info": ACCENT, "warn": WARN, "alarm": DANGER}

FONT = '"Segoe UI Variable Text", "Segoe UI", "Inter", sans-serif'
FONT_DISPLAY = '"Segoe UI Variable Display", "Segoe UI", "Inter", sans-serif'

# ------------------------------------------------------------------ icônes
# Police d'icônes de Windows 11 (repli : Windows 10). Sans elles, les icônes
# sont simplement omises : l'interface reste lisible grâce aux libellés.
ICON_FONTS = ("Segoe Fluent Icons", "Segoe MDL2 Assets")
GLYPHS = {
    "home": "", "details": "", "history": "", "settings": "",
    "play": "", "pause": "", "stop": "", "refresh": "",
    "eye": "", "eye_off": "", "camera": "", "warning": "",
    "clock": "", "coffee": "", "pin": "", "openwin": "",
    "close": "", "check": "", "volume": "", "mute": "",
    "shield": "", "info": "", "health": "", "people": "",
    "timer": "", "ringer": "", "power": "", "sleep": "",
    "head": "", "ruler": "", "lightbulb": "", "chevron": "",
    "mini": "",
}

_icon_family: str | None = None


def icon_family() -> str:
    global _icon_family
    if _icon_family is None:
        families = set(QtGui.QFontDatabase.families())
        _icon_family = next((f for f in ICON_FONTS if f in families), "")
    return _icon_family


def icon_font(pixel_size: int) -> QtGui.QFont:
    font = QtGui.QFont(icon_family())
    font.setPixelSize(pixel_size)
    font.setHintingPreference(QtGui.QFont.PreferNoHinting)
    return font


def glyph(name: str) -> str:
    return GLYPHS.get(name, "") if icon_family() else ""


def glyph_icon(name: str, color: str = TEXT, size: int = 18) -> QtGui.QIcon:
    """Icône nette à toutes les échelles d'affichage (100 %, 150 %, 200 %…)."""
    icon = QtGui.QIcon()
    if not glyph(name):
        return icon
    for ratio in (1.0, 1.5, 2.0):
        px = int(size * ratio)
        pix = QtGui.QPixmap(px, px)
        pix.fill(Qt.transparent)
        p = QtGui.QPainter(pix)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        p.setRenderHint(QtGui.QPainter.TextAntialiasing)
        p.setFont(icon_font(px))
        p.setPen(QtGui.QColor(color))
        p.drawText(QtCore.QRect(0, 0, px, px), Qt.AlignCenter, glyph(name))
        p.end()
        pix.setDevicePixelRatio(ratio)
        icon.addPixmap(pix)
    return icon


def make_icon(color: str = ACCENT, size: int = 64) -> QtGui.QIcon:
    """Logo (œil stylisé) dessiné à la volée, teinté selon l'état."""
    pix = QtGui.QPixmap(size, size)
    pix.fill(Qt.transparent)
    p = QtGui.QPainter(pix)
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    p.scale(size / 64.0, size / 64.0)
    p.setBrush(QtGui.QColor(BG))
    p.setPen(Qt.NoPen)
    p.drawRoundedRect(2, 2, 60, 60, 16, 16)
    path = QtGui.QPainterPath()
    path.moveTo(10, 32)
    path.quadTo(32, 8, 54, 32)
    path.quadTo(32, 56, 10, 32)
    p.setPen(QtGui.QPen(QtGui.QColor(color), 4))
    p.setBrush(Qt.NoBrush)
    p.drawPath(path)
    p.setBrush(QtGui.QColor(color))
    p.setPen(Qt.NoPen)
    p.drawEllipse(QtCore.QPointF(32, 32), 8, 8)
    p.end()
    return QtGui.QIcon(pix)


def dot_icon(color: str, size: int = 10) -> QtGui.QIcon:
    pix = QtGui.QPixmap(size * 2, size * 2)
    pix.fill(Qt.transparent)
    p = QtGui.QPainter(pix)
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    p.setBrush(QtGui.QColor(color))
    p.setPen(Qt.NoPen)
    p.drawEllipse(QtCore.QRectF(size * 0.5, size * 0.5, size, size))
    p.end()
    pix.setDevicePixelRatio(2.0)
    return QtGui.QIcon(pix)


def rgba(hex_color: str, alpha: float) -> str:
    c = QtGui.QColor(hex_color)
    return f"rgba({c.red()}, {c.green()}, {c.blue()}, {alpha:.2f})"


# ------------------------------------------------------------------ feuille de style
QSS = f"""
* {{ font-family: {FONT}; color: {TEXT}; font-size: 13px; }}
QMainWindow, QDialog, QWidget#page {{ background: {BG}; }}
QWidget#sidebar {{ background: {SIDEBAR}; border-right: 1px solid {BORDER}; }}
QFrame#card {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 16px; }}
QFrame#hero {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 20px; }}
QFrame#banner {{ background: {rgba(ACCENT, 0.10)}; border: 1px solid {rgba(ACCENT, 0.35)};
                 border-radius: 14px; }}
QFrame#sep {{ background: {BORDER}; max-height: 1px; min-height: 1px; border: none; }}

QLabel {{ background: transparent; }}
QLabel#appName {{ font-family: {FONT_DISPLAY}; font-size: 16px; font-weight: 700; }}
QLabel#pageTitle {{ font-family: {FONT_DISPLAY}; font-size: 24px; font-weight: 700; }}
QLabel#pageSubtitle, QLabel#muted {{ color: {MUTED}; }}
QLabel#small {{ color: {MUTED}; font-size: 12px; }}
QLabel#faint {{ color: {FAINT}; font-size: 11px; }}
QLabel#cardTitle {{ color: {MUTED}; font-size: 11px; font-weight: 600; letter-spacing: 0.6px; }}
QLabel#heroTitle {{ font-family: {FONT_DISPLAY}; font-size: 26px; font-weight: 700; }}
QLabel#heroText {{ color: {TEXT}; font-size: 15px; }}
QLabel#statValue {{ font-family: {FONT_DISPLAY}; font-size: 24px; font-weight: 700; }}
QLabel#sectionTitle {{ font-family: {FONT_DISPLAY}; font-size: 15px; font-weight: 600; }}
QLabel#rowTitle {{ font-size: 13px; font-weight: 600; }}
QLabel#link {{ color: {ACCENT}; font-weight: 600; }}

QPushButton {{
    background: {CARD_2}; border: 1px solid {BORDER}; border-radius: 10px;
    padding: 8px 16px; font-weight: 600;
}}
QPushButton:hover {{ background: {HOVER}; border-color: #2E3B52; }}
QPushButton:pressed {{ background: {BORDER}; }}
QPushButton:focus {{ outline: none; border-color: {ACCENT}; }}
QPushButton:disabled {{ color: {FAINT}; }}
QPushButton#primary {{
    background: {ACCENT}; border: none; color: #07101F; font-size: 15px;
    padding: 12px 26px; border-radius: 12px;
}}
QPushButton#primary:hover {{ background: {ACCENT_HOVER}; }}
QPushButton#primary[running="true"] {{
    background: transparent; color: {DANGER}; border: 1.5px solid {rgba(DANGER, 0.7)};
}}
QPushButton#primary[running="true"]:hover {{ background: {rgba(DANGER, 0.12)}; }}
QPushButton#ghost {{ background: transparent; border: none; color: {MUTED}; padding: 6px 10px; }}
QPushButton#ghost:hover {{ color: {TEXT}; background: {HOVER}; }}
QPushButton#nav {{
    background: transparent; border: none; border-radius: 10px; text-align: left;
    padding: 10px 14px; color: {MUTED}; font-size: 14px; font-weight: 600;
}}
QPushButton#nav:hover {{ background: {HOVER}; color: {TEXT}; }}
QPushButton#nav:checked {{ background: {rgba(ACCENT, 0.14)}; color: {TEXT}; }}

QComboBox {{
    background: {CARD_2}; border: 1px solid {BORDER}; border-radius: 10px;
    padding: 7px 12px; min-height: 20px; min-width: 170px;
}}
QComboBox:hover {{ border-color: #2E3B52; }}
QComboBox:focus {{ border-color: {ACCENT}; }}
QComboBox:disabled {{ color: {FAINT}; }}
QComboBox::drop-down {{ border: none; width: 26px; }}
QComboBox QAbstractItemView {{
    background: {CARD_2}; border: 1px solid {BORDER}; selection-background-color: {HOVER};
    outline: none; padding: 4px;
}}
QListWidget {{ background: transparent; border: none; outline: none; }}
QListWidget::item {{ padding: 8px 4px; border-bottom: 1px solid {BORDER}; }}
QTableWidget {{
    background: {CARD}; border: 1px solid {BORDER}; border-radius: 14px;
    gridline-color: transparent; font-size: 12px; alternate-background-color: {CARD_2};
}}
QTableWidget::item {{ padding: 6px; }}
QHeaderView::section {{
    background: {CARD}; color: {MUTED}; border: none; border-bottom: 1px solid {BORDER};
    padding: 10px 8px; font-weight: 600; font-size: 11px;
}}
QScrollArea {{ background: transparent; border: none; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {BORDER}; border-radius: 4px; min-height: 28px; }}
QScrollBar::handle:vertical:hover {{ background: #2E3B52; }}
QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page
    {{ height: 0; background: none; }}
QToolTip {{ background: {CARD_2}; color: {TEXT}; border: 1px solid {BORDER}; padding: 6px; }}
QMenu {{ background: {CARD_2}; border: 1px solid {BORDER}; padding: 6px; border-radius: 8px; }}
QMenu::item {{ padding: 7px 22px; border-radius: 6px; }}
QMenu::item:selected {{ background: {HOVER}; }}
QMenu::separator {{ height: 1px; background: {BORDER}; margin: 5px 8px; }}
"""
