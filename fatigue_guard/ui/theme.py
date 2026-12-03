"""Thème visuel : palettes claire et sombre, feuille de style Qt, icônes.

Les couleurs circulent dans l'interface sous forme de **jetons** (`TEXT`,
`WARN`…) et ne sont converties en valeurs qu'au moment du dessin, avec `c()`.
Changer de thème met donc à jour toute l'interface instantanément, sans
redémarrer : `apply_theme()` recharge la feuille de style, réapplique les
styles enregistrés avec `style()` et redessine les widgets.
"""
from __future__ import annotations

import weakref

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from ..analyzer import ABSENT, ATTENTIF, CALIBRATION, DISTRAIT, FATIGUE, SOMNOLENT

# ------------------------------------------------------------------ jetons
BG = "bg"
SIDEBAR = "sidebar"
CARD = "card"
CARD_2 = "card_2"
HOVER = "hover"
BORDER = "border"
BORDER_STRONG = "border_strong"
TEXT = "text"
MUTED = "muted"
FAINT = "faint"
ACCENT = "accent"
ACCENT_HOVER = "accent_hover"
ON_ACCENT = "on_accent"
OK = "ok"
WARN = "warn"
DANGER = "danger"
VIOLET = "violet"
VIDEO_BG = "video_bg"

PALETTES = {
    "sombre": {
        BG: "#0B0F17", SIDEBAR: "#0D121C", CARD: "#121926", CARD_2: "#182131",
        HOVER: "#1D2738", BORDER: "#222D40", BORDER_STRONG: "#2E3B52",
        TEXT: "#E8EEF8", MUTED: "#8B98AD", FAINT: "#5B677B",
        ACCENT: "#5B8DEF", ACCENT_HOVER: "#7BA5F5", ON_ACCENT: "#07101F",
        OK: "#34D399", WARN: "#FBBF24", DANGER: "#FB5C74", VIOLET: "#A78BFA",
        VIDEO_BG: "#080B12",
    },
    # Couleurs d'état assombries : contraste d'au moins 4,5:1 sur fond blanc.
    "clair": {
        BG: "#F3F5F9", SIDEBAR: "#FFFFFF", CARD: "#FFFFFF", CARD_2: "#F1F4F9",
        HOVER: "#E9EEF6", BORDER: "#E0E5EE", BORDER_STRONG: "#C9D1DE",
        TEXT: "#111827", MUTED: "#556070", FAINT: "#7E8899",
        ACCENT: "#2F6FEB", ACCENT_HOVER: "#4A82F0", ON_ACCENT: "#FFFFFF",
        OK: "#047857", WARN: "#B45309", DANGER: "#D02146", VIOLET: "#6D28D9",
        VIDEO_BG: "#E8ECF3",
    },
}
THEMES = ("systeme", "sombre", "clair")
THEME_LABELS = {"systeme": "Comme Windows", "sombre": "Sombre", "clair": "Clair"}

_current = "sombre"
_colors = dict(PALETTES[_current])


def c(token: str) -> str:
    """Valeur actuelle d'un jeton de couleur (une valeur #RRGGBB passe telle quelle)."""
    return _colors.get(token, token)


def qcolor(token: str, alpha: float | None = None) -> QtGui.QColor:
    color = QtGui.QColor(c(token))
    if alpha is not None:
        color.setAlphaF(alpha)
    return color


def rgba(token: str, alpha: float) -> str:
    q = QtGui.QColor(c(token))
    return f"rgba({q.red()}, {q.green()}, {q.blue()}, {alpha:.2f})"


def current_theme() -> str:
    return _current


def is_dark() -> bool:
    return _current == "sombre"


def resolve_theme(choice: str) -> str:
    """« systeme » suit le mode clair / sombre de Windows."""
    if choice in PALETTES:
        return choice
    app = QtGui.QGuiApplication.instance()
    if app is not None and app.styleHints().colorScheme() == Qt.ColorScheme.Light:
        return "clair"
    return "sombre"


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

# ------------------------------------------------------------------ styles locaux
_styled: weakref.WeakSet = weakref.WeakSet()


def style(widget: QtWidgets.QWidget, css: str, **tokens: str) -> None:
    """Feuille de style propre à un widget, dont les couleurs suivent le thème.

    `css` contient des champs `{nom}` remplacés par la couleur des jetons
    donnés : style(label, "color: {fg};", fg=WARN).
    """
    widget._themed_css = (css, tokens)
    _styled.add(widget)
    widget.setStyleSheet(css.format(**{k: c(v) for k, v in tokens.items()}))


def _restyle_all() -> None:
    for widget in list(_styled):
        try:
            css, tokens = widget._themed_css
            widget.setStyleSheet(css.format(**{k: c(v) for k, v in tokens.items()}))
        except RuntimeError:  # widget C++ déjà détruit
            pass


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
    "mini": "", "car": "", "book": "", "monitor": "",
    "education": "", "brightness": "", "back": "", "forward": "",
    "theme": "", "code": "", "globe": "", "error": "",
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
    font.setPixelSize(max(1, pixel_size))
    font.setHintingPreference(QtGui.QFont.PreferNoHinting)
    return font


def glyph(name: str) -> str:
    return GLYPHS.get(name, "") if icon_family() else ""


class _GlyphEngine(QtGui.QIconEngine):
    """Icône tirée de la police Fluent, colorée au moment du dessin.

    Elle suit donc le thème sans être recréée, et reste nette à tous les
    zooms d'affichage (100 %, 150 %, 200 %…).
    """

    def __init__(self, name: str, color: str):
        super().__init__()
        self._name = name
        self._color = color

    def paint(self, painter: QtGui.QPainter, rect: QtCore.QRect, mode, state) -> None:
        color = qcolor(FAINT if mode == QtGui.QIcon.Disabled else self._color)
        painter.save()
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        painter.setRenderHint(QtGui.QPainter.TextAntialiasing)
        painter.setFont(icon_font(min(rect.width(), rect.height())))
        painter.setPen(color)
        painter.drawText(rect, Qt.AlignCenter, glyph(self._name))
        painter.restore()

    def scaledPixmap(self, size: QtCore.QSize, mode, state, scale: float) -> QtGui.QPixmap:
        pix = QtGui.QPixmap(size * scale)
        pix.fill(Qt.transparent)
        p = QtGui.QPainter(pix)
        self.paint(p, QtCore.QRect(QtCore.QPoint(0, 0), size * scale), mode, state)
        p.end()
        pix.setDevicePixelRatio(scale)
        return pix

    def pixmap(self, size: QtCore.QSize, mode, state) -> QtGui.QPixmap:
        return self.scaledPixmap(size, mode, state, 1.0)

    def clone(self) -> QtGui.QIconEngine:
        return _GlyphEngine(self._name, self._color)


def glyph_icon(name: str, color: str = TEXT, size: int = 18) -> QtGui.QIcon:  # noqa: ARG001
    if not glyph(name):
        return QtGui.QIcon()
    return QtGui.QIcon(_GlyphEngine(name, color))


def make_icon(color: str = ACCENT, size: int = 64) -> QtGui.QIcon:
    """Logo (œil stylisé) dessiné à la volée, teinté selon l'état.

    Le fond reste sombre dans les deux thèmes : c'est l'icône de l'application,
    elle doit se reconnaître partout (barre des tâches, notifications).
    """
    pix = QtGui.QPixmap(size, size)
    pix.fill(Qt.transparent)
    p = QtGui.QPainter(pix)
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    p.scale(size / 64.0, size / 64.0)
    p.setBrush(QtGui.QColor(PALETTES["sombre"][BG]))
    p.setPen(Qt.NoPen)
    p.drawRoundedRect(2, 2, 60, 60, 16, 16)
    path = QtGui.QPainterPath()
    path.moveTo(10, 32)
    path.quadTo(32, 8, 54, 32)
    path.quadTo(32, 56, 10, 32)
    tint = QtGui.QColor(PALETTES["sombre"].get(color, color))  # teintes vives : fond sombre
    p.setPen(QtGui.QPen(tint, 4))
    p.setBrush(Qt.NoBrush)
    p.drawPath(path)
    p.setBrush(tint)
    p.setPen(Qt.NoPen)
    p.drawEllipse(QtCore.QPointF(32, 32), 8, 8)
    p.end()
    return QtGui.QIcon(pix)


# ------------------------------------------------------------------ feuille de style
def qss() -> str:
    k = {name: c(name) for name in PALETTES["sombre"]}
    return f"""
* {{ font-family: {FONT}; color: {k[TEXT]}; font-size: 13px; }}
QMainWindow, QDialog, QWidget#page {{ background: {k[BG]}; }}
QWidget#sidebar {{ background: {k[SIDEBAR]}; border-right: 1px solid {k[BORDER]}; }}
QFrame#card {{ background: {k[CARD]}; border: 1px solid {k[BORDER]}; border-radius: 16px; }}
QFrame#hero {{ background: {k[CARD]}; border: 1px solid {k[BORDER]}; border-radius: 20px; }}
QFrame#banner[tone="warn"] {{ background: {rgba(WARN, 0.10)}; border: 1px solid {rgba(WARN, 0.40)};
                 border-radius: 14px; }}
QFrame#banner {{ background: {rgba(ACCENT, 0.10)}; border: 1px solid {rgba(ACCENT, 0.35)};
                 border-radius: 14px; }}
QFrame#sep {{ background: {k[BORDER]}; max-height: 1px; min-height: 1px; border: none; }}
QFrame#choice {{ background: {k[CARD]}; border: 1.5px solid {k[BORDER]}; border-radius: 14px; }}
QFrame#choice:hover {{ border-color: {k[BORDER_STRONG]}; }}
QFrame#choice[selected="true"] {{ border-color: {k[ACCENT]}; background: {rgba(ACCENT, 0.08)}; }}

QLabel {{ background: transparent; }}
QLabel#appName {{ font-family: {FONT_DISPLAY}; font-size: 16px; font-weight: 700; }}
QLabel#pageTitle {{ font-family: {FONT_DISPLAY}; font-size: 24px; font-weight: 700; }}
QLabel#wizardTitle {{ font-family: {FONT_DISPLAY}; font-size: 28px; font-weight: 700; }}
QLabel#pageSubtitle, QLabel#muted {{ color: {k[MUTED]}; }}
QLabel#small {{ color: {k[MUTED]}; font-size: 12px; }}
QLabel#faint {{ color: {k[FAINT]}; font-size: 11px; }}
QLabel#cardTitle {{ color: {k[MUTED]}; font-size: 11px; font-weight: 600; letter-spacing: 0.6px; }}
QLabel#heroTitle {{ font-family: {FONT_DISPLAY}; font-size: 26px; font-weight: 700; }}
QLabel#heroText {{ color: {k[TEXT]}; font-size: 15px; }}
QLabel#statValue {{ font-family: {FONT_DISPLAY}; font-size: 24px; font-weight: 700; }}
QLabel#sectionTitle {{ font-family: {FONT_DISPLAY}; font-size: 15px; font-weight: 600; }}
QLabel#rowTitle {{ font-size: 13px; font-weight: 600; }}
QLabel#link {{ color: {k[ACCENT]}; font-weight: 600; }}

QPushButton {{
    background: {k[CARD_2]}; border: 1px solid {k[BORDER]}; border-radius: 10px;
    padding: 8px 16px; font-weight: 600;
}}
QPushButton:hover {{ background: {k[HOVER]}; border-color: {k[BORDER_STRONG]}; }}
QPushButton:pressed {{ background: {k[BORDER]}; }}
QPushButton:focus {{ outline: none; border-color: {k[ACCENT]}; }}
QPushButton:disabled {{ color: {k[FAINT]}; }}
QPushButton#primary {{
    background: {k[ACCENT]}; border: none; color: {k[ON_ACCENT]}; font-size: 15px;
    padding: 10px 24px; border-radius: 12px; min-width: 96px;
}}
QPushButton#primary:hover {{ background: {k[ACCENT_HOVER]}; }}
QPushButton#primary:focus {{ border: 2px solid {rgba(TEXT, 0.35)}; }}
QPushButton#primary[running="true"] {{
    background: transparent; color: {k[DANGER]}; border: 1.5px solid {rgba(DANGER, 0.7)};
}}
QPushButton#primary[running="true"]:hover {{ background: {rgba(DANGER, 0.12)}; }}
QPushButton#ghost {{ background: transparent; border: none; color: {k[MUTED]}; padding: 6px 10px; }}
QPushButton#ghost:hover {{ color: {k[TEXT]}; background: {k[HOVER]}; }}
QPushButton#link {{
    background: transparent; border: 1px solid transparent; border-radius: 6px;
    color: {k[MUTED]}; padding: 1px 6px; font-size: 11px; font-weight: 600;
}}
QPushButton#link:hover {{ color: {k[ACCENT]}; background: {k[HOVER]}; }}
QPushButton#link:focus {{ border-color: {k[ACCENT]}; }}
QPushButton#nav {{
    background: transparent; border: none; border-radius: 10px; text-align: left;
    padding: 10px 14px; color: {k[MUTED]}; font-size: 14px; font-weight: 600;
}}
QPushButton#nav:hover {{ background: {k[HOVER]}; color: {k[TEXT]}; }}
QPushButton#nav:checked {{ background: {rgba(ACCENT, 0.14)}; color: {k[TEXT]}; }}
QFrame#segmented {{ background: {k[CARD_2]}; border: 1px solid {k[BORDER]}; border-radius: 10px; }}
QPushButton#segment {{
    background: transparent; border: 1px solid transparent; border-radius: 7px;
    padding: 5px 12px; color: {k[MUTED]}; font-weight: 600;
}}
QPushButton#segment:hover {{ color: {k[TEXT]}; background: transparent; }}
QPushButton#segment:checked {{
    background: {k[CARD]}; color: {k[TEXT]}; border-color: {k[BORDER_STRONG]};
}}
QPushButton#segment:focus {{ border-color: {k[ACCENT]}; }}

QComboBox {{
    background: {k[CARD_2]}; border: 1px solid {k[BORDER]}; border-radius: 10px;
    padding: 7px 12px; min-height: 20px; min-width: 170px;
}}
QComboBox:hover {{ border-color: {k[BORDER_STRONG]}; }}
QComboBox:focus {{ border-color: {k[ACCENT]}; }}
QComboBox:disabled {{ color: {k[FAINT]}; }}
QComboBox::drop-down {{ border: none; width: 26px; }}
QComboBox QAbstractItemView {{
    background: {k[CARD]}; border: 1px solid {k[BORDER]}; selection-background-color: {k[HOVER]};
    selection-color: {k[TEXT]}; outline: none; padding: 4px;
}}
QTableWidget {{
    background: {k[CARD]}; border: 1px solid {k[BORDER]}; border-radius: 14px;
    gridline-color: transparent; font-size: 12px; alternate-background-color: {k[CARD_2]};
}}
QTableWidget::item {{ padding: 6px; }}
QHeaderView::section {{
    background: {k[CARD]}; color: {k[MUTED]}; border: none; border-bottom: 1px solid {k[BORDER]};
    padding: 10px 8px; font-weight: 600; font-size: 11px;
}}
QScrollArea {{ background: transparent; border: none; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {k[BORDER]}; border-radius: 4px; min-height: 28px; }}
QScrollBar::handle:vertical:hover {{ background: {k[BORDER_STRONG]}; }}
QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page
    {{ height: 0; background: none; }}
QToolTip {{ background: {k[CARD]}; color: {k[TEXT]}; border: 1px solid {k[BORDER]}; padding: 6px; }}
QMenu {{ background: {k[CARD]}; border: 1px solid {k[BORDER]}; padding: 6px; border-radius: 8px; }}
QMenu::item {{ padding: 7px 22px; border-radius: 6px; }}
QMenu::item:selected {{ background: {k[HOVER]}; }}
QMenu::item:disabled {{ color: {k[FAINT]}; }}
QMenu::separator {{ height: 1px; background: {k[BORDER]}; margin: 5px 8px; }}
"""


def _qpalette() -> QtGui.QPalette:
    """Palette Qt assortie (éléments natifs : menus, champs, info-bulles)."""
    pal = QtGui.QPalette()
    roles = {
        QtGui.QPalette.Window: BG, QtGui.QPalette.WindowText: TEXT, QtGui.QPalette.Base: CARD,
        QtGui.QPalette.AlternateBase: CARD_2, QtGui.QPalette.Text: TEXT,
        QtGui.QPalette.Button: CARD_2, QtGui.QPalette.ButtonText: TEXT,
        QtGui.QPalette.Highlight: ACCENT, QtGui.QPalette.HighlightedText: ON_ACCENT,
        QtGui.QPalette.ToolTipBase: CARD, QtGui.QPalette.ToolTipText: TEXT,
        QtGui.QPalette.PlaceholderText: FAINT, QtGui.QPalette.Link: ACCENT,
    }
    for role, token in roles.items():
        pal.setColor(role, qcolor(token))
    pal.setColor(QtGui.QPalette.Disabled, QtGui.QPalette.Text, qcolor(FAINT))
    pal.setColor(QtGui.QPalette.Disabled, QtGui.QPalette.ButtonText, qcolor(FAINT))
    return pal


def apply_theme(choice: str, app: QtWidgets.QApplication | None = None) -> str:
    """Applique le thème (« systeme », « sombre » ou « clair ») ; renvoie le thème réel."""
    global _current
    name = resolve_theme(choice)
    _current = name
    _colors.clear()
    _colors.update(PALETTES[name])
    app = app or QtWidgets.QApplication.instance()
    if app is not None:
        app.setPalette(_qpalette())
        app.setStyleSheet(qss())
        _restyle_all()
        for widget in app.allWidgets():
            widget.update()
    return name
