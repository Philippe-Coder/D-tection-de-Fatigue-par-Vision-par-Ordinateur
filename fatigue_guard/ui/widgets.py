"""Composants graphiques réutilisables."""
from __future__ import annotations

import math
import time
from collections import deque

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from .theme import (ACCENT, BORDER, BORDER_STRONG, CARD, CARD_2, DANGER, FAINT, MUTED, OK, ON_ACCENT,
                    TEXT, VIDEO_BG, WARN, glyph, glyph_icon, icon_font, qcolor, style)


def fmt_duration(seconds: float) -> str:
    seconds = int(seconds or 0)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h} h {m:02d}"
    if m:
        return f"{m} min {s:02d}"
    return f"{s} s"


def score_color(value: float) -> str:
    return OK if value >= 70 else WARN if value >= 40 else DANGER


def label(text: str = "", name: str = "", wrap: bool = False) -> QtWidgets.QLabel:
    w = QtWidgets.QLabel(text)
    if name:
        w.setObjectName(name)
    w.setWordWrap(wrap)
    return w


def icon_button(name: str, tooltip: str, text: str = "", object_name: str = "ghost",
                size: int = 16) -> QtWidgets.QPushButton:
    btn = QtWidgets.QPushButton(text)
    btn.setObjectName(object_name)
    btn.setIcon(glyph_icon(name, MUTED if object_name == "ghost" else TEXT, size))
    btn.setIconSize(QtCore.QSize(size, size))
    btn.setToolTip(tooltip)
    btn.setAccessibleName(tooltip)
    btn.setCursor(Qt.PointingHandCursor)
    return btn


class IconLabel(QtWidgets.QLabel):
    """Icône de la police Fluent, sous forme de libellé."""

    def __init__(self, name: str, size: int = 18, color: str = MUTED, parent=None):
        super().__init__(glyph(name), parent)
        self._size = size
        self.setFixedSize(size + 8, size + 8)
        self.setAlignment(Qt.AlignCenter)
        self.setAccessibleName("")
        self.set_color(color)

    def set_color(self, color: str) -> None:
        # La feuille de style globale impose sa police à tous les widgets :
        # la police d'icônes doit donc aussi passer par une feuille de style.
        style(self, "color: {fg}; background: transparent; border: none;"
                    f" font-family: '{icon_font(1).family()}'; font-size: {self._size}px;",
              fg=color)

    def set_glyph(self, name: str) -> None:
        self.setText(glyph(name))


class Card(QtWidgets.QFrame):
    """Carte avec un titre facultatif et un bouton d'action à droite."""

    def __init__(self, title: str = "", icon: str = "", parent=None, margins=(20, 18, 20, 18)):
        super().__init__(parent)
        self.setObjectName("card")
        self.body = QtWidgets.QVBoxLayout(self)
        self.body.setContentsMargins(*margins)
        self.body.setSpacing(12)
        self.header = QtWidgets.QHBoxLayout()
        self.header.setSpacing(8)
        if icon:
            self.header.addWidget(IconLabel(icon, 14))
        if title:
            self.title = label(title.upper(), "cardTitle")
            self.header.addWidget(self.title)
        self.header.addStretch(1)
        if title or icon:
            self.body.addLayout(self.header)


class Separator(QtWidgets.QFrame):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("sep")


class StatePill(QtWidgets.QWidget):
    """Pastille d'état : point coloré + libellé (jamais la couleur seule)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._text = "À l'arrêt"
        self._color = MUTED
        self.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Fixed)

    def set_state(self, text: str, color: str) -> None:
        if (text, color) != (self._text, self._color):
            self._text, self._color = text, color
            self.updateGeometry()
            self.update()

    def _font(self) -> QtGui.QFont:
        f = QtGui.QFont(self.font())
        f.setPixelSize(12)
        f.setBold(True)
        return f

    def sizeHint(self) -> QtCore.QSize:
        fm = QtGui.QFontMetrics(self._font())
        return QtCore.QSize(fm.horizontalAdvance(self._text.upper()) + 40, 28)

    def paintEvent(self, _e) -> None:
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        r = QtCore.QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        bg = qcolor(self._color)
        bg.setAlphaF(0.14)
        p.setBrush(bg)
        border = qcolor(self._color)
        border.setAlphaF(0.45)
        p.setPen(QtGui.QPen(border, 1))
        p.drawRoundedRect(r, r.height() / 2, r.height() / 2)
        p.setBrush(qcolor(self._color))
        p.setPen(Qt.NoPen)
        p.drawEllipse(QtCore.QPointF(15, r.center().y()), 4, 4)
        p.setPen(qcolor(self._color))
        p.setFont(self._font())
        p.drawText(r.adjusted(26, 0, -12, 0), Qt.AlignVCenter | Qt.AlignLeft, self._text.upper())
        p.end()


class Toggle(QtWidgets.QAbstractButton):
    """Interrupteur on/off, utilisable au clavier (Espace)."""

    def __init__(self, checked: bool = False, parent=None):
        super().__init__(parent)
        self.setCheckable(True)
        self.setChecked(checked)
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setFixedSize(46, 26)
        self._pos = 1.0 if checked else 0.0
        self._anim = QtCore.QVariantAnimation(self, duration=140,
                                              easingCurve=QtCore.QEasingCurve.OutCubic)
        self._anim.valueChanged.connect(self._moved)
        self.toggled.connect(self._animate)

    def _moved(self, value) -> None:
        self._pos = float(value)
        self.update()

    def _animate(self, on: bool) -> None:
        self._anim.stop()
        self._anim.setStartValue(self._pos)
        self._anim.setEndValue(1.0 if on else 0.0)
        self._anim.start()

    def setChecked(self, on: bool) -> None:  # noqa: N802 (API Qt)
        super().setChecked(on)
        if hasattr(self, "_anim") and not self._anim.state() == QtCore.QAbstractAnimation.Running:
            self._pos = 1.0 if on else 0.0
            self.update()

    def sizeHint(self) -> QtCore.QSize:
        return QtCore.QSize(46, 26)

    def paintEvent(self, _e) -> None:
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        r = QtCore.QRectF(1, 1, self.width() - 2, self.height() - 2)
        off, on = qcolor(BORDER), qcolor(ACCENT)
        track = QtGui.QColor(
            int(off.red() + (on.red() - off.red()) * self._pos),
            int(off.green() + (on.green() - off.green()) * self._pos),
            int(off.blue() + (on.blue() - off.blue()) * self._pos))
        p.setBrush(track if self.isEnabled() else qcolor(CARD_2))
        border = qcolor(ACCENT if self.hasFocus() else (BORDER_STRONG if self._pos < 0.5 else ACCENT))
        p.setPen(QtGui.QPen(border, 1))
        p.drawRoundedRect(r, r.height() / 2, r.height() / 2)
        d = r.height() - 8
        x = r.left() + 4 + (r.width() - d - 8) * self._pos
        p.setBrush(qcolor(ON_ACCENT if self._pos > 0.5 else MUTED))
        p.setPen(Qt.NoPen)
        p.drawEllipse(QtCore.QRectF(x, r.top() + 4, d, d))
        p.end()


class Gauge(QtWidgets.QWidget):
    """Anneau de vigilance (0-100), animé en douceur."""

    def __init__(self, parent=None, minimum: int = 200, thickness: float = 0.07,
                 show_caption: bool = True):
        super().__init__(parent)
        self.setMinimumSize(minimum, minimum)
        self._value = 100.0
        self._shown = 100.0
        self._active = False
        self._color = MUTED
        self._thickness = thickness
        self._caption = "VIGILANCE"
        self._show_caption = show_caption
        self._center_icon = "power"

    def sizeHint(self) -> QtCore.QSize:
        return QtCore.QSize(self.minimumWidth(), self.minimumHeight())

    def set_idle(self, icon: str = "power") -> None:
        self._active = False
        self._center_icon = icon
        self.update()

    def set_value(self, value: float, color: str | None = None) -> None:
        self._value = max(0.0, min(100.0, value))
        if not self._active:
            self._shown = self._value
        self._active = True
        self._shown += (self._value - self._shown) * 0.25  # lissage visuel
        self._color = color or score_color(self._shown)
        self.update()

    def paintEvent(self, _e) -> None:
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        side = min(self.width(), self.height()) - 8
        rect = QtCore.QRectF((self.width() - side) / 2, (self.height() - side) / 2, side, side)
        th = max(6.0, side * self._thickness)
        rect = rect.adjusted(th / 2, th / 2, -th / 2, -th / 2)

        p.setPen(QtGui.QPen(qcolor(BORDER), th, Qt.SolidLine, Qt.RoundCap))
        p.drawArc(rect, 225 * 16, -270 * 16)
        if not self._active:
            if glyph(self._center_icon):
                p.setFont(icon_font(int(side * 0.2)))
                p.setPen(qcolor(FAINT))
                p.drawText(rect, Qt.AlignCenter, glyph(self._center_icon))
            p.end()
            return

        span = -270 * self._shown / 100.0
        if self._shown > 0.5:
            glow = qcolor(self._color)
            glow.setAlphaF(0.18)
            p.setPen(QtGui.QPen(glow, th * 2.0, Qt.SolidLine, Qt.RoundCap))
            p.drawArc(rect, 225 * 16, int(span * 16))
            p.setPen(QtGui.QPen(qcolor(self._color), th, Qt.SolidLine, Qt.RoundCap))
            p.drawArc(rect, 225 * 16, int(span * 16))

        font = QtGui.QFont(self.font())
        font.setFamily("Segoe UI Variable Display")
        font.setPixelSize(max(14, int(side * 0.27)))
        font.setWeight(QtGui.QFont.Bold)
        p.setFont(font)
        p.setPen(qcolor(TEXT))
        p.drawText(rect.adjusted(0, -side * 0.06, 0, -side * 0.06), Qt.AlignCenter,
                   f"{self._shown:.0f}")
        if self._show_caption:
            font.setPixelSize(max(9, int(side * 0.055)))
            font.setWeight(QtGui.QFont.DemiBold)
            font.setLetterSpacing(QtGui.QFont.AbsoluteSpacing, 1.2)
            p.setFont(font)
            p.setPen(qcolor(MUTED))
            p.drawText(rect.adjusted(0, side * 0.36, 0, 0), Qt.AlignHCenter | Qt.AlignVCenter,
                       self._caption)
        p.end()


class StatTile(QtWidgets.QFrame):
    """Indicateur : icône, valeur, libellé et précision."""

    def __init__(self, icon: str, title: str, hint: str = "", parent=None):
        super().__init__(parent)
        self.setObjectName("card")
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(4)
        top = QtWidgets.QHBoxLayout()
        top.setSpacing(6)
        self.icon = IconLabel(icon, 14)
        top.addWidget(self.icon)
        top.addWidget(label(title.upper(), "cardTitle"))
        top.addStretch(1)
        lay.addLayout(top)
        self.value = label("—", "statValue")
        lay.addWidget(self.value)
        self.hint = label(hint, "small")
        lay.addWidget(self.hint)
        self._default_hint = hint

    def set(self, text: str, color: str = TEXT, hint: str | None = None) -> None:
        self.value.setText(text)
        style(self.value, "color: {fg};", fg=color)
        self.hint.setText(self._default_hint if hint is None else hint)


class Sparkline(QtWidgets.QWidget):
    """Courbes de la dernière minute."""

    def __init__(self, series: list[tuple[str, str]], parent=None):
        super().__init__(parent)
        self.setMinimumHeight(140)
        self._series = series
        self._data = {name: deque(maxlen=300) for name, _ in series}

    def push(self, **values: float) -> None:
        for name, value in values.items():
            self._data[name].append(max(0.0, min(100.0, value)))
        self.update()

    def clear(self) -> None:
        for d in self._data.values():
            d.clear()
        self.update()

    def paintEvent(self, _e) -> None:
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        w, h = self.width(), self.height()
        left, top, bottom = 30.0, 6.0, h - 6.0
        font = QtGui.QFont(self.font())
        font.setPixelSize(10)
        p.setFont(font)
        for frac, text in ((0.0, "100"), (0.5, "50"), (1.0, "0")):
            y = top + (bottom - top) * frac
            p.setPen(QtGui.QPen(qcolor(BORDER), 1))
            p.drawLine(QtCore.QPointF(left, y), QtCore.QPointF(w, y))
            p.setPen(qcolor(FAINT))
            p.drawText(QtCore.QRectF(0, y - 7, left - 6, 14), Qt.AlignRight | Qt.AlignVCenter, text)

        empty = all(len(d) < 2 for d in self._data.values())
        if empty:
            p.setPen(qcolor(FAINT))
            font.setPixelSize(12)
            p.setFont(font)
            p.drawText(QtCore.QRectF(left, top, w - left, bottom - top), Qt.AlignCenter,
                       "Les courbes apparaîtront pendant la surveillance")
        span = w - left
        for i, (name, color) in enumerate(self._series):
            data = self._data[name]
            if len(data) < 2:
                continue
            step = span / (data.maxlen - 1)
            x0 = w - (len(data) - 1) * step
            pts = [QtCore.QPointF(x0 + k * step, bottom - (bottom - top) * v / 100.0)
                   for k, v in enumerate(data)]
            path = QtGui.QPainterPath(pts[0])
            for pt in pts[1:]:
                path.lineTo(pt)
            if i == 0:  # aire dégradée sous la courbe principale
                area = QtGui.QPainterPath(path)
                area.lineTo(pts[-1].x(), bottom)
                area.lineTo(pts[0].x(), bottom)
                grad = QtGui.QLinearGradient(0, top, 0, bottom)
                fill = qcolor(color)
                fill.setAlpha(70)
                grad.setColorAt(0, fill)
                fill.setAlpha(0)
                grad.setColorAt(1, fill)
                p.fillPath(area, grad)
            p.setPen(QtGui.QPen(qcolor(color), 2 if i == 0 else 1.4))
            p.drawPath(path)
        p.end()


class ColumnChart(QtWidgets.QWidget):
    """Histogramme d'une seule série, en colonnes fines.

    Survol ou flèches du clavier : infobulle détaillée de la colonne. Une
    seule valeur est écrite sur le graphique (celle qui compte) ; l'axe et
    les infobulles portent les autres. Une colonne vide (None) n'est pas
    dessinée : « pas de données » ne doit pas se lire comme « zéro ».
    """

    LEFT, RIGHT, TOP, AXIS = 34.0, 6.0, 20.0, 24.0
    BAR_MAX = 24.0

    def __init__(self, empty_text: str, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(180)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self._empty_text = empty_text
        self._points: list[dict] = []
        self._ticks: list[tuple[float, str]] = []
        self._ymax = 1.0
        self._highlight: int | None = None
        self._hover: int | None = None

    def set_data(self, points: list[dict], ticks: list[tuple[float, str]],
                 highlight: int | None = None, description: str = "") -> None:
        """points : [{"label", "value" (ou None), "tip", "text" (étiquette directe)}]."""
        self._points = points
        self._ticks = ticks
        self._ymax = max([t for t, _ in ticks] + [p["value"] or 0 for p in points] + [1e-9])
        self._highlight = highlight
        self._hover = None
        self.setAccessibleDescription(description)
        self.update()

    # ---------------------------------------------------------------- géométrie
    def _plot(self) -> QtCore.QRectF:
        return QtCore.QRectF(self.LEFT, self.TOP, self.width() - self.LEFT - self.RIGHT,
                             self.height() - self.TOP - self.AXIS)

    def _slot(self) -> float:
        return self._plot().width() / max(1, len(self._points))

    def _bar(self, i: int) -> QtCore.QRectF | None:
        value = self._points[i]["value"]
        if not value:
            return None
        plot, slot = self._plot(), self._slot()
        w = max(2.0, min(self.BAR_MAX, slot * 0.62))
        h = max(2.0, plot.height() * value / self._ymax)
        x = plot.left() + slot * i + (slot - w) / 2
        return QtCore.QRectF(x, plot.bottom() - h, w, h)

    def _index_at(self, x: float) -> int | None:
        plot = self._plot()
        if not self._points or not (plot.left() <= x <= plot.right()):
            return None
        return min(len(self._points) - 1, int((x - plot.left()) / self._slot()))

    # ---------------------------------------------------------------- survol
    def _show_tip(self, i: int | None, global_pos: QtCore.QPoint | None = None) -> None:
        self._hover = i
        self.update()
        if i is None:
            QtWidgets.QToolTip.hideText()
            return
        if global_pos is None:
            plot, slot = self._plot(), self._slot()
            global_pos = self.mapToGlobal(QtCore.QPoint(int(plot.left() + slot * (i + 0.5)),
                                                        int(plot.top())))
        QtWidgets.QToolTip.showText(global_pos, self._points[i]["tip"], self)

    def mouseMoveEvent(self, e) -> None:
        i = self._index_at(e.position().x())
        if i != self._hover:
            self._show_tip(i, e.globalPosition().toPoint())

    def leaveEvent(self, _e) -> None:
        self._show_tip(None)

    def focusOutEvent(self, e) -> None:
        self._show_tip(None)
        super().focusOutEvent(e)

    def keyPressEvent(self, e) -> None:
        if not self._points or e.key() not in (Qt.Key_Left, Qt.Key_Right, Qt.Key_Home, Qt.Key_End):
            return super().keyPressEvent(e)
        last = len(self._points) - 1
        current = self._hover if self._hover is not None else last
        target = {Qt.Key_Left: current - 1, Qt.Key_Right: current + 1,
                  Qt.Key_Home: 0, Qt.Key_End: last}[e.key()]
        self._show_tip(max(0, min(last, target)))

    # ---------------------------------------------------------------- dessin
    def paintEvent(self, _e) -> None:
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        plot = self._plot()
        font = QtGui.QFont(self.font())
        font.setPixelSize(10)
        p.setFont(font)
        fm = QtGui.QFontMetrics(font)

        for value, text in self._ticks:  # grille : traits fins et discrets
            y = plot.bottom() - plot.height() * value / self._ymax
            p.setPen(QtGui.QPen(qcolor(BORDER_STRONG if value == 0 else BORDER), 1))
            p.drawLine(QtCore.QPointF(plot.left(), y), QtCore.QPointF(plot.right(), y))
            p.setPen(qcolor(FAINT))
            p.drawText(QtCore.QRectF(0, y - 7, self.LEFT - 8, 14),
                       Qt.AlignRight | Qt.AlignVCenter, text)

        if not any(pt["value"] for pt in self._points):
            p.setPen(qcolor(FAINT))
            font.setPixelSize(12)
            p.setFont(font)
            p.drawText(plot, Qt.AlignCenter | Qt.TextWordWrap, self._empty_text)
            p.end()
            return

        slot = self._slot()
        if self._hover is not None:  # bande de survol, derrière la colonne
            band = QtCore.QRectF(plot.left() + slot * self._hover + 1, plot.top() - 6,
                                 slot - 2, plot.height() + 6)
            p.setPen(Qt.NoPen)
            p.setBrush(qcolor(CARD_2))
            p.drawRoundedRect(band, 4, 4)

        p.setPen(Qt.NoPen)
        p.setBrush(qcolor(ACCENT))
        for i in range(len(self._points)):
            bar = self._bar(i)
            if bar is None:
                continue
            r = min(4.0, bar.width() / 2, bar.height())
            path = QtGui.QPainterPath()  # bout arrondi, base carrée posée sur l'axe
            path.moveTo(bar.left(), bar.bottom())
            path.lineTo(bar.left(), bar.top() + r)
            path.quadTo(bar.left(), bar.top(), bar.left() + r, bar.top())
            path.lineTo(bar.right() - r, bar.top())
            path.quadTo(bar.right(), bar.top(), bar.right(), bar.top() + r)
            path.lineTo(bar.right(), bar.bottom())
            path.closeSubpath()
            p.drawPath(path)

        # Étiquettes de l'axe horizontal : espacées pour ne jamais se chevaucher,
        # la dernière (la plus récente) toujours affichée.
        widest = max(fm.horizontalAdvance(pt["label"]) for pt in self._points) + 10
        step = max(1, math.ceil(widest / slot))
        last = len(self._points) - 1
        p.setPen(qcolor(MUTED))
        for i, pt in enumerate(self._points):
            if (last - i) % step:
                continue
            cx = plot.left() + slot * (i + 0.5)
            p.drawText(QtCore.QRectF(cx - widest / 2, plot.bottom() + 4, widest, 16),
                       Qt.AlignHCenter | Qt.AlignTop, pt["label"])

        # Étiquette directe : une seule valeur, au-dessus de sa colonne.
        if self._highlight is not None and (bar := self._bar(self._highlight)) is not None:
            text = self._points[self._highlight].get("text", "")
            f = QtGui.QFont(font)
            f.setPixelSize(11)
            f.setBold(True)
            p.setFont(f)
            p.setPen(qcolor(TEXT))
            tw = QtGui.QFontMetrics(f).horizontalAdvance(text) + 8
            x = min(max(bar.center().x() - tw / 2, plot.left()), plot.right() - tw)
            # Au-dessus de toutes les colonnes que l'étiquette survole : jamais de chevauchement.
            y = bar.top() - 18
            for j in range(len(self._points)):
                other = self._bar(j)
                if other is not None and other.right() > x and other.left() < x + tw:
                    y = min(y, other.top() - 18)
            box = QtCore.QRectF(x, max(0.0, y), tw, 16)
            p.setPen(Qt.NoPen)
            p.setBrush(qcolor(CARD))
            p.drawRoundedRect(box, 4, 4)
            p.setPen(qcolor(TEXT))
            p.drawText(box, Qt.AlignCenter, text)
        p.end()


class Segmented(QtWidgets.QFrame):
    """Sélecteur à segments (choix exclusif), utilisable au clavier."""

    changed = QtCore.Signal(object)

    def __init__(self, options: list[tuple[object, str]], current, name: str = "",
                 parent=None):
        super().__init__(parent)
        self.setObjectName("segmented")
        self.setAccessibleName(name)
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(3, 3, 3, 3)
        lay.setSpacing(2)
        self._group = QtWidgets.QButtonGroup(self)
        self._buttons: dict = {}
        for value, text in options:
            btn = QtWidgets.QPushButton(text)
            btn.setObjectName("segment")
            btn.setCheckable(True)
            btn.setCursor(Qt.PointingHandCursor)
            btn.setAccessibleName(f"{name} : {text}" if name else text)
            btn.setChecked(value == current)
            btn.clicked.connect(lambda _=False, v=value: self.changed.emit(v))
            self._group.addButton(btn)
            lay.addWidget(btn)
            self._buttons[value] = btn

    def value(self):
        for value, btn in self._buttons.items():
            if btn.isChecked():
                return value
        return None

    def set_value(self, value) -> None:
        if value in self._buttons:
            self._buttons[value].setChecked(True)


class VideoView(QtWidgets.QWidget):
    """Aperçu caméra, ou message quand la vidéo est éteinte ou masquée."""

    def __init__(self, parent=None, minimum=(320, 240)):
        super().__init__(parent)
        self.setMinimumSize(*minimum)
        self._image: QtGui.QImage | None = None
        self._icon = "camera"
        self._message = "Caméra éteinte"
        self._detail = "Elle s'allume quand la surveillance démarre."
        self._alarm_until = 0.0
        self._alarm_text = ""
        self._border = BORDER

    def set_frame(self, frame_bgr: np.ndarray) -> None:
        h, w = frame_bgr.shape[:2]
        self._image = QtGui.QImage(frame_bgr.data, w, h, 3 * w, QtGui.QImage.Format_BGR888).copy()
        self.update()

    def set_message(self, text: str, detail: str = "", icon: str = "camera") -> None:
        self._image = None
        self._message, self._detail, self._icon = text, detail, icon
        self.update()

    def set_border(self, color: str) -> None:
        if color != self._border:
            self._border = color
            self.update()

    def flash_alarm(self, text: str) -> None:
        self._alarm_text = text
        self._alarm_until = time.monotonic() + 2.5

    def flashing(self) -> bool:
        return time.monotonic() < self._alarm_until

    def paintEvent(self, _e) -> None:
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        p.setRenderHint(QtGui.QPainter.SmoothPixmapTransform)
        rect = QtCore.QRectF(self.rect()).adjusted(1, 1, -1, -1)
        clip = QtGui.QPainterPath()
        clip.addRoundedRect(rect, 14, 14)
        p.fillPath(clip, qcolor(VIDEO_BG))

        if self._image is not None:
            p.save()
            p.setClipPath(clip)
            iw, ih = self._image.width(), self._image.height()
            scale = max(rect.width() / iw, rect.height() / ih)  # recadrage centré
            w, h = iw * scale, ih * scale
            p.drawImage(QtCore.QRectF(rect.center().x() - w / 2, rect.center().y() - h / 2, w, h),
                        self._image)
            p.restore()
        else:
            cy = rect.center().y()
            if glyph(self._icon):
                p.setFont(icon_font(34))
                p.setPen(qcolor(FAINT))
                p.drawText(QtCore.QRectF(rect.left(), cy - 62, rect.width(), 46), Qt.AlignCenter,
                           glyph(self._icon))
            font = QtGui.QFont(self.font())
            font.setPixelSize(14)
            font.setBold(True)
            p.setFont(font)
            p.setPen(qcolor(MUTED))
            p.drawText(QtCore.QRectF(rect.left() + 16, cy - 10, rect.width() - 32, 24),
                       Qt.AlignCenter, self._message)
            if self._detail:
                font.setPixelSize(12)
                font.setBold(False)
                p.setFont(font)
                p.setPen(qcolor(FAINT))
                p.drawText(QtCore.QRectF(rect.left() + 24, cy + 16, rect.width() - 48, 40),
                           Qt.AlignHCenter | Qt.AlignTop | Qt.TextWordWrap, self._detail)

        alarm = self.flashing()
        if alarm:
            pulse = 0.5 + 0.5 * math.sin(time.monotonic() * 14)
            color = qcolor(DANGER)
            color.setAlphaF(0.18 + 0.22 * pulse)
            p.fillPath(clip, color)
            p.setPen(qcolor("#FFFFFF"))
            font = QtGui.QFont(self.font())
            font.setPixelSize(26)
            font.setBold(True)
            p.setFont(font)
            p.drawText(rect, Qt.AlignCenter | Qt.TextWordWrap, self._alarm_text)
        p.setPen(QtGui.QPen(qcolor(DANGER if alarm else self._border), 3 if alarm else 1.5))
        p.setBrush(Qt.NoBrush)
        p.drawPath(clip)
        p.end()


class AlertFeed(QtWidgets.QWidget):
    """Fil d'alertes : les plus récentes en haut, le texte n'est jamais tronqué.

    Une alerte ajoutée avec une clé propose « Fausse alerte » / « C'était
    juste » ; le choix est émis par `feedback(clé, juste)`.
    """

    feedback = QtCore.Signal(int, bool)

    def __init__(self, limit: int, empty_text: str, scrollable: bool = False, parent=None):
        super().__init__(parent)
        self._limit = limit
        self._asks: dict[int, QtWidgets.QWidget] = {}
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        inner = QtWidgets.QWidget()
        self._rows = QtWidgets.QVBoxLayout(inner)
        self._rows.setContentsMargins(0, 0, 0, 0)
        self._rows.setSpacing(0)
        self._rows.addStretch(1)
        if scrollable:
            scroll = QtWidgets.QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
            scroll.setWidget(inner)
            outer.addWidget(scroll, 1)
        else:
            outer.addWidget(inner, 1)
        self.empty = label(empty_text, "small")
        self._rows.insertWidget(0, self.empty)
        self._items: list[QtWidgets.QWidget] = []

    def add(self, stamp: str, message: str, color: str, key: int | None = None) -> None:
        self.empty.hide()
        row = QtWidgets.QWidget()
        lay = QtWidgets.QHBoxLayout(row)
        lay.setContentsMargins(0, 7, 0, 7)
        lay.setSpacing(10)
        dot = label("●")
        style(dot, "color: {fg}; font-size: 10px; padding-top: 3px;", fg=color)
        lay.addWidget(dot, 0, Qt.AlignTop)
        text = QtWidgets.QVBoxLayout()
        text.setSpacing(1)
        msg = label(message, wrap=True)
        msg.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        text.addWidget(msg)
        foot = QtWidgets.QHBoxLayout()
        foot.setSpacing(4)
        foot.addWidget(label(stamp, "faint"))
        foot.addStretch(1)
        if key is not None:
            ask = QtWidgets.QWidget()
            al = QtWidgets.QHBoxLayout(ask)
            al.setContentsMargins(0, 0, 0, 0)
            al.setSpacing(2)
            for text_, verdict, tip in (
                    ("Fausse alerte", False, "Cette alerte n'était pas justifiée : Fatigue Guard "
                                             "en tiendra compte pour vous."),
                    ("C'était juste", True, "L'alerte était justifiée.")):
                btn = QtWidgets.QPushButton(text_)
                btn.setObjectName("link")
                btn.setCursor(Qt.PointingHandCursor)
                btn.setToolTip(tip)
                btn.clicked.connect(lambda _=False, k=key, v=verdict: self.feedback.emit(k, v))
                al.addWidget(btn)
            foot.addWidget(ask)
            self._asks[key] = ask
        text.addLayout(foot)
        lay.addLayout(text, 1)
        row.setProperty("feedback_key", key)
        self._rows.insertWidget(0, row)
        self._items.insert(0, row)
        while len(self._items) > self._limit:
            old = self._items.pop()
            self._asks.pop(old.property("feedback_key"), None)
            self._rows.removeWidget(old)
            old.hide()          # sinon reste peinte jusqu'à sa destruction différée
            old.deleteLater()

    def mark(self, key: int, text: str) -> None:
        """Remplace les boutons de retour d'une alerte par un court accusé."""
        ask = self._asks.pop(key, None)
        if ask is None:
            return
        lay = ask.layout()
        while lay.count():
            item = lay.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        lay.addWidget(label(text, "faint"))

    def clear(self) -> None:
        for row in self._items:
            self._rows.removeWidget(row)
            row.hide()
            row.deleteLater()
        self._items.clear()
        self._asks.clear()
        self.empty.show()


class SettingRow(QtWidgets.QWidget):
    """Ligne de réglage : titre et explication à gauche, contrôle à droite."""

    def __init__(self, title: str, description: str, control: QtWidgets.QWidget, parent=None):
        super().__init__(parent)
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 10, 0, 10)
        lay.setSpacing(24)
        texts = QtWidgets.QVBoxLayout()
        texts.setSpacing(2)
        texts.addWidget(label(title, "rowTitle"))
        if description:
            texts.addWidget(label(description, "small", wrap=True))
        lay.addLayout(texts, 1)
        lay.addWidget(control, 0, Qt.AlignVCenter | Qt.AlignRight)
        self.control = control
        control.setAccessibleName(title)
