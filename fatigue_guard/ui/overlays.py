"""Fenêtres hors tableau de bord : alarme plein écran, pause guidée, mini-fenêtre."""
from __future__ import annotations

import math
import time

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from .. import alerts as sound
from .theme import BG, BORDER, CARD, MUTED, OK, TEXT, glyph_icon, qcolor, style
from .widgets import Gauge, IconLabel, label

ESCALATE_AFTER_S = 10.0
# L'alarme garde toujours ses couleurs, quel que soit le thème : elle doit saisir.
ALARM_RED = "#FB5C74"
ALARM_MUTED = "#B8A4AA"
ALARM_FAINT = "#8A7A80"


class AlarmOverlay(QtWidgets.QWidget):
    """Alarme plein écran, au-dessus de tout, qui sonne jusqu'au réveil.

    Elle s'arrête sur « Je suis réveillé », ou d'elle-même quand la fenêtre
    principale constate le réveil : yeux rouverts en continu 3 s (réglage
    « Arrêter l'alarme au réveil », voir window._check_awake). Un mouvement de
    tête ou un battement de paupières ne suffit jamais à la couper.
    Au bout de 10 s sans réaction, le son passe à une sirène plus forte.
    """

    acknowledged = QtCore.Signal()
    pause_requested = QtCore.Signal()
    false_alarm = QtCore.Signal()   # « Ce n'était pas un endormissement » (noté, rien n'est assoupli)

    def __init__(self, parent=None):
        super().__init__(parent, Qt.Window | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint
                         | Qt.Tool)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setWindowTitle("Alarme — Fatigue Guard")
        self._since = 0.0
        self._escalated = False
        self._sound = True
        self._volume = "normal"

        root = QtWidgets.QVBoxLayout(self)
        root.addStretch(1)
        panel = QtWidgets.QFrame()
        panel.setObjectName("alarmPanel")
        panel.setStyleSheet(
            f"QFrame#alarmPanel {{ background: rgba(14, 6, 10, 0.92); border-radius: 28px;"
            f" border: 2px solid {ALARM_RED}; }}")
        panel.setFixedWidth(640)
        lay = QtWidgets.QVBoxLayout(panel)
        lay.setContentsMargins(48, 40, 48, 36)
        lay.setSpacing(14)

        icon = IconLabel("warning", 56, ALARM_RED)
        icon.setFixedSize(80, 80)
        lay.addWidget(icon, 0, Qt.AlignHCenter)
        self.title = label("RÉVEILLEZ-VOUS !")
        self.title.setAlignment(Qt.AlignCenter)
        self.title.setStyleSheet(
            "font-family: 'Segoe UI Variable Display', 'Segoe UI'; font-size: 44px;"
            " font-weight: 800; color: #FFFFFF;")
        lay.addWidget(self.title)
        self.message = label("", wrap=True)
        self.message.setAlignment(Qt.AlignCenter)
        self.message.setStyleSheet("font-size: 18px; color: #F3D6DC;")
        lay.addWidget(self.message)
        self.elapsed = label("")
        self.elapsed.setAlignment(Qt.AlignCenter)
        self.elapsed.setStyleSheet(f"font-size: 13px; color: {ALARM_MUTED};")
        lay.addWidget(self.elapsed)
        lay.addSpacing(14)

        self.ack_btn = QtWidgets.QPushButton("  Je suis réveillé")
        self.ack_btn.setIcon(glyph_icon("check", "#FFFFFF", 20))
        self.ack_btn.setIconSize(QtCore.QSize(20, 20))
        self.ack_btn.setCursor(Qt.PointingHandCursor)
        self.ack_btn.setMinimumHeight(60)
        self.ack_btn.setStyleSheet(
            f"QPushButton {{ background: {ALARM_RED}; color: #FFFFFF; border: none;"
            " border-radius: 16px; font-size: 20px; font-weight: 700; }"
            " QPushButton:hover { background: #FF7A8E; }"
            " QPushButton:focus { border: 3px solid #FFFFFF; }")
        self.ack_btn.clicked.connect(self._acknowledge)
        lay.addWidget(self.ack_btn)

        self.pause_btn = QtWidgets.QPushButton("Je fais une pause (15 min)")
        self.pause_btn.setCursor(Qt.PointingHandCursor)
        self.pause_btn.setStyleSheet(
            "QPushButton { background: transparent; color: #F3D6DC; border: 1px solid"
            " rgba(255,255,255,0.25); border-radius: 12px; padding: 10px; font-size: 14px; }"
            " QPushButton:hover { background: rgba(255,255,255,0.08); }")
        self.pause_btn.clicked.connect(self._pause)
        lay.addWidget(self.pause_btn)
        self.false_btn = QtWidgets.QPushButton("Ce n'était pas un endormissement")
        self.false_btn.setCursor(Qt.PointingHandCursor)
        self.false_btn.setStyleSheet(
            f"QPushButton {{ background: transparent; color: {ALARM_MUTED}; border: none;"
            " font-size: 12px; text-decoration: underline; padding: 2px; }"
            " QPushButton:hover { color: #FFFFFF; }"
            " QPushButton:focus { color: #FFFFFF; }")
        self.false_btn.clicked.connect(self._false_alarm)
        self.false_btn.hide()
        lay.addWidget(self.false_btn, 0, Qt.AlignHCenter)
        self.hint = label("Entrée ou Espace : je suis réveillé")
        self.hint.setAlignment(Qt.AlignCenter)
        self.hint.setStyleSheet(f"font-size: 12px; color: {ALARM_FAINT};")
        lay.addWidget(self.hint)
        self._auto_stop = False

        row = QtWidgets.QHBoxLayout()
        row.addStretch(1)
        row.addWidget(panel)
        row.addStretch(1)
        root.addLayout(row)
        root.addStretch(1)

        self._timer = QtCore.QTimer(self)
        self._timer.timeout.connect(self._tick)

    # ----------------------------------------------------------------- API
    def raise_alarm(self, message: str, *, sound_on: bool, volume: str, pause_min: int,
                    ask_feedback: bool = False, auto_stop: bool = False) -> None:
        self.message.setText(message)
        self.false_btn.setVisible(ask_feedback)
        self._auto_stop = auto_stop
        if not self.isVisible():
            self.set_awake_progress(None)
        self.pause_btn.setText(f"Je fais une pause ({pause_min} min)")
        if self.isVisible():
            return
        self._sound, self._volume = sound_on, volume
        self._since = time.monotonic()
        self._escalated = False
        screen = (QtGui.QGuiApplication.screenAt(QtGui.QCursor.pos())
                  or QtGui.QGuiApplication.primaryScreen())
        self.setGeometry(screen.geometry())
        self.show()
        self.raise_()
        self.activateWindow()
        self.ack_btn.setFocus()
        if self._sound:
            sound.loop("alarm", volume)
        self._tick()
        self._timer.start(50)

    def dismiss(self) -> None:
        self._timer.stop()
        sound.stop()
        self.hide()

    def set_awake_progress(self, fraction: float | None) -> None:
        """Réveil en cours de constat (yeux rouverts) : fraction des 3 s, None = rien."""
        if fraction is None:
            self.hint.setText("Gardez les yeux ouverts 3 s pour arrêter l'alarme, ou appuyez "
                              "sur Entrée" if self._auto_stop else
                              "Entrée ou Espace : je suis réveillé")
        else:
            left = max(0.0, 3.0 * (1.0 - fraction))
            self.hint.setText(f"Yeux ouverts : arrêt de l'alarme dans {left:.0f} s…")

    # ------------------------------------------------------------ interne
    def _acknowledge(self) -> None:
        self.dismiss()
        self.acknowledged.emit()

    def _pause(self) -> None:
        self.dismiss()
        self.pause_requested.emit()

    def _false_alarm(self) -> None:
        # Vaut acquittement : l'alarme s'arrête comme avec « Je suis réveillé ».
        self.dismiss()
        self.acknowledged.emit()
        self.false_alarm.emit()

    def _tick(self) -> None:
        elapsed = time.monotonic() - self._since
        self.elapsed.setText(f"Alarme depuis {elapsed:.0f} s")
        if not self._escalated and elapsed >= ESCALATE_AFTER_S:
            self._escalated = True
            self.title.setText("RÉVEILLEZ-VOUS !!")
            if self._sound:
                sound.loop("siren", self._volume)
        self.update()

    def keyPressEvent(self, e: QtGui.QKeyEvent) -> None:
        if e.key() in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Space, Qt.Key_Escape):
            self._acknowledge()
        else:
            super().keyPressEvent(e)

    def closeEvent(self, e: QtGui.QCloseEvent) -> None:  # Alt+F4 vaut acquittement
        self._acknowledge()
        e.accept()

    def paintEvent(self, _e) -> None:
        p = QtGui.QPainter(self)
        speed = 9 if self._escalated else 5
        pulse = 0.5 + 0.5 * math.sin(time.monotonic() * speed)
        p.fillRect(self.rect(), QtGui.QColor(6, 4, 8, 215))
        red = qcolor(ALARM_RED)
        red.setAlphaF(0.20 + 0.25 * pulse)
        grad = QtGui.QRadialGradient(QtCore.QPointF(self.rect().center()),
                                     max(self.width(), self.height()) * 0.7)
        grad.setColorAt(0.0, QtGui.QColor(0, 0, 0, 0))
        grad.setColorAt(1.0, red)
        p.fillRect(self.rect(), grad)
        p.end()


class CountdownRing(QtWidgets.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(170, 170)
        self.fraction = 1.0
        self.text = ""

    def paintEvent(self, _e) -> None:
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        r = QtCore.QRectF(10, 10, self.width() - 20, self.height() - 20)
        p.setPen(QtGui.QPen(qcolor(BORDER), 10, Qt.SolidLine, Qt.RoundCap))
        p.drawEllipse(r)
        p.setPen(QtGui.QPen(qcolor(OK), 10, Qt.SolidLine, Qt.RoundCap))
        p.drawArc(r, 90 * 16, int(360 * 16 * self.fraction))
        font = QtGui.QFont("Segoe UI Variable Display")
        font.setPixelSize(44)
        font.setBold(True)
        p.setFont(font)
        p.setPen(qcolor(TEXT))
        p.drawText(r, Qt.AlignCenter, self.text)
        p.end()


class BreakDialog(QtWidgets.QDialog):
    """Pause guidée 20-20-20 : 20 s à regarder au loin."""

    DURATION_S = 20

    def __init__(self, parent=None):
        super().__init__(parent, Qt.Dialog | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setWindowTitle("Pause pour les yeux")
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        panel = QtWidgets.QFrame()
        style(panel, "QFrame {{ background: {bg}; border: 1px solid {bd}; border-radius: 22px; }}",
              bg=CARD, bd=BORDER)
        outer.addWidget(panel)
        lay = QtWidgets.QVBoxLayout(panel)
        lay.setContentsMargins(36, 30, 36, 26)
        lay.setSpacing(12)
        title = label("Pause pour les yeux", "pageTitle")
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet("border: none;")
        lay.addWidget(title)
        self.ring = CountdownRing()
        lay.addWidget(self.ring, 0, Qt.AlignHCenter)
        self.text = label("", wrap=True)
        self.text.setAlignment(Qt.AlignCenter)
        self.text.setStyleSheet("font-size: 15px; border: none;")
        self.text.setMinimumWidth(340)
        lay.addWidget(self.text)
        self.button = QtWidgets.QPushButton("Passer")
        self.button.setCursor(Qt.PointingHandCursor)
        self.button.clicked.connect(self.accept)
        lay.addWidget(self.button, 0, Qt.AlignHCenter)
        self._timer = QtCore.QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._start = 0.0

    def exec(self) -> int:  # noqa: A003 (API Qt)
        self._start = time.monotonic()
        self._timer.start(50)
        self._tick()
        return super().exec()

    def _tick(self) -> None:
        left = self.DURATION_S - (time.monotonic() - self._start)
        if left <= 0:
            self._timer.stop()
            self.ring.fraction = 0.0
            self.ring.text = "✓"
            self.text.setText("C'est fait. Vos yeux vous remercient !")
            self.button.setText("Fermer")
            sound.play("info")
            QtCore.QTimer.singleShot(2500, self.accept)
        else:
            self.ring.fraction = left / self.DURATION_S
            self.ring.text = f"{math.ceil(left)}"
            self.text.setText("Regardez un point éloigné d'au moins 6 mètres,\n"
                              "et clignez lentement des yeux.")
        self.ring.update()

    def reject(self) -> None:
        self._timer.stop()
        super().reject()

    def accept(self) -> None:
        self._timer.stop()
        super().accept()


class MiniWindow(QtWidgets.QWidget):
    """Petite fenêtre flottante, toujours visible, déplaçable à la souris."""

    open_requested = QtCore.Signal()
    toggle_requested = QtCore.Signal()
    closed = QtCore.Signal()
    moved = QtCore.Signal(int, int)

    def __init__(self, parent=None):
        super().__init__(parent, Qt.Window | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint
                         | Qt.Tool)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setWindowTitle("Fatigue Guard — mini")
        self.setFixedSize(330, 84)
        self._drag: QtCore.QPoint | None = None
        self._color = MUTED

        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(12, 10, 8, 10)
        lay.setSpacing(10)
        self.gauge = Gauge(minimum=60, thickness=0.11, show_caption=False)
        self.gauge.setFixedSize(62, 62)
        lay.addWidget(self.gauge)
        texts = QtWidgets.QVBoxLayout()
        texts.setSpacing(0)
        self.state = label("À l'arrêt")
        self.state.setStyleSheet("font-size: 15px; font-weight: 700;")
        self.detail = label("Surveillance à l'arrêt", "small")
        self.detail.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        texts.addStretch(1)
        texts.addWidget(self.state)
        texts.addWidget(self.detail)
        texts.addStretch(1)
        lay.addLayout(texts, 1)

        buttons = QtWidgets.QVBoxLayout()
        buttons.setSpacing(2)
        self.toggle_btn = self._small_button("play", "Démarrer la surveillance")
        self.toggle_btn.clicked.connect(self.toggle_requested)
        open_btn = self._small_button("openwin", "Ouvrir le tableau de bord")
        open_btn.clicked.connect(self.open_requested)
        close_btn = self._small_button("close", "Fermer la mini-fenêtre")
        close_btn.clicked.connect(self._close)
        top = QtWidgets.QHBoxLayout()
        top.setSpacing(0)
        top.addWidget(self.toggle_btn)
        top.addWidget(open_btn)
        top.addWidget(close_btn)
        buttons.addLayout(top)
        buttons.addStretch(1)
        lay.addLayout(buttons)

    @staticmethod
    def _small_button(icon: str, tip: str) -> QtWidgets.QPushButton:
        b = QtWidgets.QPushButton()
        b.setObjectName("ghost")
        b.setIcon(glyph_icon(icon, MUTED, 13))
        b.setFixedSize(28, 28)
        b.setToolTip(tip)
        b.setAccessibleName(tip)
        b.setCursor(Qt.PointingHandCursor)
        return b

    def set_running(self, running: bool) -> None:
        self.toggle_btn.setIcon(glyph_icon("pause" if running else "play", MUTED, 13))
        tip = "Arrêter la surveillance" if running else "Démarrer la surveillance"
        self.toggle_btn.setToolTip(tip)
        self.toggle_btn.setAccessibleName(tip)

    def show_state(self, state: str, detail: str, color: str, score: float | None) -> None:
        self.state.setText(state)
        style(self.state, "font-size: 15px; font-weight: 700; color: {fg};", fg=color)
        fm = self.detail.fontMetrics()
        self.detail.setText(fm.elidedText(detail, Qt.ElideRight, max(80, self.detail.width())))
        self.detail.setToolTip(detail)
        if score is None:
            self.gauge.set_idle("power")
        else:
            self.gauge.set_value(score, color)
        if color != self._color:
            self._color = color
            self.update()

    def _close(self) -> None:
        self.hide()
        self.closed.emit()

    def paintEvent(self, _e) -> None:
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        r = QtCore.QRectF(self.rect()).adjusted(1, 1, -1, -1)
        p.setBrush(qcolor(BG))
        border = qcolor(self._color)
        border.setAlphaF(0.6)
        p.setPen(QtGui.QPen(border, 1.5))
        p.drawRoundedRect(r, 18, 18)
        p.end()

    def mousePressEvent(self, e: QtGui.QMouseEvent) -> None:
        if e.button() == Qt.LeftButton:
            self._drag = e.globalPosition().toPoint() - self.frameGeometry().topLeft()

    def mouseMoveEvent(self, e: QtGui.QMouseEvent) -> None:
        if self._drag is not None and e.buttons() & Qt.LeftButton:
            self.move(e.globalPosition().toPoint() - self._drag)

    def mouseReleaseEvent(self, _e) -> None:
        if self._drag is not None:
            self._drag = None
            self.moved.emit(self.x(), self.y())

    def mouseDoubleClickEvent(self, _e) -> None:
        self.open_requested.emit()

    def place(self, pos: list[int] | None) -> None:
        """Position mémorisée si elle est encore visible, sinon en bas à droite."""
        if pos:
            point = QtCore.QPoint(*pos)
            if QtGui.QGuiApplication.screenAt(point + QtCore.QPoint(20, 20)):
                self.move(point)
                return
        area = QtGui.QGuiApplication.primaryScreen().availableGeometry()
        self.move(area.right() - self.width() - 24, area.bottom() - self.height() - 24)

