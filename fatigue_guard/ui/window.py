"""Fenêtre principale : navigation, liaison avec le moteur, zone de notification."""
from __future__ import annotations

import sys
import threading
import time
from datetime import datetime

import cv2
import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from .. import __version__
from .. import autostart as startup
from .. import settings as store
from .. import storage
from ..analyzer import ABSENT, ATTENTIF, CALIBRATION, DISTRAIT, FATIGUE, SOMNOLENT
from ..config import APP_NAME, DEFAULT_PORT, PROFILES
from ..engine import Engine
from ..features import FACE_OVAL, LEFT_EYE_LOOP, LIPS_LOOP, RIGHT_EYE_LOOP
from ..learning import eyes as personal_eyes
from ..learning.tuning import all_tunings
from ..learning.tuning import describe as describe_learning
from ..learning.tuning import describe_portraits
from ..server import StatusServer
from .onboarding import Onboarding
from .overlays import AlarmOverlay, BreakDialog, MiniWindow
from .pages import DetailsPage, HistoryPage, HomePage, SettingsPage
from .theme import (ACCENT, DANGER, MUTED, STATE_COLORS, VIOLET, WARN, apply_theme, glyph_icon,
                    make_icon, qcolor, style)
from .widgets import fmt_duration, label

SLEEP_KINDS = ("microsleep", "sleep_posture", "sleep_lost", "drowsy", "nodding")
NO_FEEDBACK_KINDS = ("break",)          # rappels, pas des détections : rien à juger
REPORT_MIN_SESSION_S = 600              # ressenti demandé après 10 min de surveillance
AWAKE_S = 3.0                           # yeux rouverts si longtemps : l'alarme s'arrête seule
AWAKE_EYE_OPEN = 0.6                    # ouverture minimale des yeux pour « rouverts »
FEEDBACK_KEPT = 200                     # alertes encore « jugeables » gardées en mémoire
NOTIFY_MIN_LEVEL = {"toutes": 0, "importantes": 1, "alarmes": 2}
LEVEL_RANK = {"info": 0, "warn": 1, "alarm": 2}

TITLES = {
    ATTENTIF: "Vous êtes attentif",
    DISTRAIT: "Attention distraite",
    FATIGUE: "Signes de fatigue",
    SOMNOLENT: "Vous vous endormez !",
    ABSENT: "Visage non détecté",
}


def _bgr(token: str) -> tuple[int, int, int]:
    color = qcolor(token)
    return color.blue(), color.green(), color.red()


def describe(snap, profile_label: str) -> dict:
    """Ce que l'accueil doit dire de cet instant, en phrases simples."""
    color = STATE_COLORS.get(snap.state, ACCENT)
    meta = f"Session {fmt_duration(snap.session_s)} · {profile_label}"
    if snap.state == CALIBRATION:
        return {"calibrating": True, "score": None, "pill": "Calibration", "color": color,
                "title": "Calibration…",
                "sentence": "Regardez l'écran normalement, comme d'habitude — "
                            f"{snap.calibration * 100:.0f} %",
                "meta": "Les seuils s'adaptent à votre visage, à votre caméra et à votre éclairage."}
    if snap.state == ATTENTIF:
        sentence = "Tout va bien. Continuez ainsi."
    elif snap.state == ABSENT:
        sentence = "Placez-vous face à la caméra, le visage bien éclairé."
    else:
        sentence = snap.reason or snap.state_label
    return {"calibrating": False, "score": None if snap.state == ABSENT else snap.vigilance,
            "pill": snap.state_label, "color": color,
            "title": TITLES.get(snap.state, snap.state_label), "sentence": sentence, "meta": meta}


class NavButton(QtWidgets.QPushButton):
    def __init__(self, icon: str, text: str, parent=None):
        super().__init__(f"   {text}", parent)
        self.setObjectName("nav")
        self.setCheckable(True)
        self.setCursor(Qt.PointingHandCursor)
        self._icon = icon
        self.setIconSize(QtCore.QSize(18, 18))
        self.toggled.connect(self._restyle)
        self._restyle(False)

    def _restyle(self, on: bool) -> None:
        self.setIcon(glyph_icon(self._icon, ACCENT if on else MUTED, 18))


class MainWindow(QtWidgets.QMainWindow):
    frame_ready = QtCore.Signal()
    engine_error = QtCore.Signal(str)
    engine_status = QtCore.Signal(str)
    camera_event = QtCore.Signal(str, str)
    remote_command = QtCore.Signal(str)

    def __init__(self, settings: store.Settings | None = None, port: int = DEFAULT_PORT, *,
                 sound_allowed: bool = True, persist: bool = True):
        super().__init__()
        self.settings = settings or store.Settings()
        self._persist = persist
        self._sound_allowed = sound_allowed
        self.setWindowTitle(APP_NAME)
        self.setWindowIcon(make_icon())
        self.setMinimumSize(1100, 620)
        # Taille confortable, mais jamais plus grande que l'écran (zoom 150 % sur un
        # écran 1080p : il ne reste qu'environ 1280 × 680 points utilisables).
        area = QtGui.QGuiApplication.primaryScreen().availableGeometry()
        self.resize(min(1240, int(area.width() * 0.94)), min(780, int(area.height() * 0.94)))

        self._pending = None
        self._pending_alerts: list = []
        self._pending_lock = threading.Lock()
        self._scheduled = False
        self._last_plot = 0.0
        self._tray_state: str | None = "init"
        self._quitting = False
        self._tray_hint_shown = False
        self._paused_until: float | None = None
        self._video_placeholder = False
        self._last_tray_kind = ""
        self._port = port if port != DEFAULT_PORT else None
        # Retours sur les alertes : clé affichée -> (alerte, profil au moment de l'alerte).
        self._feedback_seq = 0
        self._feedback_items: dict[int, tuple] = {}
        self._alarm_key: int | None = None
        self._alarm_test = False
        self._awake_since: float | None = None
        self._people_refresh = 0.0
        self._people: list[dict] = []
        self._report_session: int | None = None

        s = self.settings
        self.engine = Engine(s.profile, s.camera, sound_enabled=s.sound and sound_allowed,
                             use_phone=s.detect_phone,
                             on_update=self._on_engine_update,
                             on_error=self.engine_error.emit,
                             on_status=self.engine_status.emit,
                             on_camera=self.camera_event.emit)
        self.engine.volume = s.volume
        self.engine.use_portrait = s.learn_portrait
        self.engine.diagnostic = s.diagnostic_log
        if s.learn_feedback:
            self.engine.set_tunings(all_tunings())
        self.frame_ready.connect(self._consume, Qt.QueuedConnection)
        self.engine_error.connect(self._on_error)
        self.engine_status.connect(self._on_status)
        self.camera_event.connect(self._on_camera, Qt.QueuedConnection)
        self.remote_command.connect(self._on_remote)

        self._build_ui()
        self._build_tray()
        self.alarm = AlarmOverlay()
        self.alarm.pause_requested.connect(lambda: self.pause())
        self.alarm.false_alarm.connect(self._alarm_was_false)
        self.mini = MiniWindow()
        self.mini.open_requested.connect(self.show_window)
        self.mini.toggle_requested.connect(self.toggle)
        self.mini.closed.connect(lambda: self._setting_changed("mini_window", False, sync=True))
        self.mini.moved.connect(lambda x, y: self._setting_changed("mini_pos", [x, y]))

        self._resume_timer = QtCore.QTimer(self, singleShot=True)
        self._resume_timer.timeout.connect(self.start)
        self._quality_notified: set[str] = set()   # une notification par problème et par session

        self.server = StatusServer(self.status, port, on_command=self.remote_command.emit)
        if not self.server.start():
            self.home.banner.show_message(
                f"Le port {port} est déjà utilisé : les extensions VS Code et navigateur ne "
                "pourront pas se connecter.", "warning", WARN)

        self._watch = QtCore.QTimer(self)
        self._watch.timeout.connect(self._watchdog)
        self._watch.start(250)
        # « Comme Windows » : le thème suit le système, même quand il change en cours de route.
        QtGui.QGuiApplication.styleHints().colorSchemeChanged.connect(self._system_scheme_changed)
        self._show_idle()
        if s.mini_window:
            self._show_mini()

    # ================================================================= UI
    def _build_ui(self) -> None:
        root = QtWidgets.QWidget()
        self.setCentralWidget(root)
        outer = QtWidgets.QHBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # ---- barre latérale
        side = QtWidgets.QWidget()
        side.setObjectName("sidebar")
        side.setFixedWidth(204)
        sl = QtWidgets.QVBoxLayout(side)
        sl.setContentsMargins(16, 22, 16, 18)
        sl.setSpacing(4)
        brand = QtWidgets.QHBoxLayout()
        brand.setSpacing(10)
        logo = QtWidgets.QLabel()
        logo.setPixmap(make_icon().pixmap(34, 34))
        brand.addWidget(logo)
        names = QtWidgets.QVBoxLayout()
        names.setSpacing(0)
        names.addWidget(label(APP_NAME, "appName"))
        names.addWidget(label("Vigilance au quotidien", "faint"))
        brand.addLayout(names, 1)
        sl.addLayout(brand)
        sl.addSpacing(26)

        self.stack = QtWidgets.QStackedWidget()
        self.home = HomePage()
        self.details = DetailsPage()
        self.history = HistoryPage()
        self.settings_page = SettingsPage(startup.supported())
        self.nav_group = QtWidgets.QButtonGroup(self)
        self.nav_buttons: list[NavButton] = []
        for i, (icon, text, page) in enumerate((
                ("home", "Accueil", self.home), ("details", "Détails", self.details),
                ("history", "Historique", self.history), ("settings", "Réglages",
                                                           self.settings_page))):
            self.stack.addWidget(page)
            btn = NavButton(icon, text)
            btn.setToolTip(f"{text} (Ctrl+{i + 1})")
            btn.clicked.connect(lambda _=False, k=i: self.go(k))
            self.nav_group.addButton(btn, i)
            self.nav_buttons.append(btn)
            sl.addWidget(btn)
            QtGui.QShortcut(QtGui.QKeySequence(f"Ctrl+{i + 1}"), self, lambda k=i: self.go(k))
        sl.addStretch(1)

        status = QtWidgets.QFrame()
        status.setObjectName("card")
        st = QtWidgets.QVBoxLayout(status)
        st.setContentsMargins(14, 12, 14, 12)
        st.setSpacing(2)
        self.side_state = label("", "rowTitle")
        st.addWidget(self.side_state)
        self.side_detail = label("", "faint", wrap=True)
        st.addWidget(self.side_detail)
        sl.addWidget(status)
        sl.addSpacing(8)
        self.privacy = label("", "faint")
        sl.addWidget(self.privacy)
        sl.addWidget(label(f"Version {__version__}", "faint"))
        outer.addWidget(side)
        outer.addWidget(self.stack, 1)
        self.nav_buttons[0].setChecked(True)

        # ---- liaisons
        h = self.home
        h.toggle_clicked.connect(self.toggle)
        h.pause_clicked.connect(lambda: self.pause())
        h.recalibrate_clicked.connect(self._recalibrate)
        h.video_toggled.connect(lambda on: self._setting_changed("show_video", on, sync=True))
        h.mini_clicked.connect(self._toggle_mini)
        h.see_alerts.connect(lambda: self.go(1))
        h.banner.action.connect(self._banner_action)
        h.set_video_visible(self.settings.show_video)
        sp = self.settings_page
        sp.load(self.settings, startup.current() is not None if startup.supported() else False)
        sp.changed.connect(self._setting_changed)
        sp.autostart_changed.connect(self._set_autostart)
        sp.test_alarm.connect(self._test_alarm)
        sp.wizard_requested.connect(self.run_wizard)
        sp.forget_requested.connect(self._forget_learning)
        pp = self.home.people
        pp.toggled.connect(lambda i, on: self.engine.set_person(i, enabled=on))
        pp.selected.connect(lambda i: self.engine.set_person(i, primary=True))
        pp.renamed.connect(lambda i, name: self.engine.set_person(i, name=name))
        sp.eyes_delete_requested.connect(self._delete_eye_images)
        self.home.feed.feedback.connect(self._on_feedback)
        self.details.feed.feedback.connect(self._on_feedback)
        self.home.report.answered.connect(self._on_self_report)
        self._refresh_learning()

    def _recalibrate(self) -> None:
        self.engine.diagnostic_event("recalibrage demandé")
        self.engine.recalibrate()

    def _test_alarm(self) -> None:
        self._raise_alarm("Ceci est un test : voici ce qui s'affichera si vous vous endormez.",
                          test=True)

    def _system_scheme_changed(self, *_args) -> None:
        if self.settings.theme == "systeme":
            apply_theme("systeme")

    # ============================================================ assistant
    def run_wizard(self) -> bool:
        """Assistant de démarrage. Vrai s'il a été mené jusqu'au bout."""
        wizard = Onboarding(self.settings, autostart_supported=startup.supported(),
                            autostart_on=self._autostart_on(), camera_busy=self._starting(),
                            parent=self if self.isVisible() else None)
        wizard.theme_preview.connect(apply_theme)
        wizard.test_alarm.connect(self._test_alarm)
        accepted = wizard.exec() == QtWidgets.QDialog.Accepted
        values = wizard.values()
        wizard.deleteLater()
        if accepted:
            for key in ("profile", "camera", "theme", "sound", "volume", "fullscreen_alarm",
                        "mini_window"):
                self._setting_changed(key, values[key])
            if values["autostart"] != self._autostart_on():
                self._set_autostart(values["autostart"])
        else:
            apply_theme(self.settings.theme)  # annule l'aperçu
        # Même passé, l'assistant ne revient pas tout seul : il reste dans les Réglages.
        self._setting_changed("onboarded", True)
        self.settings_page.load(self.settings, self._autostart_on())
        if accepted and values["start_now"] and not self._starting():
            self.go(0)
            self.start()
        return accepted

    def go(self, index: int) -> None:
        self.stack.setCurrentIndex(index)
        self.nav_buttons[index].setChecked(True)
        if self.stack.currentWidget() is self.history:
            self.history.refresh()

    def _build_tray(self) -> None:
        self.tray = QtWidgets.QSystemTrayIcon(make_icon(MUTED), self)
        self.tray.setToolTip(APP_NAME)
        menu = QtWidgets.QMenu()
        menu.addAction("Afficher le tableau de bord", self.show_window)
        self.tray_toggle = menu.addAction("Démarrer la surveillance", self.toggle)
        self.tray_pause = menu.addAction(f"Pause {self.settings.pause_min} min",
                                         lambda: self.pause())
        menu.addAction("Pause pour les yeux (20 s)", self.eye_break)
        menu.addSeparator()
        self.tray_mini = menu.addAction("Mini-fenêtre flottante")
        self.tray_mini.setCheckable(True)
        self.tray_mini.setChecked(self.settings.mini_window)
        self.tray_mini.toggled.connect(
            lambda on: self._setting_changed("mini_window", on, sync=True))
        if startup.supported():
            self.autostart_action = menu.addAction("Démarrer avec Windows")
            self.autostart_action.setCheckable(True)
            self.autostart_action.setChecked(startup.current() is not None)
            self.autostart_action.toggled.connect(self._set_autostart)
        menu.addSeparator()
        menu.addAction("Quitter", self.quit)
        self.tray.setContextMenu(menu)
        self.tray.activated.connect(
            lambda reason: self.show_window()
            if reason in (QtWidgets.QSystemTrayIcon.Trigger, QtWidgets.QSystemTrayIcon.DoubleClick)
            else None)
        self.tray.messageClicked.connect(self._tray_message_clicked)
        self.tray.show()

    # ============================================================ réglages
    def _profile_label(self) -> str:
        return f"Profil {PROFILES[self.settings.profile].label}"

    def _camera_label(self) -> str:
        c = self.settings.camera
        return "Caméra intégrée" if c == 0 else f"Caméra {c}"

    def _setting_changed(self, key: str, value, sync: bool = False) -> None:
        if getattr(self.settings, key) == value:
            return
        setattr(self.settings, key, value)
        if self._persist:
            store.save(self.settings)
        if key == "profile":
            self.engine.set_profile(value)
            if not self._starting():
                self.engine.profile = PROFILES[value]
                self._show_idle()
            if startup.supported() and startup.current() is not None:
                self._set_autostart(True)  # garde le même profil au prochain démarrage
        elif key == "camera":
            self.engine.camera = value
            if not self._starting():
                self._show_idle()
        elif key == "sound":
            self.engine.sound_enabled = value and self._sound_allowed
        elif key == "volume":
            self.engine.volume = value
        elif key == "detect_phone":
            self.engine.use_phone = value
        elif key == "learn_feedback":
            self._refresh_learning()
            if not value:
                self.home.report.hide()
        elif key == "mode":
            if value == "supervision" and self.isVisible():
                QtWidgets.QMessageBox.information(
                    self, "Plusieurs personnes",
                    "Fatigue Guard va suivre chaque visage visible par la caméra.\n\n"
                    "Informez les personnes filmées et obtenez leur accord : au travail, à "
                    "l'école ou en examen, la surveillance par caméra est encadrée par la loi "
                    "(RGPD en Europe).\n\nAucune image n'est enregistrée ; les personnes ne "
                    "sont pas reconnues d'une session à l'autre.\n\nPris en compte au "
                    "prochain démarrage de la surveillance.")
        elif key == "diagnostic_log":
            self.engine.diagnostic = value       # pris en compte dès l'image suivante
        elif key == "learn_portrait":
            self.engine.use_portrait = value     # pris en compte à la prochaine session
            self._refresh_learning()
        elif key == "show_video":
            self.home.set_video_visible(value)
            self._video_placeholder = False
            if not self._starting():
                self._show_idle()
        elif key == "mini_window":
            if value:
                self._show_mini()
            else:
                self.mini.hide()
            self.tray_mini.blockSignals(True)
            self.tray_mini.setChecked(value)
            self.tray_mini.blockSignals(False)
        elif key == "pause_min":
            self.tray_pause.setText(f"Pause {value} min")
        elif key == "theme":
            apply_theme(value)
        if sync:
            self.settings_page.load(self.settings, self._autostart_on())

    def _autostart_on(self) -> bool:
        return startup.supported() and startup.current() is not None

    def _set_autostart(self, on: bool) -> None:
        try:
            if on:
                startup.enable(self.settings.profile, port=self._port)
            else:
                startup.disable()
        except OSError as exc:
            self.tray.showMessage(APP_NAME, f"Réglage impossible : {exc}",
                                  QtWidgets.QSystemTrayIcon.Warning, 5000)
        actual = self._autostart_on()
        if hasattr(self, "autostart_action"):
            self.autostart_action.blockSignals(True)
            self.autostart_action.setChecked(actual)
            self.autostart_action.blockSignals(False)
        self.settings_page.autostart.blockSignals(True)
        self.settings_page.autostart.setChecked(actual)
        self.settings_page.autostart.blockSignals(False)

    def _toggle_mini(self) -> None:
        self._setting_changed("mini_window", not self.mini.isVisible(), sync=True)

    def _show_mini(self) -> None:
        self.mini.place(self.settings.mini_pos)
        self.mini.show()
        self._refresh_mini_idle()

    # ============================================================ contrôle
    def show_window(self) -> None:
        self.showNormal()
        self.raise_()
        self.activateWindow()

    def toggle(self) -> None:
        if self._starting():
            self.stop()
        else:
            self.start()

    def _starting(self) -> bool:
        t = self.engine._thread
        return bool(t and t.is_alive())

    def start(self) -> None:
        self._resume_timer.stop()
        self._paused_until = None
        if self._starting():
            return
        self.engine.camera = self.settings.camera
        self.engine.mode = self.settings.mode
        self.home.people.set_people([])
        self.home.people.setVisible(self.settings.mode == "supervision")
        self._people_refresh = 0.0
        self.home.report.hide()          # la question portait sur la session précédente
        self._report_session = None
        self.details.reset()
        # Les alertes affichées sont celles de la session en cours : celles d'avant
        # restent dans l'Historique (constaté : « 5 bâillements » d'une session
        # passée s'affichait au début d'une nouvelle, compteur à 0).
        self.home.feed.clear()
        self._feedback_items.clear()
        self.home.reset_quality()
        self.home.set_camera("ok", "")
        self._quality_notified.clear()
        self._video_placeholder = False
        self.home.set_starting("Préparation de la caméra et du modèle de visage.")
        if self.settings.show_video:
            self.home.video.set_message("Démarrage…", "Ouverture de la caméra.", "camera")
        self._set_running_ui(True)
        self.engine.start()

    def stop(self) -> None:
        self._resume_timer.stop()
        self._paused_until = None
        self._halt()
        self._show_idle()

    def pause(self, minutes: int | None = None) -> None:
        """Arrête la surveillance et la relance seule au bout de `minutes`."""
        minutes = minutes or self.settings.pause_min
        self._halt()
        self._paused_until = time.time() + minutes * 60
        self._resume_timer.start(minutes * 60 * 1000)
        self._show_idle()

    def _halt(self) -> None:
        self.alarm.dismiss()
        self.engine.stop(wait=True)
        self.home.set_camera("ok", "")
        with self._pending_lock:
            self._pending = None
        self._set_running_ui(False)
        self._refresh_learning()        # le portrait vient peut-être de s'enrichir
        self._offer_self_report()

    def _offer_self_report(self) -> None:
        """Après une vraie session, demande (facultatif) comment on se sentait."""
        sid, self.engine.last_session_id = self.engine.last_session_id, None
        if (sid is not None and self.settings.learn_feedback
                and self.engine.last_session_s >= REPORT_MIN_SESSION_S):
            self._report_session = sid
            self.home.report.show()

    def _on_self_report(self, kss: int) -> None:
        if self._report_session is None:
            return
        storage.add_self_report(self._report_session, kss)
        self._report_session = None
        self._refresh_learning()

    # ======================================================== apprentissage
    def _refresh_learning(self) -> None:
        """Recalcule les ajustements appris et les applique au moteur."""
        on = self.settings.learn_feedback
        self.engine.set_tunings(all_tunings() if on else {})
        lines = describe_learning() if on else []
        if self.settings.learn_portrait:
            lines += describe_portraits()
        lines += personal_eyes.describe()
        self.settings_page.set_learning(lines)
        has_images = bool(personal_eyes.sessions()) or (
            personal_eyes.PERSONAL_DIR / personal_eyes.HEAD_FILE).exists()
        self.settings_page.set_eye_images(has_images)
        # Toujours vrai : si vous avez collecté des images d'yeux, on le dit.
        self.privacy.setText("Traitement 100 % local.\nImages d'yeux : sur ce PC (option)."
                             if has_images else "Traitement 100 % local.\nAucune image enregistrée.")

    def _delete_eye_images(self) -> None:
        personal_eyes.delete_all()       # le modèle général reprend à la prochaine session
        self._refresh_learning()

    def _on_feedback(self, key: int, verdict: bool) -> None:
        item = self._feedback_items.pop(key, None)
        if item is None:
            return
        alert, profile_key = item
        storage.add_feedback(profile_key, alert.kind, alert.level, verdict, alert.data)
        # Daté à l'instant de l'alerte : le retour se cale exactement sur les mesures.
        self.engine.diagnostic_event(
            f"retour {'« c était juste »' if verdict else '« fausse alerte »'} : {alert.kind} "
            f"— {alert.message}", at=alert.t or None)
        before = self.engine.tunings.get(profile_key, {})
        self._refresh_learning()
        changed = self.engine.tunings.get(profile_key, {}) != before
        text = ("Noté : Fatigue Guard s'ajuste" if changed and not verdict
                else "Noté, merci" if verdict else "Noté")
        self.home.feed.mark(key, text)
        self.details.feed.mark(key, text)

    def _alarm_was_false(self) -> None:
        key, self._alarm_key = self._alarm_key, None
        if key is not None:
            self._on_feedback(key, False)

    def _forget_learning(self) -> None:
        storage.clear_learning()
        self._refresh_learning()

    def eye_break(self) -> None:
        BreakDialog(self if self.isVisible() else None).exec()

    def _set_running_ui(self, running: bool) -> None:
        self.tray_toggle.setText("Arrêter la surveillance" if running
                                 else "Reprendre la surveillance" if self._paused_until
                                 else "Démarrer la surveillance")
        self.tray_pause.setEnabled(running)
        self.settings_page.set_running(running)
        self.mini.set_running(running)

    def _show_idle(self) -> None:
        """Accueil, barre latérale, plateau et mini-fenêtre quand rien ne tourne."""
        if self._paused_until:
            at = datetime.fromtimestamp(self._paused_until).strftime("%H:%M")
            self.home.set_paused(at, self._profile_label())
            self.home.video.set_message("En pause", f"Reprise à {at}.", "coffee")
            self.side_state.setText("● En pause")
            style(self.side_state, "color: {fg};", fg=VIOLET)
            self.side_detail.setText(f"Reprise automatique à {at}")
            self.tray.setToolTip(f"{APP_NAME} — en pause jusqu'à {at}")
        else:
            self.home.set_idle(self._profile_label(), self._camera_label())
            if self.settings.show_video:
                self.home.video.set_message("Caméra éteinte",
                                            "Elle s'allume quand la surveillance démarre.")
            else:
                self.home.video.set_message("Vidéo masquée",
                                            "Mode discret : l'image de la caméra n'est jamais "
                                            "affichée.", "eye_off")
            self.side_state.setText("● À l'arrêt")
            style(self.side_state, "color: {fg};", fg=MUTED)
            self.side_detail.setText(PROFILES[self.settings.profile].label)
            self.tray.setToolTip(f"{APP_NAME} — à l'arrêt")
        self.home.set_quality(None)
        self._set_running_ui(False)
        self._set_tray(None)
        self._refresh_mini_idle()

    def _refresh_mini_idle(self) -> None:
        if self._starting():
            return
        if self._paused_until:
            at = datetime.fromtimestamp(self._paused_until).strftime("%H:%M")
            self.mini.show_state("En pause", f"Reprise à {at}", VIOLET, None)
        else:
            self.mini.show_state("À l'arrêt", "Cliquez sur ▶ pour démarrer", MUTED, None)

    def status(self) -> dict:
        """État publié aux extensions (serveur local)."""
        data = self.engine.status()
        data["paused_until"] = self._paused_until
        return data

    def _on_remote(self, command: str) -> None:
        if command == "show":
            self.show_window()
        elif command == "start":
            self.start()
        elif command == "stop":
            self.stop()
        elif command == "quit":
            self.quit()
        elif command == "recalibrate":
            self.engine.recalibrate()

    # ================================================== flux moteur -> UI
    def _on_engine_update(self, frame, snap, face) -> None:
        """Appelé depuis le thread moteur : on ne garde que la dernière image."""
        with self._pending_lock:
            self._pending = (frame, snap, face)
            self._pending_alerts.extend(snap.alerts)
            if self._scheduled:
                return
            self._scheduled = True
        self.frame_ready.emit()

    def _consume(self) -> None:
        with self._pending_lock:
            item, self._pending = self._pending, None
            alerts, self._pending_alerts = self._pending_alerts, []
            self._scheduled = False
        if item is None or not self._starting():
            return
        frame, snap, face = item
        color = STATE_COLORS.get(snap.state, ACCENT)
        view = describe(snap, self._profile_label())

        if self.engine.mode == "supervision":
            self._people = self.engine.people_status()
            now_ui = time.monotonic()
            if now_ui - self._people_refresh >= 0.5:
                self._people_refresh = now_ui
                self.home.people.set_people(self._people)
        else:
            self._people = []
        home_visible = (self.isVisible() and not self.isMinimized()
                        and self.stack.currentWidget() is self.home)
        if home_visible:
            if self.settings.show_video:
                if face is not None and self.settings.show_landmarks:
                    self._draw_overlay(frame, face, snap, color)
                if self.engine.mode == "supervision":
                    self._draw_people(frame)
                self.home.video.set_frame(frame)
            elif not self._video_placeholder:
                self._video_placeholder = True
                self.home.video.set_message(
                    "Vidéo masquée", "Mode discret : l'analyse continue, l'image n'est pas "
                    "affichée.", "eye_off")
            self.home.video.set_border(color)
        self.home.show_snapshot(snap, view)
        self.details.show_snapshot(snap)
        issue = self.engine.quality.issue
        self.home.set_quality(issue)
        if issue and issue.code not in self._quality_notified:
            self._quality_notified.add(issue.code)
            if not self.isVisible() or self.isMinimized():
                self.tray.showMessage(f"{APP_NAME} — {issue.title}", issue.advice,
                                      QtWidgets.QSystemTrayIcon.Information, 8000)

        now = time.monotonic()
        if now - self._last_plot >= 0.2:
            self._last_plot = now
            self.details.spark.push(vigilance=snap.vigilance, yeux=snap.eye_open * 100)

        for alert in alerts:
            self._add_alert(alert)
        self._check_awake(snap)
        self._set_tray(snap.state)
        self.side_state.setText(f"● {view['pill']}")
        style(self.side_state, "color: {fg};", fg=color)
        mode = ("CNN personnel + MediaPipe" if self.engine.cnn_personal
                else "CNN + MediaPipe" if self.engine.cnn_active else "MediaPipe")
        self.side_detail.setText(f"{self.engine.fps:.0f} images/s · {mode}")
        image = issue.title.lower() if issue else "image correcte"
        self.details.footer.setText(
            f"{self.engine.fps:.0f} images/s · {mode} · {image} · {self._profile_label()}")
        if self.mini.isVisible():
            self.mini.show_state(view["pill"], view["sentence"], color, view["score"])

    def _draw_people(self, frame) -> None:
        """Supervision : un cadre par personne, à la couleur de son état, avec son nom."""
        for p in self._people:
            if not p["present"]:
                continue
            x, y, w, h = (int(v) for v in p["box"])
            col = _bgr(STATE_COLORS.get(p["state"], ACCENT) if p["enabled"] else MUTED)
            cv2.rectangle(frame, (x, y), (x + w, y + h), col, 3 if p["primary"] else 2, cv2.LINE_AA)
            cv2.putText(frame, p["name"], (x, max(14, y - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, col, 1, cv2.LINE_AA)

    def _draw_overlay(self, frame, face, snap, color: str) -> None:
        h, w = frame.shape[:2]
        pts = np.empty((face.landmarks.shape[0], 2), dtype=np.int32)
        pts[:, 0] = face.landmarks[:, 0] * w
        pts[:, 1] = face.landmarks[:, 1] * h
        main = _bgr(color)
        dots = frame.copy()
        for x, y in pts[::2]:
            cv2.circle(dots, (int(x), int(y)), 1, main, -1, cv2.LINE_AA)
        cv2.addWeighted(dots, 0.35, frame, 0.65, 0, frame)
        cv2.polylines(frame, [pts[list(FACE_OVAL)]], True, main, 1, cv2.LINE_AA)
        eye_color = _bgr(DANGER) if snap.eyes_closed_s > 0.3 else _bgr(VIOLET)
        for loop in (LEFT_EYE_LOOP, RIGHT_EYE_LOOP):
            cv2.polylines(frame, [pts[list(loop)]], True, eye_color, 2, cv2.LINE_AA)
        mouth_color = _bgr(WARN) if snap.mouth_open > 0.55 else main
        cv2.polylines(frame, [pts[list(LIPS_LOOP)]], True, mouth_color, 1, cv2.LINE_AA)

    def _add_alert(self, alert) -> None:
        stamp = datetime.now().strftime("%H:%M:%S")
        key = None
        if self.settings.learn_feedback and alert.kind not in NO_FEEDBACK_KINDS:
            self._feedback_seq += 1
            key = self._feedback_seq
            self._feedback_items[key] = (alert, self.engine.profile.key)
            while len(self._feedback_items) > FEEDBACK_KEPT:
                self._feedback_items.pop(next(iter(self._feedback_items)))
        self.home.add_alert(stamp, alert.message, alert.level, key)
        self.details.add_alert(stamp, alert.message, alert.level, key)

        if alert.kind == "break":
            self.home.banner.show_message(alert.message, "coffee", ACCENT,
                                          "Pause guidée de 20 s")
        overlay = False
        supervising = self.engine.mode == "supervision"
        if alert.level == "alarm":
            if supervising and alert.kind in SLEEP_KINDS:
                # C'est quelqu'un d'autre qui s'endort : on alerte le surveillant
                # (son, vidéo qui clignote, notification), sans lui couvrir l'écran.
                self.home.video.flash_alarm(alert.message.split(" — ")[0].upper())
                self.tray.showMessage(APP_NAME, alert.message,
                                      QtWidgets.QSystemTrayIcon.Critical, 8000)
                overlay = True               # notification déjà envoyée
            elif alert.kind in SLEEP_KINDS and self.settings.fullscreen_alarm:
                if not self.alarm.isVisible():
                    self._alarm_key = key
                self._raise_alarm(alert.message, ask_feedback=self._alarm_key is not None)
                overlay = True
            else:
                self.home.video.flash_alarm("ATTENTION !")
            QtWidgets.QApplication.alert(self, 3000)

        hidden = not self.isVisible() or self.isMinimized() or not self.isActiveWindow()
        wanted = LEVEL_RANK.get(alert.level, 0) >= NOTIFY_MIN_LEVEL[self.settings.notify]
        if hidden and wanted and not overlay:
            icon = {"alarm": QtWidgets.QSystemTrayIcon.Critical,
                    "warn": QtWidgets.QSystemTrayIcon.Warning}.get(
                alert.level, QtWidgets.QSystemTrayIcon.Information)
            self._last_tray_kind = alert.kind
            self.tray.showMessage(APP_NAME, alert.message, icon, 6000)

    def _raise_alarm(self, message: str, ask_feedback: bool = False, test: bool = False) -> None:
        if not self.alarm.isVisible():
            self._alarm_test = test
            self._awake_since = None
        self.alarm.raise_alarm(message, sound_on=self.settings.sound and self._sound_allowed,
                               volume=self.settings.volume, pause_min=self.settings.pause_min,
                               ask_feedback=ask_feedback,
                               auto_stop=self.settings.alarm_auto_stop and not self._alarm_test)

    def _check_awake(self, snap) -> None:
        """Arrête l'alarme quand la personne s'est réveillée : yeux rouverts AWAKE_S secondes.

        Visage présent, plus aucun signe d'endormissement en cours, yeux ouverts
        (ou invisibles derrière des lunettes, la tête alors seule juge). Un
        battement de paupières ne suffit pas ; si les yeux se referment ensuite,
        l'analyse redonne l'alarme dans les 2,5 s.
        """
        if (not self.alarm.isVisible() or self._alarm_test
                or not self.settings.alarm_auto_stop):
            self._awake_since = None
            return
        awake = (snap.face_present and not snap.alarm and snap.eyes_closed_s == 0.0
                 and (snap.eyes_hidden or snap.eye_open >= AWAKE_EYE_OPEN))
        now = time.monotonic()
        if not awake:
            self._awake_since = None
            self.alarm.set_awake_progress(None)
            return
        if self._awake_since is None:
            self._awake_since = now
        held = now - self._awake_since
        self.alarm.set_awake_progress(min(1.0, held / AWAKE_S))
        if held >= AWAKE_S:
            self._awake_since = None
            self.alarm.dismiss()
            self.engine.diagnostic_event("alarme arrêtée au réveil (yeux rouverts)")
            text = "Réveil constaté : l'alarme s'est arrêtée. Faites une vraie pause."
            self.home.banner.show_message(text, "coffee", WARN)
            self.tray.showMessage(APP_NAME, text, QtWidgets.QSystemTrayIcon.Warning, 6000)

    def _banner_action(self) -> None:
        self.eye_break()

    def _tray_message_clicked(self) -> None:
        if self._last_tray_kind == "break":
            self.eye_break()
        else:
            self.show_window()

    def _set_tray(self, state: str | None) -> None:
        if state == self._tray_state:
            return
        self._tray_state = state
        color = STATE_COLORS.get(state, MUTED) if state else (VIOLET if self._paused_until
                                                              else MUTED)
        self.tray.setIcon(make_icon(color))
        if state:
            self.tray.setToolTip(f"{APP_NAME} — {self.engine.latest.state_label}")

    def _on_camera(self, state: str, message: str) -> None:
        """Caméra perdue, masquée ou retrouvée : prévenir partout, fenêtre cachée ou non."""
        if not self._starting():
            return                      # message arrivé après l'arrêt : sans objet
        self.home.set_camera(state, message)
        if state == "ok":
            self.tray.showMessage(APP_NAME, message, QtWidgets.QSystemTrayIcon.Information, 4000)
            self._tray_state = "init"   # l'icône reprendra l'état réel à la prochaine image
            return
        label_ = "Caméra masquée" if state == "blocked" else "Caméra perdue"
        self.side_state.setText(f"● {label_}")
        style(self.side_state, "color: {fg};", fg=DANGER)
        self.side_detail.setText("Surveillance interrompue")
        self.tray.setIcon(make_icon(DANGER))
        self.tray.setToolTip(f"{APP_NAME} — {label_.lower()}, surveillance interrompue")
        self._tray_state = "camera"
        self.mini.show_state(label_, "Surveillance interrompue", DANGER, None)
        if self.settings.show_video:
            self.home.video.set_message(label_, message, "camera")
        # Toujours une notification : la personne croit peut-être être protégée.
        self.tray.showMessage(f"{APP_NAME} — {label_}", message,
                              QtWidgets.QSystemTrayIcon.Warning, 10000)

    def _on_error(self, message: str) -> None:
        self.tray.showMessage(f"{APP_NAME} — surveillance arrêtée", message,
                              QtWidgets.QSystemTrayIcon.Critical, 10000)
        self.home.set_camera("ok", "")
        self._set_running_ui(False)
        self.home.set_error(message)
        self.home.video.set_message("Caméra indisponible", message, "warning")
        self.side_state.setText("● Erreur")
        style(self.side_state, "color: {fg};", fg=DANGER)
        self.side_detail.setText("La surveillance n'a pas pu démarrer")
        self._set_tray(None)
        self.mini.show_state("Erreur", message, DANGER, None)

    def _on_status(self, message: str) -> None:
        if message and self._starting():
            self.home.set_starting(message)
            if self.settings.show_video:
                self.home.video.set_message("Démarrage…", message, "camera")

    def _watchdog(self) -> None:
        # Anime le clignotement d'alarme même si aucune image n'arrive.
        if self.home.video.flashing():
            self.home.video.update()
        # Le moteur s'est arrêté seul (erreur, caméra débranchée) : on remet l'interface à plat.
        if not self._starting() and self.tray_toggle.text() == "Arrêter la surveillance":
            self._show_idle()

    # ============================================================ fermeture
    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        busy = self._starting() or self._paused_until is not None
        if self._quitting or not self.tray.isVisible() or not busy:
            self.quit()
            event.accept()
            return
        # Surveillance en cours (ou en pause) : on continue en arrière-plan.
        event.ignore()
        self.hide()
        if not self._tray_hint_shown:
            self._tray_hint_shown = True
            self.tray.showMessage(
                APP_NAME, "La surveillance continue en arrière-plan. "
                "Clic droit sur l'icône pour quitter.",
                QtWidgets.QSystemTrayIcon.Information, 5000)

    def quit(self) -> None:
        self._quitting = True
        self._resume_timer.stop()
        self.alarm.dismiss()
        self.engine.stop(wait=True)
        self.server.stop()
        self.mini.hide()
        self.tray.hide()
        QtWidgets.QApplication.quit()


# ==================================================================== lancement
def _hand_over_to_running_instance(port: int, show: bool) -> bool:
    """Vrai si Fatigue Guard tourne déjà sur ce port (on lui passe la main).

    Évite deux instances qui se disputeraient la caméra, par exemple quand on
    lance l'application à la main alors que Windows l'a déjà démarrée.
    """
    import json
    import urllib.request

    base = f"http://127.0.0.1:{port}"
    try:
        with urllib.request.urlopen(f"{base}/status", timeout=0.7) as response:
            if json.loads(response.read()).get("app") != "fatigue-guard":
                return False
        if show:
            request = urllib.request.Request(f"{base}/show", method="POST",
                                             headers={"X-Fatigue-Guard": "1"})
            urllib.request.urlopen(request, timeout=0.7).close()
        return True
    except (OSError, ValueError):
        return False


def _register_windows_identity() -> None:
    """Donne à Windows le vrai nom de l'application.

    Sans cela, les notifications et la barre des tâches affichent « Python ».
    L'identité est déclarée pour l'utilisateur courant uniquement (HKCU).
    """
    if sys.platform != "win32":
        return
    app_id = "PhilippeCoder.FatigueGuard"
    try:
        import ctypes
        import winreg

        from ..config import DATA_DIR

        DATA_DIR.mkdir(parents=True, exist_ok=True)
        icon_path = DATA_DIR / "icon.png"
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER,
                              rf"Software\Classes\AppUserModelId\{app_id}") as key:
            winreg.SetValueEx(key, "DisplayName", 0, winreg.REG_SZ, APP_NAME)
            winreg.SetValueEx(key, "IconUri", 0, winreg.REG_SZ, str(icon_path))
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(app_id)
    except Exception:
        pass  # purement cosmétique : ne doit jamais empêcher le lancement


def create_app(theme: str = "systeme") -> QtWidgets.QApplication:
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    app.setApplicationName(APP_NAME)
    app.setApplicationDisplayName(APP_NAME)
    app.setQuitOnLastWindowClosed(False)
    app.setStyle("Fusion")
    apply_theme(theme, app)
    return app


def run_gui(profile: str | None = None, camera: int | None = None, sound: bool | None = None,
            port: int = DEFAULT_PORT, autostart: bool = False, minimized: bool = False,
            use_cnn: bool = True, tray: bool = False, use_phone: bool = True) -> int:
    """Lance le tableau de bord.

    `profile` et `camera` remplacent les réglages enregistrés quand ils sont
    donnés ; `sound=False` coupe le son pour cette session seulement.
    """
    if _hand_over_to_running_instance(port, show=not (minimized or tray)):
        return 0
    _register_windows_identity()
    settings = store.load()
    app = create_app(settings.theme)
    try:  # icône utilisée par Windows dans les notifications
        from ..config import DATA_DIR

        make_icon(size=128).pixmap(128, 128).save(str(DATA_DIR / "icon.png"))
    except Exception:
        pass
    if profile in PROFILES:
        settings.profile = profile
    if camera is not None:
        settings.camera = camera
    window = MainWindow(settings, port, sound_allowed=sound is not False)
    window.engine.use_cnn = use_cnn
    if not use_phone:  # --no-phone : pour cette session seulement
        window.engine.use_phone = False
    if minimized:
        autostart = True
    elif not tray:
        window.show()
    first_run = not settings.onboarded and not (minimized or tray)
    if first_run:
        # Premier lancement à la main : l'assistant d'abord (il propose de démarrer à la fin).
        QtCore.QTimer.singleShot(250, window.run_wizard)
    elif autostart or (settings.start_on_launch and not tray):
        QtCore.QTimer.singleShot(200, window.start)
    return app.exec()

