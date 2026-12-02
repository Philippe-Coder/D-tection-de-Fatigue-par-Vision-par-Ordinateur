"""Assistant de premier lancement.

Cinq étapes courtes : bienvenue, usage (profil), caméra et éclairage,
préférences, prêt. Le test de la caméra vérifie en direct ce qui fait
échouer la détection dans la vraie vie : visage introuvable, pièce trop
sombre ou contre-jour, visage trop loin, trop près ou décentré.
Les images ne sont qu'affichées, jamais enregistrées.
"""
from __future__ import annotations

import time

import cv2
import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from .. import alerts as sound
from ..config import PROFILES
from ..settings import VOLUMES, Settings
from .theme import (ACCENT, BORDER, FAINT, MUTED, OK, SIDEBAR, TEXT, THEME_LABELS, THEMES, WARN,
                    glyph_icon, make_icon, style)
from .widgets import IconLabel, Separator, SettingRow, Toggle, VideoView, label

PROFILE_ICONS = {"bureau": "monitor", "conduite": "car", "ecran": "eye", "etude": "book",
                 "examen": "education"}
STEPS = ("Bienvenue", "Votre usage", "Caméra et éclairage", "Préférences", "C'est prêt")
VOLUME_LABELS = {"faible": "Faible", "normal": "Normal", "fort": "Fort"}

# Seuils du contrôle d'image (luminosité 0-255 du visage, taille relative à l'image).
DARK_LEVEL = 70
BRIGHT_LEVEL = 215
FACE_MIN_W = 0.16
FACE_MAX_W = 0.55


def assess(frame_shape, landmarks: np.ndarray | None, gray: np.ndarray) -> dict:
    """Évalue l'éclairage et le cadrage d'une image (fonction pure, testée)."""
    if landmarks is None:
        return {"face": False, "light": "unknown", "framing": "unknown", "brightness": None}
    h, w = frame_shape[:2]
    xs, ys = landmarks[:, 0], landmarks[:, 1]
    x0, x1 = int(max(0, xs.min()) * w), int(min(1, xs.max()) * w)
    y0, y1 = int(max(0, ys.min()) * h), int(min(1, ys.max()) * h)
    face = gray[y0:max(y1, y0 + 1), x0:max(x1, x0 + 1)]
    brightness = float(face.mean()) if face.size else float(gray.mean())
    light = "dark" if brightness < DARK_LEVEL else "bright" if brightness > BRIGHT_LEVEL else "ok"
    width = float(xs.max() - xs.min())
    cx, cy = float(xs.mean()), float(ys.mean())
    if width < FACE_MIN_W:
        framing = "far"
    elif width > FACE_MAX_W:
        framing = "close"
    elif not (0.28 <= cx <= 0.72 and 0.22 <= cy <= 0.78):
        framing = "off"
    else:
        framing = "ok"
    return {"face": True, "light": light, "framing": framing, "brightness": brightness}


class CameraCheck(QtCore.QThread):
    """Ouvre la caméra et analyse le visage en continu, hors du fil de l'interface."""

    frame = QtCore.Signal(object)   # image BGR (numpy), affichée puis oubliée
    report = QtCore.Signal(dict)
    status = QtCore.Signal(str)
    failed = QtCore.Signal(str)

    def __init__(self, camera: int, parent=None):
        super().__init__(parent)
        self.camera = camera
        self._stop = False

    def stop(self) -> None:
        self._stop = True
        self.wait(4000)

    def run(self) -> None:
        from ..detector import FaceDetector
        from ..engine import open_camera

        cap = detector = None
        try:
            self.status.emit("Ouverture de la caméra…")
            cap = open_camera(self.camera)
            if cap is None:
                self.failed.emit(f"La caméra {self.camera} est inaccessible. Fermez les autres "
                                 "applications qui l'utilisent, ou choisissez-en une autre.")
                return
            if self._stop:
                return
            self.status.emit("Chargement du modèle de visage…")
            detector = FaceDetector(max_faces=1, progress=self.status.emit)
            t0 = time.monotonic()
            fails = 0
            while not self._stop:
                ok, frame = cap.read()
                if not ok:
                    fails += 1
                    if fails > 30:
                        self.failed.emit("Le flux de la caméra s'est interrompu.")
                        return
                    time.sleep(0.03)
                    continue
                fails = 0
                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                faces = detector.detect(rgb, int((time.monotonic() - t0) * 1000))
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                result = assess(frame.shape, faces[0].landmarks if faces else None, gray)
                self._draw_guide(frame, result)
                self.frame.emit(frame)
                self.report.emit(result)
        except Exception as exc:  # remonté à l'écran plutôt que perdu
            self.failed.emit(str(exc))
        finally:
            if cap is not None:
                cap.release()
            if detector is not None:
                detector.close()

    @staticmethod
    def _draw_guide(frame, result: dict) -> None:
        """Ovale de cadrage : vert quand le visage est bien placé."""
        h, w = frame.shape[:2]
        good = result["face"] and result["framing"] == "ok" and result["light"] == "ok"
        color = (153, 211, 52) if good else (220, 220, 220)
        cv2.ellipse(frame, (w // 2, int(h * 0.48)), (int(w * 0.17), int(h * 0.3)), 0, 0, 360,
                    color, 2, cv2.LINE_AA)


class CheckRow(QtWidgets.QWidget):
    """Ligne de contrôle : en attente, réussi ou à corriger, avec un conseil."""

    def __init__(self, title: str, parent=None):
        super().__init__(parent)
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 6, 0, 6)
        lay.setSpacing(10)
        self.icon = IconLabel("clock", 16, FAINT)
        lay.addWidget(self.icon, 0, Qt.AlignTop)
        texts = QtWidgets.QVBoxLayout()
        texts.setSpacing(1)
        texts.addWidget(label(title, "rowTitle"))
        self.hint = label("", "small", wrap=True)
        self.hint.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        texts.addWidget(self.hint)
        lay.addLayout(texts, 1)
        self.set("pending", "En attente du test.")

    def set(self, state: str, hint: str) -> None:
        icon, color = {"ok": ("check", OK), "bad": ("warning", WARN),
                       "pending": ("clock", FAINT)}[state]
        self.icon.set_glyph(icon)
        self.icon.set_color(color)
        self.hint.setText(hint)
        self.state = state


class ChoiceCard(QtWidgets.QFrame):
    """Carte sélectionnable (comme un bouton radio), utilisable au clavier."""

    clicked = QtCore.Signal()

    def __init__(self, icon: str, title: str, text: str = "", parent=None):
        super().__init__(parent)
        self.setObjectName("choice")
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setAccessibleName(title)
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(12)
        self.icon = IconLabel(icon, 20, MUTED)
        lay.addWidget(self.icon, 0, Qt.AlignTop)
        texts = QtWidgets.QVBoxLayout()
        texts.setSpacing(2)
        texts.addWidget(label(title, "rowTitle"))
        if text:
            desc = label(text, "small", wrap=True)
            desc.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
            texts.addWidget(desc)
        lay.addLayout(texts, 1)
        self.set_selected(False)

    def set_selected(self, on: bool) -> None:
        self.setProperty("selected", "true" if on else "false")
        self.icon.set_color(ACCENT if on else MUTED)
        self.style().unpolish(self)
        self.style().polish(self)

    def mouseReleaseEvent(self, e: QtGui.QMouseEvent) -> None:
        if e.button() == Qt.LeftButton and self.rect().contains(e.position().toPoint()):
            self.clicked.emit()

    def keyPressEvent(self, e: QtGui.QKeyEvent) -> None:
        if e.key() in (Qt.Key_Space, Qt.Key_Return, Qt.Key_Enter):
            self.clicked.emit()
        else:
            super().keyPressEvent(e)


class Onboarding(QtWidgets.QDialog):
    """Assistant de démarrage. `values()` donne les choix une fois accepté."""

    theme_preview = QtCore.Signal(str)   # pour appliquer le thème en direct
    test_alarm = QtCore.Signal()

    def __init__(self, settings: Settings, *, autostart_supported: bool, autostart_on: bool,
                 camera_busy: bool = False, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Bienvenue — Fatigue Guard")
        self.setWindowIcon(make_icon())
        self.setModal(True)
        area = QtGui.QGuiApplication.primaryScreen().availableGeometry()
        self.resize(min(880, int(area.width() * 0.9)), min(580, int(area.height() * 0.92)))
        self._s = settings
        self._camera_busy = camera_busy
        self._check: CameraCheck | None = None
        self._last_report: dict | None = None
        self.profile = settings.profile
        self.theme = settings.theme

        root = QtWidgets.QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ---- étapes, à gauche
        side = QtWidgets.QWidget()
        side.setObjectName("sidebar")
        side.setFixedWidth(220)
        sl = QtWidgets.QVBoxLayout(side)
        sl.setContentsMargins(22, 26, 18, 22)
        sl.setSpacing(6)
        brand = QtWidgets.QHBoxLayout()
        logo = QtWidgets.QLabel()
        logo.setPixmap(make_icon().pixmap(30, 30))
        brand.addWidget(logo)
        brand.addWidget(label("Fatigue Guard", "appName"), 1)
        sl.addLayout(brand)
        sl.addSpacing(24)
        self._step_labels = []
        for i, name in enumerate(STEPS):
            row = QtWidgets.QHBoxLayout()
            row.setSpacing(10)
            num = label(str(i + 1))
            num.setFixedSize(24, 24)
            num.setAlignment(Qt.AlignCenter)
            text = label(name)
            row.addWidget(num)
            row.addWidget(text, 1)
            sl.addLayout(row)
            self._step_labels.append((num, text))
        sl.addStretch(1)
        sl.addWidget(label("Vous pourrez tout modifier\nplus tard dans les Réglages.", "faint"))
        root.addWidget(side)

        # ---- contenu, à droite
        right = QtWidgets.QVBoxLayout()
        right.setContentsMargins(34, 28, 34, 22)
        right.setSpacing(16)
        self.stack = QtWidgets.QStackedWidget()
        right.addWidget(self.stack, 1)
        nav = QtWidgets.QHBoxLayout()
        nav.setSpacing(10)
        self.skip_btn = QtWidgets.QPushButton("Passer l'assistant")
        self.skip_btn.setObjectName("ghost")
        self.skip_btn.setCursor(Qt.PointingHandCursor)
        self.skip_btn.clicked.connect(self.reject)
        nav.addWidget(self.skip_btn)
        nav.addStretch(1)
        self.back_btn = QtWidgets.QPushButton("  Retour")
        self.back_btn.setIcon(glyph_icon("back", TEXT))
        self.back_btn.setCursor(Qt.PointingHandCursor)
        self.back_btn.clicked.connect(lambda: self.go(self.stack.currentIndex() - 1))
        nav.addWidget(self.back_btn)
        self.next_btn = QtWidgets.QPushButton()
        self.next_btn.setObjectName("primary")
        self.next_btn.setCursor(Qt.PointingHandCursor)
        self.next_btn.setDefault(True)
        self.next_btn.clicked.connect(self._next)
        nav.addWidget(self.next_btn)
        right.addLayout(nav)
        root.addLayout(right, 1)

        self.stack.addWidget(self._welcome())
        self.stack.addWidget(self._usage())
        self.stack.addWidget(self._camera())
        self.stack.addWidget(self._preferences(autostart_supported, autostart_on))
        self.stack.addWidget(self._ready())
        self.go(0)

    # ================================================================ étapes
    def _page(self, title: str, subtitle: str) -> tuple[QtWidgets.QWidget, QtWidgets.QVBoxLayout]:
        page = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(14)
        lay.addWidget(label(title, "wizardTitle", wrap=True))
        if subtitle:
            lay.addWidget(label(subtitle, "muted", wrap=True))
        lay.addSpacing(4)
        return page, lay

    def _welcome(self) -> QtWidgets.QWidget:
        page, lay = self._page("Bienvenue dans Fatigue Guard",
                               "Votre webcam veille sur votre vigilance pendant que vous "
                               "travaillez, étudiez ou conduisez.")
        for icon, title, text in (
                ("sleep", "Il vous réveille",
                 "Yeux qui se ferment, tête qui tombe ou bascule : une alarme se déclenche."),
                ("eye", "Il protège votre attention",
                 "Regard qui décroche, bâillements, fatigue qui s'installe : il vous le signale."),
                ("shield", "Tout reste chez vous",
                 "L'analyse se fait sur cet ordinateur. Aucune image n'est enregistrée ni "
                 "envoyée.")):
            row = QtWidgets.QHBoxLayout()
            row.setSpacing(14)
            row.addWidget(IconLabel(icon, 22, ACCENT), 0, Qt.AlignTop)
            texts = QtWidgets.QVBoxLayout()
            texts.setSpacing(2)
            texts.addWidget(label(title, "sectionTitle"))
            desc = label(text, "muted", wrap=True)
            texts.addWidget(desc)
            row.addLayout(texts, 1)
            lay.addLayout(row)
            lay.addSpacing(6)
        lay.addStretch(1)
        lay.addWidget(label("Environ une minute de réglages.", "small"))
        return page

    def _usage(self) -> QtWidgets.QWidget:
        page, lay = self._page("Comment allez-vous l'utiliser ?",
                               "Les seuils et les alertes s'adaptent à votre activité.")
        grid = QtWidgets.QGridLayout()
        grid.setSpacing(12)
        self._profile_cards: dict[str, ChoiceCard] = {}
        for i, (key, p) in enumerate(PROFILES.items()):
            card = ChoiceCard(PROFILE_ICONS.get(key, "eye"), p.label, p.description)
            card.clicked.connect(lambda k=key: self._pick_profile(k))
            grid.addWidget(card, i // 2, i % 2)
            self._profile_cards[key] = card
        lay.addLayout(grid)
        lay.addStretch(1)
        self.profile_note = label("", "small", wrap=True)
        lay.addWidget(self.profile_note)
        self._pick_profile(self.profile)
        return page

    def _pick_profile(self, key: str) -> None:
        self.profile = key
        for k, card in self._profile_cards.items():
            card.set_selected(k == key)
        notes = {
            "conduite": "Conduite : Fatigue Guard est une aide, pas un dispositif de sécurité "
                        "homologué. Au moindre signe de somnolence, arrêtez-vous.",
            "examen": "Examen : à n'utiliser qu'avec l'accord de la personne surveillée.",
        }
        self.profile_note.setText(notes.get(key, ""))
        style(self.profile_note, "color: {fg};", fg=WARN if key in notes else MUTED)

    def _camera(self) -> QtWidgets.QWidget:
        page, lay = self._page("Caméra et éclairage",
                               "Placez-vous comme d'habitude, face à l'écran. "
                               "L'image n'est ni enregistrée ni envoyée.")
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(20)
        self.preview = VideoView(minimum=(260, 195))
        self.preview.set_message("Caméra éteinte", "Cliquez sur « Tester la caméra ».")
        row.addWidget(self.preview, 3)
        col = QtWidgets.QVBoxLayout()
        col.setSpacing(4)
        pick = QtWidgets.QHBoxLayout()
        self.camera_box = QtWidgets.QComboBox()
        self.camera_box.setMinimumWidth(130)
        for i in range(6):
            self.camera_box.addItem("Caméra intégrée" if i == 0 else f"Caméra {i}", i)
        self.camera_box.setCurrentIndex(max(0, self.camera_box.findData(self._s.camera)))
        self.camera_box.currentIndexChanged.connect(self._restart_check)
        pick.addWidget(self.camera_box, 1)
        self.test_btn = QtWidgets.QPushButton("  Tester la caméra")
        self.test_btn.setIcon(glyph_icon("camera", TEXT))
        self.test_btn.setCursor(Qt.PointingHandCursor)
        self.test_btn.clicked.connect(self._toggle_check)
        pick.addWidget(self.test_btn)
        col.addLayout(pick)
        col.addSpacing(8)
        self.row_camera = CheckRow("Caméra")
        self.row_face = CheckRow("Visage détecté")
        self.row_light = CheckRow("Éclairage")
        self.row_frame = CheckRow("Cadrage")
        for r in (self.row_camera, self.row_face, self.row_light, self.row_frame):
            col.addWidget(r)
        col.addStretch(1)
        row.addLayout(col, 2)
        lay.addLayout(row, 1)
        if self._camera_busy:
            self.test_btn.setEnabled(False)
            self.preview.set_message("Caméra déjà utilisée",
                                     "La surveillance est en cours : le test est inutile.", "eye")
        return page

    def _preferences(self, autostart_supported: bool, autostart_on: bool) -> QtWidgets.QWidget:
        page, lay = self._page("Vos préférences", "")
        themes = QtWidgets.QHBoxLayout()
        themes.setSpacing(10)
        self._theme_cards: dict[str, ChoiceCard] = {}
        for t, icon in zip(THEMES, ("settings", "sleep", "brightness")):
            card = ChoiceCard(icon, THEME_LABELS[t])
            card.clicked.connect(lambda k=t: self._pick_theme(k))
            themes.addWidget(card)
            self._theme_cards[t] = card
        lay.addWidget(label("APPARENCE", "cardTitle"))
        lay.addLayout(themes)
        self._pick_theme(self.theme, preview=False)

        box = QtWidgets.QVBoxLayout()
        box.setSpacing(0)
        self.sound = Toggle(self._s.sound)
        self.volume = QtWidgets.QComboBox()
        for v in VOLUMES:
            self.volume.addItem(VOLUME_LABELS[v], v)
        self.volume.setCurrentIndex(max(0, self.volume.findData(self._s.volume)))
        self.volume.setMinimumWidth(110)
        listen = QtWidgets.QPushButton("  Écouter")
        listen.setIcon(glyph_icon("volume", TEXT))
        listen.setCursor(Qt.PointingHandCursor)
        listen.clicked.connect(lambda: sound.play("warn", self.volume.currentData()))
        sound_ctl = QtWidgets.QWidget()
        sc = QtWidgets.QHBoxLayout(sound_ctl)
        sc.setContentsMargins(0, 0, 0, 0)
        sc.setSpacing(8)
        sc.addWidget(listen)
        sc.addWidget(self.volume)
        sc.addWidget(self.sound)
        box.addWidget(SettingRow("Sons d'alerte", "Volume réglable ; testez-le ici.", sound_ctl))
        box.addWidget(Separator())
        self.fullscreen = Toggle(self._s.fullscreen_alarm)
        see = QtWidgets.QPushButton("Voir l'alarme")
        see.setCursor(Qt.PointingHandCursor)
        see.clicked.connect(self.test_alarm)
        fs_ctl = QtWidgets.QWidget()
        fl = QtWidgets.QHBoxLayout(fs_ctl)
        fl.setContentsMargins(0, 0, 0, 0)
        fl.setSpacing(8)
        fl.addWidget(see)
        fl.addWidget(self.fullscreen)
        box.addWidget(SettingRow("Alarme plein écran",
                                 "Si vous vous endormez, elle sonne jusqu'à ce que vous "
                                 "cliquiez sur « Je suis réveillé ».", fs_ctl))
        box.addWidget(Separator())
        self.autostart = Toggle(autostart_on)
        self.autostart.setEnabled(autostart_supported)
        box.addWidget(SettingRow("Démarrer avec Windows",
                                 "La surveillance démarre seule à l'ouverture de session.",
                                 self.autostart))
        box.addWidget(Separator())
        self.mini = Toggle(self._s.mini_window)
        box.addWidget(SettingRow("Mini-fenêtre flottante",
                                 "Votre état reste visible par-dessus vos fenêtres.", self.mini))
        lay.addSpacing(4)
        lay.addLayout(box)
        lay.addStretch(1)
        return page

    def _pick_theme(self, key: str, preview: bool = True) -> None:
        self.theme = key
        for k, card in self._theme_cards.items():
            card.set_selected(k == key)
        if preview:
            self.theme_preview.emit(key)

    def _ready(self) -> QtWidgets.QWidget:
        page, lay = self._page("C'est prêt !", "Voici ce que vous avez choisi.")
        self.summary = QtWidgets.QVBoxLayout()
        self.summary.setSpacing(8)
        lay.addLayout(self.summary)
        lay.addSpacing(6)
        tips = label("Astuce : l'extension VS Code et l'extension de navigateur affichent votre "
                     "vigilance pendant que vous travaillez. Voir le README pour les installer.",
                     "small", wrap=True)
        lay.addWidget(tips)
        lay.addStretch(1)
        self.start_now = Toggle(True)
        lay.addWidget(SettingRow("Démarrer la surveillance maintenant",
                                 "Les 5 premières secondes servent à la calibration : "
                                 "regardez l'écran normalement.", self.start_now))
        return page

    def _fill_summary(self) -> None:
        while self.summary.count():
            item = self.summary.takeAt(0)
            if item.layout():
                while item.layout().count():
                    w = item.layout().takeAt(0).widget()
                    if w:
                        w.deleteLater()
            elif item.widget():
                item.widget().deleteLater()
        r = self._last_report
        if r is None:
            camera = ("info", "Caméra non testée", MUTED)
        elif r.get("failed"):
            camera = ("warning", "Caméra inaccessible pour l'instant", WARN)
        elif r["face"] and r["light"] == "ok" and r["framing"] == "ok":
            camera = ("check", "Caméra, éclairage et cadrage vérifiés", OK)
        else:
            camera = ("warning", "Caméra testée, avec des points à améliorer", WARN)
        lines = [
            (PROFILE_ICONS.get(self.profile, "eye"), f"Profil : {PROFILES[self.profile].label}",
             ACCENT),
            camera,
            ("ringer", "Alarme plein écran " + ("activée" if self.fullscreen.isChecked()
                                                 else "désactivée"), ACCENT),
            ("power", "Démarrage avec Windows " + ("activé" if self.autostart.isChecked()
                                                    else "désactivé"), ACCENT),
        ]
        for icon, text, color in lines:
            row = QtWidgets.QHBoxLayout()
            row.setSpacing(10)
            row.addWidget(IconLabel(icon, 16, color))
            row.addWidget(label(text), 1)
            self.summary.addLayout(row)

    # ============================================================ caméra
    def _toggle_check(self) -> None:
        if self._check is not None:
            self._stop_check()
            self.preview.set_message("Test arrêté", "Vous pouvez le relancer à tout moment.")
        else:
            self._start_check()

    def _restart_check(self) -> None:
        if self._check is not None:
            self._stop_check()
            self._start_check()

    def _start_check(self) -> None:
        self._check = CameraCheck(self.camera_box.currentData(), self)
        self._check.frame.connect(self.preview.set_frame)
        self._check.report.connect(self._on_report)
        self._check.status.connect(lambda m: self.preview.set_message("Préparation…", m))
        self._check.failed.connect(self._on_failed)
        self._check.start()
        self.test_btn.setText("  Arrêter le test")
        self.test_btn.setIcon(glyph_icon("stop", TEXT))
        for r in (self.row_camera, self.row_face, self.row_light, self.row_frame):
            r.set("pending", "Analyse en cours…")

    def _stop_check(self) -> None:
        if self._check is not None:
            self._check.stop()
            self._check = None
        self.test_btn.setText("  Tester la caméra")
        self.test_btn.setIcon(glyph_icon("camera", TEXT))

    def _on_failed(self, message: str) -> None:
        self._stop_check()
        self._last_report = {"failed": True}
        self.row_camera.set("bad", message)
        self.preview.set_message("Caméra inaccessible", message, "warning")

    def _on_report(self, r: dict) -> None:
        self._last_report = r
        self.row_camera.set("ok", "Image reçue.")
        if not r["face"]:
            self.row_face.set("bad", "Aucun visage : placez-vous face à la caméra, sans "
                                     "contre-jour derrière vous.")
            for row in (self.row_light, self.row_frame):
                row.set("pending", "En attente d'un visage.")
            return
        self.row_face.set("ok", "Votre visage est bien suivi.")
        self.row_light.set(*{
            "ok": ("ok", "Votre visage est bien éclairé."),
            "dark": ("bad", "Trop sombre : allumez une lampe face à vous plutôt que derrière."),
            "bright": ("bad", "Surexposé : évitez la lumière directe sur le visage."),
        }[r["light"]])
        self.row_frame.set(*{
            "ok": ("ok", "Bonne distance, visage centré."),
            "far": ("bad", "Trop loin : rapprochez-vous de l'écran."),
            "close": ("bad", "Trop près : reculez un peu."),
            "off": ("bad", "Décentré : placez votre visage dans l'ovale."),
        }[r["framing"]])

    # ============================================================ navigation
    def go(self, index: int) -> None:
        index = max(0, min(len(STEPS) - 1, index))
        if self.stack.currentIndex() == 2 and index != 2:
            self._stop_check()
        self.stack.setCurrentIndex(index)
        if index == 4:
            self._fill_summary()
        for i, (num, text) in enumerate(self._step_labels):
            if i < index:
                style(num, "background: {bg}; color: {fg}; border-radius: 12px;"
                           " font-weight: 700;", bg=OK, fg=SIDEBAR)
                num.setText("✓")
                style(text, "color: {fg};", fg=MUTED)
            elif i == index:
                style(num, "background: {bg}; color: {fg}; border-radius: 12px;"
                           " font-weight: 700;", bg=ACCENT, fg=SIDEBAR)
                num.setText(str(i + 1))
                style(text, "color: {fg}; font-weight: 700;", fg=TEXT)
            else:
                style(num, "border: 1.5px solid {bd}; color: {fg}; border-radius: 12px;",
                      bd=BORDER, fg=FAINT)
                num.setText(str(i + 1))
                style(text, "color: {fg};", fg=FAINT)
        self.back_btn.setVisible(index > 0)
        last = index == len(STEPS) - 1
        self.next_btn.setText("Commencer" if index == 0 else "Terminer" if last else "Suivant")
        self.skip_btn.setVisible(not last)

    def _next(self) -> None:
        if self.stack.currentIndex() == len(STEPS) - 1:
            self.accept()
        else:
            self.go(self.stack.currentIndex() + 1)

    def done(self, result: int) -> None:  # toute fermeture : on libère la caméra
        self._stop_check()
        super().done(result)

    def values(self) -> dict:
        return {
            "profile": self.profile,
            "camera": self.camera_box.currentData(),
            "theme": self.theme,
            "sound": self.sound.isChecked(),
            "volume": self.volume.currentData(),
            "fullscreen_alarm": self.fullscreen.isChecked(),
            "mini_window": self.mini.isChecked(),
            "autostart": self.autostart.isChecked(),
            "start_now": self.start_now.isChecked(),
        }
