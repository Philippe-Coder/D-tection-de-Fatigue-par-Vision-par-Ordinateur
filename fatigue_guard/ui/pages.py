"""Pages du tableau de bord : Accueil, Détails, Historique, Réglages."""
from __future__ import annotations

from datetime import datetime

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from .. import __version__
from ..analyzer import HEAD_BACK_DEG, HEAD_TILT_DEG, TOO_CLOSE_CM
from ..config import DATA_DIR, PROFILES
from ..settings import NOTIFY_LEVELS, VOLUMES, Settings
from ..storage import daily_summary, fatigue_by_hour, sessions_in_period
from .theme import (ACCENT, BORDER, DANGER, FAINT, LEVEL_COLORS, MUTED, OK, ON_ACCENT, TEXT,
                    THEME_LABELS, THEMES, VIOLET, WARN, glyph_icon, qcolor, style)
from .widgets import (AlertFeed, Card, ColumnChart, Gauge, IconLabel, Segmented, Separator,
                      SettingRow, Sparkline, StatePill, StatTile, Toggle, VideoView, fmt_duration,
                      icon_button, label, score_color)

PAUSE_CHOICES = (5, 10, 15, 30, 60)
NOTIFY_LABELS = {"toutes": "Toutes les alertes", "importantes": "Alertes importantes",
                 "alarmes": "Alarmes uniquement"}
VOLUME_LABELS = {"faible": "Faible", "normal": "Normal", "fort": "Fort"}


class Page(QtWidgets.QWidget):
    """Page avec un titre, un sous-titre et une zone d'actions à droite."""

    def __init__(self, title: str, subtitle: str = "", parent=None):
        super().__init__(parent)
        self.setObjectName("page")
        self.root = QtWidgets.QVBoxLayout(self)
        self.root.setContentsMargins(28, 24, 28, 22)
        self.root.setSpacing(18)
        head = QtWidgets.QHBoxLayout()
        head.setSpacing(10)
        titles = QtWidgets.QVBoxLayout()
        titles.setSpacing(2)
        titles.addWidget(label(title, "pageTitle"))
        self.subtitle = label(subtitle, "pageSubtitle")
        titles.addWidget(self.subtitle)
        head.addLayout(titles, 1)
        self.actions = QtWidgets.QHBoxLayout()
        self.actions.setSpacing(8)
        head.addLayout(self.actions)
        self.root.addLayout(head)


class Banner(QtWidgets.QFrame):
    """Bandeau d'information avec une action facultative."""

    action = QtCore.Signal()
    dismissed = QtCore.Signal()

    def __init__(self, parent=None, tone: str = "info"):
        super().__init__(parent)
        self.setObjectName("banner")
        self.setProperty("tone", tone)
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(16, 10, 10, 10)
        lay.setSpacing(12)
        self.icon = IconLabel("info", 16, ACCENT)
        lay.addWidget(self.icon)
        self.text = label("", wrap=True)
        lay.addWidget(self.text, 1)
        self.button = QtWidgets.QPushButton()
        self.button.setCursor(Qt.PointingHandCursor)
        self.button.clicked.connect(self._act)
        lay.addWidget(self.button)
        close = icon_button("close", "Masquer ce message", size=12)
        close.clicked.connect(self._dismiss)
        lay.addWidget(close)
        self.hide()

    def _dismiss(self) -> None:
        self.hide()
        self.dismissed.emit()

    def show_message(self, text: str, icon: str = "info", color: str = ACCENT,
                     button: str = "") -> None:
        self.text.setText(text)
        self.icon.set_glyph(icon)
        self.icon.set_color(color)
        self.button.setText(button)
        self.button.setVisible(bool(button))
        self.show()

    def _act(self) -> None:
        self.hide()
        self.action.emit()


def columns(parent: QtWidgets.QBoxLayout, *stretches: int) -> list[QtWidgets.QVBoxLayout]:
    """Colonnes dont la largeur suit strictement les proportions, quel que soit leur contenu.

    Sans cela, une colonne s'élargit dès qu'un texte s'allonge et toute la
    page « saute » d'une image à l'autre.
    """
    row = QtWidgets.QHBoxLayout()
    row.setSpacing(18)
    parent.addLayout(row, 1)
    out = []
    for stretch in stretches:
        holder = QtWidgets.QWidget()
        policy = QtWidgets.QSizePolicy(QtWidgets.QSizePolicy.Ignored,
                                       QtWidgets.QSizePolicy.Preferred)
        policy.setHorizontalStretch(stretch)
        holder.setSizePolicy(policy)
        col = QtWidgets.QVBoxLayout(holder)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(18)
        row.addWidget(holder, stretch)
        out.append(col)
    return out


def head_label(snap) -> tuple[str, bool]:
    """Orientation de la tête en mots ; vrai si elle est normale."""
    if snap.pitch < -HEAD_BACK_DEG:
        return "En arrière", False
    if abs(snap.roll) > HEAD_TILT_DEG:
        return "Penchée", False
    if snap.pitch > 15:
        return "Baissée", False
    if abs(snap.yaw) > 20:
        return "Tournée", False
    return "Droite", True


# Échelle de somnolence de Karolinska : on propose les cinq repères nommés.
KSS_CHOICES = ((1, "Très éveillé"), (3, "Éveillé"), (5, "Entre les deux"),
               (7, "Somnolent"), (9, "Je luttais contre le sommeil"))


class SelfReport(QtWidgets.QFrame):
    """Question facultative en fin de session : « Comment vous sentiez-vous ? »."""

    answered = QtCore.Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("card")
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(18, 14, 14, 14)
        lay.setSpacing(10)
        head = QtWidgets.QHBoxLayout()
        head.setSpacing(10)
        head.addWidget(IconLabel("sleep", 18, ACCENT), 0, Qt.AlignTop)
        texts = QtWidgets.QVBoxLayout()
        texts.setSpacing(2)
        texts.addWidget(label("Comment vous sentiez-vous pendant cette session ?", "rowTitle"))
        texts.addWidget(label("Facultatif. Si vous vous sentiez somnolent alors que le score "
                              "restait bas, Fatigue Guard deviendra plus attentif pour vous.",
                              "small", wrap=True))
        head.addLayout(texts, 1)
        skip = icon_button("close", "Passer", object_name="ghost")
        skip.clicked.connect(self.hide)
        head.addWidget(skip, 0, Qt.AlignTop)
        lay.addLayout(head)
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(8)
        for value, text in KSS_CHOICES:
            btn = QtWidgets.QPushButton(text)
            btn.setCursor(Qt.PointingHandCursor)
            btn.setAccessibleName(f"{text} ({value} sur 9)")
            btn.clicked.connect(lambda _=False, v=value: self._answer(v))
            row.addWidget(btn)
        row.addStretch(1)
        lay.addLayout(row)
        self.hide()

    def _answer(self, value: int) -> None:
        self.hide()
        self.answered.emit(value)


# Rien à dire quand la précision est complète (le cas normal) : seules les limites s'affichent.
PEOPLE_TIER_TEXT = {"complete": "", "reduite": "précision réduite", "loin": "trop loin"}


class PeoplePanel(Card):
    """Mode supervision : une ligne par personne suivie, chacune surveillée séparément."""

    toggled = QtCore.Signal(int, bool)     # surveiller ou non cette personne
    selected = QtCore.Signal(int)          # l'afficher en grand
    renamed = QtCore.Signal(int, str)

    def __init__(self, parent=None):
        super().__init__("Personnes", "eye", parent=parent)
        self.empty = label("Recherche des visages…", "small", wrap=True)
        self.body.addWidget(self.empty)
        inner = QtWidgets.QWidget()
        self._list = QtWidgets.QVBoxLayout(inner)
        self._list.setContentsMargins(0, 0, 0, 0)
        self._list.setSpacing(2)
        self._list.addStretch(1)
        scroll = QtWidgets.QScrollArea()            # jusqu'à 12 personnes : la liste défile
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        scroll.setWidget(inner)
        scroll.setMinimumHeight(110)                # au moins deux personnes visibles
        self.body.addWidget(scroll, 1)
        self._rows: dict[int, dict] = {}
        self.hide()

    def _make_row(self, person_id: int) -> dict:
        row = QtWidgets.QWidget()
        lay = QtWidgets.QHBoxLayout(row)
        lay.setContentsMargins(0, 3, 0, 3)
        lay.setSpacing(8)
        check = QtWidgets.QCheckBox()
        check.setCursor(Qt.PointingHandCursor)
        check.setToolTip("Surveiller cette personne")
        check.toggled.connect(lambda on, i=person_id: self.toggled.emit(i, on))
        lay.addWidget(check)
        texts = QtWidgets.QVBoxLayout()
        texts.setSpacing(0)
        name = label("", "rowTitle")
        state = label("", "small")
        texts.addWidget(name)
        texts.addWidget(state)
        lay.addLayout(texts, 1)
        show = QtWidgets.QPushButton("Afficher")
        show.setObjectName("link")
        show.setCursor(Qt.PointingHandCursor)
        show.setToolTip("Afficher cette personne en grand")
        show.clicked.connect(lambda _=False, i=person_id: self.selected.emit(i))
        lay.addWidget(show)
        rename = QtWidgets.QPushButton("Renommer")
        rename.setObjectName("link")
        rename.setCursor(Qt.PointingHandCursor)
        rename.clicked.connect(lambda _=False, i=person_id: self._ask_name(i))
        lay.addWidget(rename)
        # Hauteur naturelle fixe : la liste défile au lieu d'écraser les lignes.
        row.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Fixed)
        self._list.insertWidget(self._list.count() - 1, row)   # avant l'espace final
        return {"row": row, "check": check, "name": name, "state": state}

    def _ask_name(self, person_id: int) -> None:
        current = self._rows[person_id]["name"].property("plain") or ""
        text, ok = QtWidgets.QInputDialog.getText(self, "Renommer", "Nom affiché :", text=current)
        if ok and text.strip():
            self.renamed.emit(person_id, text.strip())

    def set_people(self, people: list[dict]) -> None:
        from .theme import STATE_COLORS

        ids = {p["id"] for p in people}
        for gone in [i for i in self._rows if i not in ids]:
            r = self._rows.pop(gone)
            self._list.removeWidget(r["row"])
            r["row"].hide()
            r["row"].deleteLater()
        self.empty.setVisible(not people)
        for p in people:
            r = self._rows.get(p["id"]) or self._rows.setdefault(p["id"], self._make_row(p["id"]))
            r["check"].blockSignals(True)
            r["check"].setChecked(p["enabled"])
            r["check"].blockSignals(False)
            r["name"].setProperty("plain", p["name"])
            r["name"].setText(p["name"] + ("  · affichée" if p["primary"] else ""))
            if not p["enabled"]:
                text, color = "Non surveillée", FAINT
            elif not p["present"]:
                text, color = "Absente du champ", MUTED
            else:
                score = "" if p["state"] == "CALIBRATION" else f" · {p['vigilance']:.0f} %"
                tier_text = PEOPLE_TIER_TEXT.get(p["tier"], "")
                text = f"{p['state_label']}{score}" + (f" · {tier_text}" if tier_text else "")
                color = STATE_COLORS.get(p["state"], ACCENT)
            r["state"].setText(text)
            style(r["state"], "color: {fg};", fg=color)


# =================================================================== Accueil
class HomePage(Page):
    toggle_clicked = QtCore.Signal()
    pause_clicked = QtCore.Signal()
    recalibrate_clicked = QtCore.Signal()
    video_toggled = QtCore.Signal(bool)
    mini_clicked = QtCore.Signal()
    see_alerts = QtCore.Signal()

    def __init__(self, parent=None):
        super().__init__("Accueil", "", parent)
        self.subtitle.setText(self._greeting())
        self.mini_btn = icon_button("mini", "Mini-fenêtre flottante", "  Mini-fenêtre",
                                    object_name="")
        self.mini_btn.clicked.connect(self.mini_clicked)
        self.actions.addWidget(self.mini_btn)

        self.banner = Banner()
        self.root.addWidget(self.banner)
        # Caméra perdue ou masquée : la surveillance est interrompue, on le dit en premier.
        self.camera_banner = Banner(tone="warn")
        self.root.addWidget(self.camera_banner)
        # Qualité d'image : visible tant que le problème dure, retiré dès qu'il est corrigé.
        self.quality_banner = Banner(tone="warn")
        self.quality_banner.dismissed.connect(self._quality_dismissed)
        self.root.addWidget(self.quality_banner)
        self._quality_code = ""
        self._quality_hidden: set[str] = set()
        self.report = SelfReport()
        self.root.addWidget(self.report)

        left, right = columns(self.root, 3, 2)

        # ---- carte principale : état en un coup d'œil
        hero = QtWidgets.QFrame()
        hero.setObjectName("hero")
        hv = QtWidgets.QVBoxLayout(hero)
        hv.setContentsMargins(26, 22, 26, 22)
        hv.setSpacing(18)
        h = QtWidgets.QHBoxLayout()
        h.setSpacing(24)
        hv.addStretch(1)
        hv.addLayout(h)
        self.gauge = Gauge(minimum=168)
        h.addWidget(self.gauge, 0, Qt.AlignVCenter)
        info = QtWidgets.QVBoxLayout()
        info.setSpacing(6)
        info.addStretch(1)
        self.pill = StatePill()
        info.addWidget(self.pill, 0, Qt.AlignLeft)
        info.addSpacing(2)
        self.title = label("Surveillance à l'arrêt", "heroTitle", wrap=True)
        info.addWidget(self.title)
        self.sentence = label("", "heroText", wrap=True)
        info.addWidget(self.sentence)
        self.meta = label("", "small", wrap=True)
        info.addWidget(self.meta)
        info.addStretch(1)
        h.addLayout(info, 1)
        for w in (self.title, self.sentence, self.meta):  # le texte passe à la ligne
            w.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        buttons = QtWidgets.QHBoxLayout()
        buttons.setSpacing(10)
        self.start_btn = QtWidgets.QPushButton()
        self.start_btn.setObjectName("primary")
        self.start_btn.setCursor(Qt.PointingHandCursor)
        self.start_btn.setIconSize(QtCore.QSize(16, 16))
        self.start_btn.clicked.connect(self.toggle_clicked)
        buttons.addWidget(self.start_btn)
        self.pause_btn = icon_button("coffee", "Mettre la surveillance en pause", "  Pause",
                                     object_name="")
        self.pause_btn.clicked.connect(self.pause_clicked)
        buttons.addWidget(self.pause_btn)
        self.calib_btn = icon_button(
            "refresh", "Recalibrer : 5 s en regardant l'écran normalement", "  Recalibrer",
            object_name="")
        self.calib_btn.clicked.connect(self.recalibrate_clicked)
        buttons.addWidget(self.calib_btn)
        buttons.addStretch(1)
        for b in (self.start_btn, self.pause_btn, self.calib_btn):
            b.setFixedHeight(46)
        hv.addLayout(buttons)
        hv.addStretch(1)
        left.addWidget(hero, 1)

        # ---- indicateurs clés (la durée de session est déjà dans la carte principale)
        tiles = QtWidgets.QHBoxLayout()
        tiles.setSpacing(14)
        self.t_eyes = StatTile("eye", "Yeux fermés", "du temps, sur 1 min")
        self.t_blinks = StatTile("eye", "Clignements", "par minute")
        self.t_yawns = StatTile("sleep", "Bâillements", "sur 5 min")
        self._tiles = (self.t_eyes, self.t_blinks, self.t_yawns)
        for t in self._tiles:
            tiles.addWidget(t)
        left.addLayout(tiles)

        # ---- caméra
        cam = Card("Caméra", "camera")
        self.video_btn = icon_button("eye_off", "Masquer la vidéo (mode discret)", "  Masquer")
        self.video_btn.clicked.connect(lambda: self.video_toggled.emit(not self._video_on))
        cam.header.addWidget(self.video_btn)
        self.video = VideoView(minimum=(240, 150))
        cam.body.addWidget(self.video, 1)
        right.addWidget(cam, 3)
        self._video_on = True

        # ---- plusieurs personnes (mode supervision)
        self.people = PeoplePanel()
        right.addWidget(self.people, 2)

        # ---- dernières alertes
        alerts = Card("Dernières alertes", "ringer")
        more = QtWidgets.QPushButton("Tout voir")
        more.setObjectName("ghost")
        more.setCursor(Qt.PointingHandCursor)
        more.clicked.connect(self.see_alerts)
        alerts.header.addWidget(more)
        self.feed = AlertFeed(3, "Aucune alerte pour l'instant.", scrollable=True)
        alerts.body.addWidget(self.feed, 1)
        right.addWidget(alerts, 2)

        self.set_idle("", "")

    @staticmethod
    def _greeting() -> str:
        hour = datetime.now().hour
        if hour < 5 or hour >= 22:
            return "Bonsoir — il est tard, restez à l'écoute de votre fatigue."
        if hour < 12:
            return "Bonjour — prêt pour une session attentive ?"
        if hour < 18:
            return "Bon après-midi — gardez l'œil vif."
        return "Bonsoir — encore un peu de travail ?"

    # --------------------------------------------------------------- états
    def _set_primary(self, running: bool, text: str | None = None) -> None:
        text = text or ("  Arrêter" if running else "  Démarrer la surveillance")
        state = "true" if running else "false"
        if self.start_btn.text() == text and self.start_btn.property("running") == state:
            return self._secondary(running)
        self.start_btn.setText(text)
        self.start_btn.setIcon(glyph_icon("stop" if running else "play",
                                          DANGER if running else ON_ACCENT, 16))
        self.start_btn.setToolTip("Arrêter la surveillance" if running else "")
        self.start_btn.setProperty("running", state)
        self.start_btn.style().unpolish(self.start_btn)
        self.start_btn.style().polish(self.start_btn)
        self.start_btn.updateGeometry()  # la marge change avec le style : recalcul de la taille
        self._secondary(running)

    def _secondary(self, running: bool) -> None:
        self.pause_btn.setVisible(running)
        self.calib_btn.setVisible(running)

    def set_idle(self, profile_label: str, camera_label: str) -> None:
        self._set_primary(False)
        self.gauge.set_idle("power")
        self.pill.set_state("À l'arrêt", MUTED)
        self.title.setText("Prêt à veiller sur vous")
        self.sentence.setText("Fatigue Guard vous prévient si vous vous endormez "
                              "ou si votre attention décroche.")
        self.meta.setText(" · ".join(x for x in (profile_label, camera_label) if x))
        for t in self._tiles:
            t.set("—", FAINT)
        self.video.set_border(BORDER)

    def set_starting(self, message: str) -> None:
        self._set_primary(True)
        self.pause_btn.hide()
        self.calib_btn.hide()
        self.gauge.set_idle("camera")
        self.pill.set_state("Démarrage", ACCENT)
        self.title.setText("Démarrage…")
        self.sentence.setText(message or "Préparation de la caméra et du modèle de visage.")

    def set_paused(self, resume_at: str, profile_label: str) -> None:
        self._set_primary(False, "  Reprendre maintenant")
        self.gauge.set_idle("coffee")
        self.pill.set_state("En pause", VIOLET)
        self.title.setText("En pause")
        self.sentence.setText(f"La surveillance reprendra automatiquement à {resume_at}. "
                              "Profitez-en pour vous lever et regarder au loin.")
        self.meta.setText(profile_label)
        for t in self._tiles:
            t.set("—", FAINT)
        self.video.set_border(BORDER)

    def set_error(self, message: str) -> None:
        self._set_primary(False, "  Réessayer")
        self.gauge.set_idle("warning")
        self.pill.set_state("Erreur", DANGER)
        self.title.setText("La surveillance n'a pas pu démarrer")
        self.sentence.setText(message)

    def show_snapshot(self, snap, view: dict) -> None:
        if self.start_btn.property("running") != "true":
            self._set_primary(True)
        calibrating = view["calibrating"]
        self.pause_btn.setVisible(True)
        self.calib_btn.setVisible(not calibrating)
        if view["score"] is None:
            self.gauge.set_idle("camera" if calibrating else "people")
        else:  # même couleur que l'état annoncé, pour ne jamais se contredire
            self.gauge.set_value(view["score"], view["color"])
        self.pill.set_state(view["pill"], view["color"])
        self.title.setText(view["title"])
        self.sentence.setText(view["sentence"])
        self.meta.setText(view["meta"])

        perclos = snap.perclos * 100
        if snap.eyes_hidden:     # lunettes de soleil : rien de fiable à montrer
            self.t_eyes.set("—", FAINT, "yeux cachés")
            self.t_blinks.set("—", FAINT, "yeux cachés")
        else:
            self.t_eyes.set(f"{perclos:.0f} %",
                            DANGER if perclos > 18 else WARN if perclos > 10 else TEXT)
            self.t_blinks.set(f"{snap.blink_rate:.0f}" if snap.blink_rate else "—")
        self.t_yawns.set(str(snap.yawns), WARN if snap.yawns >= 3 else TEXT)

    def set_video_visible(self, on: bool) -> None:
        self._video_on = on
        self.video_btn.setText("  Masquer" if on else "  Afficher")
        self.video_btn.setIcon(glyph_icon("eye_off" if on else "eye", MUTED, 16))
        self.video_btn.setToolTip("Masquer la vidéo (mode discret)" if on else "Afficher la vidéo")

    def add_alert(self, stamp: str, message: str, level: str, key: int | None = None) -> None:
        self.feed.add(stamp, message, LEVEL_COLORS.get(level, ACCENT), key)

    def set_camera(self, state: str, message: str) -> None:
        """Bandeau « caméra perdue / masquée » ; retiré quand l'image revient."""
        if state == "ok":
            self.camera_banner.hide()
        else:
            self.camera_banner.show_message(message, "camera", DANGER)

    def set_quality(self, issue) -> None:
        """Affiche (ou retire) le problème d'image en cours ; None = image correcte."""
        code = issue.code if issue else ""
        if code == self._quality_code:
            return
        self._quality_code = code
        if issue is None or code in self._quality_hidden:
            self.quality_banner.hide()
            return
        self.quality_banner.show_message(f"<b>{issue.title}.</b> {issue.advice}", issue.icon, WARN)

    def reset_quality(self) -> None:
        """Nouvelle session : les messages masqués peuvent réapparaître."""
        self._quality_hidden.clear()
        self.set_quality(None)

    def _quality_dismissed(self) -> None:
        if self._quality_code:
            self._quality_hidden.add(self._quality_code)


# =================================================================== Détails
class DetailsPage(Page):
    def __init__(self, parent=None):
        super().__init__("Détails", "Toutes les mesures, en temps réel.", parent)
        left, right = columns(self.root, 3, 2)

        chart = Card("Dernière minute", "details")
        for text, color in (("Vigilance", OK), ("Ouverture des yeux", VIOLET)):
            dot = label("●")
            style(dot, "color: {fg}; font-size: 11px;", fg=color)
            chart.header.addWidget(dot)
            chart.header.addWidget(label(text, "small"))
            chart.header.addSpacing(6)
        self.spark = Sparkline([("vigilance", OK), ("yeux", VIOLET)])
        chart.body.addWidget(self.spark, 1)
        left.addWidget(chart, 1)

        grid = QtWidgets.QGridLayout()
        grid.setSpacing(14)
        self.t_perclos = StatTile("eye", "Yeux fermés", "du temps, sur 1 min")
        self.t_blinks = StatTile("eye", "Clignements", "par minute")
        self.t_blink_ms = StatTile("timer", "Clignement", "durée moyenne")
        self.t_yawns = StatTile("sleep", "Bâillements", "sur 5 min")
        self.t_head = StatTile("people", "Tête", "orientation")
        self.t_distance = StatTile("ruler", "Distance", "à l'écran")
        self.t_attention = StatTile("eye", "Attention", "score sur 100")
        self.t_fatigue = StatTile("health", "Fatigue", "score sur 100")
        self.t_session = StatTile("clock", "Session", "durée")
        tiles = (self.t_perclos, self.t_blinks, self.t_blink_ms, self.t_yawns, self.t_head,
                 self.t_distance, self.t_attention, self.t_fatigue, self.t_session)
        for i, tile in enumerate(tiles):
            grid.addWidget(tile, i // 3, i % 3)
        left.addLayout(grid)
        self._tiles = tiles

        alerts = Card("Journal des alertes", "ringer")
        self.feed = AlertFeed(100, "Les alertes de la session s'afficheront ici.",
                              scrollable=True)
        alerts.body.addWidget(self.feed, 1)
        self.footer = label("", "faint", wrap=True)
        alerts.body.addWidget(self.footer)
        right.addWidget(alerts, 1)
        self.reset()

    def reset(self) -> None:
        self.spark.clear()
        self.feed.clear()          # nouvelle session : pas d'alertes d'une session passée
        for t in self._tiles:
            t.set("—", FAINT)

    def show_snapshot(self, snap) -> None:
        perclos = snap.perclos * 100
        if snap.eyes_hidden:
            for tile in (self.t_perclos, self.t_blinks, self.t_blink_ms):
                tile.set("—", FAINT, "lunettes de soleil")
        else:
            self.t_perclos.set(f"{perclos:.0f} %",
                               DANGER if perclos > 18 else WARN if perclos > 10 else TEXT)
            self.t_blinks.set(f"{snap.blink_rate:.0f}" if snap.blink_rate else "—")
            self.t_blink_ms.set(f"{snap.blink_ms:.0f} ms" if snap.blink_ms else "—",
                                WARN if snap.blink_ms > 400 else TEXT)
        nods = (f"sur 5 min · {snap.nods} hochement{'s' if snap.nods > 1 else ''} de tête"
                if snap.nods else "sur 5 min")
        self.t_yawns.set(str(snap.yawns), WARN if snap.yawns >= 3 or snap.nods else TEXT, nods)
        if snap.face_present:
            head, normal = head_label(snap)
            if snap.phone:
                head, normal = "Téléphone", False
            self.t_head.set(head, TEXT if normal else WARN,
                            f"lacet {snap.yaw:+.0f}° · tangage {snap.pitch:+.0f}° · "
                            f"roulis {snap.roll:+.0f}°")
            close = 0 < snap.distance_cm < TOO_CLOSE_CM
            self.t_distance.set(f"{snap.distance_cm:.0f} cm" if snap.distance_cm else "—",
                                WARN if close else TEXT, "trop près" if close else None)
        else:
            self.t_head.set("—", FAINT, "visage absent")
            self.t_distance.set("—", FAINT)
        self.t_attention.set(f"{snap.attention:.0f}", score_color(snap.attention))
        self.t_fatigue.set(f"{snap.fatigue:.0f}", score_color(100 - snap.fatigue))
        self.t_session.set(fmt_duration(snap.session_s))

    def add_alert(self, stamp: str, message: str, level: str, key: int | None = None) -> None:
        self.feed.add(stamp, message, LEVEL_COLORS.get(level, ACCENT), key)


# =================================================================== Historique
WEEKDAYS = ("lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche")
MONTHS = ("janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août",
          "septembre", "octobre", "novembre", "décembre")


def long_date(day) -> str:
    return f"{WEEKDAYS[day.weekday()].capitalize()} {day.day} {MONTHS[day.month - 1]}"


def count_ticks(top: int) -> list[tuple[float, str]]:
    """Graduations rondes (0, milieu, haut) pour un nombre d'événements."""
    upper = 2
    for nice in (2, 4, 6, 8, 10, 20, 40, 60, 80, 100, 200, 400, 600, 800, 1000):
        upper = nice
        if nice >= top:
            break
    return [(0, "0"), (upper / 2, f"{upper // 2}"), (upper, f"{upper}")]


def daily_points(days: list[dict]) -> tuple[list[dict], int | None, str]:
    """Colonnes « vigilance par jour », jour à signaler et phrase de synthèse."""
    points = []
    for d in days:
        day, vig = d["day"], d["vigilance"]
        if vig is None:
            tip = f"{long_date(day)}\nAucune session"
        else:
            tip = (f"{long_date(day)}\nVigilance moyenne : {vig:.0f} %\n"
                   f"Temps surveillé : {fmt_duration(d['duration_s'])}\n"
                   f"Sessions : {d['sessions']} · alarmes : {d['alarms']}")
        points.append({"label": day.strftime("%d/%m"), "value": vig, "tip": tip,
                       "text": f"{vig:.0f} %" if vig is not None else ""})
    filled = [i for i, d in enumerate(days) if d["vigilance"] is not None]
    if not filled:
        return points, None, "Lancez une surveillance : vos journées s'afficheront ici."
    low = min(filled, key=lambda i: days[i]["vigilance"])
    if len(filled) == 1:
        summary = f"Une seule journée surveillée : {days[low]['vigilance']:.0f} % de vigilance."
    else:
        summary = (f"Journée la plus difficile : {long_date(days[low]['day']).lower()} "
                   f"({days[low]['vigilance']:.0f} %).")
    return points, low, summary


def hourly_points(hours: list[int]) -> tuple[list[dict], int | None, str]:
    """Colonnes « alertes de fatigue par heure », heure de pointe et conseil."""
    points = [{"label": f"{h} h", "value": n or None,
               "tip": f"De {h} h à {(h + 1) % 24} h\n"
                      + (f"{n} alerte{'s' if n > 1 else ''} de fatigue" if n
                         else "Aucune alerte de fatigue"),
               "text": str(n)} for h, n in enumerate(hours)]
    total = sum(hours)
    if not total:
        return points, None, "Aucune alerte de fatigue sur cette période."
    peak = max(range(24), key=lambda h: hours[h])
    if total < 3:
        return points, peak, "Encore trop peu d'alertes pour dégager une tendance."
    return points, peak, (f"Pic entre {peak} h et {(peak + 1) % 24} h : prévoyez une pause "
                          "un peu avant.")


class HistoryPage(Page):
    HEADERS = ["Date", "Profil", "Durée", "Vigilance moy.", "Vigilance min.", "Distrait",
               "Bâillements", "Alarmes"]
    PERIODS = ((7, "7 jours"), (30, "30 jours"), (90, "90 jours"))

    def __init__(self, parent=None):
        super().__init__("Historique", "Vos tendances et vos sessions.", parent)
        self.days = 30
        # Un seul rang de filtres, au-dessus de tout ce qu'il concerne.
        self.view = Segmented([("tendances", "Tendances"), ("sessions", "Sessions")],
                              "tendances", "Affichage")
        self.view.changed.connect(self._set_view)
        self.period = Segmented(self.PERIODS, self.days, "Période")
        self.period.changed.connect(self._set_period)
        self.actions.addWidget(self.view)
        self.actions.addWidget(self.period)

        tiles = QtWidgets.QHBoxLayout()
        tiles.setSpacing(14)
        self.t_count = StatTile("history", "Sessions", "sur la période")
        self.t_time = StatTile("clock", "Temps surveillé", "au total")
        self.t_avg = StatTile("health", "Vigilance", "moyenne")
        self.t_alarms = StatTile("warning", "Alarmes", "au total")
        for t in (self.t_count, self.t_time, self.t_avg, self.t_alarms):
            tiles.addWidget(t)
        self.root.addLayout(tiles)

        self.stack = QtWidgets.QStackedWidget()
        self.root.addWidget(self.stack, 1)

        trends = QtWidgets.QWidget()
        trends_lay = QtWidgets.QVBoxLayout(trends)
        trends_lay.setContentsMargins(0, 0, 0, 0)
        left, right = columns(trends_lay, 3, 2)
        daily = Card("Vigilance moyenne par jour", "health")
        self.daily_chart = ColumnChart("Aucune session sur cette période.")
        self.daily_chart.setAccessibleName("Vigilance moyenne par jour")
        daily.body.addWidget(self.daily_chart, 1)
        self.daily_note = label("", "small", wrap=True)
        daily.body.addWidget(self.daily_note)
        left.addWidget(daily, 1)
        hourly = Card("Fatigue selon l'heure", "clock")
        self.hourly_chart = ColumnChart("Aucune alerte de fatigue sur cette période.")
        self.hourly_chart.setAccessibleName("Alertes de fatigue selon l'heure de la journée")
        hourly.body.addWidget(self.hourly_chart, 1)
        self.hourly_note = label("", "small", wrap=True)
        hourly.body.addWidget(self.hourly_note)
        right.addWidget(hourly, 1)
        self.stack.addWidget(trends)

        sessions = QtWidgets.QWidget()
        sessions_lay = QtWidgets.QVBoxLayout(sessions)
        sessions_lay.setContentsMargins(0, 0, 0, 0)
        self.table = QtWidgets.QTableWidget(0, len(self.HEADERS))
        self.table.setHorizontalHeaderLabels(self.HEADERS)
        self.table.verticalHeader().hide()
        self.table.setShowGrid(False)
        self.table.setAlternatingRowColors(True)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.NoSelection)
        self.table.setFocusPolicy(Qt.NoFocus)
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        for col in (0, 1):  # date et profil : jamais tronqués
            self.table.horizontalHeader().setSectionResizeMode(
                col, QtWidgets.QHeaderView.ResizeToContents)
        self.table.verticalHeader().setDefaultSectionSize(38)
        sessions_lay.addWidget(self.table, 1)
        self.empty = label("Aucune session sur cette période. Les sessions de plus de "
                           "10 secondes apparaîtront ici.", "muted")
        sessions_lay.addWidget(self.empty, 1, Qt.AlignTop)
        self.stack.addWidget(sessions)

    def _set_view(self, view: str) -> None:
        self.stack.setCurrentIndex(0 if view == "tendances" else 1)

    def _set_period(self, days: int) -> None:
        self.days = days
        self.refresh()

    def refresh(self) -> None:
        sessions = sessions_in_period(self.days)
        self._fill_table(sessions)
        self._fill_tiles(sessions)
        points, low, note = daily_points(daily_summary(self.days))
        self.daily_chart.set_data(points, [(0, "0"), (50, "50"), (100, "100")], low, note)
        self.daily_note.setText(note)
        points, peak, note = hourly_points(fatigue_by_hour(self.days))
        top = max((pt["value"] or 0) for pt in points)
        self.hourly_chart.set_data(points, count_ticks(top), peak, note)
        self.hourly_note.setText(note)

    def _fill_table(self, sessions: list[dict]) -> None:
        self.table.setRowCount(len(sessions))
        for r, s in enumerate(sessions):
            profile = PROFILES.get(s["profile"])
            cells = [
                (datetime.fromtimestamp(s["started"]).strftime("%d/%m/%Y  %H:%M"), TEXT),
                (profile.label if profile else s["profile"], TEXT),
                (fmt_duration(s["duration_s"]), TEXT),
                (f"{s['avg_vigilance']:.0f} %", score_color(s["avg_vigilance"])),
                (f"{s['min_vigilance']:.0f} %", score_color(s["min_vigilance"])),
                (fmt_duration(s["distracted_s"]), TEXT),
                (str(s["yawns"]), TEXT),
                (str(s["alarms"]), DANGER if s["alarms"] else TEXT),
            ]
            for c, (text, color) in enumerate(cells):
                item = QtWidgets.QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignCenter)
                item.setForeground(QtGui.QBrush(qcolor(color)))
                self.table.setItem(r, c, item)
        self.empty.setVisible(not sessions)
        self.table.setVisible(bool(sessions))

    def _fill_tiles(self, sessions: list[dict]) -> None:
        total = sum(s["duration_s"] for s in sessions)
        self.t_count.set(str(len(sessions)) if sessions else "—")
        self.t_time.set(fmt_duration(total) if sessions else "—")
        if total > 0:
            avg = sum(s["avg_vigilance"] * s["duration_s"] for s in sessions) / total
            self.t_avg.set(f"{avg:.0f} %", score_color(avg))
        else:
            self.t_avg.set("—")
        alarms = sum(s["alarms"] for s in sessions)
        self.t_alarms.set(str(alarms) if sessions else "—", DANGER if alarms else TEXT)


# =================================================================== Réglages
class SettingsPage(Page):
    changed = QtCore.Signal(str, object)
    test_alarm = QtCore.Signal()
    autostart_changed = QtCore.Signal(bool)
    wizard_requested = QtCore.Signal()
    forget_requested = QtCore.Signal()
    eyes_delete_requested = QtCore.Signal()

    def __init__(self, autostart_supported: bool, parent=None):
        super().__init__("Réglages", "Enregistrés automatiquement.", parent)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        content = QtWidgets.QWidget()
        col = QtWidgets.QVBoxLayout(content)
        col.setContentsMargins(0, 0, 12, 0)
        col.setSpacing(18)
        scroll.setWidget(content)
        self.root.addWidget(scroll, 1)
        self._loading = False

        # ---- surveillance
        sec = self._section(col, "Surveillance", "eye")
        self.profile = QtWidgets.QComboBox()
        for key, p in PROFILES.items():
            self.profile.addItem(p.label, key)
        self.profile_desc = label("", "small", wrap=True)
        self._row(sec, "Profil d'utilisation", "Adapte les seuils et les alertes à votre activité.",
                  self.profile)
        sec.body.addWidget(self.profile_desc)
        self.profile.currentIndexChanged.connect(
            lambda: self._emit("profile", self.profile.currentData()))
        sec.body.addWidget(Separator())
        self.camera = QtWidgets.QComboBox()
        for i in range(6):
            self.camera.addItem("Caméra intégrée (0)" if i == 0 else f"Caméra {i}", i)
        self.camera.currentIndexChanged.connect(
            lambda: self._emit("camera", self.camera.currentData()))
        self.camera_row = self._row(sec, "Caméra", "Pris en compte au prochain démarrage.",
                                    self.camera)
        sec.body.addWidget(Separator())
        self.start_on_launch = self._toggle(
            sec, "start_on_launch", "Démarrer la surveillance à l'ouverture",
            "Lance la caméra dès que l'application s'ouvre.")
        sec.body.addWidget(Separator())
        self.detect_phone = self._toggle(
            sec, "detect_phone", "Détecter le téléphone",
            "Signale un téléphone tenu devant la caméra (conduite, étude, examen). "
            "Sans effet en confort visuel.")
        sec.body.addWidget(Separator())
        self.mode = self._combo(
            sec, "mode", "Personnes surveillées",
            "« Plusieurs personnes » suit chaque visage séparément, même de loin (salle, "
            "examen, poste de surveillance). Pris en compte au prochain démarrage.",
            [("Une personne (vous)", "personnel"), ("Plusieurs personnes", "supervision")])

        # ---- alertes
        sec = self._section(col, "Alertes", "ringer")
        self.sound = self._toggle(sec, "sound", "Sons", "Un son accompagne chaque alerte.")
        sec.body.addWidget(Separator())
        self.volume = self._combo(sec, "volume", "Volume", "Volume des sons d'alerte.",
                                  [(VOLUME_LABELS[v], v) for v in VOLUMES])
        sec.body.addWidget(Separator())
        self.fullscreen = self._toggle(
            sec, "fullscreen_alarm", "Alarme plein écran",
            "En cas d'endormissement, une alarme couvre l'écran et sonne jusqu'à votre réveil "
            "(yeux rouverts, ou clic sur « Je suis réveillé »). Elle devient plus forte après 10 s.")
        test = QtWidgets.QPushButton("Tester l'alarme")
        test.setCursor(Qt.PointingHandCursor)
        test.clicked.connect(self.test_alarm)
        self._row(sec, "", "", test).layout().setContentsMargins(0, 0, 0, 6)
        sec.body.addWidget(Separator())
        self.auto_stop = self._toggle(
            sec, "alarm_auto_stop", "Arrêter l'alarme au réveil",
            "L'alarme s'arrête d'elle-même quand vous rouvrez les yeux et les gardez ouverts "
            "3 s, sans cliquer (indispensable au volant). Si vos yeux se referment, elle "
            "repart. Désactivé : il faut cliquer sur « Je suis réveillé ».")
        sec.body.addWidget(Separator())
        self.notify = self._combo(sec, "notify", "Notifications Windows",
                                  "Quand la fenêtre est cachée ou réduite.",
                                  [(NOTIFY_LABELS[n], n) for n in NOTIFY_LEVELS])
        sec.body.addWidget(Separator())
        self.pause = self._combo(sec, "pause_min", "Durée d'une pause",
                                 "La surveillance reprend seule à la fin de la pause.",
                                 [(f"{m} min", m) for m in PAUSE_CHOICES])

        # ---- apprentissage
        sec = self._section(col, "Apprentissage", "lightbulb")
        self.learn = self._toggle(
            sec, "learn_feedback", "Apprendre de mes retours",
            "Sous chaque alerte, « Fausse alerte » ou « C'était juste ». Après quelques retours, "
            "les seuils de distraction s'ajustent à vous, dans des limites strictes. Les alarmes "
            "d'endormissement ne sont jamais assouplies ; les profils Conduite et Examen ne "
            "changent jamais. Tout reste sur ce PC.")
        sec.body.addWidget(Separator())
        self.portrait = self._toggle(
            sec, "learn_portrait", "Repères personnels",
            "Pendant les moments calmes, Fatigue Guard retient vos repères habituels (yeux au "
            "repos, clignements), un portrait par caméra. Ils corrigent la calibration si vous "
            "démarrez fatigué, en parlant ou avec des lunettes de soleil. Ils ne rendent jamais "
            "la détection d'endormissement moins sensible.")
        sec.body.addWidget(Separator())
        self.eyes_delete = QtWidgets.QPushButton("Supprimer mes images d'yeux")
        self.eyes_delete.setCursor(Qt.PointingHandCursor)
        self.eyes_delete.clicked.connect(self._confirm_eyes_delete)
        self._row(sec, "Modèle des yeux personnel",
                  "Facultatif. Lancez « fatigue-guard evaluate --collect-eyes » : pendant le test "
                  "guidé, de petites images de vos yeux (32×32, niveaux de gris) sont gardées sur "
                  "ce PC. Fatigue Guard apprend alors à reconnaître vos yeux, et n'adopte ce "
                  "modèle que s'il fait mieux que le modèle général.", self.eyes_delete)
        sec.body.addWidget(Separator())
        self.diagnostic = self._toggle(
            sec, "diagnostic_log", "Journal de diagnostic",
            "Enregistre pendant la surveillance uniquement des chiffres (angles de la tête, "
            "lecture des yeux et de la bouche, qualité de l'image, alertes et vos retours), "
            "jamais d'image, dans le dossier « diagnostics » des données locales. Sert à "
            "corriger les fausses alertes sur votre usage réel. Les 20 derniers journaux "
            "sont gardés.")
        sec.body.addWidget(Separator())
        self.learned = label("", "small", wrap=True)
        self.learned.setTextFormat(Qt.PlainText)
        forget = QtWidgets.QPushButton("Tout oublier")
        forget.setCursor(Qt.PointingHandCursor)
        forget.clicked.connect(self._confirm_forget)
        self._row(sec, "Ce que Fatigue Guard a appris", "", forget)
        sec.body.addWidget(self.learned)
        sec.body.addSpacing(6)
        self.set_learning([])

        # ---- affichage
        sec = self._section(col, "Affichage et confidentialité", "shield")
        self.theme = self._combo(sec, "theme", "Thème",
                                 "« Comme Windows » suit le mode clair ou sombre du système.",
                                 [(THEME_LABELS[t], t) for t in THEMES])
        sec.body.addWidget(Separator())
        self.show_video = self._toggle(
            sec, "show_video", "Afficher la vidéo",
            "Désactivé (mode discret), l'image de la caméra n'est jamais affichée ; "
            "l'analyse continue normalement.")
        sec.body.addWidget(Separator())
        self.landmarks = self._toggle(sec, "show_landmarks", "Points du visage",
                                      "Dessine les contours des yeux et de la bouche sur la vidéo.")
        sec.body.addWidget(Separator())
        self.mini = self._toggle(sec, "mini_window", "Mini-fenêtre flottante",
                                 "Une petite fenêtre toujours visible affiche votre état.")

        # ---- système
        sec = self._section(col, "Système", "settings")
        self.autostart = Toggle()
        self.autostart.setEnabled(autostart_supported)
        self.autostart.toggled.connect(self._autostart)
        self._row(sec, "Démarrer avec Windows",
                  "Fatigue Guard s'ouvre dans la zone de notification à l'ouverture de session "
                  "et lance la surveillance."
                  if autostart_supported else "Disponible uniquement sous Windows.",
                  self.autostart)
        sec.body.addWidget(Separator())
        folder = QtWidgets.QPushButton("Ouvrir le dossier")
        folder.setCursor(Qt.PointingHandCursor)
        folder.clicked.connect(lambda: QtGui.QDesktopServices.openUrl(
            QtCore.QUrl.fromLocalFile(str(DATA_DIR))))
        self._row(sec, "Données locales",
                  f"Historique et réglages : {DATA_DIR}. Aucune image n'y est enregistrée, sauf "
                  "les images d'yeux que vous collectez vous-même (modèle des yeux personnel).",
                  folder)
        sec.body.addWidget(Separator())
        wizard = QtWidgets.QPushButton("Relancer l'assistant")
        wizard.setCursor(Qt.PointingHandCursor)
        wizard.clicked.connect(self.wizard_requested)
        self._row(sec, "Assistant de démarrage",
                  "Choix du profil, test de la caméra et de l'éclairage, préférences.", wizard)

        about = label(f"Fatigue Guard {__version__} · Traitement 100 % local, aucune image "
                      "envoyée · Licence MIT", "faint", wrap=True)
        col.addWidget(about)
        col.addStretch(1)

    # ------------------------------------------------------------ aides
    def _section(self, col: QtWidgets.QVBoxLayout, title: str, icon: str) -> Card:
        card = Card(margins=(22, 16, 22, 10))
        card.body.setSpacing(0)
        head = QtWidgets.QHBoxLayout()
        head.setSpacing(8)
        head.addWidget(IconLabel(icon, 16, ACCENT))
        head.addWidget(label(title, "sectionTitle"))
        head.addStretch(1)
        card.body.addLayout(head)
        card.body.addSpacing(6)
        col.addWidget(card)
        return card

    def _row(self, card: Card, title: str, desc: str, control) -> SettingRow:
        row = SettingRow(title, desc, control)
        card.body.addWidget(row)
        return row

    def _toggle(self, card: Card, key: str, title: str, desc: str) -> Toggle:
        t = Toggle()
        t.toggled.connect(lambda on: self._emit(key, on))
        self._row(card, title, desc, t)
        return t

    def _combo(self, card: Card, key: str, title: str, desc: str, items) -> QtWidgets.QComboBox:
        box = QtWidgets.QComboBox()
        for text, value in items:
            box.addItem(text, value)
        box.currentIndexChanged.connect(lambda: self._emit(key, box.currentData()))
        self._row(card, title, desc, box)
        return box

    def _emit(self, key: str, value) -> None:
        if key == "profile":
            self.profile_desc.setText(PROFILES[value].description)
        if not self._loading:
            self.changed.emit(key, value)

    def _autostart(self, on: bool) -> None:
        if not self._loading:
            self.autostart_changed.emit(on)

    def _confirm_forget(self) -> None:
        answer = QtWidgets.QMessageBox.question(
            self, "Tout oublier",
            "Effacer vos retours sur les alertes, vos ressentis de fin de session et vos "
            "repères personnels ?\nFatigue Guard reviendra aux réglages d'usine. L'historique "
            "des sessions est conservé.")
        if answer == QtWidgets.QMessageBox.Yes:
            self.forget_requested.emit()

    def _confirm_eyes_delete(self) -> None:
        answer = QtWidgets.QMessageBox.question(
            self, "Supprimer mes images d'yeux",
            "Effacer toutes les images de vos yeux et le modèle des yeux personnel ?\n"
            "Le modèle général sera utilisé à la prochaine session.")
        if answer == QtWidgets.QMessageBox.Yes:
            self.eyes_delete_requested.emit()

    def set_eye_images(self, present: bool) -> None:
        self.eyes_delete.setEnabled(present)

    def set_learning(self, lines: list[str]) -> None:
        """Résumé de ce qui a été appris, une ligne par réglage."""
        self.learned.setText("\n".join(f"• {line}" for line in lines) if lines else
                             "Rien pour l'instant : vos retours et vos repères apparaîtront ici.")

    # ------------------------------------------------------------ données
    def load(self, s: Settings, autostart_on: bool) -> None:
        self._loading = True
        try:
            self.profile.setCurrentIndex(max(0, self.profile.findData(s.profile)))
            self.profile_desc.setText(PROFILES[s.profile].description)
            self.camera.setCurrentIndex(max(0, self.camera.findData(s.camera)))
            self.start_on_launch.setChecked(s.start_on_launch)
            self.detect_phone.setChecked(s.detect_phone)
            self.learn.setChecked(s.learn_feedback)
            self.portrait.setChecked(s.learn_portrait)
            self.diagnostic.setChecked(s.diagnostic_log)
            self.mode.setCurrentIndex(max(0, self.mode.findData(s.mode)))
            self.auto_stop.setChecked(s.alarm_auto_stop)
            self.sound.setChecked(s.sound)
            self.volume.setCurrentIndex(max(0, self.volume.findData(s.volume)))
            self.fullscreen.setChecked(s.fullscreen_alarm)
            self.notify.setCurrentIndex(max(0, self.notify.findData(s.notify)))
            self.pause.setCurrentIndex(max(0, self.pause.findData(s.pause_min)))
            self.theme.setCurrentIndex(max(0, self.theme.findData(s.theme)))
            self.show_video.setChecked(s.show_video)
            self.landmarks.setChecked(s.show_landmarks)
            self.mini.setChecked(s.mini_window)
            self.autostart.setChecked(autostart_on)
        finally:
            self._loading = False

    def set_running(self, running: bool) -> None:
        self.camera.setEnabled(not running)

