"""Analyse temporelle : transforme les mesures image par image en état de vigilance.

Ce module ne dépend ni de la caméra ni de l'interface : on lui fournit un
horodatage et des mesures, il renvoie un `Snapshot`. Il est donc testable
sans matériel.
"""
from __future__ import annotations

import statistics
from collections import deque
from dataclasses import asdict, dataclass, field

from .config import Profile
from .features import FaceMetrics
from .learning.feedback import LOCKED_PROFILES
from .learning.portrait import EYE_MARGIN, JAW_MARGIN, Portrait, Sampler

# États possibles
CALIBRATION = "CALIBRATION"
ATTENTIF = "ATTENTIF"
DISTRAIT = "DISTRAIT"
FATIGUE = "FATIGUE"
SOMNOLENT = "SOMNOLENT"
ABSENT = "ABSENT"

STATE_LABELS = {
    CALIBRATION: "Calibration…",
    ATTENTIF: "Attentif",
    DISTRAIT: "Distrait",
    FATIGUE: "Fatigue",
    SOMNOLENT: "Somnolence",
    ABSENT: "Absent",
}

CALIBRATION_S = 5.0
CALIB_MAX_S = 20.0       # au-delà, on calibre avec ce qu'on a
CALIB_SPREAD_DEG = 8.0   # dispersion tolérée de la tête pendant la calibration
WINDOW_S = 60.0          # fenêtre PERCLOS / clignements
PERCLOS_MIN_WINDOW_S = 20.0
ATTENTION_WINDOW_S = 30.0
EVENT_WINDOW_S = 300.0   # bâillements, hochements (fenêtre du score de fatigue)
BLINK_MIN_S = 0.04
BLINK_MAX_S = 0.6
YAWN_S = 1.5
# Mesuré sur un vrai bâillement : la bouche plafonne vers 0,30-0,55 ; la parole
# dépasse rarement 0,30 et jamais 1,5 s d'affilée.
YAWN_LEVEL = 0.32
GAZE_AWAY = 0.6          # regard latéral (blendshapes, -1..1) compté comme « ailleurs »
BRIEF_LOSS_S = 0.6       # trou de détection toléré sans remettre les chronos à zéro
BREAK_RESET_S = 120.0    # absence qui compte comme une vraie pause
MAX_DT = 0.5
# La distance est une estimation (la focale de la webcam est supposée) : on
# garde un seuil prudent pour ne pas harceler l'utilisateur.
TOO_CLOSE_CM = 30.0

# Postures de sommeil (angles relatifs à la position calibrée).
HEAD_BACK_DEG = 18.0     # tête basculée en arrière
HEAD_TILT_DEG = 20.0     # tête penchée vers l'épaule
DEEP_BACK_DEG = 28.0     # angles francs : alarme si la posture est tenue, immobile
DEEP_TILT_DEG = 32.0
STILL_WINDOW_S = 2.5     # fenêtre d'observation du mouvement de la tête
# Tête en arrière, la mesure d'angle saute de ±10° d'une image à l'autre alors
# que la tête est immobile. On compare donc la médiane de la première moitié de
# la fenêtre à celle de la seconde : seul un vrai déplacement les sépare.
MOVING_SHIFT_DEG = 8.0
# Tête en arrière, la caméra voit les yeux par en dessous : fermés, ils ne
# donnent que ~0,45 au lieu de ~0,8. On abaisse donc le niveau « probablement
# fermés » de cette marge, uniquement pour pondérer la posture.
POSE_EYE_MARGIN = 0.08
EVIDENCE_CLOSED = 3.0    # vitesse du compteur de sommeil selon l'état des yeux
EVIDENCE_OPEN = 0.4
LOST_ALARM_MAX_S = 15.0  # durée max de l'alarme « visage perdu »
POSTURE_LABELS = {"back": "Tête en arrière", "tilt": "Tête penchée sur le côté",
                  "down": "Tête baissée"}

# Hochements (« piquer du nez ») : la tête tombe vers l'avant, yeux fermés, puis
# se redresse d'un coup. Un coup d'œil au clavier descend aussi, mais les yeux
# restent ouverts ; lire ou regarder son téléphone laisse la tête en bas.
NOD_START_DEG = 4.0      # début de la chute, au-dessus du niveau de repos
NOD_DROP_DEG = 12.0      # amplitude minimale de la chute
NOD_DROP_MAX_S = 1.5     # la chute est rapide
NOD_RECOVER_MAX_S = 1.2  # et le redressement aussi
NOD_RECOVER_FRAC = 0.5   # la tête remonte au moins de la moitié de la chute
NOD_EYES_CLOSED = 0.6    # part des images « yeux fermés » pendant la chute
NOD_REST_S = 2.0         # fenêtre du niveau de repos
NOD_REST_BACK_DEG = 8.0  # au repos, la tête ne doit pas être basculée en arrière
NOD_REPEAT_S = 120.0     # deux hochements en 2 min : alarme
NOD_DEDUP_S = 3.0        # un hochement vu par deux détecteurs n'est compté qu'une fois
BLINK_MIN_FPS = 12.0     # en dessous, la durée des clignements n'est pas mesurable
# Yeux invisibles (lunettes de soleil) : on reconnaît le hochement à sa forme.
# La tête tombe, puis se relève en sursaut, nettement plus vite ; un coup d'œil
# au tableau de bord descend et remonte à la même vitesse.
NOD_BLIND_DROP_DEG = 15.0
NOD_BLIND_SNAP = 1.6     # vitesse de redressement / vitesse de chute
PHONE_GRACE_S = 1.2      # le téléphone n'est cherché que ~3 fois par seconde

# Bâillement caché derrière la main : la main couvre la bouche quelques
# secondes, et au moins un indice d'ouverture (menton qui descend, bouche
# encore lisible, yeux plissés) apparaît. Tousser est trop bref ; réfléchir,
# la main sur la bouche, ne montre aucun de ces indices.
COVER_MIN_S = 1.5
COVER_MAX_S = 8.0
COVER_GRACE_S = 0.8      # les mains ne sont cherchées que ~3 fois par seconde
JAW_DROP = 0.12          # menton plus bas de 12 % que la référence calibrée
COVER_EYES_S = 0.5       # yeux plissés au moins ce temps pendant l'épisode
EYE_REBASE_S = 3.0       # référence des yeux reprise après le retrait des lunettes

COOLDOWN = {"alarm": 2.5, "warn": 20.0, "info": 120.0}


class NodDetector:
    """Repère un hochement de somnolence dans la suite des angles de la tête.

    `update()` reçoit l'inclinaison (degrés, positive vers le bas, relative à
    la calibration) et l'état des yeux (None s'il est illisible) ; il renvoie
    True à l'image où un hochement complet (chute + redressement) vient
    d'être reconnu.
    """

    def __init__(self):
        self._hist: deque[tuple[float, float]] = deque()   # (t, pitch) au repos
        self._phase = "idle"       # idle -> drop -> (hochement | settle)
        self._rest = 0.0
        self._start = 0.0
        self._peak = 0.0
        self._t_peak = 0.0
        self._t_leave = 0.0        # dernier instant encore près du point bas
        self._drop: list[tuple[float, float]] = []   # trajectoire de la chute
        self._frames = 0
        self._closed = 0
        self._known = 0

    def _rest_level(self, t: float, pitch: float) -> float:
        while self._hist and t - self._hist[0][0] > NOD_REST_S:
            self._hist.popleft()
        if not self._hist:
            return pitch
        return statistics.median(p for _, p in self._hist)

    def update(self, t: float, pitch: float, eyes_closed: bool | None,
               roll: float = 0.0) -> bool:
        if self._phase == "idle":
            if pitch < -NOD_REST_BACK_DEG or abs(roll) > HEAD_TILT_DEG:
                # Tête en arrière ou sur l'épaule : l'angle mesuré y saute de
                # ±10° d'une image à l'autre. On ne part que d'une tête droite.
                self._hist.clear()
                return False
            rest = self._rest_level(t, pitch)
            if pitch - rest > NOD_START_DEG and len(self._hist) >= 5:
                self._phase, self._rest, self._start = "drop", rest, t
                self._peak, self._t_peak, self._t_leave = pitch, t, t
                self._drop = [(t, pitch)]
                self._frames = 1
                self._known = int(eyes_closed is not None)
                self._closed = int(bool(eyes_closed))
            else:
                self._hist.append((t, pitch))
            return False

        if self._phase == "drop":
            self._frames += 1
            self._drop.append((t, pitch))
            if eyes_closed is not None:
                self._known += 1
                self._closed += int(eyes_closed)
            if pitch > self._peak:
                self._peak, self._t_peak = pitch, t
            amplitude = self._peak - self._rest
            if pitch >= self._peak - 0.15 * amplitude:
                self._t_leave = t
            recovered = pitch <= self._peak - NOD_RECOVER_FRAC * amplitude
            too_slow = (t - self._t_peak > NOD_RECOVER_MAX_S
                        or self._t_peak - self._start > NOD_DROP_MAX_S)
            if not (recovered or too_slow):
                return False
            self._phase = "settle"
            # Tête restée en bas (lecture, téléphone) ou petit mouvement :
            # ce n'est pas un hochement.
            if not recovered or too_slow or amplitude < NOD_DROP_DEG:
                return False
            if self._known >= self._frames / 2:
                # Yeux lisibles : ouverts, c'est un coup d'œil volontaire.
                return self._closed / self._known >= NOD_EYES_CLOSED
            # Yeux invisibles : chute franche et redressement en sursaut.
            near = self._rest + 0.85 * amplitude
            t_near = next((tt for tt, pp in self._drop if pp >= near), self._t_peak)
            fall = (near - self._rest) / max(t_near - self._start, 1e-3)
            snap = (self._peak - pitch) / max(t - self._t_leave, 1e-3)
            return amplitude >= NOD_BLIND_DROP_DEG and snap >= NOD_BLIND_SNAP * fall

        # settle : on attend le retour au repos (ou une nouvelle position stable).
        if pitch - self._rest <= NOD_START_DEG or t - self._start > 4.0:
            self._phase = "idle"
            self._hist.clear()
        return False

    def reset(self) -> None:
        self.__init__()


@dataclass
class Alert:
    kind: str      # identifiant stable : microsleep, look_away, yawn…
    level: str     # info | warn | alarm
    message: str
    t: float = 0.0
    # Mesures au moment de l'alerte (angles, durées) : conservées avec votre
    # retour « fausse alerte / c'était juste » pour l'apprentissage local.
    data: dict = field(default_factory=dict)


@dataclass
class Snapshot:
    """État complet à un instant donné (sérialisable en JSON)."""

    t: float = 0.0
    profile: str = ""
    state: str = CALIBRATION
    state_label: str = STATE_LABELS[CALIBRATION]
    vigilance: float = 100.0
    fatigue: float = 0.0
    attention: float = 100.0
    perclos: float = 0.0
    blink_rate: float = 0.0
    blink_ms: float = 0.0
    yawns: int = 0
    nods: int = 0              # hochements de somnolence sur 5 min
    phone: bool = False        # téléphone visible en ce moment
    eyes_hidden: bool = False  # lunettes de soleil : yeux non surveillés
    eyes_degraded: bool = False  # image difficile : renfort par les mouvements de la tête
    blinks_measurable: bool = True  # caméra assez rapide pour mesurer les clignements
    hand_mouth: bool = False   # main devant la bouche en ce moment
    eye_open: float = 1.0
    mouth_open: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0
    roll: float = 0.0
    distance_cm: float = 0.0
    face_present: bool = False
    n_faces: int = 0
    eyes_closed_s: float = 0.0
    away_s: float = 0.0
    session_s: float = 0.0
    calibration: float = 0.0
    alarm: bool = False
    reason: str = ""
    quality: str = ""          # problème d'image en cours (code de quality.ISSUES), sinon ""
    alerts: list[Alert] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


class _Sustained:
    """Durée pendant laquelle une condition reste vraie (tolère un bref trou)."""

    def __init__(self, grace: float = 0.25):
        self.grace = grace
        self.start: float | None = None
        self.last_true = 0.0

    def update(self, t: float, cond: bool) -> float:
        if cond:
            if self.start is None:
                self.start = t
            self.last_true = t
        elif self.start is not None and t - self.last_true > self.grace:
            self.start = None
        return 0.0 if self.start is None else t - self.start

    def reset(self) -> None:
        self.start = None


def _clip01(x: float) -> float:
    return 0.0 if x < 0.0 else 1.0 if x > 1.0 else x


class FatigueAnalyzer:
    def __init__(self, profile: Profile, tuning: dict[str, float] | None = None,
                 portrait: Portrait | None = None):
        self.profile = profile
        # Portrait personnel (learning/portrait.py) : garde-fou de la calibration
        # et repères de confort ; les moments calmes de la session l'enrichissent.
        self.portrait: Portrait | None = portrait
        self.sampler = Sampler()
        self.portrait_used = False    # la calibration a été corrigée par le portrait
        self._calm_prev = False
        # Ajustements appris de vos retours (learning/feedback.py) : des
        # multiplicateurs ≥ 1 sur quelques seuils de distraction, jamais sur
        # les alarmes d'endormissement.
        self.tuning: dict[str, float] = dict(tuning or {})
        self.max_fatigue = 0.0
        self.t0: float | None = None
        self.last_t: float | None = None

        # Calibration
        self._calib: deque[tuple[float, FaceMetrics]] = deque()   # fenêtre glissante
        self._calib_time = 0.0
        self.calibrated = False
        self.base_eye = 0.1
        self.base_pitch = 0.0
        self.base_yaw = 0.0
        self.base_roll = 0.0
        self.base_jaw = 0.0

        # Yeux cachés (lunettes de soleil)
        self._eyes_hidden = False
        self._calib_hidden = False    # référence des yeux prise derrière des lunettes
        self._rebase: list[float] | None = None   # mesures pour reprendre cette référence
        self._rebase_start = 0.0

        # Bâillement caché derrière la main : épisode en cours
        self._cover: dict | None = None

        # Fenêtres glissantes : (t, dt, yeux fermés, distrait, présent)
        self._frames: deque[tuple[float, float, bool, bool, bool]] = deque()
        self._blinks: deque[tuple[float, float]] = deque()      # (t, durée)
        self._long_closures: deque[float] = deque()
        self._yawns: deque[float] = deque()
        self._nods: deque[float] = deque()

        # Yeux
        self._eye_is_closed = False
        self._eye_hist: deque[float] = deque(maxlen=3)
        self._closure_start = 0.0
        self._closure_alarmed = False

        # Conditions maintenues
        self._yawn = _Sustained(0.3)
        self._yawn_counted = False
        self._head_down = _Sustained(0.4)
        self._nod = NodDetector()
        self._nod_shape = NodDetector()   # yeux ignorés : renfort quand l'image est difficile
        self._last_nod_t = -1e9
        self._frame_dt: float | None = None
        self._phone = _Sustained(PHONE_GRACE_S)
        self._away = _Sustained(0.4)
        self._absent = _Sustained(0.0)
        self._multi = _Sustained(0.5)
        self._close = _Sustained(1.0)
        self._present_since: float | None = None

        # Postures de sommeil
        self._posture = _Sustained(0.5)
        self._posture_kind = ""
        self._sleep_counted = False
        self._sleep_evidence = 0.0    # secondes « équivalent sommeil » accumulées
        self._posture_frames = 0      # images dans la posture en cours…
        self._posture_open = 0        # …dont avec les yeux nettement ouverts
        self._deep = False
        self._lost_in_posture = False
        self._pose_hist: deque[tuple[float, float, float, float]] = deque()
        self._last_risk_t = -1e9      # dernier instant « yeux fermés » ou posture anormale
        self._was_present = False
        self._lost_asleep = False     # visage perdu juste après un signe d'endormissement

        self._fatigue = 0.0
        self._last_alert: dict[str, float] = {}

        # Statistiques de session
        self.total_blinks = 0
        self.total_yawns = 0
        self.total_alarms = 0
        self.distracted_s = 0.0
        self.present_s = 0.0
        self._vig_sum = 0.0
        self._vig_time = 0.0
        self.min_vigilance = 100.0

    # ------------------------------------------------------------------ utils
    @property
    def mean_vigilance(self) -> float:
        return self._vig_sum / self._vig_time if self._vig_time > 0 else 100.0

    def recalibrate(self) -> None:
        self._calib.clear()
        self._calib_time = 0.0
        self.calibrated = False
        self._rebase = None

    def _tune(self, key: str) -> float:
        return max(1.0, float(self.tuning.get(key, 1.0)))

    def _alert(self, out: list[Alert], t: float, kind: str, level: str, msg: str,
               data: dict | None = None) -> None:
        last = self._last_alert.get(kind)
        if last is not None and t - last < COOLDOWN[level]:
            return
        self._last_alert[kind] = t
        if level == "alarm":
            self.total_alarms += 1
        out.append(Alert(kind, level, msg, t, data or {}))

    @staticmethod
    def _calib_stable(frames: list[FaceMetrics]) -> bool:
        """Tête stable (dispersion 10e-90e centile) et yeux ouverts la plupart du temps."""
        def spread(values: list[float]) -> float:
            values = sorted(values)
            return values[int(0.9 * (len(values) - 1))] - values[int(0.1 * (len(values) - 1))]

        if any(spread([getattr(x, axis) for x in frames]) > CALIB_SPREAD_DEG
               for axis in ("pitch", "yaw", "roll")):
            return False
        if sum(x.eyes_hidden for x in frames) > len(frames) / 2:
            return True     # lunettes : les yeux ne peuvent pas servir de critère
        return statistics.median(x.eye_closed for x in frames) < 0.4

    def _personal(self, name: str) -> float | None:
        return self.portrait.get(name) if self.portrait is not None else None

    def _eye_ceiling(self, base: float) -> float:
        """La référence des yeux ne peut pas être plus « fermée » que votre habitude."""
        rest = self._personal("eye_rest")
        if rest is not None and base > rest + EYE_MARGIN:
            self.portrait_used = True
            return rest + EYE_MARGIN
        return base

    def _apply_portrait(self) -> None:
        """Corrige la calibration avec le portrait (seulement vers plus de sensibilité)."""
        rest = self._personal("eye_rest")
        if rest is not None and self._calib_hidden:
            # Lunettes de soleil dès le départ : la mesure des yeux est impossible.
            self.base_eye = rest
            self.portrait_used = True
        else:
            self.base_eye = self._eye_ceiling(self.base_eye)
        jaw = self._personal("jaw_rest")
        if jaw is not None and (self.base_jaw <= 0 or self.base_jaw > jaw * (1 + JAW_MARGIN)):
            # Bouche ouverte (parole) pendant la calibration : on garde votre repère.
            self.base_jaw = jaw * (1 + JAW_MARGIN)
            self.portrait_used = True

    def _comfort(self) -> tuple[float, float]:
        """Durée « longue » d'un clignement et fréquence « faible », réglées sur vous.

        Bornes étroites, et réglages d'usine en conduite et en examen.
        """
        slow, rare = 0.18, 7.0
        if self.profile.key in LOCKED_PROFILES:
            return slow, rare
        blink_ms = self._personal("blink_ms")
        if blink_ms is not None:
            slow = min(0.26, max(0.18, blink_ms / 1000.0 + 0.04))
        rate = self._personal("blink_rate")
        if rate is not None:
            rare = min(7.0, max(4.0, 0.5 * rate))
        return slow, rare

    def _eye_thresholds(self) -> tuple[float, float]:
        on = min(0.70, max(0.45, self.base_eye + 0.35))
        return on, on - 0.15

    @staticmethod
    def _prune(dq: deque, t: float, window: float) -> None:
        while dq and t - (dq[0][0] if isinstance(dq[0], tuple) else dq[0]) > window:
            dq.popleft()

    # ----------------------------------------------------------------- update
    def update(self, t: float, m: FaceMetrics | None, n_faces: int = 0,
               phone: bool | None = None) -> Snapshot:
        """`phone` : téléphone visible (None = non recherché sur cette image)."""
        if self.t0 is None:
            self.t0 = t
        dt = 0.0 if self.last_t is None else min(MAX_DT, max(0.0, t - self.last_t))
        self.last_t = t
        if dt > 0:
            # Intervalle moyen entre deux images : sert à savoir si les clignements
            # (100 à 400 ms) sont mesurables.
            self._frame_dt = dt if self._frame_dt is None else 0.95 * self._frame_dt + 0.05 * dt
        p = self.profile
        alerts: list[Alert] = []
        present = m is not None

        snap = Snapshot(t=t, profile=p.key, face_present=present, n_faces=n_faces,
                        session_s=t - self.t0, phone=bool(phone))

        # ---------------------------------------------------------- absence
        absent_for = self._absent.update(t, not present)
        if not present:
            if self._was_present:
                # Le visage vient de disparaître. Si la tête basculait ou si les
                # yeux étaient fermés juste avant, ce n'est pas une absence :
                # la personne s'est probablement affaissée hors du champ.
                self._was_present = False
                self._lost_asleep = self.calibrated and t - self._last_risk_t <= 1.2
                self._lost_in_posture = self._lost_asleep and self._posture.start is not None
            if absent_for > BREAK_RESET_S:
                self._present_since = None
            if absent_for > BRIEF_LOSS_S:
                # Aux angles extrêmes le visage disparaît par à-coups : on ne
                # remet les chronos à zéro qu'après un vrai trou.
                self._eye_is_closed = False
                self._yawn.reset()
                self._head_down.reset()
                self._away.reset()
            if self._lost_in_posture and absent_for <= LOST_ALARM_MAX_S:
                # La posture est présumée tenue pendant que le visage est perdu.
                self._posture.update(t, True)
                if self._deep:
                    self._sleep_evidence += dt
            else:
                self._posture.reset()
                self._sleep_evidence = 0.0
            lost = (self._lost_asleep
                    and max(1.0, p.microsleep_s * 1.5) <= absent_for <= LOST_ALARM_MAX_S)
            asleep = self._lost_in_posture and self._sleep_evidence >= p.posture_s
            is_absent = p.absent_s > 0 and absent_for >= p.absent_s * self._tune("absent_delay")
            self._frames.append((t, dt, lost or asleep, is_absent or lost or asleep, False))
            self._prune(self._frames, t, WINDOW_S)
            if lost or asleep:
                self._alert(alerts, t, "sleep_lost", "alarm",
                            "Votre tête a basculé hors du champ — réveillez-vous !")
                return self._finish(snap, t, dt, alerts, distracted=True, absent=False,
                                    away_s=absent_for, reason="",
                                    critical="Tête basculée hors du champ")
            if is_absent:
                self._alert(alerts, t, "absent", p.absent_level,
                            "Visage non détecté — êtes-vous toujours là ?",
                            {"absent_s": round(absent_for, 1)})
            return self._finish(snap, t, dt, alerts, distracted=is_absent,
                                absent=absent_for >= max(1.0, min(p.absent_s or 3.0, 3.0)),
                                away_s=absent_for, reason="Visage non détecté")

        self._was_present = True
        self._lost_asleep = False
        if self._present_since is None:
            self._present_since = t
        self.present_s += dt

        # ------------------------------------------------------ calibration
        if not self.calibrated:
            # Fenêtre glissante de 5 s : on ne calibre que sur un moment où la
            # tête est stable et les yeux ouverts. Sinon (personne qui s'installe,
            # yeux encore fermés) la référence serait faussée pour toute la session.
            self._calib.append((t, m))
            self._calib_time += dt
            while t - self._calib[0][0] > CALIBRATION_S:
                self._calib.popleft()
            frames = [x for _, x in self._calib]
            full = t - self._calib[0][0] >= CALIBRATION_S - 0.5 and len(frames) >= 15
            if full and (self._calib_stable(frames) or self._calib_time >= CALIB_MAX_S):
                eyes = sorted(x.eye_closed for x in frames)
                # Quartile bas : ignore les clignements pendant la calibration.
                self.base_eye = min(0.35, eyes[len(eyes) // 4])
                self.base_pitch = statistics.median(x.pitch for x in frames)
                self.base_yaw = statistics.median(x.yaw for x in frames)
                self.base_roll = statistics.median(x.roll for x in frames)
                self.base_jaw = statistics.median(x.jaw for x in frames)
                self._calib_hidden = sum(x.eyes_hidden for x in frames) > len(frames) / 2
                self._apply_portrait()
                self.calibrated = True
                self._calib.clear()
        if self.calibrated:
            snap.calibration = 1.0
        else:
            span = t - self._calib[0][0] if self._calib else 0.0
            snap.calibration = min(0.95, span / CALIBRATION_S)

        pitch = m.pitch - self.base_pitch
        yaw = m.yaw - self.base_yaw
        roll = m.roll - self.base_roll
        snap.pitch, snap.yaw, snap.roll = pitch, yaw, roll
        snap.distance_cm = m.distance_cm
        snap.mouth_open = m.mouth_open

        # ------------------------------------------------------------- yeux
        # Lunettes de soleil : l'état des yeux devient illisible (MediaPipe les
        # croit ouverts). On ne bascule pas pendant une fermeture en cours, pour
        # ne jamais couper une alarme de micro-sommeil.
        hidden = m.eyes_hidden and (self._eyes_hidden or not self._eye_is_closed)
        if hidden != self._eyes_hidden:
            self._eyes_hidden = hidden
            self._eye_hist.clear()
            if hidden:
                self._eye_is_closed = False
            elif self._calib_hidden:
                # Lunettes retirées, mais la référence des yeux a été prise
                # derrière elles : on la reprend sur quelques secondes.
                self._rebase, self._rebase_start = [], t
        if self._rebase is not None and not hidden:
            self._rebase.append(m.eye_closed)
            if t - self._rebase_start >= EYE_REBASE_S:
                values = sorted(self._rebase)
                self.base_eye = self._eye_ceiling(min(0.35, values[len(values) // 4]))
                self._rebase, self._calib_hidden = None, False
        blind = self._eyes_hidden or self._rebase is not None
        snap.eyes_hidden = blind

        on, off = self._eye_thresholds()
        if blind:
            eye = self.base_eye
            closed_now = False
            self._eye_is_closed = False
        else:
            self._eye_hist.append(m.eye_closed)
            eye = statistics.median(self._eye_hist)
            snap.eye_open = _clip01(1.0 - (eye - self.base_eye) / max(0.2, on - self.base_eye))
            closed_now = eye > (off if self._eye_is_closed else on)
        if closed_now and not self._eye_is_closed:
            self._eye_is_closed = True
            self._closure_start = t
            self._closure_alarmed = False
        elif not closed_now and self._eye_is_closed:
            self._eye_is_closed = False
            dur = t - self._closure_start
            if BLINK_MIN_S <= dur <= BLINK_MAX_S:
                self._blinks.append((t, dur))
                self.total_blinks += 1
                if self._calm_prev:
                    self.sampler.add_blink(dur)
        closed_for = t - self._closure_start if self._eye_is_closed else 0.0
        snap.eyes_closed_s = closed_for

        if closed_for > 0.3:
            self._last_risk_t = t

        critical = ""
        microsleep = self.calibrated and closed_for >= p.microsleep_s
        if microsleep:
            critical = "Yeux fermés"
            if not self._closure_alarmed:
                self._closure_alarmed = True
                self._long_closures.append(t)
            self._alert(alerts, t, "microsleep", "alarm",
                        f"Yeux fermés depuis {closed_for:.1f} s — réveillez-vous !",
                        {"closed_s": round(closed_for, 2), "eye": round(eye, 2),
                         "pitch": round(pitch, 1)})

        # ------------------------------------------------------ bâillements
        yawn_level = min(0.9, YAWN_LEVEL * self._tune("yawn_level"))
        yawn_for = self._yawn.update(t, m.mouth_open > yawn_level)
        if yawn_for >= YAWN_S and not self._yawn_counted:
            self._yawn_counted = True
            self._count_yawn(t, alerts)
        elif yawn_for == 0.0:
            self._yawn_counted = False

        # --- Bâillement caché derrière la main.
        snap.hand_mouth = bool(m.hand_mouth)
        if m.hand_mouth is not None and self.calibrated:
            self._covered_yawn(t, m, alerts, eyes_shut=closed_for >= COVER_EYES_S)

        # ------------------------------------------------------- tête / regard
        head_down_for = away_for = 0.0
        distracted = False
        reason = ""
        if self.calibrated:
            if p.head_down_s > 0:
                # L'angle appris ne vaut que pour cette distraction ; la posture
                # de sommeil « tête baissée » plus bas garde le seuil d'usine.
                head_down_for = self._head_down.update(
                    t, pitch > p.pitch_deg * self._tune("head_down_angle"))
                if head_down_for >= p.head_down_s:
                    distracted = True
                    reason = "Tête baissée"
                    self._alert(alerts, t, "head_down", p.head_down_level,
                                "Tête baissée — redressez-vous et regardez devant vous.",
                                {"pitch": round(pitch, 1)})

            # --- Hochement : la tête pique du nez, yeux fermés, puis se redresse.
            nodded = self._nod.update(t, pitch, None if blind else self._eye_is_closed, roll)
            # Image difficile (sombre, floue, visage loin) : la lecture des yeux rate
            # des fermetures, elle ne crée presque pas de fausses alarmes (mesuré).
            # On garde donc les règles des yeux, et l'on ajoute en renfort le
            # hochement reconnu à sa seule forme (chute puis sursaut), comme avec
            # des lunettes de soleil.
            by_shape = self._nod_shape.update(t, pitch, None, roll)
            if by_shape and m.eyes_degraded and not blind:
                nodded = True
            if nodded and t - self._last_nod_t < NOD_DEDUP_S:
                nodded = False                  # le même hochement, vu par les deux détecteurs
            if nodded:
                self._last_nod_t = t
            snap.eyes_degraded = m.eyes_degraded and not blind
            if nodded:
                self._nods.append(t)
                self._last_risk_t = t
                repeated = sum(1 for x in self._nods if t - x <= NOD_REPEAT_S) >= 2
                if repeated or p.nod_level == "alarm":
                    self._long_closures.append(t)   # équivaut à un micro-sommeil
                    critical = critical or "Tête qui pique du nez"
                    self._alert(alerts, t, "nodding", "alarm",
                                "Votre tête pique du nez — vous vous endormez, réveillez-vous !")
                else:
                    self._alert(alerts, t, "nodding", p.nod_level,
                                "Votre tête a piqué du nez : premier signe d'endormissement.")

            # --- Téléphone visible dans l'image (détecteur d'objets, voir objects.py).
            if p.phone_s > 0 and phone is not None:
                phone_for = self._phone.update(t, phone)
                if phone_for >= p.phone_s * self._tune("phone_delay"):
                    distracted = True
                    reason = "Téléphone en main"
                    self._alert(alerts, t, "phone", p.phone_level,
                                "Téléphone en main — posez-le et revenez à votre tâche."
                                if p.key != "conduite" else
                                "Téléphone au volant — posez-le immédiatement !",
                                {"phone_s": round(phone_for, 1)})

            # --- Postures de sommeil : tête en arrière, sur l'épaule, baissée.
            # Actives dans tous les profils : ce sont des signes d'endormissement,
            # pas de simple distraction.
            self._pose_hist.append((t, pitch, yaw, roll))
            while self._pose_hist and t - self._pose_hist[0][0] > STILL_WINDOW_S:
                self._pose_hist.popleft()
            if pitch < -HEAD_BACK_DEG:
                kind = "back"
            elif abs(roll) > HEAD_TILT_DEG:
                kind = "tilt"
            elif pitch > p.pitch_deg:
                kind = "down"
            else:
                kind = ""
            if kind:
                self._posture_kind = kind
                self._last_risk_t = t
            # Angle franc : seule cette posture peut mener à l'alarme. Une tête
            # un peu penchée (appuyée sur la main) ne donne qu'un avertissement ;
            # la tête baissée garde sa règle par profil (livre posé sur la table).
            deep = pitch < -DEEP_BACK_DEG or abs(roll) > DEEP_TILT_DEG
            self._deep = deep
            posture_for = self._posture.update(t, bool(kind))
            if posture_for == 0.0:
                self._sleep_counted = False
                self._sleep_evidence = 0.0
                self._posture_frames = self._posture_open = 0
            else:
                # Yeux nettement ouverts pendant la posture : relever la tête pour
                # parler à quelqu'un, regarder un écran en hauteur… Constaté en
                # usage réel : l'avertissement partait à tort dans ces cas.
                self._posture_frames += 1
                self._posture_open += int(not blind and eye < self.base_eye + 0.12)
                if deep and not self._is_moving():
                    # On accumule des « secondes de sommeil probable ». Les yeux
                    # sont mal lisibles sous ces angles : ils accélèrent ou
                    # ralentissent le compteur au lieu de décider seuls.
                    if blind:
                        rate = 1.0                  # lunettes : yeux inconnus
                    elif eye > on - POSE_EYE_MARGIN:
                        rate = EVIDENCE_CLOSED      # yeux probablement fermés
                    elif eye < self.base_eye + 0.12:
                        rate = EVIDENCE_OPEN        # yeux nettement ouverts
                    else:
                        rate = 1.0                  # illisibles
                    self._sleep_evidence += dt * rate
                eyes_open = self._posture_open >= 0.5 * self._posture_frames
                # Avertissement seulement si cela ressemble à un affaissement : yeux
                # pas nettement ouverts, ou posture franche et tête immobile.
                looks_asleep = not eyes_open or (deep and not self._is_moving())
                if posture_for >= p.posture_s * (0.6 if deep else 1.0) and looks_asleep:
                    label = POSTURE_LABELS[self._posture_kind]
                    distracted = True
                    reason = label
                    if self._posture_kind != "down" or p.head_down_s == 0:
                        self._alert(alerts, t, f"head_{self._posture_kind}", "warn",
                                    f"{label} — redressez-vous.")
                if self._sleep_evidence >= p.posture_s:
                    label = POSTURE_LABELS[self._posture_kind]
                    distracted = True
                    critical = critical or f"{label}, immobile"
                    if not self._sleep_counted:
                        self._sleep_counted = True
                        self._long_closures.append(t)
                    self._alert(alerts, t, "sleep_posture", "alarm",
                                f"{label} et immobile — vous vous endormez, réveillez-vous !")
            head_down_for = max(head_down_for, posture_for)

            if p.look_away_s > 0:
                head_away = abs(yaw) > p.yaw_deg * self._tune("look_away_angle")
                gaze_limit = min(0.95, GAZE_AWAY * self._tune("gaze_away"))
                gaze_away = not (self._eye_is_closed or blind) and abs(m.gaze_h) > gaze_limit
                away_for = self._away.update(t, head_away or gaze_away)
                if away_for >= p.look_away_s:
                    distracted = True
                    reason = "Regard détourné"
                    self._alert(alerts, t, "look_away", p.look_away_level,
                                "Regard détourné — revenez à votre tâche.",
                                {"yaw": round(abs(yaw), 1), "gaze": round(abs(m.gaze_h), 2),
                                 "by": "head" if head_away else "gaze"})

            if p.multi_face and self._multi.update(t, n_faces > 1) >= 2.0:
                distracted = True
                reason = "Plusieurs personnes"
                self._alert(alerts, t, "multi_face", "warn",
                            "Plusieurs visages détectés devant la caméra.")

            if p.eye_strain and m.distance_cm > 0:
                if self._close.update(t, m.distance_cm < TOO_CLOSE_CM) >= 15.0:
                    self._alert(alerts, t, "too_close", "info",
                                "Vous êtes très près de l'écran — reculez un peu.")

        snap.away_s = max(away_for, head_down_for)

        # -------------------------------------------------------- fenêtres
        # Derrière des lunettes, l'image ne compte pas dans les statistiques des
        # yeux (PERCLOS, clignements) : on ne sait pas s'ils sont ouverts.
        self._frames.append((t, dt, self._eye_is_closed, distracted, not blind))
        for dq, w in ((self._frames, WINDOW_S), (self._blinks, WINDOW_S),
                      (self._long_closures, 120.0), (self._yawns, EVENT_WINDOW_S),
                      (self._nods, EVENT_WINDOW_S)):
            self._prune(dq, t, w)

        present_time = sum(f[1] for f in self._frames if f[4])
        closed_time = sum(f[1] for f in self._frames if f[4] and f[2])
        # En début de session la fenêtre est courte : on la borne à 20 s pour
        # qu'une seule fermeture d'yeux ne pèse pas comme une somnolence installée.
        perclos = closed_time / max(present_time, PERCLOS_MIN_WINDOW_S) if present_time > 2.0 else 0.0
        span = min(WINDOW_S, max(1.0, present_time))
        blink_rate = len(self._blinks) * 60.0 / span if present_time > 10.0 else 0.0
        blink_dur = statistics.fmean(b[1] for b in self._blinks) if self._blinks else 0.0
        snap.perclos = perclos
        snap.blink_rate = blink_rate
        snap.blink_ms = blink_dur * 1000.0
        snap.yawns = len(self._yawns)
        snap.nods = len(self._nods)

        # ------------------------------------------------- portrait personnel
        # Moment calme : rien d'anormal, tête droite, bouche au repos, yeux visibles.
        calm = (self.calibrated and not blind and not distracted and not critical
                and self._fatigue < 20.0 and perclos < 0.10 and abs(pitch) < 12.0
                and abs(yaw) < 12.0 and m.mouth_open < 0.15 and not m.hand_mouth)
        if calm:
            self.sampler.add_frame(t, dt, None if self._eye_is_closed else m.eye_closed,
                                   m.jaw if m.mouth_open < 0.08 else None)
        self._calm_prev = calm

        # ---------------------------------------------------- score fatigue
        slow_blink, rare_blink = self._comfort()
        # Caméra lente (moins de 12 images/s) : un clignement de 100 ms tombe entre
        # deux images, ou paraît plus long qu'il n'est. Durée et fréquence des
        # clignements ne comptent alors plus ; les fermetures longues, si.
        blinks_measurable = self._frame_dt is None or self._frame_dt <= 1.0 / BLINK_MIN_FPS
        snap.blinks_measurable = blinks_measurable
        if self.calibrated:
            raw = (
                0.40 * _clip01((perclos - 0.06) / 0.24)
                + 0.20 * _clip01(len(self._yawns) / 4.0)
                + (0.15 * _clip01((blink_dur - slow_blink) / 0.25) if blinks_measurable else 0.0)
                + 0.20 * _clip01(len(self._nods) / 2.0)
                + 0.30 * _clip01(len(self._long_closures) / 2.0)
            )
            # Gain appris de votre ressenti en fin de session : seulement à la hausse.
            target = 100.0 * _clip01(raw * self._tune("fatigue_gain"))
            # Monte vite, redescend lentement.
            rate = 0.6 if target > self._fatigue else 0.08
            self._fatigue += (target - self._fatigue) * min(1.0, rate * dt)
            # Maximum « avant gain » : c'est lui que le ressenti vient corriger.
            self.max_fatigue = max(self.max_fatigue, self._fatigue / self._tune("fatigue_gain"))

            if perclos > 0.18 and present_time > 20.0:
                self._alert(alerts, t, "perclos", "warn",
                            f"Yeux fermés {perclos * 100:.0f} % du temps — signe net de fatigue.")
            if (p.eye_strain and blinks_measurable and present_time > 50.0
                    and 0 < blink_rate < rare_blink):
                self._alert(alerts, t, "low_blink", "info",
                            "Vous clignez peu des yeux — pensez à cligner et à regarder au loin.")
            if p.break_min > 0 and self._present_since is not None \
                    and t - self._present_since >= p.break_min * 60.0:
                self._present_since = t
                self._alert(alerts, t, "break", "info",
                            f"{p.break_min:.0f} min sans pause — levez-vous et regardez au loin 20 s.")

        return self._finish(snap, t, dt, alerts, distracted=distracted, absent=False,
                            away_s=snap.away_s, reason=reason, critical=critical)

    def _count_yawn(self, t: float, alerts: list[Alert]) -> None:
        self._yawns.append(t)
        self.total_yawns += 1
        if len(self._yawns) >= 3:
            self._alert(alerts, t, "yawn", "warn",
                        f"{len(self._yawns)} bâillements en 5 min — une pause s'impose.")

    def _covered_yawn(self, t: float, m: FaceMetrics, alerts: list[Alert],
                      eyes_shut: bool) -> None:
        """Main devant la bouche : compte un bâillement si l'épisode en a la forme."""
        c = self._cover
        if m.hand_mouth:
            if c is None:
                c = self._cover = {"start": t, "last": t, "sign": False,
                                   "yawns": self.total_yawns}
            c["last"] = t
            jaw_drop = self.base_jaw > 0 and m.jaw >= self.base_jaw * (1.0 + JAW_DROP)
            if jaw_drop or m.mouth_open > YAWN_LEVEL * self._tune("yawn_level") or eyes_shut:
                c["sign"] = True
        elif c is not None and t - c["last"] > COVER_GRACE_S:
            self._cover = None
            held = c["last"] - c["start"]
            # Déjà compté par la bouche visible : pas de doublon.
            if (COVER_MIN_S <= held <= COVER_MAX_S and c["sign"]
                    and self.total_yawns == c["yawns"]):
                self._count_yawn(t, alerts)

    def _is_moving(self) -> bool:
        """Vrai si la tête s'est réellement déplacée pendant la fenêtre d'observation."""
        hist = self._pose_hist
        if len(hist) < 8:
            return False
        middle = (hist[0][0] + hist[-1][0]) / 2.0
        first = [h for h in hist if h[0] <= middle]
        second = [h for h in hist if h[0] > middle]
        if len(first) < 3 or len(second) < 3:
            return False
        for axis in (1, 2, 3):
            shift = statistics.median(h[axis] for h in first) - statistics.median(h[axis] for h in second)
            if abs(shift) > MOVING_SHIFT_DEG:
                return True
        return False

    # ----------------------------------------------------------------- finish
    def _finish(self, snap: Snapshot, t: float, dt: float, alerts: list[Alert], *,
                distracted: bool, absent: bool, away_s: float, reason: str,
                critical: str = "") -> Snapshot:
        # `critical` : motif d'un endormissement constaté (yeux fermés, posture
        # de sommeil, tête basculée hors champ) ; force l'état Somnolence.
        microsleep = bool(critical)
        if distracted:
            self.distracted_s += dt

        recent = [f for f in self._frames if t - f[0] <= ATTENTION_WINDOW_S]
        total = sum(f[1] for f in recent)
        bad = sum(f[1] for f in recent if f[3])
        attention = 100.0 * (1.0 - bad / total) if total > 1.0 else 100.0
        # Une distraction en cours pèse immédiatement.
        if distracted:
            attention = min(attention, 45.0)

        fatigue = self._fatigue
        vigilance = min(100.0 - fatigue, attention)
        if microsleep:
            vigilance = min(vigilance, 10.0)

        if absent:
            state = ABSENT
        elif not self.calibrated:
            state = CALIBRATION
        elif microsleep or fatigue >= 65.0:
            state = SOMNOLENT
        elif distracted:
            state = DISTRAIT
        elif fatigue >= 35.0:
            state = FATIGUE
        else:
            state = ATTENTIF

        if state == SOMNOLENT and not microsleep:
            self._alert(alerts, t, "drowsy", "alarm",
                        "Somnolence détectée — arrêtez-vous et faites une vraie pause.")
            reason = reason or "Somnolence"
        elif state == FATIGUE:
            self._alert(alerts, t, "fatigue", "warn",
                        "Signes de fatigue — prévoyez une pause prochainement.")
            reason = reason or "Signes de fatigue"
        if critical:
            reason = critical

        snap.state = state
        snap.state_label = STATE_LABELS[state]
        snap.fatigue = fatigue
        snap.attention = attention
        snap.vigilance = max(0.0, vigilance)
        snap.away_s = away_s
        snap.reason = reason
        snap.alerts = alerts
        snap.alarm = any(a.level == "alarm" for a in alerts) or microsleep

        if self.calibrated and state != ABSENT:
            self._vig_sum += snap.vigilance * dt
            self._vig_time += dt
            self.min_vigilance = min(self.min_vigilance, snap.vigilance)
        return snap
