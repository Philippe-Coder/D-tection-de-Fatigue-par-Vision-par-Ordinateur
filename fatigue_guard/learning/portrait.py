"""Portrait personnel : vos repères habituels, appris d'une session à l'autre.

À chaque session, l'analyseur note vos mesures pendant les moments calmes
(attentif, peu de fatigue, tête droite, bouche fermée, yeux visibles) : niveau
des yeux au repos, distance nez-menton, durée et fréquence des clignements. À
la fin, ces repères rejoignent votre portrait par une moyenne glissante lente.

Le portrait sert de garde-fou à la calibration de 5 s du début de session :
- si vous démarrez les yeux mi-clos (fatigue) ou en plissant les yeux, la
  référence des yeux ne peut pas être plus « fermée » que votre habitude, sinon
  un endormissement serait détecté plus tard ;
- si vous démarrez avec des lunettes de soleil, la référence des yeux vient du
  portrait au lieu d'une mesure impossible ;
- si vous parlez pendant la calibration, la référence du menton reste la vôtre.
Il n'assouplit donc jamais la détection d'endormissement. Seuls deux repères de
confort (durée normale d'un clignement, fréquence habituelle) se règlent sur
vous, dans des bornes étroites, et jamais en conduite ni en examen.

Un portrait par caméra, résolution et mode de mesure des yeux : la webcam du
bureau et celle de la voiture ne donnent pas les mêmes valeurs.
"""
from __future__ import annotations

import statistics
from dataclasses import dataclass, field

MIN_SESSIONS = 3            # repère utilisé à partir de 3 sessions concordantes
MIN_CALM_S = 120.0          # temps calme minimal pour qu'une session compte
MIN_BLINKS = 20
SAMPLE_EVERY_S = 0.2        # échantillonnage des mesures continues
MAX_SAMPLES = 6000          # ~20 min de moments calmes
SLOW_ALPHA = 0.2            # poids d'une nouvelle session une fois le portrait établi

# Bornes plausibles, et écart au-delà duquel une session est jugée anormale
# (mauvaise lumière, autre personne…) et ignorée pour ce repère.
FIELDS = {
    "eye_rest": {"range": (0.0, 0.35), "tol": 0.10},
    "jaw_rest": {"range": (0.3, 3.0), "tol": 0.15},
    "blink_ms": {"range": (60.0, 500.0), "tol": 120.0},
    "blink_rate": {"range": (2.0, 50.0), "tol": 12.0},
}
EYE_MARGIN = 0.05           # la référence des yeux peut dépasser le portrait de 0,05 au plus
JAW_MARGIN = 0.05           # référence du menton : +5 % au plus


def camera_key(index: int, width: int, height: int, mode: str | bool) -> str:
    """`mode` : mesure des yeux — "mp" (MediaPipe seul), "cnn", "cnnp" (CNN personnel).

    Un booléen vaut "cnn" / "mp".
    """
    if isinstance(mode, bool):
        mode = "cnn" if mode else "mp"
    return f"{index}:{width}x{height}:{mode}"


def camera_label(key: str) -> str:
    """« caméra 0, 640×480 » à partir de la clé."""
    try:
        index, size, _mode = key.split(":")
        return f"caméra {index}, {size.replace('x', '×')}"
    except ValueError:
        return key


@dataclass
class Portrait:
    sessions: int = 0
    values: dict[str, float] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)

    def get(self, name: str) -> float | None:
        """Valeur du repère s'il est établi (assez de sessions), sinon None."""
        if self.counts.get(name, 0) >= MIN_SESSIONS:
            return self.values.get(name)
        return None

    def to_dict(self) -> dict:
        return {"sessions": self.sessions, "values": dict(self.values),
                "counts": dict(self.counts)}

    @classmethod
    def from_dict(cls, data: dict | None) -> Portrait:
        data = data or {}
        values = {k: float(v) for k, v in (data.get("values") or {}).items() if k in FIELDS}
        counts = {k: int(v) for k, v in (data.get("counts") or {}).items() if k in FIELDS}
        return cls(int(data.get("sessions", 0)), values, counts)


def merge(portrait: Portrait | None, summary: dict) -> Portrait:
    """Intègre le résumé d'une session au portrait (moyenne glissante bornée)."""
    p = Portrait.from_dict(portrait.to_dict() if portrait else None)
    used = False
    for name, spec in FIELDS.items():
        value = summary.get(name)
        if value is None:
            continue
        lo, hi = spec["range"]
        if not lo <= value <= hi:
            continue
        n = p.counts.get(name, 0)
        old = p.values.get(name)
        if old is not None and n >= MIN_SESSIONS:
            tol = spec["tol"] * (old if name == "jaw_rest" else 1.0)
            if abs(value - old) > tol:
                continue            # session atypique : ignorée pour ce repère
        alpha = max(SLOW_ALPHA, 1.0 / (n + 1))
        p.values[name] = value if old is None else old + alpha * (value - old)
        p.counts[name] = n + 1
        used = True
    if used:
        p.sessions += 1
    return p


class Sampler:
    """Collecte, pendant une session, les mesures des moments calmes."""

    def __init__(self) -> None:
        self.calm_s = 0.0
        self._eyes: list[float] = []
        self._jaws: list[float] = []
        self._blinks: list[float] = []
        self._last_sample = -1e9

    def add_frame(self, t: float, dt: float, eye: float | None, jaw: float | None) -> None:
        """Image calme ; `eye` = None pendant une fermeture, `jaw` = None bouche ouverte."""
        self.calm_s += dt
        if t - self._last_sample < SAMPLE_EVERY_S or len(self._eyes) >= MAX_SAMPLES:
            return
        self._last_sample = t
        if eye is not None:
            self._eyes.append(eye)
        if jaw is not None and jaw > 0:
            self._jaws.append(jaw)

    def add_blink(self, duration_s: float) -> None:
        self._blinks.append(duration_s)

    def summary(self) -> dict | None:
        if self.calm_s < MIN_CALM_S:
            return None
        out: dict[str, float] = {"calm_s": round(self.calm_s, 1)}
        if len(self._eyes) >= 100:
            eyes = sorted(self._eyes)
            out["eye_rest"] = eyes[len(eyes) // 4]       # comme la calibration
        if len(self._jaws) >= 100:
            out["jaw_rest"] = statistics.median(self._jaws)
        if len(self._blinks) >= MIN_BLINKS:
            out["blink_ms"] = statistics.median(self._blinks) * 1000.0
            out["blink_rate"] = len(self._blinks) * 60.0 / self.calm_s
        return out


def describe(key: str, portrait: Portrait) -> str:
    """Une ligne lisible pour les réglages et la ligne de commande."""
    where = camera_label(key)
    n = portrait.sessions
    if all(portrait.get(f) is None for f in FIELDS):
        return (f"Repères personnels ({where}) : en cours, {n} session{'s' if n > 1 else ''} "
                f"sur {MIN_SESSIONS}")
    parts = []
    if portrait.get("eye_rest") is not None:
        parts.append(f"yeux au repos {portrait.get('eye_rest'):.2f}")
    if portrait.get("blink_ms") is not None:
        parts.append(f"clignement {portrait.get('blink_ms'):.0f} ms")
    if portrait.get("blink_rate") is not None:
        parts.append(f"{portrait.get('blink_rate'):.0f} clignements/min")
    if portrait.get("jaw_rest") is not None:
        parts.append("menton repéré")
    return f"Repères personnels ({where}) : {', '.join(parts)} · {n} sessions"
