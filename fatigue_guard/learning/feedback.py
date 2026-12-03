"""Apprentissage par vos retours (« Fausse alerte » / « C'était juste »).

Principe : les règles de sécurité restent celles de l'analyseur ; l'apprentissage
ne fait que DÉCALER certains seuils de distraction, pour vous et pour un profil
donné, dans des limites strictes.

- Chaque réglage ajustable (`Knob`) correspond à un type d'alerte.
- Quand l'alerte porte une mesure parlante (angle de la tête, du regard), une
  régression logistique à une variable estime, d'après vos retours, l'angle à
  partir duquel l'alerte est « juste » chez vous. Deux observations fictives
  encodent le réglage d'usine : avec peu de retours, on reste près de lui.
- Sinon (délais), on estime la part de fausses alertes (estimateur bayésien
  simple) et on allonge le délai en proportion.

Garde-fous :
- rien ne bouge avant MIN_FEEDBACK retours pour ce réglage et ce profil ;
- un seuil ne peut que s'assouplir, et au plus de `max_relax` ;
- les alarmes d'endormissement ne sont jamais ajustées ;
- conduite et examen sont verrouillés : vos retours y sont notés, mais ne
  changent rien (sécurité au volant ; surveillance qui ne doit pas pouvoir
  être contournée par la personne surveillée).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

MIN_FEEDBACK = 5
LOCKED_PROFILES = ("conduite", "examen")


@dataclass(frozen=True)
class Knob:
    key: str
    alert: str                  # type d'alerte concerné
    label: str
    feature: str | None         # mesure parlante dans Alert.data (None = délai)
    max_relax: float            # multiplicateur maximal du seuil
    unit: str = ""
    trigger: str | None = None  # valeur de data["by"] requise (regard / tête)


KNOBS = {k.key: k for k in (
    Knob("look_away_angle", "look_away", "Regard détourné (tête tournée)", "yaw", 1.35, "°",
         trigger="head"),
    Knob("gaze_away", "look_away", "Regard détourné (yeux)", "gaze", 1.30, trigger="gaze"),
    Knob("head_down_angle", "head_down", "Tête baissée", "pitch", 1.30, "°"),
    Knob("phone_delay", "phone", "Téléphone en main", None, 2.0, " s"),
    Knob("absent_delay", "absent", "Visage absent", None, 2.0, " s"),
    Knob("yawn_level", "yawn", "Bâillements", None, 1.40),
)}

# Ces alertes demandent un retour (utile pour l'historique et le niveau 3),
# mais ne sont jamais assouplies automatiquement.
SLEEP_KINDS = ("microsleep", "sleep_posture", "sleep_lost", "drowsy", "nodding")


def knob_for(kind: str, data: dict | None) -> Knob | None:
    """Réglage concerné par une alerte, ou None."""
    by = (data or {}).get("by")
    for knob in KNOBS.values():
        if knob.alert == kind and (knob.trigger is None or knob.trigger == by):
            return knob
    return None


# ------------------------------------------------------------------ modèles
def _logistic_boundary(xs: list[float], ys: list[int], weights: list[float]) -> float | None:
    """Point où P(alerte juste) = 0,5, par régression logistique (Newton, L2 léger)."""
    a, b = 1.0, 0.0
    for _ in range(50):
        ga = gb = haa = hab = hbb = 0.0
        for x, y, w in zip(xs, ys, weights):
            z = max(-30.0, min(30.0, a * x + b))
            p = 1.0 / (1.0 + math.exp(-z))
            r = w * (p - y)
            ga += r * x
            gb += r
            s = w * p * (1 - p)
            haa += s * x * x
            hab += s * x
            hbb += s
        ga += 0.01 * a                     # régularisation : évite une pente infinie
        haa += 0.01
        hbb += 0.01
        det = haa * hbb - hab * hab
        if abs(det) < 1e-12:
            break
        da = (hbb * ga - hab * gb) / det
        db = (haa * gb - hab * ga) / det
        a, b = a - da, b - db
        if abs(da) + abs(db) < 1e-8:
            break
    if a <= 1e-6:
        return None                        # pas de tendance exploitable
    return -b / a


def fit_multiplier(knob: Knob, samples: list[tuple[float | None, bool]],
                   base: float | None = None) -> float:
    """Multiplicateur du seuil (≥ 1) appris de `samples` = [(mesure, juste ?)]."""
    if len(samples) < MIN_FEEDBACK:
        return 1.0
    n_false = sum(1 for _, ok in samples if not ok)
    if n_false == 0:
        return 1.0
    confidence = min(1.0, len(samples) / (2 * MIN_FEEDBACK))

    values = [(v, ok) for v, ok in samples if v is not None]
    if knob.feature and base and len(values) >= MIN_FEEDBACK:
        xs = [abs(v) / base for v, _ in values]
        if max(xs) - min(xs) > 0.05:
            # Réglage d'usine : juste au-dessus du seuil, faux en dessous.
            xs_all = xs + [1.25, 0.85]
            ys_all = [int(ok) for _, ok in values] + [1, 0]
            ws_all = [1.0] * len(xs) + [1.5, 1.5]
            boundary = _logistic_boundary(xs_all, ys_all, ws_all)
            if boundary is not None:
                target = min(knob.max_relax, max(1.0, boundary))
                return 1.0 + (target - 1.0) * confidence

    # Délais, ou mesure peu parlante : part estimée de fausses alertes.
    p_false = (n_false + 1) / (len(samples) + 2)
    strength = min(1.0, max(0.0, (p_false - 0.5) / 0.4))
    return 1.0 + (knob.max_relax - 1.0) * strength * confidence


def compute_tuning(profile: str, records: list[dict], bases: dict[str, float]) -> dict[str, float]:
    """Multiplicateurs par réglage pour un profil, d'après les retours enregistrés.

    `records` : dicts {profile, kind, verdict ('false'|'true'), data}.
    `bases` : valeur d'usine de chaque réglage à mesure parlante (angles).
    """
    if profile in LOCKED_PROFILES:
        return {}
    by_knob: dict[str, list[tuple[float | None, bool]]] = {}
    for r in records:
        if r["profile"] != profile:
            continue
        knob = knob_for(r["kind"], r.get("data"))
        if knob is None:
            continue
        value = (r.get("data") or {}).get(knob.feature) if knob.feature else None
        by_knob.setdefault(knob.key, []).append((value, r["verdict"] == "true"))
    out = {}
    for key, samples in by_knob.items():
        m = fit_multiplier(KNOBS[key], samples, bases.get(key))
        if m > 1.001:
            out[key] = round(m, 3)
    return out


def counts(profile: str, records: list[dict]) -> dict[str, tuple[int, int]]:
    """(fausses, justes) par réglage, pour l'affichage."""
    out: dict[str, list[int]] = {}
    for r in records:
        knob = knob_for(r["kind"], r.get("data"))
        if knob is None or r["profile"] != profile:
            continue
        c = out.setdefault(knob.key, [0, 0])
        c[0 if r["verdict"] == "false" else 1] += 1
    return {k: (v[0], v[1]) for k, v in out.items()}


# ------------------------------------------------------------- ressenti (KSS)
# Échelle de somnolence de Karolinska (1 = très éveillé … 9 = lutte contre le
# sommeil). Si vous vous dites somnolent alors que le score de fatigue restait
# bas, le score devient plus sensible pour vous. Jamais l'inverse.
KSS_TARGET = {7: 50.0, 8: 65.0, 9: 80.0}
KSS_MIN_REPORTS = 3
FATIGUE_GAIN_MAX = 1.3


def fatigue_gain(reports: list[dict]) -> float:
    """`reports` : dicts {kss, max_fatigue} ; renvoie le gain du score (≥ 1)."""
    sleepy = [r for r in reports if r.get("kss") in KSS_TARGET and r.get("max_fatigue") is not None]
    if len(sleepy) < KSS_MIN_REPORTS:
        return 1.0
    ratios = sorted(KSS_TARGET[r["kss"]] / max(float(r["max_fatigue"]), 10.0) for r in sleepy)
    median = ratios[len(ratios) // 2]
    return round(min(FATIGUE_GAIN_MAX, max(1.0, median)), 3)
