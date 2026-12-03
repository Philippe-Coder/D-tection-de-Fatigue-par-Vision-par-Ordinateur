"""Ajustements appris, prêts à être appliqués par l'analyseur."""
from __future__ import annotations

from .. import storage
from ..analyzer import GAZE_AWAY
from ..config import PROFILES, get_profile
from . import portrait
from .feedback import KNOBS, LOCKED_PROFILES, compute_tuning, counts, fatigue_gain


def bases(profile_key: str) -> dict[str, float]:
    """Valeur d'usine des réglages à mesure parlante (angles, regard)."""
    p = get_profile(profile_key)
    return {"look_away_angle": p.yaw_deg, "gaze_away": GAZE_AWAY,
            "head_down_angle": p.pitch_deg}


def tuning_for(profile_key: str, path=None) -> dict[str, float]:
    """Multiplicateurs à appliquer pour ce profil (vide = réglages d'usine)."""
    tuning = compute_tuning(profile_key, storage.feedback_records(path), bases(profile_key))
    gain = fatigue_gain(storage.self_reports(path))
    if gain > 1.0:
        tuning["fatigue_gain"] = gain
    return tuning


def all_tunings(path=None) -> dict[str, dict[str, float]]:
    records = storage.feedback_records(path)
    gain = fatigue_gain(storage.self_reports(path))
    out = {}
    for key in PROFILES:
        t = compute_tuning(key, records, bases(key))
        if gain > 1.0:
            t["fatigue_gain"] = gain
        out[key] = t
    return out


def _value(knob_key: str, profile_key: str) -> float | None:
    p = get_profile(profile_key)
    return {"look_away_angle": p.yaw_deg, "gaze_away": GAZE_AWAY,
            "head_down_angle": p.pitch_deg, "phone_delay": p.phone_s,
            "absent_delay": p.absent_s}.get(knob_key)


def describe(path=None) -> list[str]:
    """Ce qui a été appris, en phrases : « Regard détourné (bureau) : 28° → 34°, 7 retours »."""
    records = storage.feedback_records(path)
    lines = []
    for key, p in PROFILES.items():
        tuning = compute_tuning(key, records, bases(key))
        for knob_key, (n_false, n_true) in counts(key, records).items():
            knob = KNOBS[knob_key]
            m = tuning.get(knob_key, 1.0)
            base = _value(knob_key, key)
            n = n_false + n_true
            if key in LOCKED_PROFILES:
                change = "verrouillé (sécurité)"
            elif m > 1.001 and base:
                change = f"{base:g}{knob.unit} → {base * m:.3g}{knob.unit}"
            elif m > 1.001:
                change = f"seuil × {m:.2f}"
            else:
                change = "inchangé"
            lines.append(f"{knob.label} ({p.label.lower()}) : {change} · {n} retour"
                         f"{'s' if n > 1 else ''} ({n_false} fausse{'s' if n_false > 1 else ''})")
    gain = fatigue_gain(storage.self_reports(path))
    if gain > 1.0:
        lines.append(f"Score de fatigue plus sensible (× {gain:.2f}), d'après votre ressenti "
                     "en fin de session")
    return lines


def describe_portraits(path=None) -> list[str]:
    """Une ligne par caméra : « Repères personnels (caméra 0, 640×480) : … »."""
    return [portrait.describe(key, portrait.Portrait.from_dict(data))
            for key, data in storage.portraits(path).items()]
