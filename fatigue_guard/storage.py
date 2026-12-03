"""Historique local des sessions (SQLite). Aucune image n'est jamais enregistrée."""
from __future__ import annotations

import json
import sqlite3
import time
from contextlib import closing
from datetime import date, datetime, timedelta

from .config import DATA_DIR, DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    started REAL NOT NULL,
    ended REAL,
    profile TEXT NOT NULL,
    duration_s REAL DEFAULT 0,
    present_s REAL DEFAULT 0,
    distracted_s REAL DEFAULT 0,
    avg_vigilance REAL DEFAULT 100,
    min_vigilance REAL DEFAULT 100,
    blinks INTEGER DEFAULT 0,
    yawns INTEGER DEFAULT 0,
    alarms INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    t REAL NOT NULL,
    kind TEXT NOT NULL,
    level TEXT NOT NULL,
    message TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_sessions_started ON sessions(started);
CREATE INDEX IF NOT EXISTS idx_events_t ON events(t);
-- Vos retours sur les alertes : seulement des chiffres, jamais d'image.
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    t REAL NOT NULL,
    profile TEXT NOT NULL,
    kind TEXT NOT NULL,
    level TEXT NOT NULL,
    verdict TEXT NOT NULL CHECK (verdict IN ('true', 'false')),
    data TEXT NOT NULL DEFAULT '{}'
);
-- Ressenti en fin de session (échelle de Karolinska, 1 à 9).
CREATE TABLE IF NOT EXISTS self_reports (
    session_id INTEGER PRIMARY KEY REFERENCES sessions(id) ON DELETE CASCADE,
    t REAL NOT NULL,
    kss INTEGER NOT NULL CHECK (kss BETWEEN 1 AND 9)
);
-- Portrait personnel par caméra : vos repères habituels (chiffres seulement).
CREATE TABLE IF NOT EXISTS portraits (
    camera TEXT PRIMARY KEY,
    updated REAL NOT NULL,
    data TEXT NOT NULL DEFAULT '{}'
);
"""
# Colonnes ajoutées après coup aux bases existantes.
MIGRATIONS = (("sessions", "max_fatigue", "REAL"),)


def _connect(path=None) -> sqlite3.Connection:
    path = path or DB_PATH
    if path != ":memory:":
        DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=5)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    for table, column, kind in MIGRATIONS:
        names = {r["name"] for r in conn.execute(f"PRAGMA table_info({table})")}
        if column not in names:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {kind}")
    return conn


class SessionRecorder:
    """Enregistre une session ; toutes les erreurs disque sont silencieuses."""

    def __init__(self, profile: str, path=None):
        self.path = path
        self.session_id: int | None = None
        self.last_session_id: int | None = None   # session enregistrée à la fermeture
        try:
            with closing(_connect(path)) as conn, conn:
                cur = conn.execute("INSERT INTO sessions (started, profile) VALUES (?, ?)",
                                   (time.time(), profile))
                self.session_id = cur.lastrowid
        except sqlite3.Error:
            pass

    def add_events(self, alerts) -> None:
        if self.session_id is None or not alerts:
            return
        now = time.time()
        try:
            with closing(_connect(self.path)) as conn, conn:
                conn.executemany(
                    "INSERT INTO events (session_id, t, kind, level, message) VALUES (?,?,?,?,?)",
                    [(self.session_id, now, a.kind, a.level, a.message) for a in alerts],
                )
        except sqlite3.Error:
            pass

    def close(self, analyzer, duration_s: float) -> None:
        if self.session_id is None:
            return
        try:
            with closing(_connect(self.path)) as conn, conn:
                if duration_s < 10:  # session trop courte pour être utile
                    conn.execute("DELETE FROM events WHERE session_id=?", (self.session_id,))
                    conn.execute("DELETE FROM sessions WHERE id=?", (self.session_id,))
                else:
                    conn.execute(
                        """UPDATE sessions SET ended=?, duration_s=?, present_s=?, distracted_s=?,
                           avg_vigilance=?, min_vigilance=?, blinks=?, yawns=?, alarms=?,
                           max_fatigue=? WHERE id=?""",
                        (time.time(), duration_s, analyzer.present_s, analyzer.distracted_s,
                         analyzer.mean_vigilance, analyzer.min_vigilance, analyzer.total_blinks,
                         analyzer.total_yawns, analyzer.total_alarms,
                         getattr(analyzer, "max_fatigue", None), self.session_id),
                    )
                    self.last_session_id = self.session_id
        except sqlite3.Error:
            pass
        self.session_id = None


# ------------------------------------------------------------------ apprentissage
def add_feedback(profile: str, kind: str, level: str, verdict: bool, data: dict | None = None,
                 path=None) -> bool:
    try:
        with closing(_connect(path)) as conn, conn:
            conn.execute(
                "INSERT INTO feedback (t, profile, kind, level, verdict, data) VALUES (?,?,?,?,?,?)",
                (time.time(), profile, kind, level, "true" if verdict else "false",
                 json.dumps(data or {})))
        return True
    except sqlite3.Error:
        return False


def feedback_records(path=None) -> list[dict]:
    try:
        with closing(_connect(path)) as conn:
            rows = conn.execute("SELECT * FROM feedback ORDER BY t").fetchall()
    except sqlite3.Error:
        return []
    out = []
    for r in rows:
        d = dict(r)
        try:
            d["data"] = json.loads(d["data"] or "{}")
        except ValueError:
            d["data"] = {}
        out.append(d)
    return out


def add_self_report(session_id: int, kss: int, path=None) -> bool:
    try:
        with closing(_connect(path)) as conn, conn:
            conn.execute("INSERT OR REPLACE INTO self_reports (session_id, t, kss) VALUES (?,?,?)",
                         (session_id, time.time(), int(kss)))
        return True
    except sqlite3.Error:
        return False


def self_reports(path=None) -> list[dict]:
    """Ressentis déclarés, avec la fatigue maximale mesurée pendant la session."""
    try:
        with closing(_connect(path)) as conn:
            rows = conn.execute(
                "SELECT r.session_id, r.kss, s.max_fatigue, s.profile FROM self_reports r "
                "JOIN sessions s ON s.id = r.session_id ORDER BY r.t").fetchall()
            return [dict(r) for r in rows]
    except sqlite3.Error:
        return []


def get_portrait(camera: str, path=None) -> dict | None:
    try:
        with closing(_connect(path)) as conn:
            row = conn.execute("SELECT data FROM portraits WHERE camera=?", (camera,)).fetchone()
    except sqlite3.Error:
        return None
    if row is None:
        return None
    try:
        return json.loads(row["data"])
    except ValueError:
        return None


def save_portrait(camera: str, data: dict, path=None) -> bool:
    try:
        with closing(_connect(path)) as conn, conn:
            conn.execute("INSERT OR REPLACE INTO portraits (camera, updated, data) VALUES (?,?,?)",
                         (camera, time.time(), json.dumps(data)))
        return True
    except sqlite3.Error:
        return False


def portraits(path=None) -> dict[str, dict]:
    try:
        with closing(_connect(path)) as conn:
            rows = conn.execute("SELECT camera, data FROM portraits ORDER BY camera").fetchall()
    except sqlite3.Error:
        return {}
    out = {}
    for r in rows:
        try:
            out[r["camera"]] = json.loads(r["data"])
        except ValueError:
            pass
    return out


def clear_learning(path=None) -> None:
    """Oublie retours, ressentis et portraits (l'historique des sessions est conservé)."""
    try:
        with closing(_connect(path)) as conn, conn:
            conn.execute("DELETE FROM feedback")
            conn.execute("DELETE FROM self_reports")
            conn.execute("DELETE FROM portraits")
    except sqlite3.Error:
        pass


def recent_sessions(limit: int = 20, path=None) -> list[dict]:
    try:
        with closing(_connect(path)) as conn:
            rows = conn.execute(
                "SELECT * FROM sessions WHERE ended IS NOT NULL ORDER BY started DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]
    except sqlite3.Error:
        return []


# ------------------------------------------------------------------ tendances
# Alertes qui traduisent de la fatigue (et non une simple distraction).
FATIGUE_KINDS = ("microsleep", "drowsy", "sleep_posture", "sleep_lost", "yawn", "perclos")


def _period_start(days: int, now: float | None) -> tuple[date, float]:
    """Premier jour de la période (inclus) et son horodatage à minuit, heure locale."""
    today = datetime.fromtimestamp(now if now is not None else time.time()).date()
    first = today - timedelta(days=days - 1)
    return first, datetime.combine(first, datetime.min.time()).timestamp()


def sessions_in_period(days: int, path=None, now: float | None = None) -> list[dict]:
    """Sessions terminées commencées pendant les `days` derniers jours, plus récentes d'abord."""
    _, since = _period_start(days, now)
    try:
        with closing(_connect(path)) as conn:
            rows = conn.execute(
                "SELECT * FROM sessions WHERE ended IS NOT NULL AND started >= ? "
                "ORDER BY started DESC", (since,)).fetchall()
            return [dict(r) for r in rows]
    except sqlite3.Error:
        return []


def daily_summary(days: int = 14, path=None, now: float | None = None) -> list[dict]:
    """Un bilan par jour de la période, jours sans session compris (vigilance = None).

    La vigilance du jour est la moyenne des sessions pondérée par leur durée.
    """
    first, _ = _period_start(days, now)
    out = {first + timedelta(days=i): {"day": first + timedelta(days=i), "sessions": 0,
                                       "duration_s": 0.0, "weighted": 0.0, "alarms": 0,
                                       "distracted_s": 0.0, "yawns": 0}
           for i in range(days)}
    for s in sessions_in_period(days, path, now):
        d = out.get(datetime.fromtimestamp(s["started"]).date())
        if d is None:
            continue
        d["sessions"] += 1
        d["duration_s"] += s["duration_s"]
        d["weighted"] += s["avg_vigilance"] * s["duration_s"]
        d["alarms"] += s["alarms"]
        d["distracted_s"] += s["distracted_s"]
        d["yawns"] += s["yawns"]
    result = []
    for d in out.values():
        weighted = d.pop("weighted")
        d["vigilance"] = weighted / d["duration_s"] if d["duration_s"] > 0 else None
        result.append(d)
    return result


def fatigue_by_hour(days: int = 14, path=None, now: float | None = None) -> list[int]:
    """Nombre d'alertes de fatigue pour chaque heure de la journée (0 à 23)."""
    _, since = _period_start(days, now)
    hours = [0] * 24
    marks = ",".join("?" * len(FATIGUE_KINDS))
    try:
        with closing(_connect(path)) as conn:
            rows = conn.execute(
                f"SELECT t FROM events WHERE t >= ? AND kind IN ({marks})",
                (since, *FATIGUE_KINDS)).fetchall()
    except sqlite3.Error:
        return hours
    for (t,) in rows:
        hours[datetime.fromtimestamp(t).hour] += 1
    return hours
