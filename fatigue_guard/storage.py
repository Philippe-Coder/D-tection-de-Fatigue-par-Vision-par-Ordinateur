"""Historique local des sessions (SQLite). Aucune image n'est jamais enregistrée."""
from __future__ import annotations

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
"""


def _connect(path=None) -> sqlite3.Connection:
    path = path or DB_PATH
    if path != ":memory:":
        DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=5)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    return conn


class SessionRecorder:
    """Enregistre une session ; toutes les erreurs disque sont silencieuses."""

    def __init__(self, profile: str, path=None):
        self.path = path
        self.session_id: int | None = None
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
                           avg_vigilance=?, min_vigilance=?, blinks=?, yawns=?, alarms=?
                           WHERE id=?""",
                        (time.time(), duration_s, analyzer.present_s, analyzer.distracted_s,
                         analyzer.mean_vigilance, analyzer.min_vigilance, analyzer.total_blinks,
                         analyzer.total_yawns, analyzer.total_alarms, self.session_id),
                    )
        except sqlite3.Error:
            pass
        self.session_id = None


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
