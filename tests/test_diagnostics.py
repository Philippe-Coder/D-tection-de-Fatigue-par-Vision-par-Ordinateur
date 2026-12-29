"""Journal de diagnostic, arrêt de l'alarme au réveil, fil d'alertes par session."""
import csv
import os
import time

import numpy as np
import pytest

from fatigue_guard import diagnostics
from fatigue_guard import engine as engine_mod
from fatigue_guard.analyzer import Alert, FatigueAnalyzer, Snapshot
from fatigue_guard.config import get_profile
from fatigue_guard.evaluation import replay_rows
from fatigue_guard.features import FaceMetrics

FPS = 30
RNG = np.random.default_rng(9)


def face(eye=0.08):
    return FaceMetrics(eye_closed=eye, mouth_open=0.02, pitch=0.0, yaw=0.0, roll=0.0,
                       gaze_h=0.0, distance_cm=60.0, jaw=0.8)


# ------------------------------------------------------------------ journal
def test_journal_records_numbers_and_events_and_replays(tmp_path):
    """Une session réelle se rejoue telle quelle : mêmes alertes, événements ignorés."""
    log = diagnostics.DiagnosticLog(tmp_path, header="début · test")
    an = FatigueAnalyzer(get_profile("bureau"))
    t0 = time.monotonic()
    kinds = set()
    for i in range(int(12 * FPS)):
        eye = 0.9 if 8 * FPS <= i < 11 * FPS else 0.08      # 3 s les yeux fermés
        now = t0 + i / FPS
        snap = an.update(now, face(eye), 1)
        kinds |= {a.kind for a in snap.alerts}
        signals = {"eye_mediapipe": eye, "eye_fused": eye, "mouth": 0.02, "pitch_raw": 0.0,
                   "yaw_raw": 0.0, "roll_raw": 0.0, "gaze_h": 0.0, "distance_cm": 60.0,
                   "jaw": 0.8}
        log.frame(now, snap, signals, True, profile="bureau", quality="", denoise=False,
                  degraded=False, fps=30.0)
        if i == 9 * FPS:
            log.event("retour « fausse alerte » : microsleep", at=now)
    log.close()
    assert "microsleep" in kinds

    with open(log.path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    events = [r for r in rows if r["event"]]
    assert events[0]["event"].startswith("début") and "fausse alerte" in events[1]["event"]
    assert abs(float(events[1]["t"]) - 9.0) < 0.1          # daté à l'instant de l'alerte
    assert not any(r.get(k) for r in rows for k in ("image", "pixels"))   # que des chiffres

    replayed = replay_rows(log.path, "bureau")
    assert len(replayed) == int(12 * FPS)                   # lignes d'événement sautées
    assert "microsleep" in {k for r in replayed for k in r["alerts"].split("|") if k}


def test_old_journals_are_removed(tmp_path, monkeypatch):
    monkeypatch.setattr(diagnostics, "KEEP_FILES", 3)
    for i in range(5):
        (tmp_path / f"diagnostic_2026010{i}_000000.csv").write_text("x", encoding="utf-8")
    log = diagnostics.DiagnosticLog(tmp_path)
    log.close()
    kept = diagnostics.journals(tmp_path)
    assert len(kept) == 3 and log.path in kept


def test_engine_writes_a_journal_only_when_enabled(monkeypatch):
    class Cam:
        def read(self):
            time.sleep(0.01)
            return True, RNG.integers(90, 140, (240, 320, 3), dtype=np.uint8)

        def release(self):
            pass

    monkeypatch.setattr(engine_mod, "open_camera", lambda _i: Cam())
    for enabled in (False, True):
        eng = engine_mod.Engine("bureau", sound_enabled=False, record=False, use_cnn=False,
                                use_phone=False, use_hands=False)
        eng.diagnostic = enabled
        eng.start()
        try:
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline and not eng.running:
                time.sleep(0.05)
            time.sleep(1.0)
            eng.diagnostic_event("recalibrage demandé")
        finally:
            eng.stop()
        files = diagnostics.journals()
        assert bool(files) is enabled
    rows = list(csv.DictReader(open(files[0], encoding="utf-8", newline="")))
    assert rows[0]["event"].startswith("début · version")
    assert any(r["event"] == "recalibrage demandé" for r in rows)
    assert sum(1 for r in rows if not r["event"]) > 10      # une ligne par image


# ------------------------------------------------------------------ interface
pytest.importorskip("PySide6")


@pytest.fixture
def window(tmp_path, monkeypatch):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from fatigue_guard import alerts
    from fatigue_guard import settings as store
    from fatigue_guard.ui import window as win_mod

    win_mod.create_app()
    monkeypatch.setattr(store, "SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.setattr(alerts, "loop", lambda *a, **k: None)
    w = win_mod.MainWindow(store.Settings(), port=8798, persist=False)
    monkeypatch.setattr(w.tray, "showMessage", lambda *a: None)
    clock = {"t": 1000.0}
    monkeypatch.setattr(win_mod.time, "monotonic", lambda: clock["t"])
    w._clock = clock
    yield w
    w.alarm.dismiss()
    w.server.stop()
    w.tray.hide()
    w.deleteLater()


def awake_snap(eye_open=1.0, closed_s=0.0, alarm=False):
    return Snapshot(face_present=True, eye_open=eye_open, eyes_closed_s=closed_s, alarm=alarm)


def feed(window, seconds, **kw):
    for _ in range(int(seconds * 10)):
        window._clock["t"] += 0.1
        window._check_awake(awake_snap(**kw))


def test_alarm_stops_by_itself_once_eyes_stay_open(window):
    window._add_alert(Alert("microsleep", "alarm", "Yeux fermés depuis 2.0 s"))
    assert window.alarm.isVisible()
    feed(window, 0.5, eye_open=0.1, closed_s=2.5, alarm=True)    # encore endormi
    assert window.alarm.isVisible()
    feed(window, 2.0)                                            # yeux rouverts 2 s
    assert window.alarm.isVisible() and "arrêt de l'alarme" in window.alarm.hint.text()
    feed(window, 0.3, eye_open=0.2, closed_s=0.3)                # les paupières retombent
    feed(window, 2.5)                                            # le compte repart de zéro
    assert window.alarm.isVisible()
    feed(window, 0.7)
    assert not window.alarm.isVisible()
    assert "Réveil constaté" in window.home.banner.text.text()


def test_auto_stop_can_be_disabled_and_never_ends_a_test(window):
    window.settings.alarm_auto_stop = False
    window._add_alert(Alert("microsleep", "alarm", "Yeux fermés"))
    feed(window, 5.0)
    assert window.alarm.isVisible()                              # il faut cliquer
    window.alarm.dismiss()
    window.settings.alarm_auto_stop = True
    window._test_alarm()
    feed(window, 5.0)
    assert window.alarm.isVisible()                              # le test reste affiché


def test_new_session_starts_with_an_empty_alert_feed(window, monkeypatch):
    window._add_alert(Alert("yawn", "warn", "5 bâillements en 5 min"))
    assert window.home.feed._items and window.details.feed._items
    monkeypatch.setattr(window.engine, "start", lambda: None)
    window.start()
    assert not window.home.feed._items and not window.details.feed._items
    assert window._feedback_items == {}


def test_settings_toggles_reach_the_engine(window):
    page = window.settings_page
    page.diagnostic.setChecked(True)
    assert window.engine.diagnostic is True and window.settings.diagnostic_log
    page.diagnostic.setChecked(False)
    assert window.engine.diagnostic is False
    page.auto_stop.setChecked(False)
    assert window.settings.alarm_auto_stop is False
